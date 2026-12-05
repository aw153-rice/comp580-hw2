"""Content-level reuse: fold repeated tool outputs into exact diffs when shorter.

Similarity uses MinHash over number-masked word 3-shingles. Diffs are computed
on original lines so numbers, identifiers, and configuration values stay literal.
Only full (unfolded) prior outputs are indexed as whole-file bases, avoiding
multi-hop diff chains.
"""

import difflib
import os
import re
import time

from assignment2.minhash import LSHIndex, MinHasher, tokens

READ_MAX_LINES = 4000
_DIGITS = re.compile(r"\d+")
_HEXISH = re.compile(r"^[0-9a-f]+$")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_MIN_PARA_CHARS = 40


def masked_tokens(text):
    """common.content_tokens: digit runs and hex-like ids collapse to 0."""
    masked = []
    for token in tokens(text):
        if _HEXISH.match(token) and any(char.isdigit() for char in token):
            masked.append("0")
        else:
            masked.append(_DIGITS.sub("0", token))
    return masked


def masked_shingles(text, k=3):
    toks = masked_tokens(text)
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def numbered_text(lines, start=1):
    return "\n".join("%d\t%s" % (number, line) for number, line in enumerate(lines, start))


def _strip_quote(line):
    depth = 0
    rest = line
    while rest.startswith(">"):
        depth += 1
        rest = rest[1:]
        if rest.startswith(" "):
            rest = rest[1:]
    return depth, rest


def _paragraphs(lines):
    """Split lines into (start_line, end_line, orig_lines, dequoted_lines) blocks.

    Splits on blank lines (including bare quote markers like '>') and on quote-depth
    transitions so email attribution headers remain separate from quoted bodies.
    """
    paragraphs = []
    current_orig = []
    current_deq = []
    current_depth = None
    start_line = None

    def flush(end_line):
        nonlocal current_orig, current_deq, current_depth, start_line
        if current_orig:
            paragraphs.append((start_line, end_line, current_orig, current_deq))
            current_orig = []
            current_deq = []
            current_depth = None
            start_line = None

    for lineno, line in enumerate(lines, 1):
        depth, deq = _strip_quote(line)
        if deq.strip() == "":
            flush(lineno - 1)
            continue
        if current_depth is not None and depth != current_depth:
            flush(lineno - 1)
        if start_line is None:
            start_line = lineno
            current_depth = depth
        current_orig.append(line)
        current_deq.append(deq)
    flush(len(lines))
    return paragraphs


def _para_key(dequoted_lines):
    return "\n".join(line.rstrip() for line in dequoted_lines)


def _unified(prior_lines, prior_label, lines, label):
    body = "\n".join(difflib.unified_diff(
        prior_lines, lines, fromfile=prior_label, tofile=label, n=0, lineterm=""))
    header = "[reuse] repeats %s" % prior_label
    return header if not body else header + "\n" + body


def reconstruct(base_lines, folded):
    """Apply the unified diff inside a single-file [reuse] body."""
    diff_lines = []
    for line in folded.splitlines():
        if line.startswith("[reuse]"):
            continue
        diff_lines.append(line)
    index = 0
    while index < len(diff_lines) and (diff_lines[index].startswith("--- ")
                                       or diff_lines[index].startswith("+++ ")):
        index += 1
    output = []
    position = 0
    base = list(base_lines)
    while index < len(diff_lines):
        header = _HUNK.match(diff_lines[index])
        if not header:
            index += 1
            continue
        old_start = int(header.group(1))
        old_count = int(header.group(2)) if header.group(2) is not None else 1
        index += 1
        removed = []
        added = []
        while index < len(diff_lines) and not diff_lines[index].startswith("@@"):
            row = diff_lines[index]
            index += 1
            if row.startswith("\\"):
                continue
            if row.startswith("+"):
                added.append(row[1:])
            elif row.startswith("-"):
                removed.append(row[1:])
            elif row.startswith(" "):
                removed.append(row[1:])
                added.append(row[1:])
        # A zero-length old range names the line after which the hunk inserts.
        copy_until = old_start if old_count == 0 else old_start - 1
        if copy_until < position:
            copy_until = position
        output.extend(base[position:copy_until])
        output.extend(added)
        position = copy_until + len(removed)
    output.extend(base[position:])
    return output


class ContentCache:
    """Prior unfolded tool outputs for one agent trajectory."""

    def __init__(self, threshold=0.80, min_savings=0.20, para_threshold=0.90):
        self.threshold = threshold
        self.min_savings = min_savings
        self.para_threshold = para_threshold
        self.hasher = MinHasher()
        self.lsh = LSHIndex(bands=16, rows=8)
        self.entries = []
        self.by_path = {}
        self.para_exact = {}
        self.para_entries = []
        self.para_lsh = LSHIndex(bands=16, rows=8)
        self.seconds = 0.0

    def compress(self, path, lines, numbered=True):
        """Return a [reuse] fold, or None when the caller should return full output."""
        started = time.perf_counter()
        try:
            return self._compress(path, lines, numbered)
        finally:
            self.seconds += time.perf_counter() - started

    def _raw_len(self, lines, numbered):
        return len(numbered_text(lines)) if numbered else len("\n".join(lines))

    def _saves(self, folded, raw_len):
        if raw_len <= 0:
            return False
        return len(folded) <= raw_len * (1.0 - self.min_savings)

    def _compress(self, path, lines, numbered):
        raw_len = self._raw_len(lines, numbered)

        # Exact re-read of a previously shown full file, or invalidation after edit.
        if path in self.by_path:
            prev = self.entries[self.by_path[path]]
            if prev["active"] and prev["lines"] == lines:
                header = "[reuse] repeats %s" % path
                return header if self._saves(header, raw_len) else None
            prev["active"] = False

        text = "\n".join(lines)
        paragraphs = _paragraphs(lines)

        if len(text) < 400:
            if len(text) >= _MIN_PARA_CHARS and len(paragraphs) >= 2:
                self._index_paragraphs(path, paragraphs)
            return None

        shingle_set = masked_shingles(text)
        signature = self.hasher.signature(shingle_set)

        # 1. Whole-file match against previously shown (unfolded) full outputs only.
        best = None
        best_estimate = -1.0
        for item_id in self.lsh.query(signature):
            entry = self.entries[item_id]
            if not entry["active"] or entry["path"] == path:
                continue
            estimate = self.hasher.estimate(signature, entry["signature"])
            if estimate >= self.threshold and estimate > best_estimate:
                best = entry
                best_estimate = estimate
        if best is not None:
            folded = _unified(best["lines"], best["path"], lines, path)
            if self._saves(folded, raw_len):
                return folded

        # 2. Paragraph-level fold (e.g., quoted email replies or repeated sections).
        if len(paragraphs) >= 2 and (self.para_exact or self.para_entries):
            chunked, unfolded_paras = self._chunk_fold(path, paragraphs, numbered)
            if chunked is not None and self._saves(chunked, raw_len):
                self._index_paragraphs(path, unfolded_paras)
                return chunked

        # 3. Not folded: caller returns full output, so index as an unfolded base.
        self._index_full(path, lines, signature, paragraphs)
        return None

    def _chunk_fold(self, path, paragraphs, numbered):
        parts = []
        unfolded_paras = []
        folded_any = False

        for para in paragraphs:
            start_line, end_line, orig_lines, deq_lines = para
            raw_para = (numbered_text(orig_lines, start=start_line)
                        if numbered else "\n".join(orig_lines))
            key = _para_key(deq_lines)

            if len(key) < _MIN_PARA_CHARS:
                parts.append(raw_para)
                unfolded_paras.append(para)
                continue

            exact = self.para_exact.get(key)
            if exact is not None and exact[0] != path:
                ref = "[reuse] repeats %s lines %d-%d" % exact
                if len(ref) < len(raw_para):
                    parts.append(ref)
                    folded_any = True
                    continue

            shingle_set = masked_shingles(key)
            if not shingle_set:
                parts.append(raw_para)
                unfolded_paras.append(para)
                continue

            signature = self.hasher.signature(shingle_set)
            best = None
            best_estimate = self.para_threshold
            for pid in self.para_lsh.query(signature):
                previous = self.para_entries[pid]
                if previous["path"] == path:
                    continue
                estimate = self.hasher.estimate(signature, previous["signature"])
                if estimate >= best_estimate:
                    best = previous
                    best_estimate = estimate
            if best is not None:
                prior_label = "%s lines %d-%d" % (best["path"], best["start"], best["end"])
                cur_label = "%s lines %d-%d" % (path, start_line, end_line)
                diff = _unified(best["lines"], prior_label, deq_lines, cur_label)
                if len(diff) < len(raw_para):
                    parts.append(diff)
                    folded_any = True
                    continue

            parts.append(raw_para)
            unfolded_paras.append(para)

        if not folded_any:
            return None, []
        return "\n\n".join(parts), unfolded_paras

    def _index_full(self, path, lines, signature, paragraphs):
        entry = {
            "path": path,
            "lines": list(lines),
            "signature": signature,
            "active": True,
        }
        entry_id = len(self.entries)
        self.entries.append(entry)
        self.by_path[path] = entry_id
        self.lsh.insert(entry_id, signature)
        if len(paragraphs) >= 2:
            self._index_paragraphs(path, paragraphs)

    def _index_paragraphs(self, path, paragraphs):
        for start_line, end_line, _orig_lines, deq_lines in paragraphs:
            key = _para_key(deq_lines)
            if len(key) < _MIN_PARA_CHARS:
                continue
            self.para_exact.setdefault(key, (path, start_line, end_line))
            shingle_set = masked_shingles(key)
            if not shingle_set:
                continue
            signature = self.hasher.signature(shingle_set)
            pid = len(self.para_entries)
            self.para_entries.append({
                "path": path,
                "start": start_line,
                "end": end_line,
                "lines": list(deq_lines),
                "signature": signature,
            })
            self.para_lsh.insert(pid, signature)


def _resolve(root, path):
    full = os.path.realpath(os.path.join(root, path))
    if full != root and not full.startswith(root + os.sep):
        raise PermissionError("%r escapes the working directory" % path)
    return full


def read_file_tool(workdir, cache):
    """Spartacus read_file that may return a [reuse] fold. Name matches the builtin."""
    from spartacus.tools import tool

    root = os.path.realpath(workdir)

    @tool("Read a file, with line numbers",
          path="File to read, relative to the working directory")
    def read_file(path):
        full = _resolve(root, path)
        with open(full, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
        shown = lines[:READ_MAX_LINES]
        folded = cache.compress(path, shown, numbered=True)
        if folded is not None:
            if len(lines) > READ_MAX_LINES:
                return folded + ("\n... truncated at %d lines; the file has %d"
                                 % (READ_MAX_LINES, len(lines)))
            return folded
        numbered = ["%d\t%s" % (number, line) for number, line in enumerate(shown, 1)]
        if len(lines) > READ_MAX_LINES:
            numbered.append("... truncated at %d lines; the file has %d"
                            % (READ_MAX_LINES, len(lines)))
        return "\n".join(numbered)

    return read_file


def bash_tool(workdir, cache):
    """Spartacus bash wrapper that folds repeated multi-line command outputs."""
    from spartacus.tools import core_tools, tool

    base_bash = next(item for item in core_tools(workdir) if item.name == "bash")

    @tool("Run a shell command in the working directory",
          command="Command line, run through the shell",
          timeout="Seconds to wait before killing it")
    def bash(command, timeout="120"):
        output = base_bash.run(command=command, timeout=timeout)
        if ("\n" in output and len(output) >= 400
                and not output.startswith("ERROR:")
                and not output.startswith("(exit ")):
            folded = cache.compress("bash:%s" % command, output.splitlines(), numbered=False)
            if folded is not None:
                return folded
        return output

    return bash


def content_tools(workdir, cache):
    """Return Spartacus extra_tools overriding read_file and bash with content reuse."""
    return [read_file_tool(workdir, cache), bash_tool(workdir, cache)]
