"""Run the four reuse configurations, and the offline checks that gate them.

Spartacus is imported only when a live mode actually starts. Self-checks and
the label scorer never call the model. hidden/ is read only by --score-labels,
after lookup has already decided.
"""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import contextlib
import importlib
import json
import os
import random
import shutil
import sys
import threading
import time

from assignment2 import content, minhash, policy
from assignment2.datasets import common

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATASETS = (
    "tickets", "bugs", "docs", "citations",
    "hosts", "configs", "revisions", "logs",
)
CORPUS = policy.CORPUS
MODEL = "gemini-3.5-flash-lite"
MAX_TURNS = 60
DEFAULT_MAX_TPM = 2_500_000
RATE_WINDOW_SECONDS = 60.0
RATE_COOLDOWN_SECONDS = 15.0
PROMPT = ("Read INSTRUCTIONS.md and task.json. Follow the instructions. "
          "Write answer.json and nothing else.")
MODES = {
    "baseline": (False, False),
    "task": (True, False),
    "content": (False, True),
    "both": (True, True),
}


def dataset_root(name):
    return os.path.join(ROOT, "assignment2", "datasets", name)


def env_dir(name):
    return os.path.join(dataset_root(name), "env")


def load_jsonl_tasks(name):
    incoming = os.path.join(env_dir(name), "incoming")
    tasks = []
    for filename in sorted(os.listdir(incoming)):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(incoming, filename), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    tasks.sort(key=lambda task: (task.get("seq", 0), task.get("tid", "")))
    return tasks


def passed(checks):
    return all(item[0] for item in checks.values())


def grade_task(name, tid, answer):
    module = importlib.import_module("assignment2.datasets.%s.verify" % name)
    checks = module.grade(tid, answer)
    return passed(checks), checks


def failing(checks):
    return ["%s: %s" % (name, detail) for name, (ok, detail) in checks.items() if not ok]


class RateLimiter:
    """Rolling 60s input-token soft cap and post-429 launch cooldown."""

    def __init__(self, max_tpm=DEFAULT_MAX_TPM,
                 window_seconds=None,
                 cooldown_seconds=None):
        self.max_tpm = max_tpm
        self.window_seconds = RATE_WINDOW_SECONDS if window_seconds is None else window_seconds
        self.cooldown_seconds = RATE_COOLDOWN_SECONDS if cooldown_seconds is None else cooldown_seconds
        self._lock = threading.Lock()
        self._events = deque()
        self._window_tokens = 0
        self._cooldown_until = 0.0

    def _prune(self, now):
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] <= cutoff:
            _, tokens = self._events.popleft()
            self._window_tokens -= tokens

    def record(self, tokens):
        if tokens <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            self._events.append((now, tokens))
            self._window_tokens += tokens

    def note_rate_limit(self):
        now = time.monotonic()
        with self._lock:
            self._cooldown_until = max(self._cooldown_until, now + self.cooldown_seconds)

    def delay_needed(self):
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            delay = 0.0
            if now < self._cooldown_until:
                delay = max(delay, self._cooldown_until - now)
            if self.max_tpm > 0 and self._window_tokens >= self.max_tpm and self._events:
                excess = self._window_tokens - self.max_tpm
                released = 0
                for ts, tokens in self._events:
                    released += tokens
                    if released > excess:
                        delay = max(delay, (ts + self.window_seconds) - now)
                        break
            return max(0.0, delay)


class Meter:
    """Counts model requests, input tokens, and tool calls from harness events."""

    def __init__(self, limiter=None):
        self.requests = 0
        self.input_tokens = 0
        self.tool_calls = 0
        self.limiter = limiter

    def on_event(self, kind, payload):
        if kind == "assistant":
            self.requests += 1
            usage = payload.get("usage") or {}
            tokens = usage.get("input", 0)
            self.input_tokens += tokens
            if self.limiter is not None:
                self.limiter.record(tokens)
        elif kind == "tool_end":
            self.tool_calls += 1


def selfcheck_minhash():
    hasher = minhash.MinHasher()
    empty = hasher.signature(set())
    if hasher.estimate(empty, empty) != 1.0:
        raise SystemExit("empty signatures did not compare as 1")
    sample = minhash.shingles("alpha beta gamma delta epsilon")
    signature = hasher.signature(sample)
    if hasher.estimate(signature, signature) != 1.0:
        raise SystemExit("a signature did not match itself")
    text = "the same three words repeated twice here"
    left = hasher.signature(minhash.shingles(text))
    right = hasher.signature(minhash.shingles(text))
    if hasher.estimate(left, right) != 1.0:
        raise SystemExit("identical strings did not score 1")

    history = os.path.join(env_dir("tickets"), "history.jsonl")
    records = []
    with open(history, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    rng = random.Random(minhash.SEED)
    pairs = []
    seen = set()
    while len(pairs) < 30:
        first, second = rng.randrange(len(records)), rng.randrange(len(records))
        if first == second or (first, second) in seen:
            continue
        seen.add((first, second))
        pairs.append((records[first], records[second]))
    errors = []
    for left_record, right_record in pairs:
        left_text = left_record["subject"] + "\n" + left_record["body"]
        right_text = right_record["subject"] + "\n" + right_record["body"]
        exact = common.jaccard_3shingles(left_text, right_text)
        estimate = hasher.estimate(
            hasher.signature(minhash.shingles(left_text)),
            hasher.signature(minhash.shingles(right_text)))
        errors.append(abs(exact - estimate))
    mae = sum(errors) / float(len(errors))
    print("minhash MAE on 30 tickets history pairs: %.4f" % mae)
    if mae >= 0.08:
        raise SystemExit("minhash MAE %.4f is not under 0.08" % mae)
    print("selfcheck minhash ok")


def _walk_policy(name, threshold, abort_on_fail):
    """Lookup every task in seq order. Observe only answers that verify."""
    index = policy.TaskIndex(name, env_dir(name), threshold=threshold)
    rows = []
    for task in load_jsonl_tasks(name):
        answer = index.lookup(task)
        decision = dict(index.decisions[-1])
        decision["dataset"] = name
        decision["threshold"] = index.threshold
        if answer is None:
            decision["grade_ok"] = None
            rows.append(decision)
            continue
        ok, checks = grade_task(name, task["tid"], answer)
        decision["grade_ok"] = ok
        if not ok:
            decision["failures"] = failing(checks)
            if abort_on_fail:
                print("%s %s reuse failed: %s" % (name, task["tid"], "; ".join(failing(checks))))
                raise SystemExit(1)
        else:
            index.observe(task, answer)
        rows.append(decision)
    reuses = sum(1 for row in rows if row["reused"])
    failed = sum(1 for row in rows if row["reused"] and row["grade_ok"] is False)
    print("%s threshold %.2f reuses %d/%d failed %d" % (
        name, index.threshold, reuses, len(rows), failed))
    return rows


def selfcheck_policy(datasets, threshold):
    for name in datasets:
        _walk_policy(name, threshold, abort_on_fail=True)
    print("selfcheck policy ok")


def selfcheck_content():
    _hosts_round_trip()
    _logs_decline()
    _threads_chunk_fold()
    print("selfcheck content ok")


def _scenario_files(name, subdir):
    scenarios = os.path.join(env_dir(name), "scenarios")
    scenario = sorted(os.listdir(scenarios))[0]
    folder = os.path.join(scenarios, scenario, subdir)
    return scenario, [os.path.join(folder, name_) for name_ in sorted(os.listdir(folder))
                      if os.path.isfile(os.path.join(folder, name_))]


def _hosts_round_trip():
    _scenario, paths = _scenario_files("hosts", "inventory")
    cache = content.ContentCache()
    folded = 0
    folded_paths = set()
    for full in paths:
        with open(full, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        relative = "inventory/" + os.path.basename(full)
        before = {entry["path"]: entry["lines"] for entry in cache.entries if entry["active"]}
        result = cache.compress(relative, lines)
        if result is None:
            continue
        folded += 1
        folded_paths.add(relative)
        header = result.splitlines()[0]
        prefix = "[reuse] repeats "
        if not header.startswith(prefix):
            raise SystemExit("hosts fold missing [reuse] header: %s" % relative)
        prior = header[len(prefix):]
        if prior in folded_paths:
            raise SystemExit("hosts chained fold detected: %s -> %s" % (relative, prior))
        rebuilt = content.reconstruct(before[prior], result)
        if rebuilt != lines:
            raise SystemExit("hosts round trip failed for %s" % relative)
        for row in result.splitlines():
            if row.startswith("+") and not row.startswith("+++"):
                if row[1:] not in lines:
                    raise SystemExit("folded line is not a literal source line: %s" % row)
    if folded == 0:
        raise SystemExit("hosts content check folded nothing")
    print("hosts folded %d/%d inventory files (0 chained)" % (folded, len(paths)))


def _logs_decline():
    _scenario, paths = _scenario_files("logs", "logs")
    cache = content.ContentCache()
    for full in paths:
        with open(full, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        relative = "logs/" + os.path.basename(full)
        result = cache.compress(relative, lines)
        if result is not None:
            raise SystemExit("logs fold was not declined for %s (%d chars)" % (relative, len(result)))
    print("logs declined %d files" % len(paths))


def _threads_chunk_fold():
    _scenario, paths = _scenario_files("threads", "inbox")
    cache = content.ContentCache()
    folded = 0
    orig_chars = 0
    out_chars = 0
    for full in paths:
        with open(full, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        relative = "inbox/" + os.path.basename(full)
        raw = content.numbered_text(lines)
        orig_chars += len(raw)
        result = cache.compress(relative, lines)
        if result is None:
            out_chars += len(raw)
        else:
            folded += 1
            out_chars += len(result)
    if folded == 0:
        raise SystemExit("threads content check folded nothing")
    reduction = 1.0 - out_chars / float(orig_chars) if orig_chars else 0.0
    print("threads folded %d/%d messages (%.1f%% char reduction)" % (
        folded, len(paths), 100.0 * reduction))


def content_stats(datasets):
    """Measure offline content-level compression across all scenarios of corpus datasets."""
    corpus_names = [name for name in datasets if name in CORPUS]
    if not corpus_names:
        corpus_names = list(CORPUS)
    scores_dir = os.path.join(ROOT, "results", "scores")
    os.makedirs(scores_dir, exist_ok=True)
    summary = {}
    for name in corpus_names:
        scen_root = os.path.join(env_dir(name), "scenarios")
        total_files = whole_folds = chunk_folds = chained_folds = 0
        orig_chars = out_chars = 0
        total_seconds = 0.0
        for sid in sorted(os.listdir(scen_root)):
            sdir = os.path.join(scen_root, sid)
            if not os.path.isdir(sdir):
                continue
            files = []
            for base, _, fnames in os.walk(sdir):
                for fn in sorted(fnames):
                    full = os.path.join(base, fn)
                    rel = os.path.relpath(full, sdir).replace(os.sep, "/")
                    files.append((rel, full))
            files.sort()
            cache = content.ContentCache()
            folded_paths = set()
            for rel, full in files:
                with open(full, encoding="utf-8") as handle:
                    lines = handle.read().splitlines()
                raw = content.numbered_text(lines)
                orig_chars += len(raw)
                total_files += 1
                result = cache.compress(rel, lines)
                if result is None:
                    out_chars += len(raw)
                else:
                    out_chars += len(result)
                    first = result.splitlines()[0]
                    if first.startswith("[reuse] repeats ") and " lines " not in first:
                        whole_folds += 1
                        prior = first[len("[reuse] repeats "):]
                        if prior in folded_paths:
                            chained_folds += 1
                        folded_paths.add(rel)
                    else:
                        chunk_folds += 1
            total_seconds += cache.seconds
        reduction = 1.0 - out_chars / float(orig_chars) if orig_chars else 0.0
        summary[name] = {
            "files": total_files,
            "folds": whole_folds + chunk_folds,
            "whole_folds": whole_folds,
            "chunk_folds": chunk_folds,
            "chained_folds": chained_folds,
            "orig_chars": orig_chars,
            "out_chars": out_chars,
            "char_reduction": round(reduction, 4),
            "content_seconds": round(total_seconds, 4),
        }
        print("%-10s files=%3d folds=%3d (whole=%3d chunk=%3d chained=%d) char_red=%.3f time=%.3fs" % (
            name, total_files, whole_folds + chunk_folds, whole_folds, chunk_folds,
            chained_folds, reduction, total_seconds))
    out = os.path.join(scores_dir, "content_stats.json")
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


def score_labels(datasets, threshold):
    """Classify an offline policy walk. Reads hidden labels only here."""
    scores_dir = os.path.join(ROOT, "results", "scores")
    os.makedirs(scores_dir, exist_ok=True)
    for name in datasets:
        rows = _walk_policy(name, threshold, abort_on_fail=False)
        with open(os.path.join(dataset_root(name), "hidden", "labels.json"), encoding="utf-8") as handle:
            labels = json.load(handle)
        true_positive = false_positive = false_negative = hard_negative_reused = 0
        for row in rows:
            label = labels.get(row["tid"]) or {}
            is_dup = bool(label.get("dup_of"))
            if row["reused"] and is_dup and row["grade_ok"]:
                true_positive += 1
            elif row["reused"]:
                false_positive += 1
                if label.get("hard_negative_of"):
                    hard_negative_reused += 1
            elif is_dup:
                false_negative += 1
        precision = (true_positive / float(true_positive + false_positive)
                     if true_positive + false_positive else None)
        recall = (true_positive / float(true_positive + false_negative)
                  if true_positive + false_negative else None)
        stats = {
            "dataset": name,
            "threshold": rows[0]["threshold"] if rows else threshold,
            "tasks": len(rows),
            "reuses": true_positive + false_positive,
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "hn_reused": hard_negative_reused,
            "precision": precision,
            "recall": recall,
        }
        label = "default" if threshold is None else ("%.2f" % threshold)
        out = os.path.join(scores_dir, "%s_%s.json" % (name, label))
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)
            handle.write("\n")
        print("%s precision %s recall %s tp %d fp %d fn %d hn_reused %d" % (
            name, _fmt(precision), _fmt(recall), true_positive, false_positive,
            false_negative, hard_negative_reused))


def _fmt(value):
    return "n/a" if value is None else "%.3f" % value


def _resolve_scenario_dir(source, scenario):
    scenarios_root = os.path.join(source, "scenarios")
    direct = os.path.join(scenarios_root, scenario)
    if os.path.isdir(direct):
        return direct
    target = common.norm_code(scenario)
    for entry in sorted(os.listdir(scenarios_root)):
        if common.norm_code(entry) == target:
            return os.path.join(scenarios_root, entry)
    raise FileNotFoundError("scenario %r not found under %s" % (scenario, scenarios_root))


def stage_task(name, task, dest):
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    source = env_dir(name)
    for entry in sorted(os.listdir(source)):
        if entry in ("incoming", "scenarios"):
            continue
        src = os.path.join(source, entry)
        dst = os.path.join(dest, entry)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    with open(os.path.join(dest, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    if name in CORPUS:
        scenario_dir = _resolve_scenario_dir(source, task["scenario"])
        for entry in sorted(os.listdir(scenario_dir)):
            src = os.path.join(scenario_dir, entry)
            dst = os.path.join(dest, entry)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)


def _load_answer(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except ValueError:
        return None


class _Stream:
    """Per-(mode, dataset) execution queue and synchronized result writer."""

    def __init__(self, mode, dataset, use_task, use_content, index,
                 queue, out_path, file_mode):
        self.mode = mode
        self.dataset = dataset
        self.use_task = use_task
        self.use_content = use_content
        self.ordered = use_task
        self.index = index
        self.queue = queue
        self.out_path = out_path
        self.file_mode = file_mode
        self.handle = None
        self.write_lock = threading.Lock()
        self.in_flight = False


def _is_missing_api_key(exc):
    return "No API key for " in str(exc)


def _is_rate_limit(exc):
    text = str(exc)
    return "HTTP 429" in text or "RESOURCE_EXHAUSTED" in text


def _error_row(name, mode, task, exc):
    return {
        "dataset": name,
        "mode": mode,
        "tid": task["tid"],
        "passed": False,
        "reused": False,
        "model_requests": 0,
        "tool_calls": 0,
        "input_tokens": 0,
        "wall_seconds": 0.0,
        "lookup_seconds": 0.0,
        "index_seconds": 0.0,
        "content_seconds": 0.0,
        "error": "%s: %s" % (type(exc).__name__, exc),
    }


def _preload_verifiers(datasets):
    """Import verifiers and load label caches on the main thread before workers start."""
    for name in datasets:
        importlib.import_module("assignment2.datasets.%s.verify" % name)
        common.load_labels(os.path.join(dataset_root(name), "hidden"))


def _build_stream(mode, name, limit, threshold, resume):
    use_task, use_content = MODES[mode]
    tasks = load_jsonl_tasks(name)
    if limit:
        tasks = tasks[:limit]
    init_seconds = 0.0
    index = None
    if use_task:
        t0 = time.perf_counter()
        index = policy.TaskIndex(name, env_dir(name), threshold=threshold)
        init_seconds = time.perf_counter() - t0
    out_dir = os.path.join(ROOT, "results", mode)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, name + ".jsonl")

    done_tids = set()
    if resume and os.path.exists(out_path):
        existing = _read_jsonl(out_path)
        done_tids = {row["tid"] for row in existing}
        if existing:
            init_seconds = 0.0  # already accounted for in the first recorded row
        if use_task:
            tasks_by_tid = {task["tid"]: task for task in tasks}
            for row in existing:
                if row.get("passed"):
                    tid = row["tid"]
                    ans_path = os.path.join(ROOT, "runs", mode, name, tid, "answer.json")
                    ans = _load_answer(ans_path)
                    if ans is not None and tid in tasks_by_tid:
                        index.observe(tasks_by_tid[tid], ans)

    pending = [task for task in tasks if task["tid"] not in done_tids]
    queue = deque(
        (task, init_seconds if idx == 0 else 0.0)
        for idx, task in enumerate(pending)
    )
    file_mode = "a" if (resume and done_tids) else "w"
    return _Stream(mode, name, use_task, use_content, index, queue, out_path, file_mode)


def _pick_stream(streams, cursor, round_robin):
    count = len(streams)
    if not count:
        return None, cursor
    start = cursor if round_robin else 0
    for offset in range(count):
        idx = (start + offset) % count
        stream = streams[idx]
        if stream.queue and (not stream.ordered or not stream.in_flight):
            next_cursor = (idx + 1) % count if round_robin else 0
            return stream, next_cursor
    return None, cursor


def run_mode(mode, datasets, limit, threshold, resume=False,
             workers=1, max_tpm=DEFAULT_MAX_TPM, harness_cls=None):
    if workers < 1:
        raise ValueError("--workers must be >= 1")
    modes = list(MODES) if mode == "all" else [mode]

    # Preload verifier modules and hidden label dicts on the main thread so
    # worker threads never race on common._LABELS or first-time imports.
    _preload_verifiers(datasets)

    if len(modes) > 1 and workers > 1:
        pairs = [(m, name) for name in datasets for m in modes]
    else:
        pairs = [(m, name) for m in modes for name in datasets]
    streams = [_build_stream(m, name, limit, threshold, resume) for m, name in pairs]

    if harness_cls is None:
        from spartacus import Harness, models, provider
        harness_cls = Harness
        if any(stream.queue for stream in streams):
            _model, backend = models.resolve(MODEL)
            provider.api_key(backend)

    limiter = RateLimiter(max_tpm=max_tpm)
    abort_event = threading.Event()
    print_lock = threading.Lock()
    fatal_error = None
    round_robin = workers > 1
    cursor = 0

    def _run_job(stream, task, extra_init):
        if abort_event.is_set():
            return None
        try:
            row = _run_task(
                stream.dataset, task, stream.mode, stream.use_task,
                stream.use_content, stream.index, harness_cls,
                init_seconds=extra_init, limiter=limiter,
            )
        except Exception as exc:
            if _is_missing_api_key(exc):
                abort_event.set()
                raise
            if _is_rate_limit(exc):
                limiter.note_rate_limit()
            row = _error_row(stream.dataset, stream.mode, task, exc)
        with stream.write_lock:
            stream.handle.write(json.dumps(row) + "\n")
            stream.handle.flush()
        with print_lock:
            if "error" in row:
                print("%s %s %s ERROR=%s" % (
                    stream.mode, stream.dataset, task["tid"], row["error"]),
                    flush=True)
            else:
                print("%s %s %s reused=%s passed=%s tokens=%d wall=%.2fs" % (
                    stream.mode, stream.dataset, task["tid"], row["reused"],
                    row["passed"], row["input_tokens"], row["wall_seconds"]),
                    flush=True)
        return row

    with contextlib.ExitStack() as stack:
        for stream in streams:
            stream.handle = stack.enter_context(
                open(stream.out_path, stream.file_mode, encoding="utf-8")
            )
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending_futures = {}
            while not abort_event.is_set():
                while len(pending_futures) < workers and not abort_event.is_set():
                    stream, next_cursor = _pick_stream(streams, cursor, round_robin)
                    if stream is None:
                        break
                    if limiter.delay_needed() > 0.0:
                        break
                    cursor = next_cursor
                    task, extra_init = stream.queue.popleft()
                    if stream.ordered:
                        stream.in_flight = True
                    future = pool.submit(_run_job, stream, task, extra_init)
                    pending_futures[future] = stream

                if not pending_futures:
                    stream, _ = _pick_stream(streams, cursor, round_robin)
                    if stream is None:
                        break
                    delay = limiter.delay_needed()
                    if delay > 0.0:
                        abort_event.wait(min(delay, 0.5))
                    continue

                stream_ready, _ = _pick_stream(streams, cursor, round_robin)
                timeout = None
                if len(pending_futures) < workers and stream_ready is not None:
                    delay = limiter.delay_needed()
                    if delay > 0.0:
                        timeout = min(delay, 0.5)

                done, _ = wait(pending_futures, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in done:
                    stream = pending_futures.pop(future)
                    if stream.ordered:
                        stream.in_flight = False
                    try:
                        future.result()
                    except Exception as exc:
                        abort_event.set()
                        if fatal_error is None:
                            fatal_error = exc

            if fatal_error is not None:
                for future in list(pending_futures):
                    future.cancel()
                raise fatal_error


def _run_task(name, task, mode, use_task, use_content, index, harness_cls,
              init_seconds=0.0, limiter=None):
    dest = os.path.join(ROOT, "runs", mode, name, task["tid"])
    stage_task(name, task, dest)
    meter = Meter(limiter=limiter)
    started = time.perf_counter()
    lookup_seconds = 0.0
    observe_seconds = 0.0
    reused = False
    answer = None
    if use_task:
        lookup_started = time.perf_counter()
        answer = index.lookup(task)
        lookup_seconds = time.perf_counter() - lookup_started
        if answer is not None:
            with open(os.path.join(dest, "answer.json"), "w", encoding="utf-8") as handle:
                json.dump(answer, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            reused = True
    cache = None
    if not reused:
        extra = None
        if use_content:
            cache = content.ContentCache()
            extra = content.content_tools(dest, cache)
        agent = harness_cls(
            dest, model=MODEL, max_turns=MAX_TURNS, enable_subagents=False,
            extra_tools=extra, on_event=meter.on_event)
        agent.run(PROMPT)
        answer = _load_answer(os.path.join(dest, "answer.json"))
    if answer is None:
        ok = False
    else:
        ok, _checks = grade_task(name, task["tid"], answer)
    if use_task and ok:
        obs_started = time.perf_counter()
        index.observe(task, answer)
        observe_seconds = time.perf_counter() - obs_started
    wall = (time.perf_counter() - started) + init_seconds
    index_seconds = init_seconds + observe_seconds
    return {
        "dataset": name,
        "mode": mode,
        "tid": task["tid"],
        "passed": ok,
        "reused": reused,
        "model_requests": meter.requests,
        "tool_calls": meter.tool_calls,
        "input_tokens": meter.input_tokens,
        "wall_seconds": wall,
        "lookup_seconds": lookup_seconds + index_seconds,
        "index_seconds": index_seconds,
        "content_seconds": cache.seconds if cache is not None else 0.0,
    }


def _read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _aggregate():
    """mode -> dataset -> metric dict, from results/<mode>/<dataset>.jsonl."""
    summary = {}
    results = os.path.join(ROOT, "results")
    for mode in MODES:
        folder = os.path.join(results, mode)
        if not os.path.isdir(folder):
            continue
        cells = {}
        for filename in sorted(os.listdir(folder)):
            if not filename.endswith(".jsonl"):
                continue
            rows = _read_jsonl(os.path.join(folder, filename))
            if not rows:
                continue
            name = filename[:-6]
            count = float(len(rows))
            cells[name] = {
                "n": len(rows),
                "accuracy": sum(1 for row in rows if row["passed"]) / count,
                "input_tokens": sum(row["input_tokens"] for row in rows),
                "tool_calls": sum(row["tool_calls"] for row in rows),
                "model_requests": sum(row["model_requests"] for row in rows),
                "wall_seconds": sum(row["wall_seconds"] for row in rows),
                "lookup_seconds": sum(row["lookup_seconds"] for row in rows),
                "content_seconds": sum(row["content_seconds"] for row in rows),
                "reuses": sum(1 for row in rows if row["reused"]),
            }
        if cells:
            summary[mode] = cells
    return summary


def _write_summary(summary, datasets, modes):
    results_dir = os.path.join(ROOT, "results")
    with open(os.path.join(results_dir, "summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    lines = [
        "| Dataset | Mode | N | Accuracy | Reuses | Requests | Tool calls | Input tokens | Wall (s) | MinHash overhead (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in datasets:
        for mode in modes:
            cell = summary.get(mode, {}).get(name)
            if cell is None:
                continue
            overhead = cell["lookup_seconds"] + cell["content_seconds"]
            lines.append("| %s | %s | %d | %.3f | %d | %d | %d | %d | %.2f | %.3f |" % (
                name, mode, cell["n"], cell["accuracy"], cell["reuses"],
                cell["model_requests"], cell["tool_calls"], cell["input_tokens"],
                cell["wall_seconds"], overhead))
    with open(os.path.join(results_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def write_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = _aggregate()
    plot_dir = os.path.join(ROOT, "results", "plots")
    os.makedirs(plot_dir, exist_ok=True)
    if not summary and not os.path.isdir(os.path.join(ROOT, "results", "scores")):
        raise SystemExit("no results to plot")
    datasets = []
    for mode in MODES:
        for name in summary.get(mode, {}):
            if name not in datasets:
                datasets.append(name)
    modes = [mode for mode in MODES if mode in summary]
    if summary:
        _write_summary(summary, datasets, modes)
        _grouped_bars(plt, datasets, modes, summary, "accuracy",
                      os.path.join(plot_dir, "accuracy_by_mode.png"), "Accuracy")
        _grouped_bars(plt, datasets, modes, summary, "tool_calls",
                      os.path.join(plot_dir, "tool_calls_by_mode.png"), "Tool calls")
        _grouped_bars(plt, datasets, modes, summary, "model_requests",
                      os.path.join(plot_dir, "model_requests_by_mode.png"), "Model requests")
        _grouped_bars(plt, datasets, modes, summary, "input_tokens",
                      os.path.join(plot_dir, "input_tokens_by_mode.png"), "Input tokens")
        _grouped_bars(plt, datasets, modes, summary, "wall_seconds",
                      os.path.join(plot_dir, "wall_time_by_mode.png"), "Wall seconds")
        _efficiency_correctness_plot(
            plt, datasets, modes, summary,
            os.path.join(plot_dir, "efficiency_vs_correctness.png"))
        _overhead_plot(plt, datasets, modes, summary, os.path.join(plot_dir, "overhead_vs_savings.png"))
    _threshold_plot(plt, os.path.join(plot_dir, "threshold_sweep.png"))
    print("plots written to %s" % plot_dir)


def _efficiency_correctness_plot(plt, datasets, modes, summary, path):
    baseline = summary.get("baseline") or {}
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for mode in modes:
        xs, ys = [], []
        for name in datasets:
            cell = summary.get(mode, {}).get(name)
            base = baseline.get(name)
            if cell is None or base is None or base["input_tokens"] <= 0:
                continue
            token_savings = 100.0 * (base["input_tokens"] - cell["input_tokens"]) / float(base["input_tokens"])
            xs.append(token_savings)
            ys.append(cell["accuracy"])
        if xs:
            axis.scatter(xs, ys, alpha=0.55, label=mode)
            axis.scatter([sum(xs) / len(xs)], [sum(ys) / len(ys)], marker="D", s=80, edgecolor="black")
    axis.axvline(0, color="black", linewidth=0.6)
    axis.set_xlabel("Input token reduction vs baseline (%)")
    axis.set_ylabel("Task accuracy")
    axis.set_ylim(-0.05, 1.05)
    if axis.get_legend_handles_labels()[0]:
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _grouped_bars(plt, datasets, modes, summary, key, path, ylabel):
    figure, axis = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / max(1, len(modes))
    positions = list(range(len(datasets)))
    for index, mode in enumerate(modes):
        values = []
        for name in datasets:
            cell = summary.get(mode, {}).get(name)
            values.append(0 if cell is None else cell[key])
        axis.bar([position + index * width for position in positions], values, width, label=mode)
    axis.set_xticks([position + width * (len(modes) - 1) / 2.0 for position in positions])
    axis.set_xticklabels(datasets, rotation=30, ha="right")
    axis.set_ylabel(ylabel)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _threshold_plot(plt, path):
    scores_dir = os.path.join(ROOT, "results", "scores")
    if not os.path.isdir(scores_dir):
        return
    by_dataset = {}
    for filename in sorted(os.listdir(scores_dir)):
        if not filename.endswith(".json") or filename.endswith("_default.json"):
            continue
        with open(os.path.join(scores_dir, filename), encoding="utf-8") as handle:
            stats = json.load(handle)
        if not isinstance(stats, dict) or "dataset" not in stats or stats.get("threshold") is None:
            continue
        series = by_dataset.setdefault(stats["dataset"], {})
        series[stats["threshold"]] = stats
    by_dataset = {name: list(rows.values()) for name, rows in by_dataset.items() if len(rows) >= 2}
    if not by_dataset:
        return
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for name, rows in sorted(by_dataset.items()):
        rows.sort(key=lambda row: row["threshold"])
        axis.plot([row["threshold"] for row in rows],
                  [0 if row["precision"] is None else row["precision"] for row in rows],
                  marker="o", label="%s precision" % name)
        axis.plot([row["threshold"] for row in rows],
                  [0 if row["recall"] is None else row["recall"] for row in rows],
                  marker="x", linestyle="--", label="%s recall" % name)
    axis.set_xlabel("Similarity threshold")
    axis.set_ylabel("Precision / recall")
    axis.set_ylim(-0.05, 1.05)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _overhead_plot(plt, datasets, modes, summary, path):
    baseline = summary.get("baseline") or {}
    figure, axis = plt.subplots(figsize=(6.5, 4.5))
    for mode in modes:
        if mode == "baseline":
            continue
        xs, ys = [], []
        for name in datasets:
            cell = summary.get(mode, {}).get(name)
            base = baseline.get(name)
            if cell is None or base is None:
                continue
            xs.append(cell["lookup_seconds"] + cell["content_seconds"])
            ys.append(base["wall_seconds"] - cell["wall_seconds"])
        if xs:
            axis.scatter(xs, ys, label=mode)
    axis.axhline(0, color="black", linewidth=0.6)
    axis.set_xlabel("Lookup + content seconds")
    axis.set_ylabel("Wall seconds saved vs baseline")
    if axis.get_legend_handles_labels()[0]:
        axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


SWEEP_DATASETS = ("tickets", "docs")
SWEEP_THRESHOLDS = (0.40, 0.55, 0.65, 0.80, 0.90)
TABLE_SECTIONS = (
    "live-totals", "live-ratios", "live-dataset", "token-ratio",
    "offline-policy", "threshold-sweep", "content-stats", "pair-stats", "pair-examples",
)


def _score_rows():
    folder = os.path.join(ROOT, "results", "scores")
    rows = []
    if not os.path.isdir(folder):
        return rows
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(folder, filename), encoding="utf-8") as handle:
            stats = json.load(handle)
        if not isinstance(stats, dict) or "dataset" not in stats or "precision" not in stats:
            continue
        stats = dict(stats)
        stats["_file"] = filename
        rows.append(stats)
    return rows


def _live_cells(datasets):
    """mode -> dataset -> counts, summed from results/<mode>/<dataset>.jsonl."""
    modes = {}
    for mode in MODES:
        cells = {}
        for name in datasets:
            rows = _read_jsonl(os.path.join(ROOT, "results", mode, name + ".jsonl"))
            if not rows:
                continue
            cells[name] = {
                "n": len(rows),
                "passed": sum(1 for row in rows if row.get("passed")),
                "errors": sum(1 for row in rows if row.get("error")),
                "input_tokens": sum(row.get("input_tokens", 0) for row in rows),
                "tool_calls": sum(row.get("tool_calls", 0) for row in rows),
                "model_requests": sum(row.get("model_requests", 0) for row in rows),
                "wall_seconds": sum(row.get("wall_seconds", 0.0) for row in rows),
                "lookup_seconds": sum(row.get("lookup_seconds", 0.0) for row in rows),
                "content_seconds": sum(row.get("content_seconds", 0.0) for row in rows),
                "reuses": sum(1 for row in rows if row.get("reused")),
                "reuse_passed": sum(1 for row in rows if row.get("reused") and row.get("passed")),
            }
        if cells:
            modes[mode] = cells
    return modes


def _sum_cells(cells, key):
    return sum(cell[key] for cell in cells.values())


def _id_map(name):
    records = {}
    history = os.path.join(env_dir(name), "history.jsonl")
    with open(history, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                records[record["hid"]] = record
    incoming = os.path.join(env_dir(name), "incoming")
    for filename in sorted(os.listdir(incoming)):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(incoming, filename), encoding="utf-8") as handle:
            record = json.load(handle)
        records[record["tid"]] = record
    return records


def _median(values):
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _pair_estimates(datasets):
    """Signature estimate of each labelled twin. Labels are not used to choose an answer."""
    per = {}
    examples = []
    for name in datasets:
        index = policy.TaskIndex(name, env_dir(name))
        records = _id_map(name)
        with open(os.path.join(dataset_root(name), "hidden", "labels.json"), encoding="utf-8") as handle:
            labels = json.load(handle)
        dup_est = []
        dup_indexed = dup_in_band = 0
        hn_rows = []
        for task in load_jsonl_tasks(name):
            label = labels.get(task["tid"]) or {}
            task_sig = index.hasher.signature(minhash.shingles(index.text_of(task)))
            band = None
            for kind, field in (("dup", "dup_of"), ("hn", "hard_negative_of")):
                other = label.get(field)
                if not other:
                    continue
                source = records.get(other)
                if source is None:
                    continue
                indexed = other in index.by_id
                if indexed:
                    source_sig = index.by_id[other]["signature"]
                else:
                    source_sig = index.hasher.signature(minhash.shingles(index.text_of(source)))
                if band is None:
                    band = set(index.lsh.query(task_sig))
                estimate = index.hasher.estimate(task_sig, source_sig)
                same = index.validation(task) == index.validation(source)
                in_band = indexed and other in band
                if kind == "dup":
                    dup_est.append(estimate)
                    dup_indexed += int(indexed)
                    dup_in_band += int(in_band)
                else:
                    hn_rows.append({
                        "dataset": name, "tid": task["tid"], "twin": other,
                        "estimate": estimate, "same": same,
                        "indexed": indexed, "in_band": in_band,
                    })
        same_rows = [row for row in hn_rows if row["same"]]
        per[name] = {
            "threshold": index.threshold,
            "dups": len(dup_est),
            "dup_indexed": dup_indexed,
            "dup_in_band": dup_in_band,
            "dup_min": min(dup_est) if dup_est else None,
            "dup_median": _median(dup_est),
            "dup_below": sum(1 for estimate in dup_est if estimate < index.threshold),
            "hn": len(hn_rows),
            "hn_same": len(same_rows),
            "hn_same_040": sum(1 for row in same_rows if row["estimate"] >= 0.40),
            "hn_same_thr": sum(1 for row in same_rows if row["estimate"] >= index.threshold),
        }
        pools = (
            ("same-tuple", same_rows),
            ("different-tuple", [row for row in hn_rows if not row["same"]]),
        )
        for role, pool in pools:
            if not pool:
                continue
            best = dict(max(pool, key=lambda row: (row["estimate"], row["tid"])))
            best["role"] = role
            examples.append(best)
    return per, examples


def _yn(flag):
    return "yes" if flag else "no"


def _passed_cell(cell):
    if cell is None:
        return "n/a"
    return "%d (%.3f)" % (cell["passed"], cell["passed"] / float(cell["n"]))


def _reuse_cell(cell):
    if cell is None:
        return "n/a"
    return "%d/%d" % (cell["reuse_passed"], cell["reuses"])


def _ratio(part, whole):
    if not whole:
        return None
    return part / float(whole)


def table_sections(datasets, live, pairs, examples):
    """Markdown tables. Every number is summed here from logs, score files, or signatures."""
    sections = {}
    totals = {}
    for mode, cells in live.items():
        n = _sum_cells(cells, "n")
        passed = _sum_cells(cells, "passed")
        totals[mode] = {
            "n": n,
            "passed": passed,
            "errors": _sum_cells(cells, "errors"),
            "input_tokens": _sum_cells(cells, "input_tokens"),
            "tool_calls": _sum_cells(cells, "tool_calls"),
            "model_requests": _sum_cells(cells, "model_requests"),
            "wall_seconds": _sum_cells(cells, "wall_seconds"),
            "lookup_seconds": _sum_cells(cells, "lookup_seconds"),
            "content_seconds": _sum_cells(cells, "content_seconds"),
            "reuses": _sum_cells(cells, "reuses"),
            "reuse_passed": _sum_cells(cells, "reuse_passed"),
        }
    base = totals.get("baseline")
    lines = [
        "Sums of `results/<mode>/<dataset>.jsonl`. Accuracy is passed/n. "
        "Reuse passed counts reused rows the verifier accepted.",
        "",
        "| Mode | Passed | Accuracy | Input tokens | Tool calls | Model requests | Wall (s) | Reuses | Reuse passed | Lookup (s) | Content (s) | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        cell = totals.get(mode)
        if cell is None:
            continue
        lines.append("| %s | %d/%d | %.3f | %s | %s | %s | %s | %d | %d | %s | %s | %d |" % (
            mode, cell["passed"], cell["n"], cell["passed"] / float(cell["n"]),
            "{:,}".format(cell["input_tokens"]), "{:,}".format(cell["tool_calls"]),
            "{:,}".format(cell["model_requests"]), "{:,.1f}".format(cell["wall_seconds"]),
            cell["reuses"], cell["reuse_passed"],
            "{:,.2f}".format(cell["lookup_seconds"]), "{:,.2f}".format(cell["content_seconds"]),
            cell["errors"]))
    sections["live-totals"] = "\n".join(lines)

    lines = [
        "Mode total divided by the baseline total.",
        "",
        "| Mode | Token ratio | Tool ratio | Request ratio | Wall ratio |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        cell = totals.get(mode)
        if cell is None or base is None:
            continue
        lines.append("| %s | %s | %s | %s | %s |" % (
            mode, _fmt(_ratio(cell["input_tokens"], base["input_tokens"])),
            _fmt(_ratio(cell["tool_calls"], base["tool_calls"])),
            _fmt(_ratio(cell["model_requests"], base["model_requests"])),
            _fmt(_ratio(cell["wall_seconds"], base["wall_seconds"]))))
    sections["live-ratios"] = "\n".join(lines)

    lines = [
        "Passed (accuracy) by dataset. The reuse columns are verifier-accepted reuses over reuses.",
        "",
        "| Dataset | n | Baseline | Task | Content | Both | Task reuses | Both reuses |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in datasets:
        cells = [live.get(mode, {}).get(name) for mode in MODES]
        present = [cell for cell in cells if cell is not None]
        n = present[0]["n"] if present else 0
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (
            name, n, _passed_cell(cells[0]), _passed_cell(cells[1]),
            _passed_cell(cells[2]), _passed_cell(cells[3]),
            _reuse_cell(cells[1]), _reuse_cell(cells[3])))
    sections["live-dataset"] = "\n".join(lines)

    lines = [
        "Input tokens divided by that dataset's baseline.",
        "",
        "| Dataset | Task | Content | Both |",
        "|---|---:|---:|---:|",
    ]
    for name in datasets:
        base_cell = live.get("baseline", {}).get(name)
        ratios = []
        for mode in ("task", "content", "both"):
            cell = live.get(mode, {}).get(name)
            if base_cell is None or cell is None:
                ratios.append("n/a")
            else:
                ratios.append(_fmt(_ratio(cell["input_tokens"], base_cell["input_tokens"])))
        lines.append("| %s | %s | %s | %s |" % (name, ratios[0], ratios[1], ratios[2]))
    sections["token-ratio"] = "\n".join(lines)

    lines = [
        "Offline walk: history is indexed up front, and a task is indexed only after its reused answer verifies. "
        "`hidden/labels.json` is read after lookup. A true positive is a labelled duplicate whose reused answer passed.",
        "",
        "| Dataset | Threshold | Reuses | Precision | Recall | TP | FP | FN | HN reused |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    defaults = [row for row in _score_rows() if row["_file"].endswith("_default.json")]
    by_name = {row["dataset"]: row for row in defaults}
    for name in datasets:
        row = by_name.get(name)
        if row is None:
            continue
        lines.append("| %s | %.2f | %d/%d | %s | %s | %d | %d | %d | %d |" % (
            name, row["threshold"], row["reuses"], row["tasks"],
            _fmt(row["precision"]), _fmt(row["recall"]),
            row["tp"], row["fp"], row["fn"], row["hn_reused"]))
    sections["offline-policy"] = "\n".join(lines)

    lines = [
        "The same walk at each threshold.",
        "",
        "| Dataset | Threshold | Reuses | Precision | Recall | FP | HN reused |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    sweep = [row for row in _score_rows() if not row["_file"].endswith("_default.json")]
    sweep.sort(key=lambda row: (row["dataset"], row["threshold"]))
    for row in sweep:
        if row["dataset"] not in datasets and row["dataset"] not in SWEEP_DATASETS:
            continue
        lines.append("| %s | %.2f | %d/%d | %s | %s | %d | %d |" % (
            row["dataset"], row["threshold"], row["reuses"], row["tasks"],
            _fmt(row["precision"]), _fmt(row["recall"]), row["fp"], row["hn_reused"]))
    sections["threshold-sweep"] = "\n".join(lines)

    path = os.path.join(ROOT, "results", "scores", "content_stats.json")
    lines = [
        "Character reduction from folding every scenario file in sorted order. This is the file body, not the live prompt.",
        "",
        "| Dataset | Files | Folds | Whole | Chunk | Chained | Char reduction |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            summary = json.load(handle)
        for name, row in summary.items():
            lines.append("| %s | %d | %d | %d | %d | %d | %.4f |" % (
                name, row["files"], row["folds"], row["whole_folds"], row["chunk_folds"],
                row["chained_folds"], row["char_reduction"]))
    sections["content-stats"] = "\n".join(lines)

    lines = [
        "Estimate is the fraction of equal signature slots between a task and its labelled twin. "
        "The initial index holds history only, so a twin that is an earlier task is not in a band yet. "
        "`Dups below threshold` counts labelled duplicates whose estimate is strictly under the operating threshold.",
        "",
        "| Dataset | Threshold | Dups | Dup indexed | Dup in band | Dup min | Dup median | Dups below threshold | HN | HN same tuple | Same tuple ≥0.40 | Same tuple ≥ threshold |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in datasets:
        row = pairs.get(name)
        if row is None:
            continue
        lines.append("| %s | %.2f | %d | %d | %d | %s | %s | %d | %d | %d | %d | %d |" % (
            name, row["threshold"], row["dups"], row["dup_indexed"], row["dup_in_band"],
            _fmt(row["dup_min"]), _fmt(row["dup_median"]), row["dup_below"],
            row["hn"], row["hn_same"], row["hn_same_040"], row["hn_same_thr"]))
    sections["pair-stats"] = "\n".join(lines)

    lines = [
        "Highest-estimate labelled hard negative with the same validation tuple, and with a different tuple.",
        "",
        "| Dataset | Role | Task | Twin | Estimate | Tuple equal | Twin in history index | Shares a band |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    order = {name: index for index, name in enumerate(datasets)}
    examples = sorted(examples, key=lambda row: (order.get(row["dataset"], 99), row["role"], row["tid"]))
    for row in examples:
        lines.append("| %s | %s | %s | %s | %.3f | %s | %s | %s |" % (
            row["dataset"], row["role"], row["tid"], row["twin"], row["estimate"],
            _yn(row["same"]), _yn(row["indexed"]), _yn(row["in_band"])))
    sections["pair-examples"] = "\n".join(lines)
    return sections


def write_tables(datasets):
    """Recompute offline scores and write every results table from those logs."""
    score_labels(datasets, None)
    sweep = [name for name in SWEEP_DATASETS if name in datasets]
    for threshold in SWEEP_THRESHOLDS:
        if sweep:
            score_labels(sweep, threshold)
    content_stats(list(CORPUS))
    live = _live_cells(datasets)
    pairs, examples = _pair_estimates(datasets)
    sections = table_sections(datasets, live, pairs, examples)
    blocks = ["## %s\n\n%s" % (name, sections[name]) for name in TABLE_SECTIONS if name in sections]
    out = os.path.join(ROOT, "results", "tables.md")
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n\n".join(blocks) + "\n")
    print("tables written to %s" % out)


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Evaluate MinHash reuse modes")
    parser.add_argument("--mode", choices=list(MODES) + ["all"], default="baseline")
    parser.add_argument("--datasets", default=",".join(DEFAULT_DATASETS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--thresholds", nargs="+", type=float,
                        help="With --score-labels, walk once per threshold")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-tpm", type=int, default=DEFAULT_MAX_TPM,
                        help="Soft rolling 60s input-token cap for launching new tasks (0 disables)")
    parser.add_argument("--selfcheck", choices=("minhash", "policy", "content", "all"))
    parser.add_argument("--score-labels", action="store_true")
    parser.add_argument("--content-stats", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--tables", action="store_true",
                        help="Recompute offline scores and write results/tables.md from the result logs")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    if args.selfcheck in ("minhash", "all"):
        selfcheck_minhash()
    if args.selfcheck in ("policy", "all"):
        selfcheck_policy(datasets, args.threshold)
    if args.selfcheck in ("content", "all"):
        selfcheck_content()
    if args.selfcheck:
        return 0
    if args.tables:
        write_tables(datasets)
        return 0
    if args.score_labels:
        if args.thresholds:
            for threshold in args.thresholds:
                score_labels(datasets, threshold)
        else:
            score_labels(datasets, args.threshold)
        return 0
    if args.content_stats:
        content_stats(datasets)
        return 0
    if args.plots:
        write_plots()
        return 0
    run_mode(args.mode, datasets, args.limit, args.threshold,
             resume=args.resume, workers=args.workers, max_tpm=args.max_tpm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
