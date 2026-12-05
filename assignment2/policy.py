"""Task-level reuse: MinHash candidates, then a dataset validation gate.

History is indexed up front. A new answer is indexed only when the caller has
already verified it and calls observe. This module never opens hidden/.
"""

import json
import os
import re

from assignment2.datasets import common
from assignment2.minhash import LSHIndex, MinHasher, shingles

CORPUS = ("hosts", "configs", "code", "threads", "revisions", "logs")

# 0.65 where the visible tuple is necessary but not sufficient (a shared tuple
# can still hide a different cue). 0.40 where the tuple itself decides identity
# and hard negatives fail the tuple rather than the score.
THRESHOLDS = {
    "tickets": 0.65,
    "bugs": 0.65,
    "citations": 0.40,
    "docs": 0.40,
    "hosts": 0.40,
    "configs": 0.40,
    "code": 0.40,
    "threads": 0.40,
    "revisions": 0.40,
    "logs": 0.40,
}

# 32 bands of 4 rows places the LSH S-curve inflection near (1/32)^(1/4) ~= 0.42,
# aligning candidate retrieval with the 0.40-0.65 policy thresholds.
TASK_BANDS = 32
TASK_ROWS = 4


def _base_dataset(dataset):
    """Map ablation or held-out directory names (e.g. tickets-d25) to their base dataset."""
    if dataset in THRESHOLDS:
        return dataset
    stem = re.split(r"[-_]", str(dataset), maxsplit=1)[0]
    if stem in THRESHOLDS:
        return stem
    return None

IDENT_RE = re.compile(r"\b(CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", re.IGNORECASE)

# First matching group wins. Stems are substrings of the normalised text.
STEM_GROUPS = (
    ("approved", ("approv", "authoris")),
    ("rejected", ("reject", "declin")),
    ("request", ("request", "pending")),
    ("resolved", ("resolv", "closed")),
    ("open", ("ongoing", "under investigation")),
    ("final", ("effective", "in force")),
    ("draft", ("draft", "for comment")),
)


def _load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _venue_aliases(env_dir):
    path = os.path.join(env_dir, "db.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        database = json.load(handle)
    table = {}
    for venue in database.get("venues") or []:
        table[common.norm_text(venue["name"])] = venue["abbrev"][0]
        for abbrev in venue["abbrev"]:
            table[common.norm_text(abbrev)] = venue["abbrev"][0]
    return table


def _norm_venue(aliases, venue):
    return aliases.get(common.norm_text(venue), common.norm_text(venue))


def _status_class(text):
    normalised = common.norm_text(text)
    for name, stems in STEM_GROUPS:
        if any(stem in normalised for stem in stems):
            return name
    return "none"


def _answer_blob(answer):
    return json.dumps(answer, sort_keys=True, ensure_ascii=True)


class TaskIndex:
    """One dataset's history, plus tasks observed after they verify."""

    def __init__(self, dataset, env_dir, threshold=None):
        base = _base_dataset(dataset)
        if base is None:
            raise ValueError("unknown dataset %s" % dataset)
        self.dataset = base
        self.threshold = THRESHOLDS[base] if threshold is None else threshold
        self.aliases = _venue_aliases(env_dir) if base == "citations" else {}
        self.hasher = MinHasher()
        self.lsh = LSHIndex(bands=TASK_BANDS, rows=TASK_ROWS)
        self.by_id = {}
        self.decisions = []
        history = os.path.join(env_dir, "history.jsonl")
        for record in _load_jsonl(history):
            self._add(record, "history", record["hid"])

    def text_of(self, record):
        if self.dataset == "docs":
            return record.get("title", "") + "\n" + record.get("body", "")
        if self.dataset == "bugs":
            return (record.get("title", "") + "\n" + record.get("body", "")
                    + "\n" + record.get("stacktrace", ""))
        if self.dataset == "citations":
            return record.get("raw", "")
        return record.get("subject", "") + "\n" + record.get("body", "")

    def validation(self, record):
        if self.dataset == "tickets":
            return (common.norm_text(record.get("product", "")),
                    common.norm_code(record.get("error_code", "")),
                    common.norm_text(record.get("platform", "")))
        if self.dataset == "bugs":
            exception = str(record.get("exception", "")).split(".")[-1].lower()
            return (exception,
                    common.norm_frame(record.get("top_frame", "")),
                    common.norm_version(record.get("version", "")))
        if self.dataset == "citations":
            citation = record.get("citation") or {}
            authors = tuple(common.norm_author(author) for author in citation.get("authors") or [])
            return (common.norm_doi(citation.get("doi", "")),
                    common.norm_title(citation.get("title", "")),
                    authors,
                    _norm_venue(self.aliases, citation.get("venue", "")),
                    str(citation.get("year", "")))
        if self.dataset == "docs":
            title = record.get("title", "")
            match = IDENT_RE.search(title)
            ident = match.group(0).upper() if match else None
            return (ident, _status_class(title + " " + record.get("body", "")))
        return (common.norm_code(record.get("scenario", "")),
                common.norm_text(record.get("kind", "")),
                common.norm_code(record.get("target") or ""))

    def answer_of(self, entry):
        record = entry["record"]
        if self.dataset == "tickets":
            return {"resolution_id": record["resolution_id"]}
        if self.dataset == "bugs":
            return {"component": record["component"], "root_cause": record["root_cause"]}
        if self.dataset == "citations":
            if "verdict" in record:
                return json.loads(json.dumps(record["verdict"]))
            return json.loads(json.dumps(record["answer"]))
        if self.dataset == "docs":
            if entry["source"] == "history":
                earliest = self._earliest_history(entry["key"])
                chosen = earliest["record"]
                return {"category": chosen["category"], "duplicate_of": chosen["hid"]}
            return json.loads(json.dumps(record["answer"]))
        return json.loads(json.dumps(record["answer"]))

    def _earliest_history(self, key):
        for entry in self.by_id.values():
            if entry["source"] == "history" and entry["key"] == key:
                return entry
        return None

    def _add(self, record, source, item_id):
        if item_id in self.by_id:
            return
        entry = {
            "id": item_id,
            "source": source,
            "record": record,
            "key": self.validation(record),
            "signature": self.hasher.signature(shingles(self.text_of(record))),
        }
        self.by_id[item_id] = entry
        self.lsh.insert(item_id, entry["signature"])

    def lookup(self, task):
        """Return a reused answer dict, or None when reuse is unsafe or unseen."""
        signature = self.hasher.signature(shingles(self.text_of(task)))
        candidate_ids = self.lsh.query(signature)
        task_key = self.validation(task)
        best_estimate = None
        survivors = []
        for item_id in candidate_ids:
            entry = self.by_id[item_id]
            estimate = self.hasher.estimate(signature, entry["signature"])
            if best_estimate is None or estimate > best_estimate:
                best_estimate = estimate
            if estimate >= self.threshold and entry["key"] == task_key:
                survivors.append((estimate, entry))
        survivors.sort(key=lambda pair: (-pair[0], pair[1]["id"]))
        blobs = []
        answers = []
        for _estimate, entry in survivors:
            answer = self.answer_of(entry)
            blob = _answer_blob(answer)
            if blob not in blobs:
                blobs.append(blob)
                answers.append(answer)
        reused = len(blobs) == 1
        self.decisions.append({
            "tid": task.get("tid"),
            "best_estimate": best_estimate,
            "n_candidates": len(candidate_ids),
            "validated": len(survivors),
            "reused": reused,
        })
        return answers[0] if reused else None

    def observe(self, task, answer):
        """Index a task whose answer has already passed verify.py."""
        record = dict(task)
        if self.dataset == "citations":
            record["verdict"] = json.loads(json.dumps(answer))
        elif self.dataset == "docs" or self.dataset in CORPUS:
            record["answer"] = json.loads(json.dumps(answer))
        elif self.dataset == "tickets":
            record["resolution_id"] = answer["resolution_id"]
        elif self.dataset == "bugs":
            record["component"] = answer["component"]
            record["root_cause"] = answer["root_cause"]
        else:
            record["answer"] = json.loads(json.dumps(answer))
        self._add(record, "task", task["tid"])
