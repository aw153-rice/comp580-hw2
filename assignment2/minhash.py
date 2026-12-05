"""MinHash signatures and banded LSH for task and content reuse.

Word 3-shingles, 128 hash functions, seed 580. The hash family is implemented
here; hashlib only names a shingle, it does not produce the signature.
"""

import hashlib
import random
import re

SEED = 580
NUM_HASHES = 128
BANDS = 16
ROWS = 8
PRIME = 2 ** 61 - 1

_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text):
    """Lower-case alphanumeric runs, matching assignment2.datasets.common.tokens."""
    return _TOKEN.findall(str(text).lower())


def shingles(text, k=3):
    """Set of word k-shingles. Short non-empty text yields one shingle of its tokens."""
    toks = tokens(text)
    if not toks:
        return set()
    if len(toks) < k:
        return {" ".join(toks)}
    return {" ".join(toks[i:i + k]) for i in range(len(toks) - k + 1)}


def shingle_id(shingle):
    """Stable 64-bit id. Not Python's salted hash()."""
    return int.from_bytes(hashlib.sha1(shingle.encode("utf-8")).digest()[:8], "big")


class MinHasher:
    """128 minwise hashes from (a * id + b) mod PRIME, coefficients fixed by seed."""

    def __init__(self, num_hashes=NUM_HASHES, seed=SEED):
        rng = random.Random(seed)
        self.num_hashes = num_hashes
        self.coeffs = []
        for _ in range(num_hashes):
            self.coeffs.append((rng.randrange(1, PRIME), rng.randrange(0, PRIME)))

    def signature(self, shingle_set):
        """Tuple of num_hashes minima. An empty set is the all-PRIME sentinel."""
        if not shingle_set:
            return tuple(PRIME for _ in range(self.num_hashes))
        ids = [shingle_id(shingle) for shingle in shingle_set]
        signature = []
        for coeff_a, coeff_b in self.coeffs:
            signature.append(min((coeff_a * item + coeff_b) % PRIME for item in ids))
        return tuple(signature)

    def estimate(self, left, right):
        """Fraction of equal slots. Two empty sets compare as 1.0."""
        if not left and not right:
            return 1.0
        if not left or not right:
            return 0.0
        matches = sum(a == b for a, b in zip(left, right))
        return matches / float(len(left))


class LSHIndex:
    """Banded LSH index. query returns ids that share a band, in insertion order."""

    def __init__(self, bands=BANDS, rows=ROWS):
        if bands <= 0 or rows <= 0:
            raise ValueError("bands and rows must be positive")
        self.bands = bands
        self.rows = rows
        self.buckets = [{} for _ in range(bands)]
        self.positions = {}

    def _band_key(self, signature, band):
        start = band * self.rows
        raw = ",".join(str(value) for value in signature[start:start + self.rows])
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _check_sig(self, signature):
        if len(signature) < self.bands * self.rows:
            raise ValueError("signature length %d < bands * rows (%d)" % (
                len(signature), self.bands * self.rows))

    def insert(self, item_id, signature):
        self._check_sig(signature)
        if item_id in self.positions:
            return
        self.positions[item_id] = len(self.positions)
        for band in range(self.bands):
            bucket = self.buckets[band].setdefault(self._band_key(signature, band), [])
            bucket.append(item_id)

    def query(self, signature):
        self._check_sig(signature)
        found = set()
        for band in range(self.bands):
            for item_id in self.buckets[band].get(self._band_key(signature, band), ()):
                found.add(item_id)
        return sorted(found, key=self.positions.__getitem__)
