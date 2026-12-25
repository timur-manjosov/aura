"""Hybrid fact retrieval for /lyvure-ask: embedding similarity plus the question's own words.

* `lyvure.retrieval.lexical` -- the pure word-matching scorer.
* `lyvure.retrieval.stopwords` -- the per-locale stopword data files.
* `lyvure.retrieval.index_cache` -- the bounded per-guild index memo.
* `lyvure.retrieval.hybrid` -- the gate and the ranking /lyvure-ask applies.

Used by /lyvure-ask only. Proactive relief and extraction dedup retrieve through
lyvure.embeddings with their own calibrated thresholds, and
tests/test_structural_boundaries.py keeps them from importing this package.
"""
