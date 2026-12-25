"""Offline evaluation of /lyvure-ask's fact retrieval through the production code path. Free.

* `cases` -- labelled question sets and the metrics computed over them.
* `production_path` -- runs questions through lyvure.embeddings.score_active_facts
  and lyvure.retrieval.hybrid exactly as /lyvure-ask does, and through the
  similarity-only selection /lyvure-ask used before, for comparison.
* `scale_corpus` -- a deterministic, invented server of any size up to a few
  thousand facts in nine languages, with labelled questions.

Everything here is invented or read from a database copy the caller supplies;
nothing is written anywhere but where the caller asks. Imported by
scripts/evaluate_ask_retrieval.py and by the hermetic tests.
"""
