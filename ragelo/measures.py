"""Functions for the metrics of `ir_measures`.

`ir_measures` is optional. Without it, the functions raise an ImportError that says how to install it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ir_measures import Qrel, ScoredDoc

try:
    import ir_measures
    from ir_measures.measures import Measure

    _IR_MEASURES_AVAILABLE = True
except ImportError:
    _IR_MEASURES_AVAILABLE = False

DIVERSITY_MODULE = "ir_measures.measures.diversity"

UNADDRESSED_DOC_PREFIX = "__ragelo_unaddressed__"

_IMPORT_ERROR = (
    "ir_measures is not installed. Please install it with `pip install 'ragelo[eval]'`. "
    "Coverage measures additionally need `pip install 'ir-measures[pyndeval]'`."
)


def parse_measure(metric: str | Measure) -> Measure:
    """Returns the metric with a name, such as `nDCG@10`.

    Other examples are `P` and `P(rel=2)@10`. A metric object is returned as it is.

    `ir_measures.parse_measure` does not work in Python 3.14, because it uses `ast.Num`.
    """
    if not _IR_MEASURES_AVAILABLE:
        raise ImportError(_IMPORT_ERROR)
    if not isinstance(metric, str):
        return metric

    body, _, cutoff = metric.rpartition("@")
    if not body:
        body, cutoff = cutoff, ""
    name, _, params = body.partition("(")
    name = name.strip()

    registry = ir_measures.measures.registry
    if name not in registry:
        raise ValueError(f"Metric {metric} not found. Valid metrics are: {sorted(registry)}")
    measure = registry[name]
    if params:
        measure = measure(**_parse_params(params.rstrip(") ")))
    if cutoff:
        measure = measure @ _parse_value(cutoff)
    return measure


def _parse_params(params: str) -> dict[str, Any]:
    parsed = {}
    for pair in params.split(","):
        key, sep, value = pair.partition("=")
        if not sep:
            raise ValueError(f"Measure parameter {pair!r} is not of the form key=value")
        parsed[key.strip()] = _parse_value(value)
    return parsed


def _parse_value(value: str) -> Any:
    value = value.strip().strip("'\"")
    if value in ("True", "False"):
        return value == "True"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            continue
    return value


def make_qrel(query_id: str, doc_id: str, relevance: int, subtopic: str | None = None) -> Qrel:
    """Returns one row of the qrels.

    `ir_measures` reads the subtopic from the field `iteration`.
    """
    if not _IR_MEASURES_AVAILABLE:
        raise ImportError(_IMPORT_ERROR)
    if subtopic is None:
        return ir_measures.Qrel(query_id, doc_id, relevance)
    return ir_measures.Qrel(query_id, doc_id, relevance, iteration=subtopic)


def make_run(run: dict[str, dict[str, float]]) -> list[ScoredDoc]:
    if not _IR_MEASURES_AVAILABLE:
        raise ImportError(_IMPORT_ERROR)
    return [
        ir_measures.ScoredDoc(qid, did, -rank)
        for qid, docs in run.items()
        for rank, did in enumerate(sorted(docs, key=lambda did: docs[did], reverse=True))
    ]


def calc_per_query(
    measures: list[Measure],
    qrels: dict[str, dict[str, float]] | list[Qrel],
    run: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Returns the score of each query in the qrels, by measure.

    A query without documents in the run counts as 0.
    """
    if not _IR_MEASURES_AVAILABLE:
        raise ImportError(_IMPORT_ERROR)
    if isinstance(qrels, dict):
        qrels = [make_qrel(qid, did, int(label)) for qid, labels in qrels.items() for did, label in labels.items()]
    # The program that calculates ERR needs query ids that are numbers, and document ids without spaces.
    rows = make_run(run)
    qids = sorted({qrel.query_id for qrel in qrels})
    query_numbers = {qid: str(number) for number, qid in enumerate(qids)}
    dids = dict.fromkeys([qrel.doc_id for qrel in qrels] + [row.doc_id for row in rows])
    document_numbers = {did: str(number) for number, did in enumerate(dids)}

    def replace_ids(row: Any) -> Any:
        return row._replace(query_id=query_numbers[row.query_id], doc_id=document_numbers[row.doc_id])

    scores = {str(measure): dict.fromkeys(qids, 0.0) for measure in measures}
    judged = [replace_ids(qrel) for qrel in qrels]
    retrieved = [replace_ids(row) for row in rows if row.query_id in query_numbers]
    for metric in ir_measures.iter_calc(measures, judged, retrieved):
        scores[str(metric.measure)][qids[int(metric.query_id)]] = metric.value
    return scores


def paired_permutation_pvalue(deltas: Sequence[float], n_permutations: int = 10_000, seed: int = 42) -> float:
    """Two-sided sign-flip permutation test over paired per-query score differences."""
    values = np.asarray(deltas, dtype=float)
    if values.size == 0 or not values.any():
        return 1.0
    observed = abs(values.mean())
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_permutations, values.size))
    permuted = np.abs((signs * values).mean(axis=1))
    return float((1 + (permuted >= observed - 1e-9).sum()) / (n_permutations + 1))


def is_coverage_measure(measure: Measure) -> bool:
    """Returns whether a metric measures coverage.

    These metrics, such as `StRecall`, need the criteria covered by each document, not only its relevance.
    """
    return type(measure).__module__ == DIVERSITY_MODULE
