"""Apply trusted feedback while retaining the previous engram state."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .rdf_mapper import ENG, MINER, PROV, _datetime_literal, _ensure_promotion

_VERDICTS = {"confirm", "contradict", "refine", "retire", "reactivate"}
_TRUST_LEVELS = {"untrustedData", "reviewedData", "operatorData"}
_KIND_ALIASES = {"error_avoidance": "error", "repeated_procedure": "procedure"}


@dataclass
class FeedbackEvent:
    feedback_id: str
    target_engram_id: str
    source_kind: str
    verdict: str
    trust_level: str
    note: str
    timestamp: str
    revised_content: str | None = None
    reviewer: str | None = None


@dataclass
class FeedbackOutcome:
    feedback_id: str
    target_engram_id: str
    applied: bool
    reason: str
    old_strength: Decimal
    new_strength: Decimal
    old_status: str
    new_status: str
    version_uri: str | None
    reconsolidation_uri: str | None


def load_feedback_json(path: str | Path) -> list[FeedbackEvent]:
    with Path(path).open(encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError("Expected a JSON list of feedback objects")
    return [FeedbackEvent(**record) for record in records]


def _record_reconsolidation(
    graph: Graph, *, engram: URIRef, version: URIRef, retrieval: URIRef,
    recon: URIRef, timestamp: Literal, sources: tuple[URIRef, ...],
) -> None:
    for triple in (
        (retrieval, RDF.type, ENG.Retrieval),
        (retrieval, ENG.retrievedEngram, engram),
        (retrieval, PROV.startedAtTime, timestamp),
        (version, RDF.type, ENG.EngramVersion),
        (version, ENG.versionOf, engram),
        (version, PROV.generatedAtTime, timestamp),
        (recon, RDF.type, ENG.Reconsolidation),
        (recon, ENG.reconsolidatedEngram, engram),
        (recon, ENG.triggeredBy, retrieval),
        (recon, PROV.generated, version),
        (recon, PROV.startedAtTime, timestamp),
    ):
        graph.add(triple)
    for predicate in (ENG.content, ENG.strength, ENG.status):
        graph.add((version, predicate, graph.value(engram, predicate, any=False)))
    for source in sources:
        graph.add((recon, PROV.used, source))


def apply_feedback(
    graph: Graph,
    feedback: FeedbackEvent,
    *,
    engram_uri: URIRef,
    tenant_uri: URIRef,
    base_ns: Namespace,
    archive_threshold: Decimal = Decimal("0.20"),
) -> FeedbackOutcome:
    if feedback.verdict not in _VERDICTS or feedback.trust_level not in _TRUST_LEVELS:
        raise ValueError(f"Invalid verdict or trust level for feedback {feedback.feedback_id!r}")
    if (engram_uri, RDF.type, ENG.Engram) not in graph or (engram_uri, ENG.tenant, tenant_uri) not in graph:
        raise ValueError(f"Feedback target {engram_uri} is not an engram in tenant {tenant_uri}")
    key = quote(feedback.feedback_id, safe="")
    feedback_uri = base_ns[f"feedback/{key}"]
    if (feedback_uri, None, None) in graph:
        raise ValueError(f"Duplicate feedback ID: {feedback.feedback_id!r}")
    timestamp = _datetime_literal(feedback.timestamp)

    strength = graph.value(engram_uri, ENG.strength, any=False)
    status = graph.value(engram_uri, ENG.status, any=False)
    content = graph.value(engram_uri, ENG.content, any=False)
    if not isinstance(strength, Literal) or not isinstance(strength.value, Decimal) or status is None or content is None:
        raise ValueError(f"Feedback target {engram_uri} lacks a complete engram state")
    old_strength = new_strength = strength.value
    new_status, new_content = status, content
    applied = feedback.trust_level != "untrustedData"
    version = recon = None

    if applied:
        if feedback.verdict == "confirm":
            new_strength = min(Decimal("1.00"), old_strength + Decimal("0.10"))
        elif feedback.verdict == "contradict":
            new_strength = max(Decimal("0.00"), old_strength - Decimal("0.25"))
            if new_strength <= archive_threshold:
                new_status = ENG.archived
        elif feedback.verdict == "refine":
            new_strength = max(Decimal("0.00"), old_strength - Decimal("0.05"))
            if feedback.revised_content is not None:
                new_content = Literal(feedback.revised_content)
        elif feedback.verdict == "retire":
            new_strength, new_status = min(old_strength, Decimal("0.10")), ENG.archived
        elif feedback.verdict == "reactivate":
            new_strength, new_status = max(old_strength, Decimal("0.50")), ENG.active
            _ensure_promotion(graph, engram_uri, base_ns[f"feedback/{key}/promotion"])

        retrieval = base_ns[f"feedback/{key}/retrieval"]
        version = base_ns[f"feedback/{key}/version"]
        recon = base_ns[f"feedback/{key}/reconsolidation"]
        _record_reconsolidation(
            graph, engram=engram_uri, version=version, retrieval=retrieval,
            recon=recon, timestamp=timestamp, sources=(feedback_uri,),
        )
        graph.set((engram_uri, ENG.strength, Literal(new_strength, datatype=XSD.decimal)))
        graph.set((engram_uri, ENG.status, new_status))
        graph.set((engram_uri, ENG.content, new_content))

    for triple in (
        (feedback_uri, RDF.type, ENG.Feedback),
        (feedback_uri, ENG.feedbackAbout, engram_uri),
        (feedback_uri, ENG.feedbackVerdict, ENG[feedback.verdict]),
        (feedback_uri, ENG.trustLevel, ENG[feedback.trust_level]),
        (feedback_uri, ENG.applied, Literal(applied)),
        (feedback_uri, ENG.feedbackNote, Literal(feedback.note)),
        (feedback_uri, ENG.tenant, tenant_uri),
        (feedback_uri, PROV.generatedAtTime, timestamp),
        (feedback_uri, MINER.sourceKind, Literal(feedback.source_kind)),
    ):
        graph.add(triple)
    if feedback.reviewer is not None:
        graph.add((feedback_uri, MINER.reviewer, Literal(feedback.reviewer)))
    return FeedbackOutcome(
        feedback.feedback_id, feedback.target_engram_id, applied,
        feedback.verdict if applied else "untrusted feedback", old_strength, new_strength,
        str(status).removeprefix(str(ENG)), str(new_status).removeprefix(str(ENG)),
        str(version) if version is not None else None, str(recon) if recon is not None else None,
    )


def apply_feedback_batch(
    graph: Graph,
    events: list[FeedbackEvent],
    *,
    engram_map: dict[str, URIRef],
    tenant_uri: URIRef,
    base_ns: Namespace,
) -> list[FeedbackOutcome]:
    """Apply in input order; first:<kind> follows the candidate map's insertion order."""
    targets = []
    for event in events:
        target = event.target_engram_id
        engram = engram_map.get(target)
        if engram is None and target.startswith("first:"):
            kind = target.removeprefix("first:")
            kinds = {Literal(kind), Literal(_KIND_ALIASES.get(kind, kind))}
            engram = next(
                (uri for uri in engram_map.values() if kinds.intersection(graph.objects(uri, MINER.candidateKind))),
                None,
            )
        if engram is None:
            raise ValueError(f"Unknown feedback target: {target!r}")
        targets.append(engram)
    return [
        apply_feedback(graph, event, engram_uri=engram, tenant_uri=tenant_uri, base_ns=base_ns)
        for event, engram in zip(events, targets)
    ]
