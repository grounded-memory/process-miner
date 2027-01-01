"""Classify adjudicated blind-solve mismatches and scope penalties to explicit step links."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from urllib.parse import quote

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

from .feedback import _record_reconsolidation
from .rdf_mapper import ENG, MINER, PROV, _datetime_literal
from .validate import _value, validate_graph


@dataclass(frozen=True)
class MismatchClassification:
    cause: str
    responsible_step: str | None
    action: str
    reason: str


_CAUSES = {
    "item_error": MismatchClassification("item_error", "draft", "adjust_strength", "review_found_item_defect"),
    "answer_key_error": MismatchClassification(
        "answer_key_error", "answer_key", "adjust_strength", "review_found_answer_key_defect",
    ),
    "solver_mistake": MismatchClassification("solver_mistake", "blind_solve", "solver_note", "review_found_solver_error"),
}
_REVIEW_CHECKS = dict(zip(("item_valid", "answer_key_correct", "solver_correct"), _CAUSES))
_STEP_TAGS = {
    "draft": {"draft", "drafting", "item_creation", "item-creation"},
    "answer_key": {"answer_key", "answer-key", "verification", "answer_key_verification", "answer-key-verification"},
}


def _hold(reason: str) -> MismatchClassification:
    return MismatchClassification("ambiguous_human_review", None, "human_review_hold", reason)


def classify_mismatch(record: Mapping) -> MismatchClassification:
    """Use reviewed cause or a complete set of reviewed checks, never disagreement alone."""
    if record.get("reviewed") is not True:
        return _hold("missing_review")
    cause = record.get("cause")
    if cause == "ambiguous_human_review":
        return _hold("review_inconclusive")
    if "cause" in record and (not isinstance(cause, str) or cause not in _CAUSES):
        return _hold("unknown_review_cause")
    if any(check in record for check in _REVIEW_CHECKS):
        if not all(type(record.get(check)) is bool for check in _REVIEW_CHECKS):
            return _hold("incomplete_review_checks")
        failures = [finding for check, finding in _REVIEW_CHECKS.items() if record[check] is False]
        if len(failures) != 1 or (cause is not None and cause != failures[0]):
            return _hold("non_unique_or_conflicting_cause")
        cause = failures[0]
    return _CAUSES[cause] if cause is not None else _hold("missing_review_findings")


def _targets(graph: Graph, step: str, tenant: URIRef | None) -> list[URIRef]:
    tags = {Literal(tag) for tag in _STEP_TAGS[step]}
    linked = {engram for tag in tags for engram in graph.subjects(MINER.step, tag)}
    for tag in tags:
        for node in graph.subjects(MINER.stepName, tag):
            if _value(graph, node, MINER.stepName) == tag:
                linked.update(graph.subjects(MINER.step, node))
    return sorted(engram for engram in linked if isinstance(engram, URIRef)
                  and (engram, RDF.type, ENG.Engram) in graph and _value(graph, engram, ENG.tenant) == tenant
                  and tenant is not None)


def _adjust(graph: Graph, engram: URIRef, audit: URIRef, time: Literal, delta: Decimal) -> dict | None:
    strength = _value(graph, engram, ENG.strength)
    old = strength.value if isinstance(strength, Literal) else None
    if (not isinstance(old, Decimal) or not old.is_finite() or not 0 <= old <= 1
            or _value(graph, engram, ENG.status) not in (ENG.candidate, ENG.active, ENG.archived)
            or not isinstance(_value(graph, engram, ENG.content), Literal)):
        raise ValueError(f"Mismatch target {engram} lacks a complete engram state")
    new = max(Decimal("0"), old - delta)
    if new == old:
        return None
    key = f"{audit}/target/{quote(str(engram), safe='')}"
    version, retrieval, recon = (URIRef(f"{key}/{suffix}") for suffix in ("version", "retrieval", "reconsolidation"))
    for node in (version, retrieval, recon):
        if (node, None, None) in graph:
            raise ValueError(f"Mismatch provenance URI already in use: {node}")
    _record_reconsolidation(graph, engram=engram, version=version, retrieval=retrieval, recon=recon,
                            timestamp=time, sources=(audit,))
    graph.set((engram, ENG.strength, Literal(new)))
    return {"engram": str(engram), "before": str(old), "after": str(new),
            "version": str(version), "reconsolidation": str(recon)}


def apply_step_targeted_adjustments(
    graph: Graph, mismatches: Iterable[Mapping], *, timestamp: str | None = None,
    delta: Decimal = Decimal("0.10"),
) -> tuple[Graph, dict]:
    """Return a proposed graph and report without mutating the input graph.

    Delta is a nonnegative penalty. Mismatch IDs are immutable and graph-wide;
    repeating a classified ID does not penalize newly tagged targets retroactively.
    """
    try:
        delta = Decimal(str(delta))
    except InvalidOperation as error:
        raise ValueError("Expected a delta between 0 and 1") from error
    if not delta.is_finite() or not 0 <= delta <= 1:
        raise ValueError("Expected a delta between 0 and 1")
    time = Literal(_datetime_literal(timestamp if timestamp is not None else datetime.now(timezone.utc).isoformat()).toPython())
    proposed = graph + Graph()
    proposed.bind("miner", MINER)
    tenants = {tenant for engram in graph.subjects(RDF.type, ENG.Engram) for tenant in graph.objects(engram, ENG.tenant)}
    entries = []
    for record in mismatches:
        if not isinstance(record, Mapping) or not isinstance(record.get("mismatch_id"), str) or not record["mismatch_id"].strip():
            raise ValueError("Expected a nonempty mismatch_id on each mismatch object")
        mismatch_id = record["mismatch_id"]
        classification = classify_mismatch(record)
        tenant_iri = record.get("tenant")
        if "tenant" in record and (not isinstance(tenant_iri, str) or URIRef(tenant_iri) not in tenants):
            raise ValueError("Mismatch tenant must be an existing engram tenant IRI")
        tenant = URIRef(tenant_iri) if tenant_iri is not None else next(iter(tenants)) if len(tenants) == 1 else None
        should_adjust = classification.action == "adjust_strength"
        if should_adjust and tenant is None and tenants:
            raise ValueError("Specify a tenant for strength adjustments in multi-tenant graphs")
        audit = MINER[f"mismatch/{quote(mismatch_id, safe='')}"]
        kind = {"solver_note": MINER.SolverNote, "human_review_hold": MINER.HumanReviewHold}.get(
            classification.action, MINER.StepAdjustment,
        )
        fields = asdict(classification)
        entry = {"mismatch_id": mismatch_id, **fields, "audit": str(audit), "adjustments": []}
        facts = [(RDF.type, MINER.MismatchClassification), (RDF.type, kind), (MINER.mismatchId, Literal(mismatch_id))]
        facts.extend((MINER[key], Literal(value)) for key, value in fields.items()
                     if value is not None and key != "responsible_step")
        if classification.responsible_step is not None:
            facts.append((MINER.responsibleStep, Literal(classification.responsible_step)))
        if tenant is not None:
            facts.append((MINER.tenant, tenant))
        if (audit, None, None) in proposed:
            existing = {(p, o) for p, o in proposed.predicate_objects(audit) if p != PROV.generatedAtTime}
            if existing != set(facts):
                raise ValueError(f"Conflicting mismatch record for ID {mismatch_id!r}")
            entry["outcome"] = "already_recorded"
        else:
            for predicate, value in (*facts, (PROV.generatedAtTime, time)):
                proposed.add((audit, predicate, value))
            if should_adjust:
                for target in _targets(proposed, classification.responsible_step, tenant):
                    change = _adjust(proposed, target, audit, time, delta)
                    if change is not None:
                        entry["adjustments"].append(change)
                entry["outcome"] = "adjusted" if entry["adjustments"] else "no_strength_change"
            else:
                entry["outcome"] = classification.action
        entries.append(entry)
    validation = validate_graph(proposed)
    return proposed, {"mismatches": entries, "outcomes": dict(Counter(entry["outcome"] for entry in entries)),
                      "conforms": validation.conforms, "shacl_conforms": validation.shacl_conforms,
                      "validation": validation.to_dict()}
