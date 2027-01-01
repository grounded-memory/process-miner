"""Validate RDF against the vendored Engram shapes and process-miner invariants."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from typing import Any

from pyshacl import validate
from rdflib import Graph, Literal
from rdflib.namespace import RDF, RDFS, XSD

from .rdf_mapper import ENG, OA, PROV


@dataclass
class ValidationReport:
    conforms: bool
    shacl_conforms: bool
    shacl_report_text: str
    engram_count: int
    engrams_with_evidence: int
    evidence_segments_checked: int
    evidence_mismatches: list[str]
    applied_feedback_count: int
    untrusted_feedback_count: int
    untrusted_applied_violations: int
    preserved_versions_count: int
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _vendor_graph(name: str) -> Graph:
    resource = files(__package__).joinpath("_vendor").joinpath(name)
    if not resource.is_file():
        resource = Path(__file__).resolve().parents[2] / "vendor" / "engram-ontology" / name
    with resource.open("rb") as stream:
        return Graph().parse(file=stream, format="turtle")


def _value(graph, subject, predicate):
    values = list(graph.objects(subject, predicate))
    return values[0] if len(values) == 1 else None


def _typed_objects(graph, subject, predicate, rdf_type):
    return [node for node in graph.objects(subject, predicate) if (node, RDF.type, rdf_type) in graph]


def _check_segment(graph, segment) -> str | None:
    source = _value(graph, segment, OA.hasSource)
    if source is None or source != _value(graph, segment, PROV.wasQuotedFrom) or (
        source, RDF.type, ENG.RawEvent
    ) not in graph:
        return "expected matching RawEvent sources"
    summary = _value(graph, source, ENG.summary)
    quotes = _typed_objects(graph, segment, OA.hasSelector, OA.TextQuoteSelector)
    positions = _typed_objects(graph, segment, OA.hasSelector, OA.TextPositionSelector)
    if len(quotes) != 1 or len(positions) != 1:
        return "expected one quote selector and one position selector"
    exact = _value(graph, quotes[0], OA.exact)
    start = _value(graph, positions[0], OA.start)
    end = _value(graph, positions[0], OA.end)
    if not isinstance(summary, Literal) or not isinstance(exact, Literal) or not exact:
        return "missing or invalid source summary or exact quote"
    if not all(isinstance(offset, Literal) and type(offset.value) is int for offset in (start, end)):
        return "missing or invalid integer offsets"
    if not 0 <= start.value <= end.value <= len(summary) or summary[start.value:end.value] != str(exact):
        return "exact quote does not match the source summary at the declared offsets"
    return None


def _is_preserved_version(graph, version, target) -> bool:
    strength = _value(graph, version, ENG.strength)
    return (
        (version, RDF.type, ENG.EngramVersion) in graph
        and _value(graph, version, ENG.versionOf) == target
        and isinstance(strength, Literal)
        and isinstance(strength.value, Decimal)
        and strength.value.is_finite()
        and 0 <= strength.value <= 1
        and _value(graph, version, ENG.status) in {ENG.candidate, ENG.active, ENG.archived}
        and isinstance(_value(graph, version, ENG.content), Literal)
    )


def _has_promotion(graph, engram) -> bool:
    for gate in _typed_objects(graph, engram, ENG.promotedBy, ENG.EvalGate):
        if (gate, ENG.gateSubject, engram) in graph and (gate, ENG.gateDecision, ENG.promoted) in graph:
            for evaluation in _typed_objects(graph, gate, ENG.usedEvaluation, ENG.Evaluation):
                if (evaluation, ENG.evaluationOf, engram) in graph and (
                    evaluation, ENG.evaluationPassed, Literal(True, datatype=XSD.boolean)
                ) in graph:
                    return True
    return False


def validate_graph(graph: Graph) -> ValidationReport:
    ontology = _vendor_graph("engram.ttl")
    # v0.2.0's domains classify snapshots carrying these two properties as live
    # Engrams under RDFS. Exclude just those entailments in the in-memory schema;
    # the shipped ontology and all SHACL shapes stay untouched.
    for predicate in (ENG.strength, ENG.status):
        ontology.remove((predicate, RDFS.domain, ENG.Engram))
    shacl_conforms, _, shacl_text = validate(
        graph, shacl_graph=_vendor_graph("engram.shacl.ttl"), ont_graph=ontology,
        inference="rdfs", abort_on_first=False,
    )
    engrams = set(graph.subjects(RDF.type, ENG.Engram))
    segments = set(graph.subjects(RDF.type, ENG.EvidenceSegment))
    errors = []
    with_evidence = 0
    for engram in sorted(engrams):
        if any(segment in segments for segment in graph.objects(engram, ENG.hasEvidenceSegment)):
            with_evidence += 1
        else:
            errors.append(f"Engram {engram} has no evidence segment")
        if (engram, ENG.status, ENG.active) in graph and not _has_promotion(graph, engram):
            errors.append(f"Active engram {engram} lacks a successful promotion gate")
    mismatches = []
    for segment in sorted(segments):
        problem = _check_segment(graph, segment)
        if problem is not None:
            mismatches.append(f"Evidence segment {segment}: {problem}")

    applied_count = untrusted_count = violations = 0
    preserved = set()
    for feedback in sorted(set(graph.subjects(RDF.type, ENG.Feedback))):
        untrusted = (feedback, ENG.trustLevel, ENG.untrustedData) in graph
        if untrusted:
            untrusted_count += 1
        if (feedback, ENG.applied, Literal(True)) not in graph:
            continue
        applied_count += 1
        if untrusted:
            violations += 1
            errors.append(f"Untrusted feedback {feedback} is marked applied")
        target = _value(graph, feedback, ENG.feedbackAbout)
        versions = {
            version
            for recon in graph.subjects(PROV.used, feedback)
            if (recon, RDF.type, ENG.Reconsolidation) in graph
            and (recon, ENG.reconsolidatedEngram, target) in graph
            for version in graph.objects(recon, PROV.generated)
            if target in engrams and _is_preserved_version(graph, version, target)
        }
        if not versions:
            errors.append(f"Applied feedback {feedback} lacks a reconsolidation with a complete prior version")
        preserved.update(versions)

    return ValidationReport(
        bool(shacl_conforms and not mismatches and not errors), bool(shacl_conforms), str(shacl_text),
        len(engrams), with_evidence, len(segments), mismatches, applied_count, untrusted_count,
        violations, len(preserved), errors,
    )


def validate_ttl_file(path: str | Path) -> ValidationReport:
    path = Path(path).resolve()
    with path.open("rb") as source:
        graph = Graph().parse(file=source, publicID=path.as_uri(), format="turtle")
    return validate_graph(graph)
