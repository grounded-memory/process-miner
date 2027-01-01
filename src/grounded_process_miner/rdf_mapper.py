"""Map mined memories and their exact OCEL evidence to Engram RDF."""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING
from urllib.parse import quote

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .ocel import format_event_record

if TYPE_CHECKING:
    from .miner import MiningReport
    from .ocel import OcelLog

ENG = Namespace("https://kairose-master.github.io/engram-ontology/ns#")
OA = Namespace("http://www.w3.org/ns/oa#")
PROV = Namespace("http://www.w3.org/ns/prov#")
MINER = Namespace("https://grounded-memory.org/process-miner/ns#")
DEFAULT_BASE_IRI = "https://grounded-memory.org/process-miner/run#"


def _datetime_literal(value: str) -> Literal:
    # OCEL accepts ISO spellings (space separator, comma fraction, basic
    # offset) that aren't valid lexical forms of xsd:dateTime.
    if len(value) < 19 or value[10] not in "Tt ":
        raise ValueError("Expected an ISO date and time")
    lexical = value[:10] + "T" + value[11:].replace(",", ".").removesuffix("z")
    if value.endswith("z"):
        lexical += "Z"
    lexical = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", lexical)
    timestamp = Literal(lexical, datatype=XSD.dateTime, normalize=False)
    if not isinstance(timestamp.value, datetime):
        raise ValueError("Expected a valid ISO date and time")
    return timestamp


def _ensure_promotion(graph: Graph, engram: URIRef, prefix: URIRef) -> None:
    passed = Literal(True)
    for gate in graph.objects(engram, ENG.promotedBy):
        if all(triple in graph for triple in (
            (gate, RDF.type, ENG.EvalGate),
            (gate, ENG.gateSubject, engram),
            (gate, ENG.gateDecision, ENG.promoted),
        )) and any(
            (evaluation, RDF.type, ENG.Evaluation) in graph
            and (evaluation, ENG.evaluationOf, engram) in graph
            and (evaluation, ENG.evaluationPassed, passed) in graph
            for evaluation in graph.objects(gate, ENG.usedEvaluation)
        ):
            return
    evaluation, gate = URIRef(f"{prefix}/evaluation"), URIRef(f"{prefix}/gate")
    for triple in (
        (evaluation, RDF.type, ENG.Evaluation),
        (evaluation, ENG.evaluationOf, engram),
        (evaluation, ENG.evaluationPassed, passed),
        (gate, RDF.type, ENG.EvalGate),
        (gate, ENG.gateSubject, engram),
        (gate, ENG.gateDecision, ENG.promoted),
        (gate, ENG.usedEvaluation, evaluation),
        (engram, ENG.promotedBy, gate),
    ):
        graph.add(triple)


def _add_evidence(graph, engram, segment, raw_event, summary, exact):
    start = summary.find(exact) if exact else -1
    if start < 0:
        raise ValueError(f"Evidence for {engram} is not a verbatim quote of {raw_event}")
    quote_selector = URIRef(f"{segment}/quote")
    position_selector = URIRef(f"{segment}/position")
    for triple in (
        (engram, PROV.wasDerivedFrom, raw_event),
        (engram, ENG.hasEvidenceSegment, segment),
        (segment, RDF.type, ENG.EvidenceSegment),
        (segment, RDF.type, OA.SpecificResource),
        (segment, OA.hasSource, raw_event),
        (segment, PROV.wasQuotedFrom, raw_event),
        (segment, ENG.line, Literal(1, datatype=XSD.positiveInteger)),
        (segment, ENG.verificationStatus, ENG.verbatim),
        (segment, OA.hasSelector, quote_selector),
        (segment, OA.hasSelector, position_selector),
        (quote_selector, RDF.type, OA.TextQuoteSelector),
        (quote_selector, OA.exact, Literal(exact)),
        (position_selector, RDF.type, OA.TextPositionSelector),
        (position_selector, OA.start, Literal(start, datatype=XSD.integer)),
        (position_selector, OA.end, Literal(start + len(exact), datatype=XSD.integer)),
    ):
        graph.add(triple)


def map_mining_report_to_rdf(
    log: OcelLog,
    report: MiningReport,
    *,
    base_iri: str = DEFAULT_BASE_IRI,
    promote_candidates: bool = False,
) -> tuple[Graph, URIRef, dict[str, URIRef]]:
    graph, base = Graph(), Namespace(base_iri)
    for prefix, namespace in (("eng", ENG), ("oa", OA), ("prov", PROV), ("miner", MINER), ("run", base)):
        graph.bind(prefix, namespace)
    tenant = base[f"tenant/{quote(log.tenant_id, safe='')}"]
    graph.add((tenant, RDF.type, ENG.Tenant))
    raw_events = {}
    for event in log.events:
        raw_event = base[f"event/{quote(event.id, safe='')}"]
        summary = format_event_record(event)
        for triple in (
            (raw_event, RDF.type, ENG.RawEvent),
            (raw_event, ENG.immutable, Literal(True)),
            (raw_event, ENG.tenant, tenant),
            (raw_event, ENG.activityType, Literal(event.type)),
            (raw_event, ENG.summary, Literal(summary)),
            (raw_event, PROV.generatedAtTime, _datetime_literal(event.time)),
        ):
            graph.add(triple)
        raw_events[event.id] = (raw_event, summary)

    engram_map = {}
    for candidate in report.candidates:
        if candidate.candidate_id in engram_map or not candidate.evidence_event_ids:
            raise ValueError(f"Candidate {candidate.candidate_id!r} must have a unique ID and cite evidence")
        key = quote(candidate.candidate_id, safe="")
        engram = base[f"engram/{key}"]
        engram_map[candidate.candidate_id] = engram
        for triple in (
            (engram, RDF.type, ENG.Engram),
            (engram, ENG.tenant, tenant),
            (engram, ENG.content, Literal(candidate.content)),
            (engram, ENG.strength, Literal(candidate.initial_strength, datatype=XSD.decimal)),
            (engram, ENG.status, ENG.active if promote_candidates else ENG.candidate),
            (engram, MINER.candidateKind, Literal(candidate.kind)),
        ):
            graph.add(triple)
        if candidate.support_kind is not None:
            graph.add((engram, MINER.supportKind, Literal(candidate.support_kind)))
            graph.add((engram, MINER.qualityVerified, Literal(False)))
        for index, event_id in enumerate(candidate.evidence_event_ids, start=1):
            raw_event, summary = raw_events[event_id]
            exact = candidate.evidence_quotes[event_id]
            _add_evidence(graph, engram, base[f"engram/{key}/evidence/{index}"], raw_event, summary, exact)
        if promote_candidates:
            _ensure_promotion(graph, engram, base[f"engram/{key}/promotion"])
    return graph, tenant, engram_map
