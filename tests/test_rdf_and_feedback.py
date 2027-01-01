from decimal import Decimal
from pathlib import Path

import pytest
from rdflib import Literal, Namespace, URIRef
from rdflib.namespace import RDF

from grounded_process_miner.feedback import FeedbackEvent, apply_feedback, apply_feedback_batch, load_feedback_json
from grounded_process_miner.miner import DirectlyFollowsResult, MiningReport, ProceduralMemoryCandidate, mine_ocel_log
from grounded_process_miner.ocel import OcelAttribute, OcelEvent, OcelEventType, OcelLog, format_event_record, load_ocel_json
from grounded_process_miner.rdf_mapper import ENG, OA, PROV, map_mining_report_to_rdf
from grounded_process_miner.validate import validate_graph

BASE = Namespace("https://example.org/synthetic#")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONTENT = "Verify before proceeding."


@pytest.fixture
def mapped():
    events = [
        OcelEvent("évent-1", "checks", "2026-01-01 10:00:00,125+0000", [OcelAttribute("status", "failed")]),
        OcelEvent("event-2", "checks", "2026-01-01T10:01:00Z", [OcelAttribute("status", "passed")]),
    ]
    log = OcelLog([], [OcelEventType("checks", [{"name": "status", "type": "string"}])], [], events)
    candidate = ProceduralMemoryCandidate(
        "check-1", "error", "Check", CONTENT, log.domain, 2, Decimal("0.40"),
        [event.id for event in events], {event.id: f"status={event.attributes[0].value}" for event in events},
    )
    report = MiningReport(log.domain, DirectlyFollowsResult({}, {}, {}), [], [], [candidate])
    graph, tenant, engram_map = map_mining_report_to_rdf(log, report, base_iri=str(BASE), promote_candidates=True)
    return graph, tenant, engram_map, log


def feedback(verdict, trust="operatorData", *, revised=None, target="check-1"):
    return FeedbackEvent(verdict, target, "synthetic_check", verdict, trust, "Synthetic evidence review",
                         "2026-01-02T10:00:00Z", revised_content=revised)


def test_mapping_has_exact_unicode_offsets_and_provenance(mapped):
    graph, tenant, engram_map, log = mapped
    engram = engram_map["check-1"]
    report = validate_graph(graph)
    assert report.conforms, report.to_dict()
    assert report.shacl_conforms
    assert report.engrams_with_evidence == 1
    assert report.evidence_segments_checked == 2
    summaries = {format_event_record(event) for event in log.events}
    derived_from = set(graph.objects(engram, PROV.wasDerivedFrom))
    assert len(derived_from) == 2
    for segment in graph.objects(engram, ENG.hasEvidenceSegment):
        source = graph.value(segment, OA.hasSource)
        assert source == graph.value(segment, PROV.wasQuotedFrom) and source in derived_from
        assert (source, ENG.tenant, tenant) in graph
        assert (source, ENG.immutable, Literal(True)) in graph
        assert (segment, ENG.line, Literal(1, datatype=URIRef("http://www.w3.org/2001/XMLSchema#positiveInteger"))) in graph
        assert (segment, ENG.verificationStatus, ENG.verbatim) in graph
        summary = str(graph.value(source, ENG.summary))
        assert summary in summaries
        selectors = {graph.value(node, RDF.type): node for node in graph.objects(segment, OA.hasSelector)}
        start = graph.value(selectors[OA.TextPositionSelector], OA.start).value
        end = graph.value(selectors[OA.TextPositionSelector], OA.end).value
        assert start > 0
        assert summary[start:end] == str(graph.value(selectors[OA.TextQuoteSelector], OA.exact))

    position = next(graph.subjects(RDF.type, OA.TextPositionSelector))
    graph.set((position, OA.start, Literal(0)))
    invalid = validate_graph(graph)
    assert invalid.shacl_conforms and not invalid.conforms
    assert len(invalid.evidence_mismatches) == 1


def test_trusted_feedback_archives_and_preserves_each_prior_state(mapped):
    graph, tenant, engram_map, _ = mapped
    engram = engram_map["check-1"]
    results = apply_feedback_batch(
        graph, [feedback("refine", "reviewedData", revised="Verify twice.", target="first:error_avoidance"),
                feedback("contradict")], engram_map=engram_map, tenant_uri=tenant, base_ns=BASE,
    )
    assert [result.applied for result in results] == [True, True]
    assert results[1].old_status == "active" and results[1].new_status == "archived"
    assert results[1].new_strength == Decimal("0.10")
    assert (engram, ENG.status, ENG.archived) in graph
    for result, old_strength, old_content in zip(results, ("0.40", "0.35"), (CONTENT, "Verify twice.")):
        version, recon = URIRef(result.version_uri), URIRef(result.reconsolidation_uri)
        retrieval = graph.value(recon, ENG.triggeredBy)
        assert (retrieval, RDF.type, ENG.Retrieval) in graph
        assert (retrieval, ENG.retrievedEngram, engram) in graph
        assert (recon, PROV.generated, version) in graph
        assert (recon, PROV.used, BASE[f"feedback/{result.feedback_id}"]) in graph
        assert (version, ENG.versionOf, engram) in graph
        assert graph.value(version, ENG.strength).value == Decimal(old_strength)
        assert (version, ENG.status, ENG.active) in graph
        assert (version, ENG.content, Literal(old_content)) in graph
    report = validate_graph(graph)
    assert report.conforms, report.to_dict()
    assert report.applied_feedback_count == report.preserved_versions_count == 2

    graph.remove((URIRef(results[0].version_uri), ENG.content, None))
    invalid = validate_graph(graph)
    assert not invalid.conforms and invalid.preserved_versions_count == 1


def test_untrusted_feedback_cannot_retire_and_shacl_catches_mutation(mapped):
    graph, tenant, engram_map, _ = mapped
    engram = engram_map["check-1"]
    result = apply_feedback(graph, feedback("retire", "untrustedData"), engram_uri=engram,
                            tenant_uri=tenant, base_ns=BASE)
    assert not result.applied
    assert result.old_strength == result.new_strength == Decimal("0.40")
    assert result.old_status == result.new_status == "active"
    assert (engram, ENG.status, ENG.active) in graph
    assert (engram, ENG.content, Literal(CONTENT)) in graph
    assert result.version_uri is result.reconsolidation_uri is None
    assert not list(graph.subjects(RDF.type, ENG.Reconsolidation))
    assert not list(graph.subjects(RDF.type, ENG.EngramVersion))
    assert validate_graph(graph).conforms
    graph.set((BASE["feedback/retire"], ENG.applied, Literal(True)))
    invalid = validate_graph(graph)
    assert not invalid.conforms and not invalid.shacl_conforms
    assert invalid.untrusted_feedback_count == invalid.untrusted_applied_violations == 1
    assert "Untrusted feedback must not be marked as applied" in invalid.shacl_report_text


def test_reactivate_without_previous_gate(mapped):
    graph, tenant, engram_map, _ = mapped
    engram = engram_map["check-1"]
    graph.set((engram, ENG.status, ENG.archived))
    graph.remove((engram, ENG.promotedBy, None))
    result = apply_feedback(graph, feedback("reactivate"), engram_uri=engram, tenant_uri=tenant, base_ns=BASE)
    assert result.new_strength == Decimal("0.50") and result.new_status == "active"
    gate = graph.value(engram, ENG.promotedBy)
    assert gate == BASE["feedback/reactivate/promotion/gate"]
    assert validate_graph(graph).conforms


def test_real_mining_and_sample_feedback():
    log = load_ocel_json(EXAMPLES / "logs" / "question-review-synthetic.ocel.json")
    mining = mine_ocel_log(log)
    graph, tenant, engram_map = map_mining_report_to_rdf(log, mining, base_iri=str(BASE), promote_candidates=True)
    results = apply_feedback_batch(graph, load_feedback_json(EXAMPLES / "feedback" / "sample-feedback.json"),
                                   engram_map=engram_map, tenant_uri=tenant, base_ns=BASE)
    assert [result.applied for result in results] == [True, True, True, False]
    assert results[2].new_status == "archived"
    report = validate_graph(graph)
    assert report.conforms, report.to_dict()
    assert report.engram_count == report.engrams_with_evidence == len(mining.candidates) > 0
    assert report.evidence_segments_checked == sum(len(c.evidence_event_ids) for c in mining.candidates)
    assert report.preserved_versions_count == 3
