"""Plan evaluation-gated memory updates without modifying the source graphs."""

from __future__ import annotations

from collections import Counter
from decimal import Decimal
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.compare import to_canonical_graph, to_isomorphic
from rdflib.namespace import RDF, XSD

from .feedback import _record_reconsolidation
from .rdf_mapper import ENG, MINER, PROV, _datetime_literal
from .validate import _value, validate_graph

EVAL = Namespace("https://grounded-memory.org/eval/ns#")
_STATUSES = (ENG.candidate, ENG.active, ENG.archived)
_STEP = Decimal("0.10")
_TRUE, _FALSE = Literal(True), Literal(False)


def load_turtle(paths: list[Path]) -> Graph:
    graph = Graph()
    for index, path in enumerate(paths, start=1):
        with path.open("rb") as source:
            incoming = Graph().parse(file=source, publicID=path.resolve().as_uri(), format="turtle")
        # The Stage 2 samples reused feedback IDs across runs. Keep the first
        # description under its original URI and re-key conflicting history in
        # later files, including references to each re-keyed resource.
        history = {node for kind in (ENG.Feedback, ENG.EngramVersion, ENG.Retrieval, ENG.Reconsolidation)
                   for node in incoming.subjects(RDF.type, kind) if isinstance(node, URIRef)}
        conflicts = {node for node in history if (node, None, None) in graph
                     and set(graph.predicate_objects(node)) != set(incoming.predicate_objects(node))}
        pending = list(conflicts)
        while pending:
            for node in incoming.subjects(None, pending.pop()):
                if node in history and node not in conflicts and (node, None, None) in graph:
                    conflicts.add(node)
                    pending.append(node)
        renamed = {node: URIRef(f"{node}/merge/{index}") for node in conflicts}
        for node in renamed.values():
            if any((node, None, None) in g or (None, None, node) in g for g in (graph, incoming)):
                raise ValueError(f"Memory history merge URI already in use: {node}")
        for prefix, namespace in incoming.namespaces():
            graph.bind(prefix, namespace, replace=False)
        for subject, predicate, obj in incoming:
            graph.add((renamed.get(subject, subject), predicate, renamed.get(obj, obj)))
    return graph


def _record_graph(records: Graph) -> Graph:
    """Import record descriptions and their provenance, not live memory facts."""
    pending = set()
    for kind in (ENG.EvalGate, ENG.Evaluation, ENG.Feedback, PROV.Activity):
        pending.update(records.subjects(RDF.type, kind))
    selected = Graph()
    visited = set()
    while pending:
        subject = pending.pop()
        visited.add(subject)
        for triple in records.triples((subject, None, None)):
            _, predicate, obj = triple
            selected.add(triple)
            if (isinstance(obj, BNode) or predicate in (PROV.wasGeneratedBy, ENG.usedEvaluation)) and obj not in visited:
                pending.add(obj)
    if not any(isinstance(term, BNode) for triple in selected for term in triple):
        return selected
    # Turtle reparsing allocates fresh blank nodes; stable, document-scoped
    # skolem IRIs let the same records merge again without duplicate nodes.
    canonical = to_canonical_graph(selected)
    scope = format(to_isomorphic(canonical).graph_digest(), "x")
    return canonical.skolemize(basepath=f"/.well-known/genid/gate-loop/{scope}/")


def _name(term):
    return str(term).removeprefix(str(ENG)) if term is not None else None


def _counts(graph: Graph) -> dict:
    engrams = set(graph.subjects(RDF.type, ENG.Engram))
    return {
        "engrams_by_status": {
            _name(status): sum((engram, ENG.status, status) in graph for engram in engrams)
            for status in _STATUSES
        },
        "engram_versions": len(set(graph.subjects(RDF.type, ENG.EngramVersion))),
        "reconsolidations": len(set(graph.subjects(RDF.type, ENG.Reconsolidation))),
    }


def _normalized_time(text: str) -> Literal:
    # Match RDFLib's Turtle parser so the serialized timestamp round-trips.
    return Literal(_datetime_literal(text).toPython())


def _timestamp(records: Graph, gate, evaluation, override: Literal | None) -> Literal:
    if override is not None:
        return override
    for nodes, predicates in (
        ((evaluation,), (PROV.generatedAtTime, PROV.endedAtTime)),
        (tuple(records.objects(evaluation, PROV.wasGeneratedBy)),
         (PROV.generatedAtTime, PROV.endedAtTime, PROV.startedAtTime)),
        ((gate, *records.objects(gate, PROV.wasGeneratedBy)),
         (PROV.generatedAtTime, PROV.endedAtTime, PROV.startedAtTime)),
        (tuple(records.subjects(RDF.type, PROV.Activity)),
         (PROV.generatedAtTime, PROV.endedAtTime, PROV.startedAtTime)),
    ):
        for predicate in predicates:
            values = {obj for node in nodes for obj in records.objects(node, predicate)}
            if len(values) > 1:
                raise ValueError(f"Ambiguous activity time for gate {gate}; provide --timestamp")
            if values:
                return _normalized_time(str(values.pop()))
    raise ValueError(f"No activity time for gate {gate}; provide --timestamp")


def _trusted(graph: Graph, gate, subject, evaluation) -> bool:
    return (
        subject is not None and evaluation is not None
        and _value(graph, gate, ENG.gateSubject) == subject
        and _value(graph, gate, ENG.usedEvaluation) == evaluation
        and _value(graph, evaluation, ENG.evaluationOf) == subject
        and _value(graph, evaluation, EVAL.reviewed) == _TRUE
    )


def _passing_outcome_evaluation(graph: Graph, subject):
    for evaluation in sorted(set(graph.subjects(ENG.evaluationOf, subject)), key=str):
        if ((evaluation, RDF.type, ENG.Evaluation) in graph
                and _value(graph, evaluation, ENG.evaluationOf) == subject
                and _value(graph, evaluation, EVAL.outcomeQuality) == _TRUE
                and _value(graph, evaluation, EVAL.reviewed) == _TRUE
                and _value(graph, evaluation, ENG.evaluationPassed) == _TRUE):
            return evaluation
    return None


def _apply_gate(graph: Graph, records: Graph, gate: URIRef, timestamp: Literal | None) -> dict:
    subject = _value(records, gate, ENG.gateSubject)
    decision = _value(records, gate, ENG.gateDecision)
    evaluation = _value(records, gate, ENG.usedEvaluation)
    trusted = _trusted(records, gate, subject, evaluation) and _trusted(graph, gate, subject, evaluation)
    known = subject is not None and (subject, RDF.type, ENG.Engram) in graph
    status = _value(graph, subject, ENG.status) if known else None
    strength = _value(graph, subject, ENG.strength) if known else None
    old = strength.value if isinstance(strength, Literal) and isinstance(strength.value, Decimal) else None
    before = {"status": _name(status), "strength": float(old) if old is not None and old.is_finite() else None}
    entry = {
        "gate": str(gate), "subject": str(subject) if subject is not None else None,
        "decision": _name(decision), "trusted": trusted, "before": before, "after": before.copy(),
        "version": None, "reconsolidation": None,
    }
    recon = URIRef(f"{gate}/loop/reconsolidation")
    passed = _value(records, evaluation, ENG.evaluationPassed) if evaluation is not None else None
    if evaluation is not None and _value(graph, evaluation, ENG.evaluationPassed) != passed:
        passed = None
    if _value(graph, gate, ENG.gateDecision) != decision:
        decision = None

    if (recon, RDF.type, ENG.Reconsolidation) in graph and (recon, PROV.used, gate) in graph:
        version = _value(graph, recon, PROV.generated)
        return dict(entry, outcome="already applied", version=str(version) if version is not None else None,
                    reconsolidation=str(recon))
    if decision == ENG.held and not (trusted and passed == _FALSE):
        return dict(entry, outcome="held: no change")
    if not trusted:
        return dict(entry, outcome="skipped: untrusted or unreviewed")
    quality_evaluation = None
    if (decision == ENG.promoted and known and status != ENG.archived
            and (subject, MINER.supportKind, Literal("frequent")) in graph
            and (subject, MINER.qualityVerified, _FALSE) in graph):
        quality_evaluation = _passing_outcome_evaluation(graph, subject)
        if quality_evaluation is None:
            return dict(entry, outcome="held: no change", reason="frequent_without_quality_signal")
    if decision != ENG.held and not (decision == ENG.promoted and passed == _TRUE):
        return dict(entry, outcome="skipped: not applicable")
    if not known:
        return dict(entry, outcome="skipped: subject not in memory")
    if decision == ENG.promoted and status == ENG.archived:
        return dict(entry, outcome="skipped: archived")
    if (status not in _STATUSES or old is None or not old.is_finite() or not 0 <= old <= 1
            or not isinstance(_value(graph, subject, ENG.content), Literal)):
        raise ValueError(f"Gate target {subject} lacks a complete engram state")

    new_status, new_strength = status, old
    if decision == ENG.held:
        outcome, new_status, new_strength = "retired", ENG.archived, min(old, _STEP)
    elif status == ENG.candidate:
        outcome, new_status = "promoted", ENG.active
    else:
        outcome, new_strength = "reinforced", min(Decimal("1.00"), old + _STEP)

    version, retrieval = URIRef(f"{gate}/loop/version"), URIRef(f"{gate}/loop/retrieval")
    for node in (version, retrieval, recon):
        if (node, None, None) in graph:
            raise ValueError(f"Gate loop provenance URI already in use: {node}")
    _record_reconsolidation(
        graph, engram=subject, version=version, retrieval=retrieval, recon=recon,
        timestamp=_timestamp(records, gate, evaluation, timestamp),
        sources=(gate, evaluation) if quality_evaluation is None else (gate, evaluation, quality_evaluation),
    )
    if quality_evaluation is not None:
        graph.set((subject, MINER.qualityVerified, _TRUE))
        graph.add((subject, MINER.qualityEvaluation, quality_evaluation))
        entry["quality_evaluation"] = str(quality_evaluation)
    if outcome == "promoted":
        graph.add((subject, ENG.promotedBy, gate))
    if new_status != status:
        graph.set((subject, ENG.status, new_status))
    if new_strength != old:
        graph.set((subject, ENG.strength, Literal(new_strength, datatype=XSD.decimal)))
    return dict(entry, outcome=outcome, after={"status": _name(new_status), "strength": float(new_strength)},
                version=str(version), reconsolidation=str(recon))


def apply_gates(memory: Graph, records: Graph, *, timestamp: str | None = None,
                dry_run: bool = True) -> tuple[Graph, dict]:
    """Return the proposed graph and its verification report for either CLI mode."""
    override = _normalized_time(timestamp) if timestamp is not None else None
    before = _counts(memory)
    records = _record_graph(records)
    protected = set(memory.subjects(RDF.type, ENG.Engram)) | set(memory.subjects(RDF.type, ENG.EngramVersion))
    for kind in (ENG.Engram, ENG.EngramVersion, ENG.Reconsolidation):
        protected.update(records.subjects(RDF.type, kind))
    if protected.intersection(records.subjects()):
        raise ValueError("Evaluation records must not write engrams, versions, or reconsolidations")
    graph = memory + records
    feedback = []
    for item in sorted(set(records.subjects(RDF.type, ENG.Feedback)), key=str):
        untrusted = (item, ENG.trustLevel, ENG.untrustedData) in graph
        if untrusted:
            graph.set((item, ENG.applied, _FALSE))
        feedback.append({"feedback": str(item), "outcome": "untrusted: not applied" if untrusted else "ignored",
                         "applied": False if untrusted else None})
    gates = [_apply_gate(graph, records, gate, override)
             for gate in sorted(set(records.subjects(RDF.type, ENG.EvalGate)), key=str)]
    validation = validate_graph(graph)
    diff = []
    for gate in gates:
        old, new = gate["before"], gate["after"]
        reason = f" [{gate['reason']}]" if "reason" in gate else ""
        diff.append(f"{gate['gate']}: {gate['outcome']} ({gate['subject']}: "
                    f"{old['status']}/{old['strength']} -> {new['status']}/{new['strength']}){reason}")
    diff.extend(f"{item['feedback']}: {item['outcome']}" for item in feedback)
    report = {
        "before": before, "after": _counts(graph), "gates": gates, "feedback": feedback,
        "outcomes": dict(Counter(gate["outcome"] for gate in gates)), "diff": diff,
        "shacl_conforms": validation.shacl_conforms, "conforms": validation.conforms,
        "validation": validation.to_dict(), "dry_run": dry_run,
    }
    return graph, report
