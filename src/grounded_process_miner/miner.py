"""Object-centric discovery and evidence-grounded memory candidates."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import pairwise
from typing import Any, Iterable, Iterator

from .ocel import OcelEvent, OcelLog, _timestamp_key, event_attr, format_event_record


@dataclass
class DirectlyFollowsResult:
    activity_counts: dict[str, int]
    dfg_counts: dict[tuple[str, str], int]
    by_object_type: dict[str, dict[tuple[str, str], int]]


@dataclass
class TraceVariant:
    object_type: str
    sequence: tuple[str, ...]
    count: int
    object_ids: list[str]
    event_ids: list[str]


@dataclass
class ReworkPattern:
    pattern_kind: str
    activities: tuple[str, ...]
    count: int
    object_ids: list[str]
    event_ids: list[str]
    error_codes: list[str]


@dataclass
class ProceduralMemoryCandidate:
    candidate_id: str
    kind: str
    title: str
    content: str
    domain: str
    support_count: int
    initial_strength: Decimal
    evidence_event_ids: list[str]
    evidence_quotes: dict[str, str]

    @property
    def support_kind(self) -> str | None:
        """Procedure discovery measures frequency, not downstream quality."""
        return "frequent" if self.kind == "procedure" else None


@dataclass
class MiningReport:
    domain: str
    dfg: DirectlyFollowsResult
    variants: list[TraceVariant]
    rework_patterns: list[ReworkPattern]
    candidates: list[ProceduralMemoryCandidate]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "activity_counts": dict(self.dfg.activity_counts),
            "dfg_edge_count": len(self.dfg.dfg_counts),
            "variant_count": len(self.variants),
            "rework_pattern_count": len(self.rework_patterns),
            "candidate_count": len(self.candidates),
        }


@dataclass
class _Occurrences:
    count: int = 0
    object_ids: set[str] = field(default_factory=set)
    event_ids: set[str] = field(default_factory=set)
    error_codes: set[str] = field(default_factory=set)

    def add(self, object_ids: Iterable[str], events: Iterable[OcelEvent]) -> None:
        self.count += 1
        self.object_ids.update(object_ids)
        for event in events:
            self.event_ids.add(event.id)
            code = _error_code(event)
            if code is not None:
                self.error_codes.add(code)


def _related_ids(event: OcelEvent) -> set[str]:
    return {rel.object_id for rel in event.relationships}


def _event_order(event: OcelEvent) -> tuple:
    return _timestamp_key(event.time), event.id


def _traces(log: OcelLog) -> Iterator[tuple[str, str, list[OcelEvent]]]:
    """Project globally ordered events onto each object, once per event/object pair."""
    by_object: dict[str, list[OcelEvent]] = defaultdict(list)
    for event in sorted(log.events, key=_event_order):
        for object_id in _related_ids(event):
            by_object[object_id].append(event)
    for obj in sorted(log.objects, key=lambda obj: (obj.type, obj.id)):
        if obj.id in by_object:
            yield obj.type, obj.id, by_object[obj.id]


def _as_dfg(log: OcelLog, by_type: dict[str, Counter]) -> DirectlyFollowsResult:
    combined: Counter[tuple[str, str]] = Counter()
    for counts in by_type.values():
        combined.update(counts)
    return DirectlyFollowsResult(
        dict(sorted(Counter(event.type for event in log.events).items())),
        dict(sorted(combined.items())),
        {name: dict(sorted(counts.items())) for name, counts in sorted(by_type.items())},
    )


def compute_dfg(log: OcelLog) -> DirectlyFollowsResult:
    by_type: dict[str, Counter] = defaultdict(Counter)
    for object_type, _, events in _traces(log):
        by_type[object_type].update((left.type, right.type) for left, right in pairwise(events))
    return _as_dfg(log, by_type)


def _variants(
    traces: Iterable[tuple[str, str, list[OcelEvent]]], primary_object_types: tuple[str, ...] | None,
) -> list[TraceVariant]:
    grouped: dict[tuple[str, tuple[str, ...]], _Occurrences] = defaultdict(_Occurrences)
    for object_type, object_id, events in traces:
        if primary_object_types is None or object_type in primary_object_types:
            key = object_type, tuple(event.type for event in events)
            grouped[key].add((object_id,), events)
    return [
        TraceVariant(object_type, sequence, hit.count, sorted(hit.object_ids), sorted(hit.event_ids))
        for (object_type, sequence), hit in sorted(grouped.items(), key=lambda item: (-item[1].count, item[0]))
    ]


def extract_variants(log: OcelLog, *, primary_object_types: tuple[str, ...] | None = None) -> list[TraceVariant]:
    return _variants(_traces(log), primary_object_types)


def _error_code(event: OcelEvent) -> str | None:
    code = event_attr(event, "error_code")
    return str(code) if code is not None and code != "" else None


def _rework_and_errors(
    log: OcelLog, traces: Iterable[tuple[str, str, list[OcelEvent]]], *, min_error_occurrences: int,
) -> list[ReworkPattern]:
    grouped: dict[tuple[str, tuple[str, ...], str | None], _Occurrences] = defaultdict(_Occurrences)
    for _, object_id, events in traces:
        previous: dict[str, int] = {}
        for index, event in enumerate(events):
            start = previous.get(event.type)
            if start is not None:
                span = events[start:index + 1]
                kind = "self_loop" if index == start + 1 else "rework_cycle"
                activities = tuple(item.type for item in span)
                grouped[kind, activities, None].add((object_id,), span)
            previous[event.type] = index

    # Error events are counted once globally, even if linked to multiple objects.
    for event in log.events:
        code = _error_code(event)
        if code is not None or event.type == "mismatch" or event_attr(event, "status") == "failed":
            grouped["repeated_error", (event.type,), code].add(_related_ids(event), (event,))
    return [
        ReworkPattern(kind, activities, hit.count, sorted(hit.object_ids), sorted(hit.event_ids), sorted(hit.error_codes))
        for (kind, activities, _), hit in grouped.items()
        if kind != "repeated_error" or hit.count >= min_error_occurrences
    ]


def _pattern_order(pattern: ReworkPattern) -> tuple:
    return (-pattern.count, pattern.pattern_kind, pattern.activities, pattern.error_codes, pattern.event_ids)


def detect_rework_and_errors(log: OcelLog) -> list[ReworkPattern]:
    return sorted(_rework_and_errors(log, _traces(log), min_error_occurrences=2), key=_pattern_order)


def mine_ocel_log(log: OcelLog, *, min_procedure_support: int = 2, min_error_support: int = 2) -> MiningReport:
    if min_procedure_support < 1 or min_error_support < 1:
        raise ValueError("support thresholds must be positive")
    traces = list(_traces(log))
    variants = _variants(traces, None)
    patterns = sorted(
        _rework_and_errors(log, traces, min_error_occurrences=min(2, min_error_support)), key=_pattern_order,
    )
    transitions: dict[tuple[str, str], _Occurrences] = defaultdict(_Occurrences)
    by_type: dict[str, Counter] = defaultdict(Counter)
    for object_type, object_id, events in traces:
        counts = by_type[object_type]
        for left, right in pairwise(events):
            edge = left.type, right.type
            counts[edge] += 1
            transitions[edge].add((object_id,), (left, right))

    candidates: list[ProceduralMemoryCandidate] = []
    slug = re.sub(r"[^a-z0-9]+", "-", log.domain.lower()).strip("-") or "generic"
    serial: Counter[str] = Counter()
    events_by_id = {event.id: event for event in log.events}
    quotes: dict[str, str] = {}

    def add(kind: str, title: str, content: str, count: int, event_ids: Iterable[str]) -> None:
        prefix = "proc" if kind == "procedure" else "err"
        serial[prefix] += 1
        evidence = sorted(set(event_ids))
        for event_id in evidence:
            if event_id not in quotes:
                quotes[event_id] = format_event_record(events_by_id[event_id])
        strength = min(Decimal("0.75"), Decimal("0.50") + Decimal("0.05") * count).quantize(Decimal("0.01"))
        candidates.append(ProceduralMemoryCandidate(
            f"{prefix}-{slug}-{serial[prefix]:02d}", kind, title, content, log.domain, count, strength,
            evidence, {event_id: quotes[event_id] for event_id in evidence},
        ))

    for variant in variants:
        if variant.count >= min_procedure_support:
            sequence = " -> ".join(variant.sequence)
            add("procedure", f"{variant.object_type} procedure: {sequence}",
                f"Observed this sequence for {variant.count} {variant.object_type} objects: {sequence}.",
                variant.count, variant.event_ids)
    for edge, hit in sorted(transitions.items(), key=lambda item: (-item[1].count, item[0])):
        if hit.count >= min_procedure_support:
            left, right = edge
            add("procedure", f"Transition: {left} -> {right}",
                f"{right} directly followed {left} in {hit.count} object-trace transitions.",
                hit.count, hit.event_ids)
    for pattern in patterns:
        if pattern.count >= min_error_support:
            sequence = " -> ".join(pattern.activities)
            label = pattern.pattern_kind.replace("_", " ")
            codes = f" Error codes: {', '.join(pattern.error_codes)}." if pattern.error_codes else ""
            add("error", f"{label.capitalize()}: {sequence}",
                f"Observed {pattern.count} occurrences of {label}: {sequence}.{codes}",
                pattern.count, pattern.event_ids)

    return MiningReport(log.domain, _as_dfg(log, by_type), variants, patterns, candidates)
