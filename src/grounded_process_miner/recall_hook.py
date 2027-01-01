"""OCEL 2.0 event hook for Recall Memory operations."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .ocel import (
    OcelAttribute, OcelEvent, OcelEventType, OcelLog, OcelObject, OcelObjectType,
    OcelRelationship, _timestamp_key, dump_ocel_json,
)

RECALL_EVENT_TYPES: tuple[str, ...] = (
    "recall_triggered", "engram_recalled", "engram_reverified", "engram_rejected_after_recall",
)
RECALL_OBJECT_TYPES: tuple[str, ...] = ("source", "recall", "engram")

_CORE_ATTRIBUTES = ("tenant_id", "source_id", "revision_hash", "recall_id", "reason")
_VALUE_TYPES = {str: "string", int: "integer", float: "float", bool: "boolean"}
# Identity attributes never change, so they use the same initial time as dump_ocel_json.
_INITIAL_TIME = "1970-01-01T00:00:00Z"
_sequence = itertools.count()


def _require_text(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _object(kind: str, raw_id: str, tenant_id: str) -> dict[str, Any]:
    # Prefix by type: OCEL object IDs share one namespace, while raw IDs may overlap.
    return {"id": f"{kind}:{raw_id}", "type": kind, "attributes": [
        {"name": name, "value": value, "time": _INITIAL_TIME}
        for name, value in (("tenant_id", tenant_id), (f"{kind}_id", raw_id))
    ]}


def emit_recall_ocel_event(
    event_type: str,
    *,
    tenant_id: str,
    source_id: str,
    revision_hash: str,
    engram_ids: Iterable[str] = (),
    recall_id: str | None = None,
    reason: str = "",
    timestamp: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return ``{"event": event, "objects": [source, recall, *engrams]}`` as OCEL 2.0 dicts.

    Without ``recall_id``, events sharing a tenant, source, and revision share a derived one.
    Pass it explicitly to tell apart repeated recalls of the same revision. ``metadata`` adds
    scalar event attributes. Only ``recall_triggered`` may omit ``engram_ids``.
    """
    if event_type not in RECALL_EVENT_TYPES:
        raise ValueError(f"Unsupported recall event type: {event_type!r}")
    for name, value in (("tenant_id", tenant_id), ("source_id", source_id), ("revision_hash", revision_hash)):
        _require_text(name, value)
    if isinstance(engram_ids, str):
        raise ValueError("engram_ids must be a collection of IDs, not a string")
    engrams = list(engram_ids)
    for engram_id in engrams:
        _require_text("engram ID", engram_id)
    engrams = list(dict.fromkeys(engrams))
    if not engrams and event_type != "recall_triggered":
        raise ValueError(f"{event_type} requires at least one engram ID")
    if recall_id is None:
        key = json.dumps([tenant_id, source_id, revision_hash]).encode()
        recall_id = f"recall-{hashlib.sha256(key).hexdigest()[:16]}"
    _require_text("recall_id", recall_id)
    if not isinstance(reason, str):
        raise ValueError("reason must be a string")
    if timestamp is None:
        timestamp = datetime.now(timezone.utc).isoformat()
    _timestamp_key(timestamp)

    attributes = dict(zip(_CORE_ATTRIBUTES, (tenant_id, source_id, revision_hash, recall_id, reason)))
    for name, value in (metadata or {}).items():
        _require_text("metadata name", name)
        if name in attributes:
            raise ValueError(f"metadata cannot override {name!r}")
        if type(value) not in _VALUE_TYPES or (isinstance(value, float) and not math.isfinite(value)):
            raise ValueError(f"metadata {name!r} must be a string, integer, finite float, or boolean")
        attributes[name] = value

    objects = [_object("source", source_id, tenant_id), _object("recall", recall_id, tenant_id)]
    objects += [_object("engram", engram_id, tenant_id) for engram_id in engrams]
    return {
        "event": {
            # The miner breaks timestamp ties by event ID, so IDs sort in emission order.
            "id": f"recall-evt-{time.time_ns():020d}-{next(_sequence):010d}-{uuid.uuid4().hex[:8]}",
            "type": event_type,
            "time": timestamp,
            "attributes": [{"name": name, "value": value} for name, value in attributes.items()],
            "relationships": [{"objectId": obj["id"], "qualifier": obj["type"]} for obj in objects],
        },
        "objects": objects,
    }


class RecallOcelRecorder:
    """Collect one tenant's recall events in memory and export them as an OCEL 2.0 log."""

    def __init__(self, tenant_id: str, *, domain: str = "recall_memory") -> None:
        _require_text("tenant_id", tenant_id)
        _require_text("domain", domain)
        self.tenant_id = tenant_id
        self.domain = domain
        self._events: dict[str, dict[str, Any]] = {}
        self._objects: dict[str, dict[str, Any]] = {}
        self._attribute_types: dict[str, dict[str, str]] = {
            name: dict.fromkeys(_CORE_ATTRIBUTES, "string") for name in RECALL_EVENT_TYPES
        }

    def record(self, event_type: str, **kwargs: Any) -> dict[str, Any]:
        """Emit and store an event; takes ``emit_recall_ocel_event`` arguments except the tenant."""
        emitted = emit_recall_ocel_event(event_type, tenant_id=self.tenant_id, **kwargs)
        self.add(emitted)
        return emitted

    def add(self, emitted: dict[str, Any]) -> None:
        """Store a result of ``emit_recall_ocel_event``; a rejected event changes nothing."""
        emitted = copy.deepcopy(emitted)
        event = emitted["event"]
        values = {attr["name"]: attr["value"] for attr in event["attributes"]}
        if values["tenant_id"] != self.tenant_id:
            raise ValueError("event belongs to a different tenant")
        if event["id"] in self._events:
            raise ValueError(f"Duplicate event ID: {event['id']!r}")
        declared = dict(self._attribute_types[event["type"]])
        for name, value in values.items():
            kind = _VALUE_TYPES[type(value)]
            if declared.setdefault(name, kind) != kind:
                raise ValueError(f"attribute {name!r} of {event['type']} must be of type {declared[name]}")
        self._attribute_types[event["type"]] = declared
        self._events[event["id"]] = event
        for obj in emitted["objects"]:
            self._objects.setdefault(obj["id"], obj)

    def to_ocel_dict(self) -> dict[str, Any]:
        """Return an independent OCEL 2.0 JSON document."""
        return copy.deepcopy({
            "objectTypes": [
                {"name": kind, "attributes": [
                    {"name": "tenant_id", "type": "string"}, {"name": f"{kind}_id", "type": "string"},
                ]}
                for kind in RECALL_OBJECT_TYPES
            ],
            "eventTypes": [
                {"name": name, "attributes": [{"name": attr, "type": kind} for attr, kind in attrs.items()]}
                for name, attrs in self._attribute_types.items()
            ],
            "objects": list(self._objects.values()),
            "events": list(self._events.values()),
            "x-grounded-domain": self.domain,
            "x-grounded-tenant": self.tenant_id,
        })

    def to_log(self) -> OcelLog:
        """Return the typed log accepted by ``mine_ocel_log``."""
        data = self.to_ocel_dict()

        def attributes(row: dict[str, Any]) -> list[OcelAttribute]:
            return [OcelAttribute(attr["name"], attr["value"]) for attr in row["attributes"]]

        return OcelLog(
            [OcelObjectType(**row) for row in data["objectTypes"]],
            [OcelEventType(**row) for row in data["eventTypes"]],
            [OcelObject(row["id"], row["type"], attributes(row)) for row in data["objects"]],
            [
                OcelEvent(row["id"], row["type"], row["time"], attributes(row), [
                    OcelRelationship(rel["objectId"], rel["qualifier"]) for rel in row["relationships"]
                ])
                for row in data["events"]
            ],
            self.domain, self.tenant_id,
        )

    def write_json(self, path: str | Path) -> None:
        """Write a log readable by ``load_ocel_json``."""
        dump_ocel_json(self.to_log(), path)
