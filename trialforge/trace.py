"""Execution trace: every agent action is logged so a study can be audited and replayed."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class TraceEvent:
    seq: int
    ts: str
    agent: str
    action: str
    status: str
    detail: dict = field(default_factory=dict)
    ms: int = 0


class Trace:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def log(self, agent: str, action: str, status: str = "ok", ms: int = 0, **detail) -> TraceEvent:
        ev = TraceEvent(len(self.events) + 1, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        agent, action, status, json.loads(json.dumps(detail, default=str)), ms)
        self.events.append(ev)
        return ev

    @contextmanager
    def step(self, agent: str, action: str, **detail):
        t0 = time.perf_counter()
        info: dict = dict(detail)
        try:
            yield info
        except Exception as e:
            self.log(agent, action, "error", int((time.perf_counter() - t0) * 1000), error=f"{type(e).__name__}: {e}", **info)
            raise
        else:
            self.log(agent, action, "ok", int((time.perf_counter() - t0) * 1000), **info)

    def to_jsonl(self) -> str:
        return "\n".join(json.dumps(asdict(e)) for e in self.events)

    def to_rows(self) -> list[dict]:
        return [{"#": e.seq, "time (UTC)": e.ts, "agent": e.agent, "action": e.action, "status": e.status,
                 "ms": e.ms, "detail": json.dumps(e.detail)[:240]} for e in self.events]
