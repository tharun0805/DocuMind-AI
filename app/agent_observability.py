"""Bounded, session-only diagnostics with no prompt or document contents."""

from math import isfinite
from time import perf_counter
from uuid import uuid4

import streamlit as st


MAX_TRACES = 50
MAX_EVENTS = 12
STAGES = {"retrieval", "web_search", "provider", "workflow"}
MODES = {"chat", "documents"}
OUTCOMES = {"ok", "error", "empty"}
PROVIDERS = {"Groq", "Gemini"}


class Trace:
    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("Invalid trace mode")
        self.id = uuid4().hex[:8]
        self.mode = mode
        self.events = []
        self.status = "running"
        self.duration_ms = None
        self._started = perf_counter()

    def record(self, stage, duration_ms, *, outcome="ok", count=None, provider=None):
        if stage not in STAGES or outcome not in OUTCOMES:
            raise ValueError("Invalid trace event")
        if provider is not None and provider not in PROVIDERS:
            raise ValueError("Invalid provider")
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("Invalid count")
        if type(duration_ms) not in (float, int) or not isfinite(duration_ms) or duration_ms < 0:
            raise ValueError("Invalid duration")
        event = {"stage": stage, "duration_ms": round(min(duration_ms, 3_600_000), 1),
                 "outcome": outcome}
        if count is not None:
            event["count"] = min(count, 10_000)
        if provider is not None:
            event["provider"] = provider
        if len(self.events) < MAX_EVENTS:
            self.events.append(event)

    def finish(self, status="ok"):
        if status not in {"ok", "error"}:
            raise ValueError("Invalid trace status")
        if self.duration_ms is None:
            self.duration_ms = round((perf_counter() - self._started) * 1000, 1)
            self.status = status

    def summary(self):
        return {"id": self.id, "mode": self.mode, "status": self.status,
                "duration_ms": self.duration_ms, "events": [dict(event) for event in self.events]}


class TraceStore:
    def __init__(self):
        self._traces = []

    def begin(self, mode):
        trace = Trace(mode)
        self._traces.append(trace)
        del self._traces[:-MAX_TRACES]
        return trace

    def recent(self):
        return [trace.summary() for trace in self._traces]

    def clear(self):
        self._traces.clear()


def store_for(state):
    if "_agent_trace_store" not in state:
        state["_agent_trace_store"] = TraceStore()
    return state["_agent_trace_store"]


def begin_if_enabled(state, mode):
    return store_for(state).begin(mode) if state.get("agent_diagnostics_enabled", False) else None


def render_controls():
    """Show content-free traces only to the current Streamlit session."""
    st.toggle("Session diagnostics", key="agent_diagnostics_enabled",
              help="Show timing and outcomes for this session only. No questions, answers, or document text are recorded.")
    if not st.session_state.agent_diagnostics_enabled:
        return
    store = store_for(st.session_state)
    with st.expander("Recent agent activity"):
        if st.button("Clear diagnostics", key="clear_agent_diagnostics"):
            store.clear()
            st.rerun()
        for trace in reversed(store.recent()[-10:]):
            st.caption(f"{trace['mode'].title()} · {trace['status']} · {trace['duration_ms']} ms")
            for event in trace["events"]:
                detail = f"{event['stage']}: {event['outcome']} · {event['duration_ms']} ms"
                if "count" in event:
                    detail += f" · {event['count']} results"
                if "provider" in event:
                    detail += f" · {event['provider']}"
                st.write(detail)
