# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""心跳回合只拦指标、trace 照常（spec-team-trace.md §10）。"""

from __future__ import annotations

import asyncio
import sys
import threading
import types

import agentarts_instrumentation.openjiuwen.inject as inj
import pytest
from agentarts_instrumentation.openjiuwen.metrics import (
    derive_agentarts_metrics,
    heartbeat_turn_enter,
    heartbeat_turn_exit,
)

MODULE = "jiuwenswarm.runtime.service"
_PARENTS = ("jiuwenswarm", "jiuwenswarm.runtime")


class _Request:
    def __init__(self, session_id="s1"):
        self.session_id = session_id


def _attrs(session_id: str) -> dict:
    return {
        "gen_ai.span.kind": "LLM",
        "gen_ai.user.id": "u",
        "gen_ai.conversation.id": session_id,
        "gen_ai.usage.input_tokens": 10,
    }


def _count(make_span, session_id: str) -> int:
    return len(list(derive_agentarts_metrics(make_span(), _attrs(session_id))))


def _fake_runtime(make_span, *, raises=False, with_run=True):
    seen: list[tuple[str, int]] = []

    class AgentRuntime:
        async def run_heartbeat(self, request, operation, *, timeout_seconds):
            seen.append(("own", _count(make_span, request.session_id)))
            seen.append(("other", _count(make_span, "s2")))
            if raises:
                raise RuntimeError("boom")
            return None

    if not with_run:
        del AgentRuntime.run_heartbeat
    module = types.ModuleType(MODULE)
    module.AgentRuntime = AgentRuntime
    return module, AgentRuntime, seen


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    heartbeat_turn_exit("s1")
    heartbeat_turn_exit("s2")


@pytest.fixture
def install(monkeypatch):
    """Install a fake workswarm runtime and reset the probe's flags."""

    def _install(module):
        for name in _PARENTS:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setitem(sys.modules, MODULE, module)
        monkeypatch.setattr(inj, "_HEARTBEAT_SUPPRESSION_DONE", False)
        monkeypatch.setattr(inj, "_HEARTBEAT_SUPPRESSION_WARNED", False)
        inj._install_heartbeat_metric_suppression()

    return _install


def test_metrics_suppressed_only_for_the_session_in_a_heartbeat_turn(make_span):
    span = make_span()
    assert list(derive_agentarts_metrics(span, _attrs("s1")))
    heartbeat_turn_enter("s1")
    assert list(derive_agentarts_metrics(span, _attrs("s1"))) == []
    assert list(derive_agentarts_metrics(span, _attrs("s2")))
    heartbeat_turn_exit("s1")
    assert list(derive_agentarts_metrics(span, _attrs("s1")))


def test_metrics_suppressed_from_another_thread(make_span):
    span = make_span()
    heartbeat_turn_enter("s1")
    result: list[int] = []

    def _derive() -> None:
        result.append(len(list(derive_agentarts_metrics(span, _attrs("s1")))))

    thread = threading.Thread(target=_derive)
    thread.start()
    thread.join()
    assert result == [0]


def test_span_without_session_id_is_not_suppressed(make_span):
    heartbeat_turn_enter("s1")
    attrs = {"gen_ai.span.kind": "LLM", "gen_ai.user.id": "u", "gen_ai.conversation.id": "c"}
    assert list(derive_agentarts_metrics(make_span(), attrs))


def test_run_wrapper_suppresses_its_session_only(make_span, install):
    _module, cls, seen = _fake_runtime(make_span)
    install(_module)
    assert asyncio.run(cls().run_heartbeat(_Request(), None, timeout_seconds=300)) is None
    assert seen == [("own", 0), ("other", _count(make_span, "s2"))]
    assert _count(make_span, "s1") > 0


def test_run_wrapper_reports_the_suppressed_span_count(make_span, install, capsys):
    _module, cls, _seen = _fake_runtime(make_span)
    install(_module)
    asyncio.run(cls().run_heartbeat(_Request(), None, timeout_seconds=300))
    assert "heartbeat turn ended: session s1, 1 span(s) suppressed" in capsys.readouterr().err


def test_run_wrapper_releases_the_session_on_exception(make_span, install):
    _module, cls, _seen = _fake_runtime(make_span, raises=True)
    install(_module)
    with pytest.raises(RuntimeError):
        asyncio.run(cls().run_heartbeat(_Request(), None, timeout_seconds=300))
    assert _count(make_span, "s1") > 0


def test_run_without_session_id_is_not_registered(make_span, install):
    _module, cls, _seen = _fake_runtime(make_span)
    install(_module)
    asyncio.run(cls().run_heartbeat(_Request(session_id=""), None, timeout_seconds=300))
    assert _count(make_span, "s1") > 0


def test_install_is_idempotent(make_span, install):
    _module, cls, _seen = _fake_runtime(make_span)
    install(_module)
    first = cls.run_heartbeat
    inj._install_heartbeat_metric_suppression()
    assert cls.run_heartbeat is first


def test_install_skips_when_the_method_is_missing(make_span, install, capsys):
    _module, cls, _seen = _fake_runtime(make_span, with_run=False)
    install(_module)
    assert not hasattr(cls, "run_heartbeat")
    assert "heartbeat metric suppression not installed" in capsys.readouterr().err


def test_install_without_workswarm_prints_once(monkeypatch, capsys):
    monkeypatch.setattr(inj, "_HEARTBEAT_SUPPRESSION_DONE", False)
    monkeypatch.setattr(inj, "_HEARTBEAT_SUPPRESSION_WARNED", False)

    def _missing(name):
        raise ImportError(name)

    monkeypatch.setattr(inj.importlib, "import_module", _missing)
    inj._install_heartbeat_metric_suppression()
    inj._install_heartbeat_metric_suppression()
    err = capsys.readouterr().err
    assert err.count("heartbeat metric suppression not installed") == 1
