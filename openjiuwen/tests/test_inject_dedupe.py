# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""探针 exporter 的交接：同一个宿主 provider 只挂一次，宿主 shutdown 后重建
（spec-team-trace.md §11）。"""

from __future__ import annotations

import sys
import types

import agentarts_instrumentation as core
import agentarts_instrumentation.openjiuwen.inject as inj
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor


class _HostWrapper:
    """Like openjiuwen's TransformingSpanExporter: holds the override in ``.exporter``."""

    def __init__(self, exporter):
        self._exporter = exporter

    @property
    def exporter(self):
        return self._exporter

    def shutdown(self):
        self._exporter.shutdown()


class _Runtime:
    def __init__(self):
        self._provider = None


class _Host:
    """Mimics openjiuwen's ``runtime.initialize``: an exporter override handed to
    an already initialized provider is appended as another processor."""

    def __init__(self, wrap=_HostWrapper):
        self.runtime = _Runtime()
        self.handed: list = []
        self._wrap = wrap

    def init_observability(
        self,
        config,
        *,
        span_exporter_override=None,
        additional_span_processors=(),
        tracer_provider_override=None,
    ):
        self.handed.append(span_exporter_override)
        if self.runtime._provider is None:
            provider = tracer_provider_override or TracerProvider()
            if span_exporter_override is not None:
                provider.add_span_processor(SimpleSpanProcessor(self._wrap(span_exporter_override)))
            self.runtime._provider = provider
        elif span_exporter_override is not None:
            self.runtime._provider.add_span_processor(
                SimpleSpanProcessor(self._wrap(span_exporter_override))
            )


def _init_for(host, module_name):
    def init_observability(config, **kwargs):
        return host.init_observability(config, **kwargs)

    init_observability.__module__ = module_name  # the probe looks the runtime up by module
    return init_observability


def _other_exporter():
    return types.SimpleNamespace(
        export=lambda spans: None,
        force_flush=lambda timeout_millis=30000: True,
        shutdown=lambda: None,
    )


def _processors(runtime):
    return list(runtime._provider._active_span_processor._span_processors)


def _arm(monkeypatch, *, wrap=_HostWrapper, accessor="runtime"):
    host = _Host(wrap=wrap)
    built: list = []

    def fake_build(config):
        inner = types.SimpleNamespace(
            export=lambda spans: ("export", spans),
            force_flush=lambda timeout_millis=30000: True,
            shutdown=lambda: built.append("shutdown"),
            marker="inner",
        )
        built.append(inner)
        return inner

    for name in (inj._EXT_SETUP_MODULE, inj._TEAMS_SETUP_MODULE):
        module = types.ModuleType(name)
        module.init_observability = _init_for(host, name)
        if accessor == "runtime":
            module.get_observability_runtime = lambda: host.runtime
        elif accessor == "raising":
            module.get_observability_runtime = _raising
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.delenv("agentarts_env_file", raising=False)
    monkeypatch.setenv(inj.ENV_TOKEN, "tok")
    monkeypatch.setenv(inj.ENV_RESOURCE_ID, "rid")
    monkeypatch.setattr(inj, "_enable_log_trace_lookup", lambda settings: None)
    monkeypatch.setattr(inj, "_install_heartbeat_metric_suppression", lambda: None)
    monkeypatch.setattr(core, "build_exporter", fake_build)
    assert inj.main() is True
    host.built = built
    return host


def _raising():
    raise RuntimeError("no runtime here")


@pytest.fixture
def host(monkeypatch):
    return _arm(monkeypatch)


def _ext_init():
    return sys.modules[inj._EXT_SETUP_MODULE].init_observability


def _teams_init():
    return sys.modules[inj._TEAMS_SETUP_MODULE].init_observability


@pytest.mark.parametrize(
    "wrap",
    [_HostWrapper, lambda exporter: _HostWrapper(_HostWrapper(exporter))],
    ids=["one-host-wrapper", "two-host-wrappers"],
)
def test_second_init_does_not_hand_over_the_exporter_again(monkeypatch, wrap):
    host = _arm(monkeypatch, wrap=wrap)
    _ext_init()(object())
    assert host.handed[-1] is not None
    _ext_init()(object())
    assert host.handed[-1] is None
    assert len(_processors(host.runtime)) == 1


def test_team_init_after_agent_init_does_not_duplicate(host):
    _ext_init()(object())
    first = host.handed[-1]
    _teams_init()(object())
    assert host.handed == [first, None]
    assert len(_processors(host.runtime)) == 1


def test_new_provider_gets_the_same_exporter_again(host):
    _ext_init()(object())
    first = host.handed[-1]
    host.runtime._provider = None
    _ext_init()(object())
    assert host.handed[-1] is first
    assert len(_processors(host.runtime)) == 1


def test_provider_with_another_exporter_still_gets_the_probe_one(host):
    host.runtime._provider = TracerProvider()
    host.runtime._provider.add_span_processor(SimpleSpanProcessor(_other_exporter()))
    _ext_init()(object())
    assert host.handed[-1] is not None
    assert len(_processors(host.runtime)) == 2


def test_host_exporter_override_untouched(host):
    own = _other_exporter()
    _ext_init()(object(), span_exporter_override=own)
    assert host.handed[-1] is own


def test_provider_override_branch_attaches_once(host):
    provider = TracerProvider()
    _ext_init()(object(), tracer_provider_override=provider)
    _ext_init()(object(), tracer_provider_override=provider)
    procs = _processors(host.runtime)
    assert len(procs) == 1
    assert procs[0].span_exporter.exporter is host.built[0]
    assert procs[0].span_exporter.marker == "inner"


def test_detection_failure_falls_back_and_warns_once(monkeypatch, capsys):
    host = _arm(monkeypatch, accessor="raising")
    _ext_init()(object())
    _ext_init()(object())
    assert host.handed[0] is not None
    assert host.handed[1] is host.handed[0]
    assert len(_processors(host.runtime)) == 2
    assert capsys.readouterr().err.count("cannot tell whether the host already carries") == 1


def test_missing_runtime_accessor_falls_back(monkeypatch, capsys):
    host = _arm(monkeypatch, accessor=None)
    _ext_init()(object())
    _ext_init()(object())
    assert host.handed[1] is host.handed[0]
    assert len(_processors(host.runtime)) == 2
    assert "cannot tell whether the host already carries" in capsys.readouterr().err


def test_exporter_rebuilt_after_host_shutdown(host):
    _ext_init()(object())
    first = host.handed[-1]
    host.runtime._provider.shutdown()  # the host shuts the probe's exporter down with it
    assert first.closed is True
    assert host.built == [host.built[0], "shutdown"]
    host.runtime._provider = None
    _ext_init()(object())
    second = host.handed[-1]
    assert second is not first
    assert second.closed is False
    assert len(host.built) == 3


def test_resettable_exporter_forwards():
    calls: list = []
    inner = types.SimpleNamespace(
        export=lambda spans: calls.append(("export", spans)) or "exported",
        force_flush=lambda timeout_millis=30000: calls.append(("flush", timeout_millis)) or True,
        shutdown=lambda: calls.append(("shutdown",)),
        marker="inner",
    )
    proxy = inj._ResettableExporter(inner)
    assert proxy.exporter is inner
    assert proxy.marker == "inner"
    assert proxy.export(["s"]) == "exported"
    assert proxy.force_flush(timeout_millis=5) is True
    assert proxy.closed is False
    proxy.shutdown()
    assert proxy.closed is True
    assert calls == [("export", ["s"]), ("flush", 5), ("shutdown",)]
