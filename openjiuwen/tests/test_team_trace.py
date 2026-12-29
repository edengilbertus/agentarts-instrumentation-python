# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Team（集群）模式 trace 主干（spec-team-trace.md D1 / D3 / D7）。"""

from __future__ import annotations

import json

import pytest
from agentarts_instrumentation.config import Projection
from agentarts_instrumentation.openjiuwen.preset import (
    _error_aggregator,
    _input_aggregator,
    _parent_refs,
    _round_counter,
    _subtree,
    _token_aggregator,
)
from agentarts_instrumentation.projection import project_span
from opentelemetry.sdk.trace import InstrumentationScope
from opentelemetry.trace import Status, StatusCode

P = Projection(preset="agentarts")

MONITOR = InstrumentationScope("openjiuwen.agent_teams.observability.monitor")
CONTEXT = InstrumentationScope("openjiuwen.extensions.observability.context")
TEAM_ROOT = InstrumentationScope("openjiuwen.agent_teams.observability")
LLM_SCOPE = InstrumentationScope("openjiuwen.extensions.observability")
RAIL = InstrumentationScope("openjiuwen.harness.observability.rail")

_ROOT = 0xA000000000000001
_A = 0xA000000000000011
_A_STEP = 0xA000000000000012
_B = 0xA000000000000021
_B_STEP = 0xA000000000000022


@pytest.fixture(autouse=True)
def _reset_aggregators():
    for agg in (
        _input_aggregator,
        _token_aggregator,
            _error_aggregator,
        _parent_refs,
        _round_counter,
        _subtree,
    ):
        agg.clear()
    yield
    for agg in (
        _input_aggregator,
        _token_aggregator,
            _error_aggregator,
        _parent_refs,
        _round_counter,
        _subtree,
    ):
        agg.clear()


def _user(text: str) -> str:
    return json.dumps(
        [{"role": "user", "parts": [{"type": "text", "content": text}]}],
        ensure_ascii=False,
    )


def _llm(make_span, span_id, parent_id, *, text=None, usage=None, status=None, start_time=1):
    attrs = {"gen_ai.operation.name": "chat"}
    if text is not None:
        attrs["gen_ai.input.messages"] = _user(text)
    if usage is not None:
        attrs["gen_ai.usage.input_tokens"] = usage[0]
        attrs["gen_ai.usage.output_tokens"] = usage[1]
    return make_span(
        "chat model",
        attributes=attrs,
        span_id=span_id,
        parent_span_id=parent_id,
        status=status,
        start_time=start_time,
        instrumentation_scope=LLM_SCOPE,
    )


def _step(make_span, span_id, parent_id, agent="team-leader"):
    return make_span(
        f"agent.{agent}.react_iteration.1",
        attributes={"openjiuwen.trajectory.record.kind": "step"},
        span_id=span_id,
        parent_span_id=parent_id,
        instrumentation_scope=RAIL,
    )


def _cluster_agent(
    make_span, span_id, parent_id, *, agent="team-leader", name=None, extra=None, with_agent_name=True
):
    """集群 agent span：record.kind=agent + invoke_agent + agentteam.member.name。"""
    attrs = {
        "openjiuwen.trajectory.record.kind": "agent",
        "gen_ai.operation.name": "invoke_agent",
        "agentteam.member.name": agent,
    }
    if with_agent_name:
        attrs["gen_ai.agent.name"] = agent
    attrs.update(extra or {})
    return make_span(
        name or f"agent.{agent}.task_iteration.1",
        attributes=attrs,
        span_id=span_id,
        parent_span_id=parent_id,
        instrumentation_scope=RAIL,
    )


# ---- D1: span.input → gen_ai.input.messages，原样不拆信封 ----


def test_span_input_mapped_as_user_message(make_span):
    span = make_span(
        "team.t1",
        attributes={"openjiuwen.span.input": "你收到一条消息：\n{\"content\": \"写一首诗\"}"},
        instrumentation_scope=TEAM_ROOT,
    )
    out = project_span(span, P)
    assert out.attributes["gen_ai.input.messages"] == _user(
        "你收到一条消息：\n{\"content\": \"写一首诗\"}"
    )
    assert "openjiuwen.span.input" not in out.attributes


def test_span_input_does_not_override_host_input_messages(make_span):
    span = make_span(
        "team.t1",
        attributes={
            "openjiuwen.span.input": "from span.input",
            "gen_ai.input.messages": "written by the host",
        },
        instrumentation_scope=TEAM_ROOT,
    )
    out = project_span(span, P)
    assert out.attributes["gen_ai.input.messages"] == "written by the host"


def test_span_input_blank_not_mapped(make_span):
    span = make_span(
        "team.t1",
        attributes={"openjiuwen.span.input": "   "},
        instrumentation_scope=TEAM_ROOT,
    )
    out = project_span(span, P)
    assert "gen_ai.input.messages" not in out.attributes


def test_span_input_structured_list_passes_through(make_span):
    structured = _user("already structured")
    span = make_span(
        "team.t1",
        attributes={"openjiuwen.span.input": structured},
        instrumentation_scope=TEAM_ROOT,
    )
    out = project_span(span, P)
    assert out.attributes["gen_ai.input.messages"] == structured


def test_root_span_input_wins_over_llm_aggregation(make_span):
    project_span(_llm(make_span, 0xB1, _ROOT, text="from llm"), P)
    root = make_span(
        "agent.code.sess-1",
        attributes={"openjiuwen.trace.root": True, "openjiuwen.span.input": "from host"},
        span_id=_ROOT,
    )
    out = project_span(root, P)
    assert out.attributes["gen_ai.input.messages"] == _user("from host")


# ---- D3: 两个 scope + gw. / team- 前缀不上报 ----


@pytest.mark.parametrize(
    "name",
    [
        "task.t1",
        "task.t1.created",
        "task.t1.claimed",
        "member.team-leader.status_changed",
        "msg.a->b",
        "event.task.list.drained",
        "team.cleaned",
        "team.completed",
    ],
)
def test_monitor_scope_spans_filtered(make_span, name):
    span = make_span(name, instrumentation_scope=MONITOR)
    assert project_span(span, P) is None


def test_context_scope_spans_filtered(make_span):
    span = make_span("compaction.completed", instrumentation_scope=CONTEXT)
    assert project_span(span, P) is None


def test_team_root_scope_kept(make_span):
    span = make_span("team.t1", instrumentation_scope=TEAM_ROOT)
    out = project_span(span, P)
    assert out is not None
    assert out.attributes["gen_ai.span.kind"] == "WORKFLOW"


def test_llm_scope_kept(make_span):
    out = project_span(_llm(make_span, 0xB2, _ROOT, text="hi"), P)
    assert out is not None
    assert out.attributes["gen_ai.span.kind"] == "LLM"


@pytest.mark.parametrize("name", ["gw.session.message", "gw.agent.request", "team-internal"])
def test_gw_and_team_dash_prefixes_filtered(make_span, name):
    assert project_span(make_span(name), P) is None


def test_scope_filtered_spans_do_not_feed_error_aggregation(make_span):
    failed = make_span(
        "member.x.failed",
        instrumentation_scope=MONITOR,
        status=Status(StatusCode.ERROR, "boom"),
    )
    assert project_span(failed, P) is None
    root = make_span("agent.code.sess-1", attributes={"openjiuwen.trace.root": True}, span_id=_ROOT)
    out = project_span(root, P)
    assert out.status is None or out.status.status_code != StatusCode.ERROR


# ---- D7: 集群 agent span 改判 AGENT，显示名用 agent 名 ----


def test_cluster_task_iteration_becomes_agent_named_by_agent(make_span):
    project_span(_step(make_span, _A_STEP, _A), P)
    out = project_span(_cluster_agent(make_span, _A, _ROOT), P)
    assert out.attributes["gen_ai.span.kind"] == "AGENT"
    assert out.name == "team-leader"


def test_cluster_invoke_becomes_agent(make_span):
    out = project_span(
        _cluster_agent(make_span, _A, _ROOT, agent="distant-scene", name="agent.distant-scene.invoke"),
        P,
    )
    assert out.attributes["gen_ai.span.kind"] == "AGENT"
    assert out.name == "distant-scene"


def test_single_agent_task_iteration_unchanged(make_span):
    project_span(_step(make_span, _A_STEP, _A, agent="main_agent"), P)
    task = make_span(
        "agent.main_agent.task_iteration.1",
        attributes={
            "openjiuwen.trajectory.record.kind": "agent",
            "gen_ai.operation.name": "invoke_agent",
        },
        span_id=_A,
        parent_span_id=_ROOT,
        instrumentation_scope=RAIL,
    )
    out = project_span(task, P)
    assert out.attributes["gen_ai.span.kind"] == "WORKFLOW"
    assert out.name == "task 1"


def test_agent_tier_without_member_attribute_stays_workflow(make_span):
    span = make_span(
        "agent.x.invoke",
        attributes={
            "openjiuwen.trajectory.record.kind": "agent",
            "gen_ai.operation.name": "invoke_agent",
        },
        instrumentation_scope=RAIL,
    )
    out = project_span(span, P)
    assert out.attributes["gen_ai.span.kind"] == "WORKFLOW"


def test_cluster_agent_without_agent_name_falls_back_to_task_n(make_span):
    project_span(_step(make_span, _A_STEP, _A), P)
    span = _cluster_agent(make_span, _A, _ROOT, with_agent_name=False)
    out = project_span(span, P)
    assert out.attributes["gen_ai.span.kind"] == "AGENT"
    assert out.name == "task 1"


def test_cluster_agent_tokens_sum_own_subtree_only(make_span):
    project_span(_llm(make_span, 0xC1, _A_STEP, usage=(100, 20)), P)
    project_span(_step(make_span, _A_STEP, _A), P)
    out_a = project_span(_cluster_agent(make_span, _A, _ROOT), P)
    project_span(_llm(make_span, 0xC2, _B_STEP, usage=(7, 3)), P)
    project_span(_step(make_span, _B_STEP, _B), P)
    out_b = project_span(_cluster_agent(make_span, _B, _ROOT, agent="near-scene"), P)
    assert out_a.attributes["gen_ai.usage.input_tokens"] == 100
    assert out_a.attributes["gen_ai.usage.output_tokens"] == 20
    assert out_a.attributes["gen_ai.usage.total_tokens"] == 120
    assert out_b.attributes["gen_ai.usage.input_tokens"] == 7
    assert out_b.attributes["gen_ai.usage.output_tokens"] == 3


def test_cluster_agent_input_from_earliest_llm_in_subtree(make_span):
    # 先结束的是后开始的那个；按开始时间取最早的那个
    project_span(_llm(make_span, 0xC3, _A_STEP, text="later", start_time=50), P)
    project_span(_llm(make_span, 0xC4, _A_STEP, text="earlier", start_time=10), P)
    project_span(_step(make_span, _A_STEP, _A), P)
    span = _cluster_agent(make_span, _A, _ROOT, extra={"openjiuwen.span.input": "span.input"})
    out = project_span(span, P)
    assert out.attributes["gen_ai.input.messages"] == _user("earlier")


def test_cluster_agent_input_falls_back_to_span_input_without_llm(make_span):
    project_span(_step(make_span, _A_STEP, _A), P)
    span = _cluster_agent(make_span, _A, _ROOT, extra={"openjiuwen.span.input": "only span.input"})
    out = project_span(span, P)
    assert out.attributes["gen_ai.input.messages"] == _user("only span.input")


def test_cluster_agent_error_escalates_from_own_subtree(make_span):
    failed = make_span(
        "execute_tool shell",
        attributes={"gen_ai.tool.name": "shell"},
        span_id=0xC5,
        parent_span_id=_A_STEP,
        status=Status(StatusCode.ERROR, "exit code 1"),
        instrumentation_scope=RAIL,
    )
    project_span(failed, P)
    project_span(_step(make_span, _A_STEP, _A), P)
    project_span(_step(make_span, _B_STEP, _B), P)
    out_a = project_span(_cluster_agent(make_span, _A, _ROOT), P)
    out_b = project_span(_cluster_agent(make_span, _B, _ROOT, agent="near-scene"), P)
    assert out_a.status.status_code == StatusCode.ERROR
    assert out_a.status.description == "child span failed: execute_tool shell"
    assert out_b.status is None or out_b.status.status_code != StatusCode.ERROR


def test_cluster_agent_recovered_error_not_escalated(make_span):
    failed = make_span(
        "execute_tool shell",
        attributes={"gen_ai.tool.name": "shell"},
        span_id=0xC6,
        parent_span_id=_A_STEP,
        status=Status(StatusCode.ERROR, "exit code 1"),
        instrumentation_scope=RAIL,
    )
    project_span(failed, P)
    project_span(
        _llm(make_span, 0xC7, _A_STEP, status=Status(StatusCode.OK)),
        P,
    )
    project_span(_step(make_span, _A_STEP, _A), P)
    out = project_span(_cluster_agent(make_span, _A, _ROOT), P)
    assert out.status is None or out.status.status_code != StatusCode.ERROR
    assert out.attributes["gen_ai.error.recovered"] == "execute_tool shell"


def test_cluster_agent_does_not_consume_trace_level_aggregates(make_span):
    project_span(_llm(make_span, 0xC8, _A_STEP, text="turn input", usage=(100, 20)), P)
    project_span(_step(make_span, _A_STEP, _A), P)
    project_span(_cluster_agent(make_span, _A, _ROOT), P)
    root = make_span(
        "agent.code.sess-1",
        attributes={"openjiuwen.trace.root": True, "openjiuwen.trajectory.record.kind": "turn"},
        span_id=_ROOT,
    )
    out = project_span(root, P)
    assert out.attributes["gen_ai.usage.input_tokens"] == 100
    assert out.attributes["gen_ai.usage.output_tokens"] == 20
    assert out.attributes["gen_ai.input.messages"] == _user("turn input")
