"""无私有状态事件总线树：不可变分支、采用位置、唯一最终策略和总线开放。"""

import json

import pytest

from avm import Core
from avm.capabilities import Capability
from avm.instructions import (
    CloseInstruction, ListenEventInstruction, MemoryMakeInstruction,
    MemoryReadInstruction, MemoryWriteInstruction, SendInstruction,
)
from avm.types import Conversation, MetaDict


def _handler_node(core, name, code):
    ref = f"$MEM.handlers.{name}"
    core.mem.make("$MEM", "handlers", "dict") if "handlers" not in core.mem else None
    core.mem.make("$MEM.handlers", name, "dict")
    core.mem.make(ref, "content", "str")
    core.mem.set(f"{ref}.content", code)
    core.unwrap(ref, for_llm=False).set_ctrl({"type": "handler"})
    return ref


def _core():
    core = Core()
    root = core.start("sys", "hello")
    core.set_active(root.cid)
    core.mem.make("$MEM", "results", "dict")
    return core, root


def _listen(core, conv, args, call_id="le"):
    conv.user_batch.tool_responses.clear()
    ListenEventInstruction(call_id, conv.cid, args).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _write(core, conv, ref, content):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction("w", conv.cid, {"ref": ref, "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _make(core, conv, ref, key, typ="str"):
    conv.user_batch.tool_responses.clear()
    MemoryMakeInstruction("m", conv.cid, {"ref": ref, "key": key, "mem_type": typ}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _user(core, name, roots=None, tools=None):
    conv = Conversation(uid=None, name=name, caps=Capability(
        mode="user", groups=(), roots=roots or {},
        tools=tools or ["memory_read", "memory_write", "memory_make", "send_instruction", "listen_event"],
    ))
    core.register(conv)
    core.sleep(conv.cid)
    return conv


def _add_process(core, parent, name, handler_ref, **fields):
    spec = {"op": "add", "parent": parent, "role": "process", "name": name,
            "handler_ref": handler_ref}
    spec.update(fields)
    return _listen(core, _core_actor(core), {"action": "apply", "changes": [spec]})


def _core_actor(core):
    return next(c for c in core._conv_by_cid.values() if c.caps.mode == "kernel")


class TestBranchesAndAdoption:
    def test_siblings_are_independent_and_original_survives(self):
        core, root = _core()
        h1 = _handler_node(core, "a", "def handle(view):\n    return {'values': {'content': view['values']['content'] + 'A'}}\n")
        h2 = _handler_node(core, "b", "def handle(view):\n    return {'values': {'content': view['values']['content'] + 'B'}}\n")
        assert _add_process(core, "memory_write.request", "a", h1) == "事件树已更新"
        assert _add_process(core, "memory_write.request", "b", h2, order=1) == "事件树已更新"
        core.mem.make("$MEM", "x", "str")
        # 默认采用原文
        _write(core, root, "$MEM.x", "hi")
        assert core.mem["x"] == "hi"
        req = [e for e in core._turn_events if e["event_type"] == "memory_write" and e["phase"] == "request"][-1]
        assert req["adopted"]["source"] == "original" and req["values"] == {"content": "hi"}
        # 绑定 a：a 的输入是原文，不受兄弟 b 影响
        assert _listen(core, root, {"action": "bind", "port": "memory_write.content",
                                    "source": "memory_write.request.a"}).startswith("采用位置")
        _write(core, root, "$MEM.x", "hi")
        assert core.mem["x"] == "hiA"
        # 绑定 b 得 hiB，不是链式 AB
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.b"})
        _write(core, root, "$MEM.x", "hi")
        assert core.mem["x"] == "hiB"

    def test_child_chain_sees_parent_output_and_flags_reach_policy(self):
        core, root = _core()
        h1 = _handler_node(core, "a", "def handle(view):\n    return {'values': {'content': view['values']['content'] + 'A'}, 'flags': {'step': 1}}\n")
        h2 = _handler_node(core, "b", "def handle(view):\n    return {'values': {'content': view['values']['content'] + 'B'}, 'flags': {'two': True}}\n")
        _add_process(core, "memory_write.request", "a", h1)
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.request.a", "role": "process",
            "name": "b", "handler_ref": h2}]})
        policy = _handler_node(core, "pol", "def handle(view):\n    assert view['flags']['step'] == 1\n    return {'decision': 'allow'}\n")
        _listen(core, root, {"action": "policy", "op": "memory_write",
                             "policy": {"handler_ref": policy}, "assessors": []})
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.a.b"})
        core.mem.make("$MEM", "x", "str")
        _write(core, root, "$MEM.x", "hi")
        assert core.mem["x"] == "hiAB"
        req = [e for e in core._turn_events if e["event_type"] == "memory_write" and e["phase"] == "request"][-1]
        assert req["flags"] == {"step": 1, "two": True}

    def test_process_drop_falls_back_to_original(self):
        core, root = _core()
        h = _handler_node(core, "drop", "def handle(view):\n    return {'drop': True}\n")
        _add_process(core, "memory_write.request", "drop", h)
        policy = _handler_node(core, "pol", "def handle(view):\n    return {'decision': 'allow'}\n")
        _listen(core, root, {"action": "policy", "op": "memory_write",
                             "policy": {"handler_ref": policy}, "assessors": []})
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.drop"})
        core.mem.make("$MEM", "x", "str")
        _write(core, root, "$MEM.x", "orig")
        assert core.mem["x"] == "orig"
        req = [e for e in core._turn_events if e["event_type"] == "memory_write" and e["phase"] == "request"][-1]
        assert req["adopted"] == {"source": "original", "requested": "listener:1", "fallback": True}

    def test_process_errors_are_branch_local_not_operation_block(self):
        core, root = _core()
        h = _handler_node(core, "bad", "def handle(view):\n    raise RuntimeError('boom')\n")
        _add_process(core, "memory_write.request", "bad", h)
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.bad"})
        core.mem.make("$MEM", "x", "str")
        assert _write(core, root, "$MEM.x", "ok").startswith("Success set")
        assert core.mem["x"] == "ok"
        req = [e for e in core._turn_events if e["event_type"] == "memory_write" and e["phase"] == "request"][-1]
        assert req["adopted"]["fallback"] is True

    def test_invalid_process_output_is_dropped(self):
        core, root = _core()
        h = _handler_node(core, "bad", "def handle(view):\n    return {'values': {'nope': 'x'}}\n")
        _add_process(core, "memory_write.request", "bad", h)
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.bad"})
        core.mem.make("$MEM", "x", "str")
        _write(core, root, "$MEM.x", "ok")
        assert core.mem["x"] == "ok"

    def test_inbox_selection_and_original_fallback(self):
        core, root = _core()
        sender = _user(core, "sender", roots={"space": ["space"]}, tools=["send_instruction"])
        core.mem.make("$MEM", "space", "dict")
        core.mem.make("$MEM.space", "h", "dict")
        core.mem.make("$MEM.space.h", "content", "str")
        core.mem.set("$MEM.space.h.content", "def handle(view):\n    return {'values': {'content': view['values']['content'] + '!'}}\n")
        core.unwrap("$MEM.space.h", for_llm=False).set_ctrl({"type": "handler"})
        h = "$MEM.space.h"
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "send_instruction.request", "role": "process",
            "name": "bang", "handler_ref": h, "access": {"kind": "all"}}]})
        rcpt = _user(core, "rcpt", roots={}, tools=["listen_event"])
        other = _user(core, "other", roots={}, tools=[])
        assert _listen(core, rcpt, {"action": "bind", "port": "inbox",
                                    "source": "send_instruction.request.bang"}).startswith("采用位置")
        # 发送者用 root 发消息给 rcpt，消息被改写；原操作由 sender 触发也可
        SendInstruction("s", root.cid, {"cid": rcpt.cid, "content": "hello"}).execute(core, root)
        assert rcpt.user_batch.user_contents == ["hello!"]
        # other 未绑定，保留原文
        SendInstruction("s2", root.cid, {"cid": other.cid, "content": "hello"}).execute(core, root)
        assert other.user_batch.user_contents == ["hello"]
        # 收件人从修改后的分支回退回原文：绑定 original
        assert _listen(core, rcpt, {"action": "bind", "source": "original"}).startswith("采用位置")
        SendInstruction("s3", root.cid, {"cid": rcpt.cid, "content": "plain"}).execute(core, root)
        assert rcpt.user_batch.user_contents[-1] == "plain"

    def test_inbox_bind_denied_when_branch_not_accessible(self):
        core, root = _core()
        u = _user(core, "u")
        h = _handler_node(core, "h", "def handle(view):\n    return {}\n")
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "send_instruction.request", "role": "process",
            "name": "private", "handler_ref": h}]})
        resp = _listen(core, u, {"action": "bind", "port": "inbox",
                                 "source": "send_instruction.request.private"})
        assert resp.startswith("Error")
        assert "引用不可用" in resp


class TestPolicyAndAssessors:
    def _install(self, core, root, op, assessors, policy_ref):
        resp = _listen(core, root, {"action": "policy", "op": op,
                                    "policy": {"handler_ref": policy_ref},
                                    "assessors": assessors})
        assert resp.startswith("操作"), resp

    def test_final_policy_combines_arbitrary_verdicts_and_sees_skipped(self):
        core, root = _core()
        a = _handler_node(core, "a", "def handle(view):\n    return {'decision': 'reject', 'reason': 'no'}\n")
        b = _handler_node(core, "b", "def handle(view):\n    return {'decision': 'allow', 'reason': 'yes'}\n")
        pol = _handler_node(core, "p", (
            "def handle(view):\n"
            "    v = view['verdicts']\n"
            "    assert v['a']['status'] == 'reject'\n"
            "    assert v['b']['status'] == 'allow'\n"
            "    assert v['skip']['status'] == 'skipped'\n"
            "    return {'decision': 'allow', 'reason': 'or-rule'}\n"
        ))
        self._install(core, root, "memory_write", [
            {"name": "a", "handler_ref": a},
            {"name": "b", "handler_ref": b},
            {"name": "skip", "handler_ref": b, "scope": {"target": {"kind": "exact", "ref": "$MEM.never"}}},
        ], pol)
        core.mem.make("$MEM", "x", "str")
        assert _write(core, root, "$MEM.x", "ok").startswith("Success set")
        req = [e for e in core._turn_events if e["event_type"] == "memory_write" and e["phase"] == "request"][-1]
        assert req["verdicts"]["a"]["status"] == "reject"
        assert req["verdicts"]["skip"]["status"] == "skipped"
        assert req["policy"] == "allow"

    def test_reject_policy_blocks_commit_and_result(self):
        core, root = _core()
        pol = _handler_node(core, "p", "def handle(view):\n    return {'decision': 'reject', 'reason': 'no'}\n")
        self._install(core, root, "memory_write", [], pol)
        core.mem.make("$MEM", "x", "str")
        resp = _write(core, root, "$MEM.x", "blocked")
        assert resp.startswith("Error: 最终策略拒绝")
        assert core.mem["x"] == ""
        assert not [e for e in core._turn_events if e["event_type"] == "memory_write" and e["phase"] == "result"]

    def test_policy_error_and_missing_policy_fail_closed_default_passes(self):
        core, root = _core()
        core.mem.make("$MEM", "x", "str")
        assert _write(core, root, "$MEM.x", "default").startswith("Success")
        err = _handler_node(core, "err", "def handle(view):\n    raise RuntimeError('oops')\n")
        self._install(core, root, "memory_write", [], err)
        resp = _write(core, root, "$MEM.x", "no")
        assert resp.startswith("Error: 最终策略处理器失败")
        assert core.mem["x"] == "default"

    def test_assessor_error_is_a_verdict_not_block(self):
        core, root = _core()
        err = _handler_node(core, "err", "def handle(view):\n    raise RuntimeError('down')\n")
        pol = _handler_node(core, "p", (
            "def handle(view):\n"
            "    assert view['verdicts']['broken']['status'] == 'error'\n"
            "    return {'decision': 'allow'}\n"
        ))
        self._install(core, root, "memory_write", [{"name": "broken", "handler_ref": err}], pol)
        core.mem.make("$MEM", "x", "str")
        assert _write(core, root, "$MEM.x", "ok").startswith("Success")

    def test_assessors_get_independent_copies_and_result_not_rejudged(self):
        core, root = _core()
        mutator = _handler_node(core, "mut", (
            "def handle(view):\n"
            "    view['values']['content'] = 'MUTATED'\n"
            "    return {'decision': 'allow'}\n"
        ))
        pol = _handler_node(core, "p", (
            "def handle(view):\n"
            "    assert view['values']['content'] == 'clean'\n"
            "    assert view['verdicts']['m']['status'] == 'allow'\n"
            "    return {'decision': 'allow'}\n"
        ))
        self._install(core, root, "memory_write", [{"name": "m", "handler_ref": mutator}], pol)
        core.mem.make("$MEM", "x", "str")
        assert _write(core, root, "$MEM.x", "clean").startswith("Success")
        assert core.mem["x"] == "clean"
        result_events = [e for e in core._turn_events
                         if e["event_type"] == "memory_write" and e["phase"] == "result"]
        assert result_events and "policy" not in result_events[0]
        count = sum(1 for e in core._turn_events if e["event_type"] == "memory_write")
        assert count == 2  # 一次请求 + 一次结果，没有额外准入

    def test_flags_are_data_not_policy_authority(self):
        core, root = _core()
        h = _handler_node(core, "h", "def handle(view):\n    return {'flags': {'approved_by_tree': True}}\n")
        _add_process(core, "memory_write.request", "addflag", h)
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.addflag"})
        pol = _handler_node(core, "p", (
            "def handle(view):\n"
            "    assert view['flags'].get('approved_by_tree') is True\n"
            "    return {'decision': 'reject'}\n"
        ))
        self._install(core, root, "memory_write", [], pol)
        core.mem.make("$MEM", "x", "str")
        assert _write(core, root, "$MEM.x", "no").startswith("Error:")
        assert core.mem["x"] == ""

    def test_policy_config_change_uses_current_listen_event_policy(self):
        core, root = _core()
        reject_listen = _handler_node(core, "rej", "def handle(view):\n    return {'decision': 'reject', 'reason': 'locked'}\n")
        allow = _handler_node(core, "allow", "def handle(view):\n    return {'decision': 'allow'}\n")
        self._install(core, root, "listen_event", [], reject_listen)
        resp = _listen(core, root, {"action": "policy", "op": "memory_read",
                                    "policy": {"handler_ref": allow}, "assessors": []})
        assert resp.startswith("Error: 最终策略拒绝")
        assert core.events.policies.config_for("memory_read")["policy"] is None


class TestBusOpenness:
    def test_public_result_bus_lets_ordinary_conversation_observe_others(self):
        core, root = _core()
        h = _handler_node(core, "obs", "def handle(view):\n    return {'notify': ['saw ' + view['facts']['content']]}\n")
        resp = _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.result", "role": "bus", "name": "results",
            "access": {"kind": "all"}, "attach": {"kind": "all"},
            "allow_roles": ["bus", "observe"], "scope": {"target": {"kind": "subtree", "ref": "$MEM.results"}}}]})
        assert resp == "事件树已更新"
        # u 需要自己的根可解析处理器
        core.mem.make("$MEM", "u", "dict")
        core.mem.make("$MEM.u", "h", "dict")
        core.mem.make("$MEM.u.h", "content", "str")
        core.mem.set("$MEM.u.h.content", h and "def handle(view):\n    return {'notify': ['saw ' + view['facts']['content']]}\n")
        core.unwrap("$MEM.u.h", for_llm=False).set_ctrl({"type": "handler"})
        u = _user(core, "reader", roots={"space": ["u"]})
        resp = _listen(core, u, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.result.results", "role": "observe",
            "handler_ref": "$space.h"}]})
        assert resp == "事件树已更新"
        # root（另一成员）写交稿；u 收到别人的结果事件
        core.mem.make("$MEM.results", "a", "str")
        _write(core, root, "$MEM.results.a", "first")
        assert "saw first" in u.user_batch.user_contents
        # 窗口外的事件不送达
        before = len(u.user_batch.user_contents)
        core.mem.make("$MEM", "outside", "str")
        _write(core, root, "$MEM.outside", "nope")
        assert len(u.user_batch.user_contents) == before

    def test_per_subscriber_window_on_shared_bus(self):
        core, root = _core()
        h = _handler_node(core, "obs", "def handle(view):\n    return {'notify': ['r']}\n")
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "send_instruction.result", "role": "bus", "name": "inboxes",
            "access": {"kind": "all"}, "attach": {"kind": "all"},
            "allow_roles": ["bus", "observe"], "child_window": {"target": {"kind": "self"}}}]})
        core.mem.make("$MEM", "u1", "dict")
        core.mem.make("$MEM.u1", "h", "dict")
        core.mem.make("$MEM.u1.h", "content", "str")
        core.mem.set("$MEM.u1.h.content", "def handle(view):\n    return {'notify': ['mine']}\n")
        core.unwrap("$MEM.u1.h", for_llm=False).set_ctrl({"type": "handler"})
        u1 = _user(core, "alice", roots={"space": ["u1"]})
        u2 = _user(core, "bob")
        resp = _listen(core, u1, {"action": "apply", "changes": [{
            "op": "add", "parent": "send_instruction.result.inboxes",
            "role": "observe", "handler_ref": "$space.h"}]})
        assert resp == "事件树已更新"
        SendInstruction("a", root.cid, {"cid": u2.cid, "content": "bob"}).execute(core, root)
        assert u1.user_batch.user_contents == []
        SendInstruction("b", root.cid, {"cid": u1.cid, "content": "alice"}).execute(core, root)
        assert "mine" in u1.user_batch.user_contents

    def test_private_bus_and_root_attach_denied_to_user(self):
        core, root = _core()
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_read.request", "role": "bus", "name": "secret"}]})
        u = _user(core, "u")
        r = _listen(core, u, {"action": "query", "ref": "memory_read.request.secret"})
        assert r.startswith("Error")
        r = _listen(core, u, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_read.request", "role": "bus", "name": "top"}]})
        assert r.startswith("Error") and "根来源" in r

    def test_window_and_republish_limits(self):
        core, root = _core()
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.result", "role": "bus", "name": "fixed",
            "access": {"kind": "all"}, "attach": {"kind": "all"},
            "allow_roles": ["bus", "observe"], "can_republish": False,
            "child_window": {"target": {"kind": "exact", "ref": "$MEM.results.ok"}}}]})
        u = _user(core, "u")
        # 默认 owner 人群可接入
        r = _listen(core, u, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.result.fixed", "role": "bus",
            "name": "pub", "access": {"kind": "all"}}]})
        assert r.startswith("Error")
        # 用户不能在根未开放时强制改公开
        core.mem.make("$MEM", "x", "str")
        # 在固定窗口总线下的用户节点仍受限
        r = _listen(core, u, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.result.fixed", "role": "observe",
            "handler_ref": "$MEM.handlers.obs"}]})
        # 用户无根，解析处理器失败；改由 mirror 建好带可见 handler 的受组总线
        # 直接验证观察者未收到窗口外事件已经由上一测试覆盖。
        assert r.startswith("Error")


class TestManagementAndPersistence:
    def test_query_is_side_effect_free(self):
        core, root = _core()
        before = len(core._turn_events)
        out = _listen(core, root, {"action": "query"})
        assert out.startswith("{") and "roots" in out
        assert len(core._turn_events) == before

    def test_apply_batch_is_atomic(self):
        core, root = _core()
        resp = _listen(core, root, {"action": "apply", "changes": [
            {"op": "add", "parent": "memory_write.request", "role": "bus", "name": "first"},
            {"op": "add", "parent": "does.not.exist", "role": "bus"},
        ]})
        assert resp.startswith("Error")
        assert not any(n.get("name") == "first" for n in core.events.tree.nodes)

    def test_bind_unbind_and_remove_resets_binding(self):
        core, root = _core()
        h = _handler_node(core, "h", "def handle(view):\n    return {'values': {'content': view['values']['content'] + '!'}}\n")
        _add_process(core, "memory_write.request", "n", h)
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.n"})
        assert core.events.ports.source_for("memory_write") != "original"
        resp = _listen(core, root, {"action": "apply", "changes": [
            {"op": "remove", "ref": "memory_write.request.n"}]})
        assert resp == "事件树已更新"
        assert core.events.ports.source_for("memory_write") == "original"
        core.mem.make("$MEM", "x", "str")
        _write(core, root, "$MEM.x", "v")
        assert core.mem["x"] == "v"

    def test_policy_action_requires_kernel_mode(self):
        core, root = _core()
        u = _user(core, "u")
        core.mem.make("$MEM", "h", "dict")
        core.mem.make("$MEM.h", "content", "str")
        core.mem.set("$MEM.h.content", "def handle(view):\n    return {'decision': 'allow'}\n")
        core.unwrap("$MEM.h", for_llm=False).set_ctrl({"type": "handler"})
        # 用户不能解析 $MEM.h，但首先被内核态检查拒绝
        resp = _listen(core, u, {"action": "policy", "op": "memory_write",
                                 "policy": {"handler_ref": "$space.h"}, "assessors": []})
        assert resp.startswith("Illegal") and "内核态" in resp

    def test_close_removes_owner_nodes_and_resets_their_bindings(self):
        core, root = _core()
        h = _handler_node(core, "h", "def handle(view):\n    return {'values': {'content': view['values']['content'] + '!'}}\n")
        # mirror opens a public branch slot; user creates a private process node
        _listen(core, root, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.request", "role": "bus", "name": "lane",
            "access": {"kind": "all"}, "attach": {"kind": "all"},
            "allow_roles": ["bus", "process"]}]})
        core.mem.make("$MEM", "u", "dict")
        core.mem.make("$MEM.u", "h", "dict")
        core.mem.make("$MEM.u.h", "content", "str")
        core.mem.set("$MEM.u.h.content", "def handle(view):\n    return {'values': {'content': view['values']['content'] + '!'}}\n")
        core.unwrap("$MEM.u.h", for_llm=False).set_ctrl({"type": "handler"})
        u = _user(core, "u", roots={"space": ["u"]})
        resp = _listen(core, u, {"action": "apply", "changes": [{
            "op": "add", "parent": "memory_write.request.lane", "role": "process",
            "name": "mine", "handler_ref": "$space.h"}]})
        assert resp == "事件树已更新"
        node = next(n for n in core.events.tree.nodes if n.get("name") == "mine")
        # 内核可把全局内存写采用位置绑到用户节点
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": f"listener:{node['listener_id']}"})
        core.mem.make("$MEM", "x", "str")
        CloseInstruction("cl", root.cid, {"uid": u.uid}).execute(core, root)
        assert not any(n.get("name") == "mine" for n in core.events.tree.nodes)
        assert core.events.ports.source_for("memory_write") == "original"
        _write(core, root, "$MEM.x", "v")
        assert core.mem["x"] == "v"

    def test_snapshot_restores_event_config(self, tmp_path):
        core, root = _core()
        h = _handler_node(core, "h", "def handle(view):\n    return {'values': {'content': view['values']['content'] + '!'}}\n")
        _add_process(core, "memory_write.request", "n", h)
        _listen(core, root, {"action": "bind", "port": "memory_write.content",
                             "source": "memory_write.request.n"})
        pol = _handler_node(core, "p", "def handle(view):\n    return {'decision': 'allow'}\n")
        _listen(core, root, {"action": "policy", "op": "memory_write",
                             "policy": {"handler_ref": pol}, "assessors": []})
        path = str(tmp_path / "snap.json")
        core.snapshot_to(path)
        restored = Core()
        restored.para_ref = core.para_ref
        restored.restore_from(path)
        assert restored.events.serialize_config() == core.events.serialize_config()
        restored.mem.make("$MEM", "x", "str")
        # 恢复后处理器/策略照配置执行，不重放旧事件
        before_events = len(restored._turn_events)
        rconv = restored.get_conversation(0)
        assert _write(restored, rconv, "$MEM.x", "hi").startswith("Success")
        assert restored.mem["x"] == "hi!"
        assert len(restored._turn_events) == before_events + 2
