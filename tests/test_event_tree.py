"""不可变事件分支、唯一最终处理器、行为日志与默认事件范围测试。"""

import json

from avm.capabilities import Capability
from avm.core import Core
from avm.instructions import (
    ListenEventInstruction, MemoryMakeInstruction, MemoryWriteInstruction,
    SendInstruction,
)
from avm.types import AssistantMessage, Conversation, MetaDict


def _core():
    core = Core()
    root = core.start("sys", "hello")
    core.set_active(root.uid)
    core.mem.make("$MEM", "handlers", "dict")
    return core, root


def _h(core, name, code):
    ref = f"$MEM.handlers.{name}"
    if "handlers" not in core.mem:
        core.mem.make("$MEM", "handlers", "dict")
    core.mem.make("$MEM.handlers", name, "dict")
    core.mem.make(ref, "content", "str")
    core.mem.set(f"{ref}.content", code)
    core.unwrap(ref, for_llm=False).set_ctrl({"type": "handler"})
    return ref


def _listen(core, conv, args, call_id="le"):
    conv.user_batch.tool_responses.clear()
    ListenEventInstruction(call_id, conv.uid, args).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _query(core, conv, **args):
    content = _listen(core, conv, {"action": "query", **args})
    if content.startswith(("Error:", "Illegal:")):
        raise AssertionError(content)
    return json.loads(content)


def _child_ref(core, conv, parent, name):
    data = _query(core, conv, ref=parent)
    for child in data.get("children") or []:
        if child.get("name") == name:
            return child["ref"]
    raise AssertionError((parent, name, data))


def _add(core, conv, parent, name, role, handler_ref, **extra):
    spec = {"op": "add", "parent": parent, "role": role, "name": name,
            "handler_ref": handler_ref}
    spec.update(extra)
    content = _listen(core, conv, {"action": "apply", "changes": [spec]})
    assert content == "事件树已更新", content
    return _child_ref(core, conv, parent, name)


def _set_final(core, conv, **args):
    content = _listen(core, conv, {"action": "final", **args})
    assert content in ("最终处理器已更新", "最终处理器原本为 original", "最终处理器已清除"), content
    return content


def _write(core, conv, content):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction("w", conv.uid, {"ref": "$MEM.out", "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _user(core, name="u", roots=None, event_scopes=None, tools=None):
    conv = Conversation(
        messages=[AssistantMessage(content="ready")],
        name=name,
        caps=Capability(
            mode="user",
            roots=roots if roots is not None else {},
            tools=tools or ["memory_read", "memory_write", "send_instruction", "listen_event"],
            event_scopes=event_scopes,
        ),
    )
    core.register(conv)
    core.sleep(conv.uid)
    return conv


def test_branch_independence_and_final_source():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "a", "def handle(view):\n    return {'values': {'content': 'A'}}\n")
    _h(core, "b", "def handle(view):\n    return {'flags': {'seen': True}}\n")
    pa = _add(core, root, "memory_write.request", "a", "process",
              "$MEM.handlers.a")
    pb = _add(core, root, "memory_write.request", "b", "process",
              "$MEM.handlers.b")
    final_ref = "$MEM.handlers.final"
    _h(core, "final", "def handle(view):\n    return {'source': view['params']['source']}\n")
    _set_final(core, root, op="memory_write", handler_ref=final_ref,
               params={"source": pa})
    assert _write(core, root, "original") == "Success set: $MEM.out"
    assert core.mem["out"] == "A", "选中的分支候选必须生效"
    # 另一分支的 flags 不进入兄弟分支，但最终视图的 branches 能列出两个候选
    data = _query(core, root, ref=pa)
    assert data["node"]["ref"] == pa and data["node"]["name"] == "a"
    q = _query(core, root, ref="memory_write.request")
    assert {c["name"] for c in q["children"]} == {"a", "b"}
    assert pb != pa


def test_default_final_original_and_explicit_allow():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "a", "def handle(view):\n    return {'values': {'content': 'changed'}}\n")
    _add(core, root, "memory_write.request", "a", "process", "$MEM.handlers.a")
    assert _write(core, root, "original") == "Success set: $MEM.out"
    assert core.mem["out"] == "original"
    _h(core, "allow", "def handle(view):\n    return {'decision': 'allow', 'source': 'original'}\n")
    _set_final(core, root, op="memory_write", handler_ref="$MEM.handlers.allow")
    assert _write(core, root, "again") == "Success set: $MEM.out"
    assert core.mem["out"] == "again"


def test_final_reject_blocks_request_with_reason():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "final", "def handle(view):\n    return {'decision': 'reject', 'reason': 'no way'}\n")
    _set_final(core, root, op="memory_write", handler_ref="$MEM.handlers.final")
    content = _write(core, root, "new")
    assert content.startswith("Error: 最终处理器拒绝") and "no way" in content
    assert core.mem["out"] == "old"


def test_final_error_falls_back_original_and_is_logged():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "bad", "def handle(view):\n    raise RuntimeError('boom')\n")
    _set_final(core, root, op="memory_write", handler_ref="$MEM.handlers.bad")
    assert _write(core, root, "fallback") == "Success set: $MEM.out"
    assert core.mem["out"] == "fallback"

    q = _query(core, root)
    fref = q["finalizers"][0]["ref"]
    data = _query(core, root, ref=fref, log=5)
    entry = data["log"][-1]
    assert entry["outcome"] == "fallback"
    assert entry["fallback"] is True and "boom" in entry["error"]
    assert entry["role"] == "final"
    assert entry["processor"] == fref
    assert entry["source"] == "original"


def test_process_error_is_branch_local():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "bad", "def handle(view):\n    raise RuntimeError('bad branch')\n")
    _h(core, "good", "def handle(view):\n    return {'values': {'content': 'good'}}\n")
    bad = _add(core, root, "memory_write.request", "bad", "process", "$MEM.handlers.bad")
    good = _add(core, root, "memory_write.request", "good", "process", "$MEM.handlers.good")
    _h(core, "final", "def handle(view):\n    return {'source': view['params']['source']}\n")
    _set_final(core, root, op="memory_write", handler_ref="$MEM.handlers.final",
               params={"source": good})
    assert _write(core, root, "original") == "Success set: $MEM.out"
    assert core.mem["out"] == "good"
    data = _query(core, root, ref=bad, log=5)
    assert data["log"][-1]["outcome"] == "error"
    assert data["log"][-1]["fallback"] is True


def test_process_drop_removes_only_candidate():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "drop", "def handle(view):\n    return {'drop': True}\n")
    drop = _add(core, root, "memory_write.request", "drop", "process", "$MEM.handlers.drop")
    _h(core, "final", "def handle(view):\n    return {'source': view['params']['source']}\n")
    _set_final(core, root, op="memory_write", handler_ref="$MEM.handlers.final",
               params={"source": drop})
    # drop 不是候选；引用失败的 source 让最终处理器报错并回退 original
    assert _write(core, root, "original") == "Success set: $MEM.out"
    assert core.mem["out"] == "original"
    data = _query(core, root, ref=drop, log=5)
    assert data["log"][-1]["outcome"] == "drop"


def test_observe_notify_and_result_finalizer_source_and_reject():
    core, root = _core()
    core.mem["out"] = "old"
    _h(core, "obs", "def handle(view):\n    return {'notify': ['hello note']}\n")
    obs = _add(core, root, "memory_write.result", "obs", "observe", "$MEM.handlers.obs")
    # 默认 original 交付全部通知
    root.user_batch.user_contents.clear()
    _write(core, root, "one")
    assert list(root.user_batch.user_contents) == ["hello note"]

    _h(core, "final", "def handle(view):\n    return {'source': view['params']['source']}\n")
    _set_final(core, root, op="memory_write", phase="result",
               handler_ref="$MEM.handlers.final", params={"source": obs})
    root.user_batch.user_contents.clear()
    _write(core, root, "two")
    assert list(root.user_batch.user_contents) == ["hello note"]

    _h(core, "reject", "def handle(view):\n    return {'decision': 'reject', 'reason': 'quiet'}\n")
    _set_final(core, root, op="memory_write", phase="result",
               handler_ref="$MEM.handlers.reject")
    root.user_batch.user_contents.clear()
    _write(core, root, "three")
    assert list(root.user_batch.user_contents) == []
    # 结果已提交，拒绝不能撤回原操作
    assert core.mem["out"] == "three"


def test_send_finalizer_is_per_target_and_target_can_set_its_own():
    core, root = _core()
    a = _user(core, "a", roots={"h": ("handlers",)})
    b = _user(core, "b")
    _h(core, "reject", "def handle(view):\n    return {'decision': 'reject', 'reason': 'closed inbox'}\n")
    # 收件人 a 能配置自己的 send_instruction.request 槽位
    _set_final(core, a, op="send_instruction", handler_ref="$h.reject")
    q = _query(core, a)
    assert q["finalizers"][0]["target"] == a.path
    # 普通对话不能配置别人的槽位或结果槽位
    assert _listen(core, a, {"action": "final", "op": "send_instruction",
                             "target": b.path, "handler_ref": "$h.reject"}).startswith("Error:")
    # 普通对话对其它操作没有最终处理器管理权
    assert _listen(core, a, {"action": "final", "op": "memory_write",
                             "handler_ref": "$h.reject"}).startswith("Error:")
    root.user_batch.tool_responses.clear()
    SendInstruction("s", root.uid, {"target": [a.path, b.path], "content": "hi"}).execute(core, root)
    response = root.user_batch.tool_responses[-1].content
    assert b.path in response and "已投递到" in response
    assert list(b.user_batch.user_contents) == ["hi"]
    assert list(a.user_batch.user_contents) == []
    # 只影响 a，不影响另一个收件人
    assert a.path not in {n["target"] for n in _query(core, b)["finalizers"]}


def test_query_no_ref_is_bounded_and_refs_directly_reusable():
    core, root = _core()
    _h(core, "h", "def handle(view):\n    return {}\n")
    parent = _add(core, root, "memory_write.request", "p", "process", "$MEM.handlers.h")
    child = _add(core, root, parent, "c", "process", "$MEM.handlers.h")
    data = _query(core, root)
    assert "roots" in data and "finalizers" in data
    assert "nodes" not in data and "children" not in data
    # 引用查询只展开直接子节点
    root_view = _query(core, root, ref="memory_write.request")
    names = {c["name"] for c in root_view["children"]}
    assert names == {"p"}
    assert all("children" not in c for c in root_view["children"])
    p_view = _query(core, root, ref=parent)
    assert [c["ref"] for c in p_view["children"]] == [child]
    # 日志查询可直接用引用
    assert _query(core, root, ref=parent, log=5)["log"] == []


def test_user_event_scopes_empty_and_narrowed():
    core, root = _core()
    empty = _user(core, "empty", event_scopes=set())
    q = _query(core, empty)
    assert q == {"roots": [], "finalizers": []}
    content = _listen(core, empty, {
        "action": "apply",
        "changes": [{"op": "add", "parent": "memory_write.request",
                     "role": "process", "handler_ref": "$X"}],
    })
    assert content.startswith(("Error:", "Illegal:")), content

    own = _user(core, "own", event_scopes={"own_requests"})
    q = _query(core, own)
    assert "memory_write.request" in {r["ref"] for r in q["roots"]}
    assert "send_instruction.result" not in {r["ref"] for r in q["roots"]}
    assert q["finalizers"] == []

    inbound = _user(core, "inbound", event_scopes={"inbound_send"})
    q = _query(core, inbound)
    assert {r["ref"] for r in q["roots"]} == {"send_instruction.request"}


def test_user_node_log_is_owner_only():
    core, root = _core()
    owner = _user(core, "owner", roots={"h": ("handlers",)},
                  event_scopes={"own_requests"})
    other = _user(core, "other", roots={"h": ("handlers",)})
    _h(core, "h", "def handle(view):\n    return {}\n")
    node = _add(core, owner, "memory_write.request", "mine", "process", "$h.h")
    # 节点所有者与内核可读日志，其他用户不可读
    assert _query(core, owner, ref=node, log=5)["log"] == []
    assert _query(core, root, ref=node, log=5)["log"] == []
    denied = _listen(core, other, {"action": "query", "ref": node, "log": 5})
    assert denied.startswith(("Error:", "Illegal:"))
    # 普通对话的 query 不泄露其他用户节点
    assert node not in {c.get("ref") for c in _query(core, other, ref="memory_write.request").get("children", [])}


def test_old_event_config_and_query_use_version_and_access():
    core, root = _core()
    for bad in ({"version": 1, "tree": {}, "finalizers": {}},
                {"tree": {}}, {"version": 2}):
        try:
            core.events.load_config(bad)
        except Exception:
            pass
        else:
            raise AssertionError("旧/坏的 event_config 应被拒绝")
    # 持久化配置带版本 2、最终处理器表与节点；恢复只替换配置
    _h(core, "h", "def handle(view):\n    return {}\n")
    _add(core, root, "memory_write.request", "p", "process", "$MEM.handlers.h")
    saved = core.events.serialize_config()
    assert saved["version"] == 2 and saved["finalizers"]["version"] == 1
    clone = Core()
    clone.events.load_config(saved)
    assert clone.events.serialize_config() == saved


def test_close_clears_owner_nodes_slots_and_logs():
    core, root = _core()
    u = _user(core, "u", roots={"h": ("handlers",)},
              event_scopes={"inbound_send"})
    _h(core, "reject", "def handle(view):\n    return {'decision': 'reject', 'reason': 'x'}\n")
    _set_final(core, u, op="send_instruction", handler_ref="$h.reject")
    q = _query(core, u)
    fref = q["finalizers"][0]["ref"]
    assert _query(core, u, ref=fref, log=5)["log"] == []
    core._close_conversation(u.uid)
    remaining = [key for key, _ in core.events.finalizers.items() if key[2] == u.uid]
    assert remaining == []
    assert core.events.logs.query(fref, 5) == []


def test_update_user_node_uses_caller_space_and_preserves_identity():
    core, root = _core()
    core.mem["work"] = MetaDict(data={}, ctrl={"type": "dict"})
    core.mem.make("$MEM.work", "h", "dict")
    core.mem.make("$MEM.work.h", "content", "str")
    core.mem.set("$MEM.work.h.content", "def handle(view):\n    return {}\n")
    core.unwrap("$MEM.work.h", for_llm=False).set_ctrl({"type": "handler"})
    user = _user(core, "worker", roots={"work": ("work",)}, event_scopes={"own_requests"})
    node = _add(core, user, "memory_write.request", "mine", "process", "$work.h")
    content = _listen(core, user, {
        "action": "apply",
        "changes": [{"op": "update", "ref": node, "fields": {"enabled": False}}],
    })
    assert content == "事件树已更新", content
    view = _query(core, user, ref=node)
    assert view["node"]["name"] == "mine"
    assert view["node"]["enabled"] is False
    assert view["node"]["handler_ref"] == "$work.h"


def test_observe_update_preserves_other_notify_target():
    core, root = _core()
    a = _user(core, "a")
    b = _user(core, "b")
    _h(core, "obs", "def handle(view):\n    return {}\n")
    node = _add(core, root, "memory_write.result", "obs", "observe", "$MEM.handlers.obs",
                notify_to=b.path)
    content = _listen(core, root, {
        "action": "apply",
        "changes": [{"op": "update", "ref": node, "fields": {"enabled": False}}],
    })
    assert content == "事件树已更新", content
    view = _query(core, root, ref=node)
    assert view["node"]["name"] == "obs"
    assert view["node"]["notify"] == b.path


def test_event_notify_keeps_ready_recipient_position():
    core, root = _core()
    a = _user(core, "a")
    b = _user(core, "b")
    _h(core, "notify", "def handle(view):\n    return {'notify': ['more']}\n")
    _add(core, root, "memory_write.result", "notify", "observe",
         "$MEM.handlers.notify", notify_to=a.path)
    core.mem["out"] = "old"
    core.wake(a.uid)
    core.wake(b.uid)
    before = core.ready_ids()

    _write(core, root, "x")

    assert list(a.user_batch.user_contents) == ["more"]
    assert core.ready_ids() == before


def test_failed_apply_keeps_removed_node_log():
    core, root = _core()
    _h(core, "h", "def handle(view):\n    return {}\n")
    node = _add(core, root, "memory_write.request", "p", "process", "$MEM.handlers.h")
    _write(core, root, "x")
    assert len(_query(core, root, ref=node, log=5)["log"]) == 1
    content = _listen(core, root, {
        "action": "apply",
        "changes": [
            {"op": "remove", "ref": node},
            {"op": "add", "parent": "memory_write.request", "role": "process",
             "name": "bad", "handler_ref": "$MEM.handlers.missing"},
        ],
    })
    assert content.startswith(("Error:", "Illegal:")), content
    view = _query(core, root, ref=node, log=5)
    assert view["node"]["name"] == "p"
    assert len(view["log"]) == 1


def test_final_omitted_handler_updates_params_and_explicit_null_clears():
    core, root = _core()
    _h(core, "final", "def handle(view):\n    return {}\n")
    _set_final(core, root, op="memory_write", handler_ref="$MEM.handlers.final",
               params={"tag": "old"})
    q = _query(core, root)
    ref = q["finalizers"][0]["ref"]
    content = _listen(core, root, {
        "action": "final", "op": "memory_write", "params": {"tag": "new"},
    })
    assert content == "最终处理器已更新", content
    q = _query(core, root, ref=ref)
    assert q["finalizer"]["handler_ref"] == "$MEM.handlers.final"
    assert q["finalizer"]["params"] == {"tag": "new"}
    content = _listen(core, root, {
        "action": "final", "op": "memory_write", "handler_ref": None,
    })
    assert content == "最终处理器已清除", content
    assert _query(core, root)["finalizers"] == []
