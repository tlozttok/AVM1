"""事件载荷解包第一版：目标摘要、创建事实与结果事实。"""

import json

from avm.core import Core
from avm.instructions import (
    CloseInstruction, CreateInstruction, CreateSubInstruction,
    EditMetadataInstruction, ListenEventInstruction, MemoryDeleteInstruction,
    MemoryMakeInstruction, MemoryReadInstruction, MemoryWriteInstruction,
    SendInstruction,
)
from avm.memory_device import MemoryDevice
from avm.types import LinkNode


def _core():
    core = Core()
    root = core.start("sys", "hello")
    core.set_active(root.uid)
    return core, root


def _seed(core, ref, value):
    try:
        core.mem.set(ref, value)
    except Exception:
        parent, _, key = ref.rpartition(".")
        core.mem.make(parent, key, "str")
        core.mem.set(ref, value)


def _events(core, op, phase=None):
    out = [e for e in core._turn_events if e["event_type"] == op]
    if phase is not None:
        out = [e for e in out if e["phase"] == phase]
    return out


def _make_node(core):
    core.mem.make("$MEM", "p", "dict")
    _seed(core, "$MEM.p.model", "m1")
    _seed(core, "$MEM.p.provider", "default")
    core.mem.make("$MEM", "s", "dict")
    _seed(core, "$MEM.s.content", "be nice")
    _seed(core, "$MEM.s.name", "helper")
    _seed(core, "$MEM.s.para_ref", "$MEM.p")
    core.mem.make("$MEM", "msg", "str")
    core.mem.set("$MEM.msg", "do x")
    core.unwrap("$MEM.p", for_llm=False).set_ctrl({"type": "para"})
    core.unwrap("$MEM.s", for_llm=False).set_ctrl({"type": "settingup"})


def test_memory_read_target_summary_and_link_alias():
    core, root = _core()
    core.mem.make("$MEM", "box", "dict")
    core.mem.make("$MEM.box", "msg", "str")
    core.mem.set("$MEM.box.msg", "v")
    core.unwrap("$MEM.box.msg", for_llm=False).set_ctrl({"tag": "t"})
    core.mem.attach("$MEM.alias", LinkNode("$MEM.box.msg"))

    MemoryReadInstruction("c1", root.uid, {"ref": "$MEM.alias"}).execute(core, root)
    req = _events(core, "memory_read", "request")[-1]
    res = _events(core, "memory_read", "result")[-1]
    assert req["target"] == {
        "kind": "memory", "ref": "$MEM.alias", "exists": True,
        "node_type": "str", "meta": None, "ctrl": {"tag": "t"}, "status": "ok",
    }
    assert res["target"] == req["target"]
    assert "$MEM.box" not in json.dumps(req["target"]) + json.dumps(res["target"])
    assert res["facts"] == {"ref": "$MEM.alias", "result": "v"}

    MemoryReadInstruction("c2", root.uid, {"ref": "$MEM.missing"}).execute(core, root)
    missing = _events(core, "memory_read", "request")[-1]
    assert missing["target"]["exists"] is False
    assert missing["target"]["status"] == "missing"
    assert missing["target"]["node_type"] is None


def test_memory_delete_link_summary_is_link_node():
    core, root = _core()
    _seed(core, "$MEM.target", "keep")
    core.mem.attach("$MEM.alias", LinkNode("$MEM.target"))

    MemoryDeleteInstruction("d1", root.uid, {"ref": "$MEM.alias"}).execute(core, root)
    req = _events(core, "memory_delete", "request")[-1]
    res = _events(core, "memory_delete", "result")[-1]
    assert req["target"]["node_type"] == "link"
    assert req["target"]["exists"] is True
    assert res["target"] == req["target"]
    assert core.unwrap("$MEM.target", for_llm=False) == "keep"
    assert "alias" not in core.mem


def test_memory_write_target_reflects_meta_change():
    core, root = _core()
    core.mem.make("$MEM", "d", "dict")
    core.unwrap("$MEM.d", for_llm=False).set_metadata("old")

    MemoryWriteInstruction("w1", root.uid, {"ref": "$MEM.d", "content": "new"}).execute(core, root)
    req = _events(core, "memory_write", "request")[-1]
    res = _events(core, "memory_write", "result")[-1]
    assert req["target"]["node_type"] == "dict"
    assert req["target"]["meta"] == "old"
    assert res["target"]["meta"] == "new"


def test_memory_make_parent_summary_and_key_existence():
    core, root = _core()
    core.mem.make("$MEM", "box", "dict")
    core.mem.make("$MEM.box", "taken", "str")
    core.mem.set("$MEM.box.taken", "x")

    MemoryMakeInstruction("m1", root.uid, {
        "ref": "$MEM.box", "key": "fresh", "mem_type": "str",
    }).execute(core, root)
    req = _events(core, "memory_make", "request")[-1]
    res = _events(core, "memory_make", "result")[-1]
    assert req["target"]["ref"] == "$MEM.box.fresh"
    assert req["target"]["exists"] is False
    assert req["target"]["parent"]["ref"] == "$MEM.box"
    assert req["target"]["parent"]["node_type"] == "dict"
    assert req["target"]["key_exists"] is False
    assert res["target"]["exists"] is True
    assert res["target"]["node_type"] == "str"

    MemoryMakeInstruction("m2", root.uid, {
        "ref": "$MEM.box", "key": "taken", "mem_type": "str",
    }).execute(core, root)
    blocked = [e for e in _events(core, "memory_make", "request") if e["target"]["ref"] == "$MEM.box.taken"]
    assert blocked[-1]["target"]["key_exists"] is True


def test_memory_write_append_summary_and_result_address():
    core, root = _core()
    core.mem.make("$MEM", "lst", "list")

    MemoryWriteInstruction("w1", root.uid, {
        "ref": "$MEM.lst.-1", "content": "a",
    }).execute(core, root)
    req = _events(core, "memory_write", "request")[-1]
    res = _events(core, "memory_write", "result")[-1]
    assert req["target"]["status"] == "missing"
    assert req["target"]["parent"]["node_type"] == "list"
    assert req["target"]["key_exists"] is False
    assert res["target"]["ref"] == "$MEM.lst.0"
    assert res["target"]["exists"] is True
    assert res["target"]["node_type"] == "str"


def test_device_target_is_not_dereferenced():
    class ProbeDevice(MemoryDevice):
        def __init__(self):
            self.calls = 0

        def pretend_as_type(self):
            return "str"

        def to_llm_string(self):
            self.calls += 1
            return "probe"

        def resolve_path(self, path):
            self.calls += 1
            return "x"

        def resolve_path_with_context(self, path, context):
            self.calls += 1
            return "x"

    core, root = _core()
    device = ProbeDevice()
    device.mount_path = "probe"
    core.mem.mount("probe", device)
    prep = core.events.request(
        "memory_read", root, target="$MEM.probe", facts={"ref": "$MEM.probe"},
        space=root.space(),
    )
    assert prep.target["node_type"] == "device"
    assert prep.target["status"] == "device"
    assert prep.target["exists"] is None
    assert device.calls == 0


def test_edit_metadata_result_values():
    core, root = _core()
    core.mem.make("$MEM", "n", "dict")

    EditMetadataInstruction("e1", root.uid, {
        "ref": "$MEM.n", "type": "set", "key": "k", "value": "v",
    }).execute(core, root)
    set_res = _events(core, "edit_metadata", "result")[-1]
    assert set_res["facts"]["value"] == "v"
    assert set_res["facts"]["old_value"] is None
    assert set_res["target"]["ctrl"] == {"k": "v"}

    EditMetadataInstruction("e2", root.uid, {
        "ref": "$MEM.n", "type": "get", "key": "k",
    }).execute(core, root)
    get_res = _events(core, "edit_metadata", "result")[-1]
    assert get_res["facts"]["value"] == "v"

    EditMetadataInstruction("e3", root.uid, {
        "ref": "$MEM.n", "type": "del", "key": "k",
    }).execute(core, root)
    del_res = _events(core, "edit_metadata", "result")[-1]
    assert del_res["facts"]["old_value"] == "v"
    assert del_res["target"]["ctrl"] == {}


def test_create_cmd_request_and_result_facts():
    core, root = _core()
    _make_node(core)
    CreateInstruction("c1", root.uid, {
        "system_ref": "$MEM.s", "para_ref": "$MEM.p", "member_name": "child",
    }).execute(core, root)
    req = _events(core, "create_cmd", "request")[-1]
    res = _events(core, "create_cmd", "result")[-1]
    assert req["facts"]["program"]["type"] == "settingup"
    assert req["facts"]["program"]["name"] == "helper"
    assert req["facts"]["program"]["child_caps"]["mode"] == "kernel"
    assert req["facts"]["para"] == {"model": "m1", "api": None, "provider": "default"}
    assert req["facts"]["home_space"] == []
    assert res["target"]["kind"] == "conversation"
    assert res["target"]["path"] == "child"
    assert res["target"]["mode"] == "kernel"
    assert res["target"]["is_sub"] is False
    assert res["target"]["state"] == "dormant"
    assert "uid" not in json.dumps(res["target"])


def test_create_sub_has_user_content_and_result_summary():
    core, root = _core()
    _make_node(core)
    CreateSubInstruction("c2", root.uid, {
        "system_ref": "$MEM.s", "para_ref": "$MEM.p",
        "user_ref": "$MEM.msg", "member_name": "sub1",
    }).execute(core, root)
    req = _events(core, "create_sub", "request")[-1]
    res = _events(core, "create_sub", "result")[-1]
    assert req["facts"]["user_content"] == "do x"
    assert res["target"]["is_sub"] is True
    assert res["target"]["path"] == "sub1"


def test_send_and_close_target_conversation_summary():
    core, root = _core()
    _make_node(core)
    CreateInstruction("c1", root.uid, {
        "system_ref": "$MEM.s", "para_ref": "$MEM.p", "member_name": "child",
    }).execute(core, root)
    SendInstruction("s1", root.uid, {"target": "child", "content": "hi"}).execute(core, root)
    sent = _events(core, "send_instruction", "request")[-1]
    assert sent["target"]["path"] == "child"
    assert sent["target"]["display_name"] == "helper"
    assert sent["target"]["mode"] == "kernel"
    assert sent["target"]["is_sub"] is False
    assert sent["target"]["parent_path"] == root.path
    assert "uid" not in json.dumps(sent["target"])
    assert sent["facts"] == {"target": "child"}

    CloseInstruction("x1", root.uid, {"target": "child"}).execute(core, root)
    closed = _events(core, "close_conversation", "result")[-1]
    assert closed["facts"]["path"] == "child"
    assert closed["facts"]["dropped"] is True
    assert closed["target"]["path"] == "child"


def test_listen_final_facts_include_handler_summary():
    core, root = _core()
    core.mem.make("$MEM", "h", "dict")
    _seed(core, "$MEM.h.content", "def handle(view):\n    return {}\n")
    core.unwrap("$MEM.h", for_llm=False).set_ctrl({"type": "handler"})

    ListenEventInstruction("l1", root.uid, {
        "action": "final", "op": "memory_read", "handler_ref": "$MEM.h",
    }).execute(core, root)
    req = _events(core, "listen_event", "request")[-1]
    assert req["facts"]["handler"]["ref"] == "$MEM.h"
    assert req["facts"]["handler"]["ctrl"] == {"type": "handler"}
    res = _events(core, "listen_event", "result")[-1]
    assert res["facts"] == {"action": "final", "changed": True}


def test_listen_final_send_target_conversation_summary():
    core, root = _core()
    core.mem.make("$MEM", "h", "dict")
    _seed(core, "$MEM.h.content", "def handle(view):\n    return {}\n")
    core.unwrap("$MEM.h", for_llm=False).set_ctrl({"type": "handler"})

    ListenEventInstruction("l2", root.uid, {
        "action": "final", "op": "send_instruction",
        "target": root.path, "handler_ref": "$MEM.h",
    }).execute(core, root)
    req = _events(core, "listen_event", "request")[-1]
    target = req["facts"]["target_conversation"]
    assert target["path"] == root.path
    assert target["mode"] == "kernel"
    assert target["state"] == "active"
    assert "uid" not in json.dumps(target)
