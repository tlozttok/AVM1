"""内核控制面：$MEM.control 命令设备 + 只读观测设备（2026-12-12 重做）。

不调真实 API：直接执行 memory_write 指令 + 检查 Core 运行时对象与事件载荷。
"""

import json

import pytest

from avm.capabilities import CONTROL_DEVICE_ROOTS
from avm.core import Core, CreateInstruction, MemoryReadInstruction, MemoryWriteInstruction
from avm.exceptions import IllegalOperationError, VMMemoryError
from avm.memory_device import StringDevice
from avm.types import MetaDict, MetaList, StrNode


def _caps_node(caps):
    data = {}
    if "mode" in caps:
        data["mode"] = StrNode(str(caps["mode"]))
    for key in ("groups", "roots", "tools"):
        if key in caps:
            data[key] = MetaList([StrNode(str(x)) for x in caps[key]])
    return MetaDict(data=data)


def _core():
    core = Core()
    core.mem["p"] = MetaDict(data={"provider": "default", "model": "test"}, ctrl={"type": "para"})
    core.mem["s"] = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    root = core.start("sys", "user", para_ref="$MEM.p")
    core.set_active(root.cid)
    return core, root


def _handler(code="def handle(event):\n    return {}\n"):
    return MetaDict(data={"content": code}, ctrl={"type": "handler"})


def _write(core, conv, ref, content, call_id="w1"):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction(call_id, conv.cid, {"ref": ref, "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _control(core, conv, payload, call_id="c1"):
    return _write(core, conv, "$MEM.control", json.dumps(payload), call_id)


def _raw_control(core, conv, content, call_id="c1"):
    return _write(core, conv, "$MEM.control", content, call_id)


def _read(core, conv, ref, call_id="r1"):
    conv.user_batch.tool_responses.clear()
    MemoryReadInstruction(call_id, conv.cid, {"ref": ref}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _user_conv(core, root):
    """内核态 root 创建一个用户态对话，返回该对话。"""
    up = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    up["caps"] = _caps_node({"mode": "user"})
    core.mem["up"] = up
    conv = CreateInstruction("c1", root.cid, {
        "system_ref": "$MEM.up", "para_ref": "$MEM.p",
    })
    conv.execute(core, root)
    text = root.user_batch.tool_responses[-1].content
    assert text.startswith("Success created: cid="), text
    return core.get_conversation(int(text.split("=")[-1]))


class TestControlDeviceActions:
    def test_groups_write_and_read_back(self):
        core, root = _core()
        text = _control(core, root, {
            "action": "set_conversation_groups", "cid": 0,
            "groups": ["worker", "auditor"],
        })
        assert text == "Success set: $MEM.control"
        assert root.caps.groups == ("worker", "auditor")
        assert json.loads(_read(core, root, "$MEM.conversations.0.groups")) == [
            "worker", "auditor"]
        # 组名去重与去空白
        _control(core, root, {
            "action": "set_conversation_groups", "cid": 0,
            "groups": ["worker", " worker "],
        })
        assert root.caps.groups == ("worker",)

    def test_new_groups_immediately_visible_in_event_payload(self):
        core, root = _core()
        core.mem["box"] = MetaDict(data={}, ctrl={"owner": "0"})
        core.mem["h"] = _handler(
            "def handle(event):\n"
            "    return {'notify': [{'cid': 1, 'content': "
            "json.dumps(event['source']['conversation']['groups'])}]}\n"
        )
        sink = core.start("s", "u", para_ref="$MEM.p")
        core.add_dormant(sink.cid)
        core.restore_schedule(core.active_conversation_id(), [c for c in core.ready_ids() if c != sink.cid], core.dormant_ids())
        _control(core, root, {
            "action": "set_conversation_groups", "cid": 0, "groups": ["worker"],
        })
        core.events.register(0, "memory_read", "$MEM.box", "$MEM.h", phase="before")
        MemoryReadInstruction("r2", 0, {"ref": "$MEM.box"}).execute(core, root)
        assert json.loads(sink.user_batch.user_contents[-1]) == ["worker"]

    def test_meta_replace_and_single_key(self):
        core, root = _core()
        assert _control(core, root, {
            "action": "set_conversation_meta", "cid": 0,
            "meta": {"role": "admin", "level": "9"},
        }) == "Success set: $MEM.control"
        assert root.attrs == {"role": "admin", "level": "9"}
        assert json.loads(_read(core, root, "$MEM.conversations.0.meta")) == {
            "role": "admin", "level": "9"}
        _control(core, root, {
            "action": "set_conversation_meta_key", "cid": 0,
            "key": "role", "value": "auditor",
        })
        assert root.attrs == {"role": "auditor", "level": "9"}
        assert _read(core, root, "$MEM.conversations.0.meta.role") == "auditor"
        assert _read(core, root, "$MEM.conversations.0.meta.missing").startswith("Error:")

    def test_kernel_roots_write_rejected(self):
        core, root = _core()
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": 0,
            "roots": {"lib": "$MEM.lib"},
        })
        assert text.startswith("Illegal:") and "内核态" in text
        assert root.caps.roots == {"MEM": (), "whoami": ("whoami",)}

    def test_closed_conversation_returns_error(self):
        core, root = _core()
        from avm.core import _build_conversation
        child = _build_conversation(core, "$MEM.s", "$MEM.p", parent=root, is_sub=False)
        core.add_dormant(child.cid)
        core._close_conversation(child.cid)
        assert _control(core, root, {
            "action": "set_conversation_groups", "cid": child.cid, "groups": [],
        }).startswith("Error:")
        text = _read(core, root, f"$MEM.conversations.{child.cid}")
        assert "已关闭" in text and child.uid in text

    def test_listener_priority_and_enabled_roundtrip(self):
        core, root = _core()
        core.mem["h"] = _handler(
            "def handle(event):\n    return {'action': 'replace', 'response': 'blocked'}"
        )
        lid = core.events.register(0, "memory_read", "$MEM.box", "$MEM.h",
                                   phase="before", kernel_mode=True)
        assert _control(core, root, {
            "action": "set_listener_priority", "listener_id": lid, "priority": 5,
        }) == "Success set: $MEM.control"
        assert core.events.listeners[-1]["priority"] == 5
        assert _read(core, root, f"$MEM.listeners.{lid}.priority") == "5"
        _control(core, root, {
            "action": "set_listener_enabled", "listener_id": lid, "enabled": False,
        })
        assert core.events.listeners[-1]["enabled"] is False
        assert _read(core, root, f"$MEM.listeners.{lid}.enabled") == "false"

    def test_disabled_listener_stops_firing(self):
        core, root = _core()
        core.mem["box"] = MetaDict(data={"x": "v"}, ctrl={"owner": "0"})
        core.mem["h"] = _handler(
            "def handle(event):\n    return {'action': 'replace', 'response': 'blocked'}"
        )
        lid = core.events.register(0, "memory_read", "$MEM.box.x", "$MEM.h",
                                   phase="before", kernel_mode=True)
        _control(core, root, {
            "action": "set_listener_enabled", "listener_id": lid, "enabled": False,
        })
        assert _read(core, root, "$MEM.box.x") == "v"
        _control(core, root, {
            "action": "set_listener_enabled", "listener_id": lid, "enabled": True,
        })
        assert _read(core, root, "$MEM.box.x") == "Interrupted: blocked"

    def test_priority_change_takes_effect_in_next_dispatch(self):
        core, root = _core()
        core.mem["box"] = MetaDict(data={"x": "v"}, ctrl={"owner": "0"})
        core.mem["h"] = _handler("def handle(event):\n    return {'action': 'replace', 'response': 'blocked'}")
        core.mem["h2"] = _handler("def handle(event):\n    return {'action': 'allow'}")
        low = core.events.register(0, "memory_read", "$MEM.box", "$MEM.h",
                                   phase="before", kernel_mode=True)
        high = core.events.register(0, "memory_read", "$MEM.box", "$MEM.h2",
                                    phase="before", tier="kernel", kernel_mode=True)
        _control(core, root, {"action": "set_listener_priority", "listener_id": low, "priority": 0})
        _control(core, root, {"action": "set_listener_priority", "listener_id": high, "priority": 9})
        # 高优先级 allow 先短路 → 原 read 正常执行
        assert _read(core, root, "$MEM.box").startswith("dict[keys=")
        # 高优先级降回 0 后，先注册的 replace 先执行 → 被拦截
        _control(core, root, {"action": "set_listener_priority", "listener_id": high, "priority": 0})
        assert _read(core, root, "$MEM.box") == "Interrupted: blocked"


class TestControlDeviceRouting:
    def test_roots_write_preserves_caps_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        caps_target = user.caps.roots["caps"]
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid,
            "roots": {"lib": "$MEM.lib"},
        })
        assert text == "Success set: $MEM.control", text
        assert user.caps.roots["lib"] == ("lib",)
        assert user.caps.roots["caps"] == caps_target
        data = json.loads(_read(core, root, f"$MEM.conversations.{user.cid}.roots"))
        assert data["caps"]["core"] is True
        assert data["lib"] == {"target": "$MEM.lib", "core": False}

    def test_granted_root_is_usable_after_write(self):
        core, root = _core()
        user = _user_conv(core, root)
        core.mem["lib"] = MetaDict(data={"greeting": "hi"})
        _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid,
            "roots": {"lib": "$MEM.lib"},
        })
        assert _read(core, user, "$lib.greeting") == "hi"

    def test_roots_write_can_remove_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        core.mem["ws"] = MetaDict(data={"x": "v"})
        core.set_conversation_roots(user.cid, {"work": ["ws"]})
        assert _read(core, user, "$work.x") == "v"
        caps_target = user.caps.roots["caps"]
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid, "roots": {},
        })
        assert text == "Success set: $MEM.control", text
        assert "work" not in user.caps.roots
        assert user.caps.roots["caps"] == caps_target
        assert _read(core, user, "$work.x").startswith("Error:")

    def test_roots_cannot_cover_device_mount(self):
        core, root = _core()
        user = _user_conv(core, root)
        core.mem.mount("box.dev", StringDevice("v"))
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid,
            "roots": {"box": "$MEM.box"},
        })
        assert text.startswith("Illegal:") and "设备" in text
        # 显式授予设备本身允许
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid,
            "roots": {"dev": "$MEM.box.dev"},
        })
        assert text.startswith("Success set"), text

    def test_roots_share_same_target_allowed_but_not_prefix(self):
        core, root = _core()
        user = _user_conv(core, root)
        other = _user_conv(core, root)
        core.mem["lib"] = MetaDict(data={})
        _control(core, root, {
            "action": "set_conversation_roots", "cid": other.cid,
            "roots": {"lib": "$MEM.lib"},
        })
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid,
            "roots": {"lib": "$MEM.lib"},
        })
        assert text.startswith("Success set"), text
        # 与另一个对话的根目标前缀可比：拒绝
        core.mem.make("$MEM", "shared", "dict")
        core.set_conversation_roots(other.cid, {"lib": ["lib"], "work": ["shared", "sub"]})
        text = _control(core, root, {
            "action": "set_conversation_roots", "cid": user.cid,
            "roots": {"w": "$MEM.shared.sub.x"},
        })
        assert text.startswith("Illegal:"), text


class TestControlDeviceValidation:
    def test_unknown_action_and_extra_fields(self):
        core, root = _core()
        assert _control(core, root, {"action": "wat"}).startswith("Illegal:")
        assert _control(core, root, {
            "action": "set_conversation_groups", "cid": 0, "groups": [], "x": 1,
        }).startswith("Illegal:")
        assert _control(core, root, {"action": "set_conversation_groups"}).startswith("Illegal:")
        assert _raw_control(core, root, "not-json").startswith("Illegal:")
        assert _raw_control(core, root, "[]").startswith("Illegal:")

    def test_groups_validation(self):
        core, root = _core()
        for groups in ({"a": 1}, [""], [1], "x"):
            text = _control(core, root, {
                "action": "set_conversation_groups", "cid": 0, "groups": groups,
            })
            assert text.startswith("Illegal:"), (groups, text)
        assert _control(core, root, {
            "action": "set_conversation_groups", "cid": 99, "groups": [],
        }).startswith("Error:")

    def test_meta_validation(self):
        core, root = _core()
        for meta in ([], {"a": 1}, {"a": None}):
            text = _control(core, root, {
                "action": "set_conversation_meta", "cid": 0, "meta": meta,
            })
            assert text.startswith("Illegal:"), (meta, text)
        assert _control(core, root, {
            "action": "set_conversation_meta_key", "cid": 0, "key": "", "value": "v",
        }).startswith("Illegal:")
        assert _control(core, root, {
            "action": "set_conversation_meta_key", "cid": 0, "key": "k", "value": 1,
        }).startswith("Illegal:")

    def test_listener_validation(self):
        core, root = _core()
        core.mem["h"] = _handler()
        lid = core.events.register(0, "memory_read", "$MEM.p", "$MEM.h",
                                   phase="before", kernel_mode=True)
        for priority in (-1, 10001, "5", True):
            text = _control(core, root, {
                "action": "set_listener_priority", "listener_id": lid, "priority": priority,
            })
            assert text.startswith("Illegal:"), (priority, text)
        assert _control(core, root, {
            "action": "set_listener_enabled", "listener_id": lid, "enabled": "yes",
        }).startswith("Illegal:")
        assert _control(core, root, {
            "action": "set_listener_priority", "listener_id": 99, "priority": 1,
        }).startswith("Error:")

    def test_control_roots_reject_old_write_paths(self):
        core, root = _core()
        cases = [
            "$MEM.conversations.0.groups",
            "$MEM.conversations.0.roots",
            "$MEM.conversations.0.meta",
            "$MEM.roots",
            "$MEM.roots.lib",
        ]
        for ref in cases:
            text = _write(core, root, ref, "{}")
            assert text.startswith("Error:") and "只读" in text, (ref, text)
        core.mem["h"] = _handler()
        lid = core.events.register(0, "memory_read", "$MEM.p", "$MEM.h",
                                   phase="before", kernel_mode=True)
        for field in ("priority", "enabled"):
            text = _write(core, root, f"$MEM.listeners.{lid}.{field}", "1")
            assert text.startswith("Error:") and "只读" in text, (field, text)

    def test_reserved_control_and_module_loader(self):
        core, root = _core()
        assert "control" in CONTROL_DEVICE_ROOTS
        assert "module_loader" in CONTROL_DEVICE_ROOTS
        for name in ("control", "module_loader"):
            with pytest.raises(VMMemoryError):
                core.install_security_config({"x": [name]})
        user = _user_conv(core, root)
        for name in ("control", "module_loader"):
            with pytest.raises(IllegalOperationError):
                core.set_conversation_roots(user.cid, {"x": [name]})


class TestControlSurfaceEventsAndAuth:
    def test_before_listener_can_block_control_write(self):
        core, root = _core()
        core.mem["h"] = _handler(
            "def handle(event):\n    return {'action': 'replace', 'response': '禁止改组'}"
        )
        core.events.register(0, "memory_write", "$MEM.control", "$MEM.h",
                             phase="before", tier="kernel", kernel_mode=True)
        text = _control(core, root, {
            "action": "set_conversation_groups", "cid": 0, "groups": ["auditor"],
        })
        assert text == "Interrupted: 禁止改组"
        assert root.caps.groups == ()

    def test_after_event_payload_is_minimal(self):
        core, root = _core()
        seen = []
        core.events.add_observer(seen.append)
        _control(core, root, {
            "action": "set_conversation_groups", "cid": 0, "groups": ["worker"],
        })
        after = [e for e in seen if e["event_type"] == "memory_write" and e["phase"] == "after"]
        assert after
        payload = after[-1]["payload"]
        assert payload["action"] == "set_conversation_groups"
        assert payload["cid"] == 0
        assert "groups" not in payload and "caps" not in payload
        assert after[-1]["source"]["kind"] == "device"

    def test_control_device_listener_requires_kernel(self):
        core, root = _core()
        core.mem["h"] = _handler()
        lid = core.events.register(0, "memory_write", "$MEM.control",
                                   "$MEM.h", phase="before", kernel_mode=True)
        assert lid >= 1
        with pytest.raises(ValueError):
            core.events.register(1, "memory_write", "$MEM.control",
                                 "$MEM.h", phase="before")

    def test_user_conversation_cannot_name_control_device(self):
        core, root = _core()
        user = _user_conv(core, root)
        text = _control(core, user, {
            "action": "set_conversation_groups", "cid": 0, "groups": ["worker"],
        })
        assert text.startswith("Error:") and "根" in text


class TestControlEffects:
    def test_control_actions_record_semantic_effects(self):
        core, root = _core()
        core.journal = object()
        core._recording = True
        try:
            _control(core, root, {
                "action": "set_conversation_groups", "cid": 0, "groups": ["worker"],
            })
            _control(core, root, {
                "action": "set_conversation_meta", "cid": 0, "meta": {"role": "admin"},
            })
            _control(core, root, {
                "action": "replace_root_registry", "roots": {"lib": "$MEM.p"},
            })
        finally:
            core._recording = False
            core.journal = None
        kinds = [e["kind"] for e in core._turn_effects]
        assert "conversation_groups" in kinds
        assert "conversation_attrs" in kinds
        assert "root_registry" in kinds
