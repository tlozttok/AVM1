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
    core.set_active(root.uid)
    return core, root


def _handler(code="def handle(event):\n    return {}\n"):
    return MetaDict(data={"content": code}, ctrl={"type": "handler"})


def _write(core, conv, ref, content, call_id="w1"):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction(call_id, conv.uid, {"ref": ref, "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _control(core, conv, payload, call_id="c1"):
    return _write(core, conv, "$MEM.control", json.dumps(payload), call_id)


def _raw_control(core, conv, content, call_id="c1"):
    return _write(core, conv, "$MEM.control", content, call_id)


def _read(core, conv, ref, call_id="r1"):
    conv.user_batch.tool_responses.clear()
    MemoryReadInstruction(call_id, conv.uid, {"ref": ref}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _user_conv(core, root):
    """内核态 root 创建一个用户态对话，返回该对话。"""
    up = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    up["caps"] = _caps_node({"mode": "user"})
    core.mem["up"] = up
    conv = CreateInstruction("c1", root.uid, {
        "system_ref": "$MEM.up", "para_ref": "$MEM.p",
    })
    conv.execute(core, root)
    text = root.user_batch.tool_responses[-1].content
    assert text.startswith("Success created: "), text
    return core.get_conversation_by_path(text.split(": ", 1)[1])


class TestControlDeviceActions:
    def test_groups_write_and_read_back(self):
        core, root = _core()
        text = _control(core, root, {
            "action": "set_conversation_groups", "path": root.path,
            "groups": ["worker", "auditor"],
        })
        assert text == "Success set: $MEM.control"
        assert root.caps.groups == ("worker", "auditor")
        assert json.loads(_read(core, root, f"$MEM.conversations.{root.path}.groups")) == [
            "worker", "auditor"]
        # 组名去重与去空白
        _control(core, root, {
            "action": "set_conversation_groups", "path": root.path,
            "groups": ["worker", " worker "],
        })
        assert root.caps.groups == ("worker",)


    def test_meta_replace_and_single_key(self):
        core, root = _core()
        assert _control(core, root, {
            "action": "set_conversation_meta", "path": root.path,
            "meta": {"role": "admin", "level": "9"},
        }) == "Success set: $MEM.control"
        assert root.attrs == {"role": "admin", "level": "9"}
        assert json.loads(_read(core, root, f"$MEM.conversations.{root.path}.meta")) == {
            "role": "admin", "level": "9"}
        _control(core, root, {
            "action": "set_conversation_meta_key", "path": root.path,
            "key": "role", "value": "auditor",
        })
        assert root.attrs == {"role": "auditor", "level": "9"}
        assert _read(core, root, f"$MEM.conversations.{root.path}.meta.role") == "auditor"
        assert _read(core, root, f"$MEM.conversations.{root.path}.meta.missing").startswith("Error:")

    def test_kernel_roots_write_rejected(self):
        core, root = _core()
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": root.path,
            "roots": {"lib": "$MEM.lib"},
        })
        assert text.startswith("Illegal:") and "内核态" in text
        assert root.caps.roots == {"MEM": (), "whoami": ("whoami",)}

    def test_closed_conversation_returns_error(self):
        core, root = _core()
        from avm.core import _build_conversation
        child = _build_conversation(core, "$MEM.s", "$MEM.p", parent=root, is_sub=False)
        core.add_dormant(child.uid)
        core._close_conversation(child.uid)
        assert _control(core, root, {
            "action": "set_conversation_groups", "path": child.path, "groups": [],
        }).startswith("Error:")
        text = _read(core, root, f"$MEM.conversations.{child.path}")
        assert text.startswith("Error:") and child.path in text




    def test_roots_write_preserves_caps_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        caps_target = user.caps.roots["caps"]
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"lib": "$MEM.lib"},
        })
        assert text == "Success set: $MEM.control", text
        assert user.caps.roots["lib"] == ("lib",)
        assert user.caps.roots["caps"] == caps_target
        data = json.loads(_read(core, root, f"$MEM.conversations.{user.path}.roots"))
        assert data["caps"]["core"] is True
        assert data["lib"] == {"target": "$MEM.lib", "core": False}

    def test_granted_root_is_usable_after_write(self):
        core, root = _core()
        user = _user_conv(core, root)
        core.mem["lib"] = MetaDict(data={"greeting": "hi"})
        _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"lib": "$MEM.lib"},
        })
        assert _read(core, user, "$lib.greeting") == "hi"

    def test_roots_write_can_remove_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        core.mem["ws"] = MetaDict(data={"x": "v"})
        core.set_conversation_roots(user.uid, {"work": ["ws"]})
        assert _read(core, user, "$work.x") == "v"
        caps_target = user.caps.roots["caps"]
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path, "roots": {},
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
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"box": "$MEM.box"},
        })
        assert text.startswith("Illegal:") and "设备" in text
        # 显式授予设备本身允许
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"dev": "$MEM.box.dev"},
        })
        assert text.startswith("Success set"), text

    def test_roots_share_same_target_allowed_but_not_prefix(self):
        core, root = _core()
        user = _user_conv(core, root)
        other = _user_conv(core, root)
        core.mem["lib"] = MetaDict(data={})
        _control(core, root, {
            "action": "set_conversation_roots", "path": other.path,
            "roots": {"lib": "$MEM.lib"},
        })
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"lib": "$MEM.lib"},
        })
        assert text.startswith("Success set"), text
        # 与另一个对话的根目标前缀可比：拒绝
        core.mem.make("$MEM", "shared", "dict")
        core.set_conversation_roots(other.uid, {"lib": ["lib"], "work": ["shared", "sub"]})
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"w": "$MEM.shared.sub.x"},
        })
        assert text.startswith("Illegal:"), text


class TestControlDeviceValidation:
    def test_unknown_action_and_extra_fields(self):
        core, root = _core()
        assert _control(core, root, {"action": "wat"}).startswith("Illegal:")
        assert _control(core, root, {
            "action": "set_conversation_groups", "path": root.path, "groups": [], "x": 1,
        }).startswith("Illegal:")
        assert _control(core, root, {"action": "set_conversation_groups"}).startswith("Illegal:")
        assert _raw_control(core, root, "not-json").startswith("Illegal:")
        assert _raw_control(core, root, "[]").startswith("Illegal:")

    def test_groups_validation(self):
        core, root = _core()
        for groups in ({"a": 1}, [""], [1], "x"):
            text = _control(core, root, {
                "action": "set_conversation_groups", "path": root.path, "groups": groups,
            })
            assert text.startswith("Illegal:"), (groups, text)
        assert _control(core, root, {
            "action": "set_conversation_groups", "path": "no-such-conversation", "groups": [],
        }).startswith("Error:")

    def test_meta_validation(self):
        core, root = _core()
        for meta in ([], {"a": 1}, {"a": None}):
            text = _control(core, root, {
                "action": "set_conversation_meta", "path": root.path, "meta": meta,
            })
            assert text.startswith("Illegal:"), (meta, text)
        assert _control(core, root, {
            "action": "set_conversation_meta_key", "path": root.path, "key": "", "value": "v",
        }).startswith("Illegal:")
        assert _control(core, root, {
            "action": "set_conversation_meta_key", "path": root.path, "key": "k", "value": 1,
        }).startswith("Illegal:")


    def test_control_roots_reject_old_write_paths(self):
        core, root = _core()
        cases = [
            f"$MEM.conversations.{root.path}.groups",
            "$MEM.conversations.0.roots",
            f"$MEM.conversations.{root.path}.meta",
            "$MEM.roots",
            "$MEM.roots.lib",
        ]
        for ref in cases:
            text = _write(core, root, ref, "{}")
            assert text.startswith("Error:") and "只读" in text, (ref, text)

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
                core.set_conversation_roots(user.uid, {"x": [name]})


class TestControlSurfaceEventsAndAuth:



    def test_user_conversation_cannot_name_control_device(self):
        core, root = _core()
        user = _user_conv(core, root)
        text = _control(core, user, {
            "action": "set_conversation_groups", "path": root.path, "groups": ["worker"],
        })
        assert text.startswith("Error:") and "根" in text


class TestControlEffects:
    def test_control_actions_record_semantic_effects(self):
        core, root = _core()
        core.journal = object()
        core._recording = True
        try:
            _control(core, root, {
                "action": "set_conversation_groups", "path": root.path, "groups": ["worker"],
            })
            _control(core, root, {
                "action": "set_conversation_meta", "path": root.path, "meta": {"role": "admin"},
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
