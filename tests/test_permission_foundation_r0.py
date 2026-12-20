"""R0 权限基础一致性修复测试（B2/B3/B7/B9/C1/C2）。

不调真实 API；全部用 Core 直调 + 指令执行。
"""

import json

import pytest

from avm.capabilities import ALL_TOOL_NAMES, Capability
from avm.core import (
    CloseInstruction,
    Core,
    CreateInstruction,
    MemoryMakeInstruction,
    MemoryReadInstruction,
    MemoryWriteInstruction,
)
from avm.exceptions import VMMemoryError
from avm.types import LinkNode, MetaDict, MetaList, StrNode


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


def _make(core, conv, ref, key, mem_type="dict", call_id="m1"):
    conv.user_batch.tool_responses.clear()
    MemoryMakeInstruction(call_id, conv.uid, {
        "ref": ref, "key": key, "mem_type": mem_type,
    }).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _user_conv(core, root):
    """内核 root 创建一个用户态对话，并用软件建目录 + 动态加根给它一个 $work。"""
    up = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    up["caps"] = _caps_node({"mode": "user", "tools": list(ALL_TOOL_NAMES)})
    core.mem["up"] = up
    CreateInstruction("c1", root.uid, {
        "system_ref": "$MEM.up", "para_ref": "$MEM.p",
    }).execute(core, root)
    text = root.user_batch.tool_responses[-1].content
    assert text.startswith("Success created: "), text
    child = core.get_conversation_by_path(text.split(": ", 1)[1])
    core.mem.make("$MEM", "ws", "dict")
    core.set_conversation_roots(child.uid, {"work": ["ws"]})
    return child


def _observe(core):
    seen = []
    core.events.add_observer(seen.append)
    return seen


class TestB9CloseRestriction:
    def test_user_cannot_close_kernel(self):
        core, root = _core()
        user = _user_conv(core, root)
        user.user_batch.tool_responses.clear()
        CloseInstruction("cl", user.uid, {"target": root.path}).execute(core, user)
        text = user.user_batch.tool_responses[-1].content
        assert text.startswith("Illegal:") and "内核态" in text
        assert root.uid not in core._finished

    def test_user_can_close_user(self):
        core, root = _core()
        user = _user_conv(core, root)
        from avm.core import _build_conversation
        other = _build_conversation(core, "$MEM.s", "$MEM.p", parent=root, is_sub=False)
        core.add_dormant(other.uid)
        other.caps = Capability(mode="user", roots={}, tools=list(ALL_TOOL_NAMES))
        user.user_batch.tool_responses.clear()
        CloseInstruction("cl", user.uid, {"target": other.path}).execute(core, user)
        assert other.uid in core._finished


class TestC1C2ReservedAreas:
    def test_image_registry_rejects_control_devices(self):
        core = Core()
        for target in (("conversations",), ("roots",), ("caps",),
                       ("control",), ("module_loader",),
                       ("conversations", "0", "roots")):
            with pytest.raises(VMMemoryError):
                core.install_security_config({"admin": target})

    def test_runtime_roots_rejects_control_devices(self):
        core, root = _core()
        user = _user_conv(core, root)
        for target in ("$MEM.conversations", "$MEM.roots",
                       "$MEM.caps", "$MEM.control", "$MEM.module_loader",
                       "$MEM.conversations.0.roots"):
            text = _control(core, root, {
                "action": "set_conversation_roots", "path": user.path,
                "roots": {"admin": target},
            })
            assert text.startswith("Illegal:"), (target, text)

    def test_observation_device_still_grantable(self):
        core, root = _core()
        user = _user_conv(core, root)
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"sched": "$MEM.scheduler"},
        })
        assert text.startswith("Success"), text
