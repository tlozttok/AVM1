"""R2/R3：运行期根注册表 $MEM.roots 与只读能力自述 $MEM.caps。"""

import json


from avm.capabilities import ALL_TOOL_NAMES
from avm.core import Core, CreateInstruction, MemoryReadInstruction, MemoryWriteInstruction, ListenEventInstruction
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


def _program(core, key, caps):
    node = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    node["caps"] = _caps_node(caps)
    core.mem[key] = node
    return f"$MEM.{key}"


def _write(core, conv, ref, content, call_id="w1"):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction(call_id, conv.uid, {"ref": ref, "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _control(core, conv, payload, call_id="c1"):
    return _write(core, conv, "$MEM.control", json.dumps(payload), call_id)


def _read(core, conv, ref, call_id="r1"):
    conv.user_batch.tool_responses.clear()
    MemoryReadInstruction(call_id, conv.uid, {"ref": ref}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _user_conv(core, root, caps=None):
    _program(core, "up", caps or {"mode": "user", "tools": list(ALL_TOOL_NAMES)})
    root.user_batch.tool_responses.clear()
    CreateInstruction("c1", root.uid, {
        "system_ref": "$MEM.up", "para_ref": "$MEM.p",
    }).execute(core, root)
    text = root.user_batch.tool_responses[-1].content
    assert text.startswith("Success created: "), text
    return core.get_conversation_by_path(text.split(": ", 1)[1])


class TestRuntimeRootRegistry:
    def test_whole_replace_add_and_remove(self):
        core, root = _core()
        assert json.loads(_read(core, root, "$MEM.roots")) == {}
        assert _control(core, root, {
            "action": "replace_root_registry",
            "roots": {"lib": "$MEM.lib", "repo": "$MEM.repo"},
        }) == "Success set: $MEM.control"
        assert core.root_registry == {"lib": ("lib",), "repo": ("repo",)}
        assert json.loads(_read(core, root, "$MEM.roots")) == {
            "lib": "$MEM.lib", "repo": "$MEM.repo"}
        assert _read(core, root, "$MEM.roots.lib") == "$MEM.lib"
        # 整个替换：缺省的 repo 被删除
        _control(core, root, {
            "action": "replace_root_registry", "roots": {"lib": "$MEM.lib"},
        })
        assert core.root_registry == {"lib": ("lib",)}

    def test_per_name_write(self):
        core, root = _core()
        assert _control(core, root, {
            "action": "set_root", "name": "data", "target": "$MEM.data",
        }) == "Success set: $MEM.control"
        assert core.root_registry == {"data": ("data",)}
        assert _read(core, root, "$MEM.roots.data") == "$MEM.data"

    def test_runtime_root_usable_by_program_caps(self):
        core, root = _core()
        core.mem["lib"] = MetaDict(data={"greeting": "hi"})
        _control(core, root, {"action": "set_root", "name": "lib", "target": "$MEM.lib"})
        user = _user_conv(core, root, {
            "mode": "user", "roots": ["lib"],
            "tools": list(ALL_TOOL_NAMES),
        })
        assert user.caps.roots["lib"] == ("lib",)
        assert _read(core, user, "$lib.greeting") == "hi"

    def test_validation(self):
        core, root = _core()
        _control(core, root, {
            "action": "replace_root_registry", "roots": {"lib": "$MEM.lib"},
        })
        bad = [
            {"action": "replace_root_registry", "roots": {"wat": "lib"}},       # 目标不是 $MEM
            {"action": "replace_root_registry", "roots": {"MEM": "$MEM.x"}},    # 保留名
            {"action": "replace_root_registry", "roots": {"x": "$MEM"}},        # 根本身
            {"action": "replace_root_registry", "roots": {"x": "$MEM.conversations"}},  # 保留设备
            {"action": "replace_root_registry",
             "roots": {"lib": "$MEM.lib", "x": "$MEM.lib.sub"}},                # 前缀冲突
            {"action": "set_root", "name": "wat", "target": "lib"},             # 目标不是 $MEM
        ]
        for payload in bad:
            text = _control(core, root, payload)
            assert text.startswith(("Illegal:", "Error:")), (payload, text)
        assert core.root_registry == {"lib": ("lib",)}

    def test_validation_against_live_conversation_roots(self):
        core, root = _core()
        user = _user_conv(core, root)
        core.mem.make("$MEM", "ws", "dict")
        core.set_conversation_roots(user.uid, {"work": ["ws"]})
        text = _control(core, root, {
            "action": "replace_root_registry", "roots": {"w": "$MEM.ws.sub"},
        })
        assert text.startswith("Illegal:"), text

    def test_user_conversation_cannot_name_roots_device(self):
        core, root = _core()
        user = _user_conv(core, root)
        text = _write(core, user, "$MEM.roots", '{"lib": "$MEM.lib"}')
        assert text.startswith("Error:") and "根" in text

    def test_final_policy_can_block_registry_write(self):
        core, root = _core()
        core.mem["h"] = MetaDict(
            data={"content": "def handle(view):\n    values = (view.get('original') or {}).get('values') or {}\n    if 'replace_root_registry' in str(values.get('content')):\n        return {'decision': 'reject', 'reason': 'no'}\n    return {'decision': 'allow'}\n"},
            ctrl={"type": "handler"},
        )
        resp = ListenEventInstruction("le", root.uid, {
            "action": "final", "op": "memory_write",
            "handler_ref": "$MEM.h",
        })
        resp.execute(core, root)
        assert root.user_batch.tool_responses[-1].content == "最终处理器已更新"
        text = _control(core, root, {
            "action": "replace_root_registry", "roots": {"lib": "$MEM.lib"},
        })
        assert text.startswith("Error: 最终处理器拒绝")
        assert core.root_registry == {}

    def test_result_trace_is_minimal(self):
        core, root = _core()
        seen = []
        core.events.add_observer(seen.append)
        _control(core, root, {
            "action": "replace_root_registry", "roots": {"lib": "$MEM.lib"},
        })
        results = [e for e in seen if e["event_type"] == "memory_write" and e["phase"] == "result"]
        assert results
        assert results[-1]["target"]["kind"] == "memory"
        assert results[-1]["target"]["ref"] == "$MEM.control"
        assert results[-1]["target"]["node_type"] == "device"
        assert results[-1]["target"]["status"] == "device"
        assert "root_registry" not in results[-1]["facts"]


class TestCapsSelfDescription:
    def test_invalid_references_do_not_suggest_the_kernel_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        for reply in (_read(core, user, "$"), _write(core, user, "$", "x")):
            assert reply.startswith("Illegal:") and "根名" in reply
            assert "$MEM" not in reply
        for ref in ("$caps.unknown", "$caps.mode.unknown"):
            reply = _read(core, user, ref)
            assert reply.startswith("Error:") and "$MEM" not in reply
        assert "引用根不可用" in _read(core, user, "$MEM")

    def test_user_conversation_has_caps_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        assert user.caps.roots["caps"] == ("caps", *user.home_space, user.member_name)

    def test_user_reads_own_caps(self):
        core, root = _core()
        user = _user_conv(core, root, {
            "mode": "user", "groups": ["worker"],
            "roots": [], "tools": ["memory_read"],
        })
        core.mem.make("$MEM", "ws", "dict")
        core.set_conversation_roots(user.uid, {"work": ["ws"]})
        data = json.loads(_read(core, user, "$caps"))
        assert data["identity"] == user.path
        assert data["mode"] == "user"
        assert data["groups"] == ["worker"]
        assert data["tools"] == ["memory_read"]
        assert "workspace" not in data
        assert data["roots"]["work"]["core"] is False  # 动态授予根不是 core 根
        assert data["roots"]["caps"]["core"] is True
        assert _read(core, user, "$caps.mode") == "user"
        assert json.loads(_read(core, user, "$caps.tools")) == ["memory_read"]
        assert json.loads(_read(core, user, "$caps.roots"))["work"]["core"] is False

    def test_groups_change_visible_immediately(self):
        core, root = _core()
        user = _user_conv(core, root)
        _control(core, root, {
            "action": "set_conversation_groups", "path": user.path, "groups": ["auditor"],
        })
        data = json.loads(_read(core, user, "$caps"))
        assert data["groups"] == ["auditor"]

    def test_caps_device_is_read_only(self):
        core, root = _core()
        user = _user_conv(core, root)
        assert _write(core, user, "$caps", "{}").startswith("Error:")
        assert _write(core, user, "$caps.mode", "kernel").startswith("Error:")

    def test_kernel_can_read_any_caps(self):
        core, root = _core()
        user = _user_conv(core, root)
        data = json.loads(_read(core, root, f"$MEM.caps.{user.path}"))
        assert data["identity"] == user.path and data["mode"] == "user"

    def test_control_roots_cannot_overwrite_caps_root(self):
        core, root = _core()
        user = _user_conv(core, root)
        text = _control(core, root, {
            "action": "set_conversation_roots", "path": user.path,
            "roots": {"caps": "$MEM.lib"},
        })
        assert text.startswith("Illegal:"), text
        assert user.caps.roots["caps"][0] == "caps"
