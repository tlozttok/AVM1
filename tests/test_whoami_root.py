"""对话只读自述根 $whoami：设备上下文、字段名单与旧 $caps 共用边界。"""

import json

import pytest

from avm.capabilities import Capability, WHOAMI_DEFAULT_FIELDS
from avm.core import (
    Core, CreateInstruction, MemoryReadInstruction, MemoryWriteInstruction,
    _derive_child_caps,
)
from avm.exceptions import IllegalOperationError, VMMemoryError
from avm.persistence.snapshot import restore, snapshot
from avm.types import Conversation, MetaDict, MetaList, StrNode


def _caps_node(caps):
    data = {}
    if "mode" in caps:
        data["mode"] = StrNode(str(caps["mode"]))
    for key in ("groups", "roots", "tools", "imports", "whoami_fields"):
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


def _program_without_caps(core, key):
    core.mem[key] = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    return f"$MEM.{key}"


def _read(core, conv, ref):
    conv.user_batch.tool_responses.clear()
    MemoryReadInstruction("r1", conv.uid, {"ref": ref}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _write(core, conv, ref, content="{}"):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction("w1", conv.uid, {"ref": ref, "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _create(core, parent, caps, key="program"):
    _program(core, key, caps)
    parent.user_batch.tool_responses.clear()
    CreateInstruction("c1", parent.uid, {
        "system_ref": f"$MEM.{key}", "para_ref": "$MEM.p",
    }).execute(core, parent)
    text = parent.user_batch.tool_responses[-1].content
    assert text.startswith("Success created: "), text
    return core.get_conversation_by_path(text.split(": ", 1)[1])


class TestWhoamiReads:
    def test_same_root_returns_each_callers_summary(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        kernel_child = _create(core, kernel, {"mode": "kernel"}, key="program2")

        summaries = {}
        for conv in (kernel, user, kernel_child):
            data = json.loads(_read(core, conv, "$whoami"))
            summaries[conv.uid] = data
            assert "cid" not in data and "uid" not in data
            assert data["mode"] == conv.caps.mode
            assert data["identity"] == conv.path
            assert data["tools"] == sorted(conv.caps.tools)
            assert data["imports"]["base"] == ["math", "json", "re"]
            assert data["roots"]["whoami"] == {"core": True}
            assert set(data) == set(WHOAMI_DEFAULT_FIELDS)

        assert summaries[kernel.uid]["identity"] != summaries[user.uid]["identity"]

    def test_single_fields_and_unknowns(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        assert _read(core, user, "$whoami.uid").startswith("Error:")
        assert _read(core, user, "$whoami.identity") == user.path
        assert _read(core, user, "$whoami.mode") == "user"
        assert json.loads(_read(core, user, "$whoami.groups")) == []
        assert json.loads(_read(core, user, "$whoami.tools")) == sorted(user.caps.tools)
        assert json.loads(_read(core, user, "$whoami.roots")) == {
            "caps": {"core": True}, "whoami": {"core": True},
        }
        reply = _read(core, user, "$whoami.not_a_field")
        assert reply.startswith("Error:") and "not_a_field" in reply

    def test_no_root_name_shortcut(self):
        core, kernel = _core()
        core.mem["ws"] = MetaDict(data={"x": "v"})
        core.root_registry["work"] = ("ws",)
        user = _create(core, kernel, {"mode": "user", "roots": ["work"]})
        assert json.loads(_read(core, user, "$whoami.roots"))["work"] == {"core": False}
        assert _read(core, user, "$whoami.work").startswith("Error:")

    def test_read_only(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        assert _write(core, user, "$whoami").startswith("Error:")
        assert _write(core, user, "$whoami.identity", "99").startswith("Error:")
        assert _read(core, user, "$whoami.identity") == user.path

    def test_without_caller_context_returns_no_conversation_data(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        text = core.unwrap("$whoami", for_llm=True)
        assert "uid" not in text
        with pytest.raises(VMMemoryError):
            core.unwrap("$whoami.identity", for_llm=False)
        direct = core.unwrap("$whoami", for_llm=False, space=user.caps.space())
        assert not isinstance(direct, str)


class TestWhoamiFields:
    def test_field_list_filters_summary_and_single_fields(self):
        core, kernel = _core()
        user = _create(core, kernel, {
            "mode": "user", "whoami_fields": ["identity", "roots"],
        })
        summary = json.loads(_read(core, user, "$whoami"))
        assert set(summary) == {"identity", "roots"}
        assert _read(core, user, "$whoami.identity") == user.path
        assert _read(core, user, "$whoami.uid").startswith("Error:")
        assert _read(core, user, "$whoami.tools").startswith("Error:")
        assert "可用字段" not in _read(core, user, "$whoami.uid")

    def test_child_inherits_or_narrows_parent_fields(self):
        core, kernel = _core()
        parent = _create(core, kernel, {
            "mode": "user", "whoami_fields": ["identity", "mode"],
        })
        node = _program_without_caps(core, "child_program")
        assert _derive_child_caps(core, parent, core.mem["child_program"], is_sub=False).whoami_fields == frozenset({"identity", "mode"})

        _program(core, "narrow_program", {"mode": "user", "whoami_fields": ["identity"]})
        assert _derive_child_caps(core, parent, core.mem["narrow_program"], is_sub=False).whoami_fields == frozenset({"identity"})

        _program(core, "empty_program", {"mode": "user", "whoami_fields": []})
        assert _derive_child_caps(core, parent, core.mem["empty_program"], is_sub=False).whoami_fields == frozenset()

        _program(core, "wide_program", {"mode": "user", "whoami_fields": ["identity", "mode", "tools"]})
        with pytest.raises(VMMemoryError) as ei:
            _derive_child_caps(core, parent, core.mem["wide_program"], is_sub=False)
        assert "不可超出父对话" in str(ei.value)

        _program(core, "unknown_program", {"mode": "user", "whoami_fields": ["tools", "nope"]})
        with pytest.raises(IllegalOperationError) as ei:
            _derive_child_caps(core, parent, core.mem["unknown_program"], is_sub=False)
        assert "未知字段" in str(ei.value)

    def test_capability_rejects_unknown_fields_and_redirected_self_root(self):
        with pytest.raises(IllegalOperationError):
            Capability(whoami_fields=["nope"])
        with pytest.raises(IllegalOperationError):
            Capability(roots={"whoami": ("elsewhere",)})

    def test_old_caps_self_read_uses_same_fields(self):
        core, kernel = _core()
        core.mem["ws"] = MetaDict(data={"x": "v"})
        core.root_registry["work"] = ("ws",)
        user = _create(core, kernel, {
            "mode": "user", "roots": ["work"], "whoami_fields": ["identity"],
        })
        summary = json.loads(_read(core, user, "$caps"))
        assert set(summary) == {"identity"}
        assert summary["identity"] == user.path
        assert _read(core, user, "$caps.work").startswith("Error:")
        assert _read(core, user, "$caps.roots").startswith("Error:")
        # 同一台设备给内核管理面的其他对话仍是完整能力摘要。
        global_caps = json.loads(_read(core, kernel, f"$MEM.caps.{user.path}"))
        assert global_caps["mode"] == "user" and "tools" in global_caps

    def test_old_caps_root_shortcut_survives_when_roots_allowed(self):
        core, kernel = _core()
        core.mem["ws"] = MetaDict(data={"x": "v"})
        core.root_registry["work"] = ("ws",)
        user = _create(core, kernel, {
            "mode": "user", "roots": ["work"], "whoami_fields": ["roots"],
        })
        assert _read(core, user, "$caps.work") == "$work"
        assert json.loads(_read(core, user, "$caps.roots"))["work"] == {"core": False}


class TestWhoamiPersistence:
    def test_dynamic_roots_replacement_keeps_whoami(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user", "whoami_fields": ["identity"]})
        core.mem["lib"] = MetaDict(data={})
        core.set_conversation_roots(user.uid, {"lib": ["lib"]})
        assert user.caps.roots["whoami"] == ("whoami",)
        assert core.core_roots(user)["whoami"] == ("whoami",)
        assert _read(core, user, "$whoami.identity") == user.path
        assert set(json.loads(_read(core, user, "$whoami"))) == {"identity"}

    def test_capability_roundtrip_and_old_default(self):
        from avm.capabilities import caps_from_dict, caps_to_dict

        caps = Capability(mode="user", roots={}, whoami_fields=["identity", "tools"])
        data = caps_to_dict(caps)
        assert data["whoami_fields"] == ["identity", "tools"]
        assert data["roots"]["whoami"] == ["whoami"]
        assert caps_from_dict(data) == caps
        assert caps_from_dict({"mode": "user", "roots": {}}).whoami_fields == WHOAMI_DEFAULT_FIELDS
        assert caps.copy().whoami_fields == frozenset({"identity", "tools"})

    def test_snapshot_restore_keeps_fields_and_caller_context(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user", "whoami_fields": ["identity"]})
        restored = Core()
        restore(restored, snapshot(core))

        restored_user = restored.get_conversation(user.uid)
        assert restored_user.caps.whoami_fields == frozenset({"identity"})
        assert restored_user.caps.roots["whoami"] == ("whoami",)
        assert json.loads(_read(restored, restored_user, "$whoami")) == {"identity": user.path}

        restored_kernel = restored.get_conversation(kernel.uid)
        data = json.loads(_read(restored, restored_kernel, "$whoami"))
        assert data["identity"] == kernel.path

    def test_checkpoint_roundtrip_keeps_fields_and_root(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user", "whoami_fields": ["identity"]})
        restored = Conversation.from_checkpoint(
            json.loads(json.dumps(user.to_checkpoint()))
        )
        assert restored.caps.whoami_fields == frozenset({"identity"})
        assert restored.caps.roots["whoami"] == ("whoami",)
        assert restored.caps == user.caps
