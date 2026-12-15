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
    core.set_active(root.cid)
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
    MemoryReadInstruction("r1", conv.cid, {"ref": ref}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _write(core, conv, ref, content="{}"):
    conv.user_batch.tool_responses.clear()
    MemoryWriteInstruction("w1", conv.cid, {"ref": ref, "content": content}).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def _create(core, parent, caps, key="program"):
    _program(core, key, caps)
    parent.user_batch.tool_responses.clear()
    CreateInstruction("c1", parent.cid, {
        "system_ref": f"$MEM.{key}", "para_ref": "$MEM.p",
    }).execute(core, parent)
    text = parent.user_batch.tool_responses[-1].content
    assert text.startswith("Success created: cid="), text
    return core.get_conversation(int(text.split("=")[-1]))


class TestWhoamiReads:
    def test_same_root_returns_each_callers_summary(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        kernel_child = _create(core, kernel, {"mode": "kernel"}, key="program2")

        summaries = {}
        for conv in (kernel, user, kernel_child):
            data = json.loads(_read(core, conv, "$whoami"))
            summaries[conv.cid] = data
            assert data["cid"] == conv.cid
            assert data["uid"] == conv.uid
            assert data["mode"] == conv.caps.mode
            assert data["identity"] == conv.identity
            assert data["tools"] == sorted(conv.caps.tools)
            assert data["imports"]["base"] == ["math", "json", "re"]
            assert data["roots"]["whoami"] == {"core": True}
            assert set(data) == set(WHOAMI_DEFAULT_FIELDS)

        assert summaries[kernel.cid]["uid"] != summaries[user.cid]["uid"]

    def test_single_fields_and_unknowns(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        assert _read(core, user, "$whoami.cid") == str(user.cid)
        assert _read(core, user, "$whoami.uid") == user.uid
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
        assert _write(core, user, "$whoami.cid", "99").startswith("Error:")
        assert _read(core, user, "$whoami.cid") == str(user.cid)

    def test_without_caller_context_returns_no_conversation_data(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user"})
        text = core.unwrap("$whoami", for_llm=True)
        assert "uid" not in text
        with pytest.raises(VMMemoryError):
            core.unwrap("$whoami.uid", for_llm=False)
        direct = core.unwrap("$whoami", for_llm=False, space=user.caps.space())
        assert not isinstance(direct, str)


class TestWhoamiFields:
    def test_field_list_filters_summary_and_single_fields(self):
        core, kernel = _core()
        user = _create(core, kernel, {
            "mode": "user", "whoami_fields": ["cid", "roots"],
        })
        summary = json.loads(_read(core, user, "$whoami"))
        assert set(summary) == {"cid", "roots"}
        assert _read(core, user, "$whoami.cid") == str(user.cid)
        assert _read(core, user, "$whoami.uid").startswith("Error:")
        assert _read(core, user, "$whoami.tools").startswith("Error:")
        assert "可用字段" not in _read(core, user, "$whoami.uid")

    def test_child_inherits_or_narrows_parent_fields(self):
        core, kernel = _core()
        parent = _create(core, kernel, {
            "mode": "user", "whoami_fields": ["cid", "mode"],
        })
        node = _program_without_caps(core, "child_program")
        assert _derive_child_caps(core, parent, core.mem["child_program"], is_sub=False).whoami_fields == frozenset({"cid", "mode"})

        _program(core, "narrow_program", {"mode": "user", "whoami_fields": ["cid"]})
        assert _derive_child_caps(core, parent, core.mem["narrow_program"], is_sub=False).whoami_fields == frozenset({"cid"})

        _program(core, "empty_program", {"mode": "user", "whoami_fields": []})
        assert _derive_child_caps(core, parent, core.mem["empty_program"], is_sub=False).whoami_fields == frozenset()

        _program(core, "wide_program", {"mode": "user", "whoami_fields": ["cid", "mode", "tools"]})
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
            "mode": "user", "roots": ["work"], "whoami_fields": ["cid"],
        })
        summary = json.loads(_read(core, user, "$caps"))
        assert set(summary) == {"cid"}
        assert _read(core, user, "$caps.work").startswith("Error:")
        assert _read(core, user, "$caps.roots").startswith("Error:")
        # 同一台设备给内核管理面的其他对话仍是完整能力摘要。
        global_caps = json.loads(_read(core, kernel, f"$MEM.caps.{user.cid}"))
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
        user = _create(core, kernel, {"mode": "user", "whoami_fields": ["cid"]})
        core.mem["lib"] = MetaDict(data={})
        core.set_conversation_roots(user.cid, {"lib": ["lib"]})
        assert user.caps.roots["whoami"] == ("whoami",)
        assert core.core_roots(user)["whoami"] == ("whoami",)
        assert _read(core, user, "$whoami.cid") == str(user.cid)
        assert set(json.loads(_read(core, user, "$whoami"))) == {"cid"}

    def test_capability_roundtrip_and_old_default(self):
        from avm.capabilities import caps_from_dict, caps_to_dict

        caps = Capability(mode="user", roots={}, whoami_fields=["cid", "tools"])
        data = caps_to_dict(caps)
        assert data["whoami_fields"] == ["cid", "tools"]
        assert data["roots"]["whoami"] == ["whoami"]
        assert caps_from_dict(data) == caps
        assert caps_from_dict({"mode": "user", "roots": {}}).whoami_fields == WHOAMI_DEFAULT_FIELDS
        assert caps.copy().whoami_fields == frozenset({"cid", "tools"})

    def test_snapshot_restore_keeps_fields_and_caller_context(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user", "whoami_fields": ["cid"]})
        restored = Core()
        restore(restored, snapshot(core))

        restored_user = restored.get_conversation(user.cid)
        assert restored_user.caps.whoami_fields == frozenset({"cid"})
        assert restored_user.caps.roots["whoami"] == ("whoami",)
        assert json.loads(_read(restored, restored_user, "$whoami")) == {"cid": user.cid}

        restored_kernel = restored.get_conversation(kernel.cid)
        data = json.loads(_read(restored, restored_kernel, "$whoami"))
        assert data["cid"] == kernel.cid
        assert data["uid"] == kernel.uid

    def test_checkpoint_roundtrip_keeps_fields_and_root(self):
        core, kernel = _core()
        user = _create(core, kernel, {"mode": "user", "whoami_fields": ["cid"]})
        restored = Conversation.from_checkpoint(
            json.loads(json.dumps(user.to_checkpoint()))
        )
        assert restored.caps.whoami_fields == frozenset({"cid"})
        assert restored.caps.roots["whoami"] == ("whoami",)
        assert restored.caps == user.caps
