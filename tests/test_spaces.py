"""对话空间的归属路径、局部名、创建边界和只读映射设备测试。"""

import json

import pytest

from avm.capabilities import ALL_TOOL_NAMES, Capability
from avm.core import Core
from avm.exceptions import VMMemoryError
from avm.persistence.journal import _effect_conversation_create, conversation_create_payload
from avm.persistence.snapshot import SnapshotError, snapshot, write_atomic
from avm.plm.builtin import PYTHON_TOOL_SPECS, _tool_create_cmd, _tool_create_sub
from avm.types import MetaDict


def _core():
    core = Core()
    root = core.start("sys", "user")
    core.mem["prog"] = MetaDict(data={"content": "child"}, ctrl={"type": "settingup"})
    core.mem["para"] = MetaDict(data={"provider": "default", "model": "test"}, ctrl={"type": "para"})
    core.set_active(root.uid)
    return core, root


def _call(core, conv, cmd, args, call_id="c1"):
    conv.user_batch.tool_responses.clear()
    core._process_return_calls(
        [{"cmd_type": cmd, "call_id": call_id, "args": args}], conv
    )
    assert len(conv.user_batch.tool_responses) == 1
    return conv.user_batch.tool_responses[0].content


def _create(core, creator, **extra):
    args = {
        "system_ref": "$MEM.prog",
        "para_ref": "$MEM.para",
    }
    args.update(extra)
    content = _call(core, creator, "create_cmd", args)
    assert content.startswith("Success created: "), content
    path = content.split(": ", 1)[1]
    return core.get_conversation_by_path(path)


def _space_json(core, ref, conv):
    return json.loads(core.unwrap(ref, for_llm=True, space=conv.space()))


def _close(core, conv):
    core._close_conversation(conv.uid)


class TestSameSpaceCreation:
    def test_omitted_path_creates_member_in_creator_space(self):
        core, root = _core()
        assert root.home_space == ()
        child = _create(core, root, member_name="b")
        assert child.home_space == root.home_space == ()
        assert child.member_name == "b"

    def test_child_creates_another_same_space_member(self):
        core, root = _core()
        first = _create(core, root, member_name="a")
        second = _create(core, first, member_name="b")
        assert first.home_space == second.home_space == ()
        assert second.member_name == "b"

    def test_descendant_path_creates_space_without_nodes(self):
        core, root = _core()
        child = _create(core, root, space_path="svc.workers", member_name="0")
        assert child.home_space == ("svc", "workers")
        space = _space_json(core, "$MEM.spaces.svc", root)
        assert space["spaces"] == ["workers"]
        members = space["members"]
        # svc 没有直接成员；workers 的成员只在 workers 目录出现
        assert members == []
        workers = _space_json(core, "$MEM.spaces.svc.workers", root)
        assert workers["members"][0]["member"] == "0"

    def test_member_name_auto_generation_is_unique(self):
        core, root = _core()
        first = _create(core, root)
        second = _create(core, root)
        assert first.member_name and second.member_name
        assert first.member_name != second.member_name
        assert "." not in first.member_name and "." not in second.member_name

    def test_create_sub_uses_same_membership_rule(self):
        core, root = _core()
        core.mem["src"] = "hello"
        root.user_batch.tool_responses.clear()
        core._process_return_calls([{
            "call_id": "sub1",
            "cmd_type": "create_sub",
            "args": {
                "system_ref": "$MEM.prog",
                "user_ref": "$MEM.src",
                "para_ref": "$MEM.para",
                "space_path": "team",
                "member_name": "worker",
            },
        }], root)
        # create_sub 正常时父进入等待，工具调用本身没有普通回执
        assert root.user_batch.tool_responses == []
        sub = [c for c in core.conversations.values() if c.is_sub][0]
        assert sub.home_space == ("team",)
        assert sub.member_name == "worker"


class TestMembershipValidation:
    def test_member_and_subspace_cannot_share_name(self):
        core, root = _core()
        member = _create(core, root, member_name="svc")
        content = _call(core, root, "create_cmd", {
            "system_ref": "$MEM.prog", "para_ref": "$MEM.para",
            "space_path": "svc", "member_name": "x",
        })
        assert content.startswith(("Error:", "Illegal:"))
        _close(core, member)
        child = _create(core, root, space_path="svc", member_name="x")
        assert child.home_space == ("svc",)
        # 已有子空间 svc，不能再在根空间建立同名成员
        content = _call(core, root, "create_cmd", {
            "system_ref": "$MEM.prog", "para_ref": "$MEM.para",
            "member_name": "svc",
        })
        assert content.startswith(("Error:", "Illegal:"))
        _close(core, child)
        # 子空间随最后一个成员消失，名字可再次用作成员
        member2 = _create(core, root, member_name="svc")
        assert member2.member_name == "svc"

    def test_duplicate_member_name_in_same_space_fails(self):
        core, root = _core()
        _create(core, root, member_name="dup")
        content = _call(core, root, "create_cmd", {
            "system_ref": "$MEM.prog", "para_ref": "$MEM.para",
            "member_name": "dup",
        })
        assert content.startswith(("Error:", "Illegal:"))
        assert sum(1 for c in core.conversations.values() if c.member_name == "dup") == 1

    def test_same_member_name_allowed_in_different_spaces(self):
        core, root = _core()
        a = _create(core, root, space_path="a", member_name="x")
        b = _create(core, root, space_path="b", member_name="x")
        assert a.member_name == b.member_name == "x"
        assert a.home_space != b.home_space

    def test_invalid_relative_path_and_member_name(self):
        core, root = _core()
        for extra in (
            {"space_path": "a..b"},
            {"space_path": "."},
            {"member_name": "a.b"},
            {"member_name": ""},
        ):
            content = _call(core, root, "create_cmd", {
                "system_ref": "$MEM.prog", "para_ref": "$MEM.para", **extra,
            })
            assert content.startswith("Illegal:"), content

    def test_space_path_cannot_use_parent_or_root(self):
        core, root = _core()
        parent = _create(core, root, space_path="S", member_name="parent")
        child = _create(core, parent, member_name="child")
        assert child.home_space == ("S",)
        before = len(core.conversations)
        content = _call(core, child, "create_cmd", {
            "system_ref": "$MEM.prog", "para_ref": "$MEM.para",
            "space_path": "..", "member_name": "escape",
        })
        assert content.startswith("Illegal:")
        assert len(core.conversations) == before


class TestMappingDevice:
    def test_directory_and_member_json_do_not_expose_cid(self):
        core, root = _core()
        child = _create(core, root, space_path="svc", member_name="0")
        root_dir = _space_json(core, "$MEM.spaces", root)
        assert root_dir["kind"] == "space"
        assert "svc" in root_dir["spaces"]
        svc = _space_json(core, "$MEM.spaces.svc", root)
        entry = svc["members"][0]
        assert entry["member"] == "0"
        assert entry["path"] == child.path
        assert "uid" not in entry
        assert "cid" not in entry
        member = _space_json(core, "$MEM.spaces.svc.0", root)
        assert member["kind"] == "member"
        assert member["path"] == child.path
        assert "uid" not in member

    def test_hidden_member_omitted_but_name_reserved(self):
        core, root = _core()
        panel = core.ensure_operator_conversation()
        assert panel.member_name
        root_dir = _space_json(core, "$MEM.spaces", root)
        assert all(m["path"] != panel.path for m in root_dir["members"])
        content = _call(core, root, "create_cmd", {
            "system_ref": "$MEM.prog", "para_ref": "$MEM.para",
            "member_name": panel.member_name,
        })
        assert content.startswith(("Error:", "Illegal:"))

    def test_device_is_read_only(self):
        core, root = _core()
        with pytest.raises(VMMemoryError):
            core.mem.set("$MEM.spaces", "x", space=root.space())

    def test_space_path_requires_granted_root(self):
        core, root = _core()
        user = core.start("sys", "user")
        user.caps = Capability(
            mode="user", groups=(), roots={}, tools=["memory_read"],
        )
        no_root = _call(core, user, "memory_read", {"ref": "$space"})
        assert no_root.startswith(("Error:", "Illegal:"))
        core.set_conversation_roots(user.uid, {"space": ["spaces"]})
        result = _call(core, user, "memory_read", {"ref": "$space"})
        assert result.startswith("{")
        data = json.loads(result)
        assert data["kind"] == "space"
        with pytest.raises(VMMemoryError):
            core.set_conversation_roots(user.uid, {"space": ["spaces", "internal"]})

    def test_image_security_roots_may_target_whole_spaces_device(self):
        core = Core()
        core.install_security_config({"space": ["spaces"]})
        assert core.root_registry == {"space": ("spaces",)}


class TestSpaceDisappears:
    def test_last_member_removes_space_from_mapping(self):
        core, root = _core()
        child = _create(core, root, space_path="only", member_name="solo")
        assert _space_json(core, "$MEM.spaces.only", root)["members"][0]["member"] == "solo"
        _close(core, child)
        with pytest.raises(VMMemoryError):
            _space_json(core, "$MEM.spaces.only", root)
        # 路径可以重新出现，名字可以复用
        again = _create(core, root, space_path="only", member_name="solo")
        assert again.member_name == "solo"

    def test_space_with_descendants_survives_direct_member_close(self):
        core, root = _core()
        direct = _create(core, root, space_path="top", member_name="direct")
        nested = _create(core, root, space_path="top.sub", member_name="n")
        _close(core, direct)
        top = _space_json(core, "$MEM.spaces.top", root)
        assert top["spaces"] == ["sub"]
        assert top["members"] == []
        assert _space_json(core, "$MEM.spaces.top.sub", root)["members"][0]["member"] == "n"


class TestToolSurfaces:
    def test_plm_tool_specs_and_command_wrappers_accept_placement(self):
        assert PYTHON_TOOL_SPECS["create_cmd"][1] == ("space_path", "member_name")
        assert PYTHON_TOOL_SPECS["create_sub"][1] == ("space_path", "member_name")
        gen = _tool_create_cmd(
            "$MEM.prog", "$MEM.para", space_path="svc", member_name="0"
        )
        assert next(gen) == ("create_cmd", {
            "system_ref": "$MEM.prog", "para_ref": "$MEM.para",
            "space_path": "svc", "member_name": "0",
        })
        gen = _tool_create_sub(
            "$MEM.prog", "$MEM.src", "$MEM.para",
            space_path="svc", member_name="0",
        )
        assert next(gen) == ("create_sub", {
            "system_ref": "$MEM.prog", "user_ref": "$MEM.src",
            "para_ref": "$MEM.para", "space_path": "svc", "member_name": "0",
        })


class TestPersistence:
    def test_snapshot_roundtrip_keeps_membership(self, tmp_path):
        core, root = _core()
        child = _create(core, root, space_path="svc.workers", member_name="0")
        doc = snapshot(core)
        snap = tmp_path / "state.json"
        write_atomic(str(snap), doc)

        restored = Core()
        restored.restore_from(str(snap))
        got = restored.get_conversation_by_uid(child.uid)
        assert got.home_space == ("svc", "workers")
        assert got.member_name == "0"
        got_root = restored.get_conversation_by_uid(root.uid)
        data = json.loads(restored.unwrap("$MEM.spaces.svc.workers", for_llm=True, space=got_root.space()))
        assert data["members"][0]["path"] == child.path

    def test_old_snapshot_without_membership_falls_back_to_root(self, tmp_path):
        core, root = _core()
        child = _create(core, root, space_path="svc.workers", member_name="0")
        doc = snapshot(core)
        doc = json.loads(json.dumps(doc))
        for item in doc["conversations"]:
            item.pop("space_path", None)
            item.pop("member_name", None)
        snap = tmp_path / "old.json"
        write_atomic(str(snap), doc)

        restored = Core()
        restored.restore_from(str(snap))
        for conv in restored.conversations.values():
            assert conv.home_space == ()
            assert conv.member_name
        old_child = restored.get_conversation_by_uid(child.uid)
        assert old_child.home_space == ()

    def test_snapshot_rejects_duplicate_member_names(self, tmp_path):
        core, root = _core()
        first = _create(core, root, member_name="dup")
        second = _create(core, root, member_name="other")
        doc = snapshot(core)
        doc = json.loads(json.dumps(doc))
        for item in doc["conversations"]:
            if item["uid"] == second.uid:
                item["member_name"] = first.member_name
        snap = tmp_path / "bad.json"
        write_atomic(str(snap), doc)
        restored = Core()
        with pytest.raises(SnapshotError):
            restored.restore_from(str(snap))

    def test_snapshot_rejects_member_name_colliding_with_subspace(self, tmp_path):
        core, root = _core()
        _create(core, root, space_path="svc", member_name="w")
        doc = snapshot(core)
        doc = json.loads(json.dumps(doc))
        for item in doc["conversations"]:
            if item["uid"] == root.uid:
                item["member_name"] = "svc"
        snap = tmp_path / "conflict.json"
        write_atomic(str(snap), doc)
        restored = Core()
        with pytest.raises(SnapshotError):
            restored.restore_from(str(snap))

    def test_snapshot_rejects_invalid_space_segment(self, tmp_path):
        core, root = _core()
        child = _create(core, root, space_path="svc", member_name="0")
        doc = snapshot(core)
        doc = json.loads(json.dumps(doc))
        for item in doc["conversations"]:
            if item["uid"] == child.uid:
                item["space_path"] = ["bad.segment"]
        snap = tmp_path / "badpath.json"
        write_atomic(str(snap), doc)
        restored = Core()
        with pytest.raises(SnapshotError):
            restored.restore_from(str(snap))

    def test_create_payload_carries_membership(self):
        core, root = _core()
        child = _create(core, root, space_path="svc", member_name="0")
        payload = conversation_create_payload(core, child)
        assert payload["conversation"]["space_path"] == ["svc"]
        assert payload["conversation"]["member_name"] == "0"

    def test_journal_create_effect_restores_membership(self):
        core, root = _core()
        child = _create(core, root, space_path="svc", member_name="0")
        target = Core()
        for conv in (root, child):
            _effect_conversation_create(target, conversation_create_payload(core, conv))
        got = target.get_conversation_by_uid(child.uid)
        assert got.home_space == ("svc",)
        assert got.member_name == "0"

    def test_old_journal_create_effect_without_membership_falls_back_to_root(self):
        core, root = _core()
        child = _create(core, root, space_path="svc", member_name="0")
        target = Core()
        for conv in (root, child):
            effect = conversation_create_payload(core, conv)
            effect["conversation"].pop("space_path", None)
            effect["conversation"].pop("member_name", None)
            _effect_conversation_create(target, effect)
        got = target.get_conversation_by_uid(child.uid)
        assert got.home_space == ()
        assert got.member_name
