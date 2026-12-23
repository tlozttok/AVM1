"""回合级效果日志（avm/persistence/journal.py）测试。

验收（计划 A 批次）：日志重放一致、幂等、半截日志、投递/对话生命周期/监听器的
效果可重放；全部用脚本化执行器，不调真实 API。
"""

import json
import os

import pytest

from avm.persistence.journal import Journal, JournalError
from avm.persistence.snapshot import snapshot
from persist_helpers import (
    assert_same_state, load_core, out_path, run_turns, write_image,
)

# 三轮：写内存 → 建节点并写 → 无指令（对话休眠、run 结束）
THREE_TURNS = [
    ("", [{"call_id": "c1", "cmd_type": "memory_write",
           "args": {"ref": "$MEM.src", "content": "v1"}}]),
    ("", [{"call_id": "c2", "cmd_type": "memory_make",
           "args": {"ref": "$MEM", "key": "made", "mem_type": "dict"}},
          {"call_id": "c3", "cmd_type": "memory_write",
           "args": {"ref": "$MEM.made", "content": "x"}}]),
    ("done", []),
]


def _run(image_path, responses, turns=None):
    core = load_core(image_path, responses)
    core.attach_journal(core.journal_path)
    if turns is None:
        run_turns(core, len(responses))
    else:
        run_turns(core, turns)
    return core


def _replay(image_path):
    core = load_core(image_path)
    core.attach_journal(core.journal_path)
    applied = core.replay_journal()
    return core, applied


class TestJournalFile:
    def test_append_assigns_seq_and_reads(self, tmp_path):
        journal = Journal(str(tmp_path / "j.jsonl"))
        assert journal.append({"cid": 0}) == 1
        assert journal.append({"cid": 0}) == 2
        assert journal.last_seq() == 2
        assert [r["seq"] for r in journal.read()] == [1, 2]
        assert [r["seq"] for r in journal.read(after_seq=1)] == [2]

    def test_partial_last_line_is_ignored(self, tmp_path):
        path = str(tmp_path / "j.jsonl")
        journal = Journal(path)
        journal.append({"cid": 0})
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"seq": 2, "cid": 0')  # 半行
        # 重新打开：last_seq 停在上一条提交
        reopened = Journal(path)
        assert reopened.last_seq() == 1
        assert reopened.read() == [{"cid": 0, "seq": 1}]

    @pytest.mark.parametrize("tail", [
        b'{"seq": 2', b'{"value": "\xe4\xb8', b'bad\n{"seq": 2}\n', b'{"seq": 3}\n',
    ])
    def test_invalid_suffix_cannot_hide_acknowledged_appends(self, tmp_path, tail):
        path = tmp_path / "j.jsonl"
        original = b'{"seq": 1}\n' + tail
        path.write_bytes(original)
        journal = Journal(str(path))
        assert journal.last_seq() == 1
        with pytest.raises(JournalError):
            journal.append({"cid": 1})
        assert path.read_bytes() == original
        journal.truncate(1)
        assert journal.append({"cid": 2}) == 2
        assert Journal(str(path)).read() == [{"seq": 1}, {"cid": 2, "seq": 2}]

    def test_last_record_without_newline_can_be_extended(self, tmp_path):
        path = tmp_path / "j.jsonl"
        path.write_bytes(b'{"seq": 1}')
        assert Journal(str(path)).append({"cid": 2}) == 2
        assert Journal(str(path)).read() == [{"seq": 1}, {"cid": 2, "seq": 2}]

    def test_failed_sync_requires_rescan_before_reusing_sequence(self, tmp_path, monkeypatch):
        path = str(tmp_path / "j.jsonl")
        journal = Journal(path)

        def fail_sync(fd):
            raise OSError("sync failed")

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", fail_sync)
            with pytest.raises(OSError, match="sync failed"):
                journal.append({"cid": 1})
        assert journal.last_seq() == 0
        with pytest.raises(JournalError, match="不能续写"):
            journal.append({"cid": 2})
        # flush 已写出完整的一行，重开后按实际文件分配下一个序号。
        assert Journal(path).append({"cid": 2}) == 2
        assert [r["seq"] for r in Journal(path).read()] == [1, 2]

    def test_truncate_keeps_prefix(self, tmp_path):
        journal = Journal(str(tmp_path / "j.jsonl"))
        for _ in range(3):
            journal.append({"cid": 0})
        journal.truncate(2)
        assert journal.last_seq() == 2
        assert [r["seq"] for r in journal.read()] == [1, 2]


class TestReplay:
    def test_repeated_delivery_preserves_order_and_message_boundaries(self, tmp_path):
        image = write_image(tmp_path)
        create = {"system_ref": "$MEM.programs.main", "para_ref": "$MEM.model_params"}
        calls = [
            {"call_id": "a", "cmd_type": "create_cmd",
             "args": {**create, "member_name": "one"}},
            {"call_id": "b", "cmd_type": "create_cmd",
             "args": {**create, "member_name": "two"}},
        ]
        for i, (target, text) in enumerate([("one", "a\n\nb"), ("two", "other"), ("one", "c")]):
            calls.append({"call_id": f"s{i}", "cmd_type": "send_instruction",
                          "args": {"target": target, "content": text}})
        mine = _run(image, [("", calls), ("done", []), ("first", []), ("second", [])], turns=1)
        one = mine.get_conversation_by_path("one")
        two = mine.get_conversation_by_path("two")
        assert mine.ready_ids() == [one.uid, two.uid]
        assert one.user_batch.user_contents == ["a\n\nb", "c"]
        restored, _ = _replay(image)
        assert_same_state(mine, restored)
        run_turns(mine, 3)
        history = one.messages
        assert [m.content for m in history if m.role == "user"] == ["a\n\nb", "c"]
        assert history[-1].content == "first"
        restored, _ = _replay(image)
        assert_same_state(mine, restored)

    def test_failed_make_followed_by_delete_replays(self, tmp_path):
        image = write_image(tmp_path)
        mine = _run(image, [
            ("", [{"call_id": "make", "cmd_type": "memory_make",
                   "args": {"ref": "$MEM.rows", "key": "-1", "mem_type": "str"}}]),
            ("", [{"call_id": "delete", "cmd_type": "memory_delete",
                   "args": {"ref": "$MEM.rows"}}]),
        ])
        replayed, applied = _replay(image)
        assert applied == 2
        assert "rows" not in mine.mem
        assert_same_state(mine, replayed)

    def test_replay_reproduces_end_state(self, tmp_path):
        image = write_image(tmp_path)
        mine = _run(image, THREE_TURNS)
        assert mine.mem["src"] == "v1"
        assert "made" in mine.mem

        replayed, applied = _replay(image)
        assert applied == 3
        assert replayed._journal_seq == 3
        assert_same_state(mine, replayed)

    def test_replay_is_idempotent(self, tmp_path):
        image = write_image(tmp_path)
        _run(image, THREE_TURNS)
        replayed, applied = _replay(image)
        before = snapshot(replayed)
        second = replayed.replay_journal()
        assert second == 0
        assert snapshot(replayed) == before

    def test_truncated_log_replays_previous_commit(self, tmp_path):
        image = write_image(tmp_path)
        _run(image, THREE_TURNS)
        journal_file = out_path(image, "run.journal")
        with open(journal_file, encoding="utf-8") as f:
            lines = f.readlines()
        with open(journal_file, "w", encoding="utf-8") as f:
            f.writelines(lines[:-1])

        expected = _run(image, THREE_TURNS[:2], turns=2)
        # 上面这次运行会往同一份日志追加两条新记录（seq 3/4），重放前先恢复文件
        with open(journal_file, "w", encoding="utf-8") as f:
            f.writelines(lines[:-1])

        replayed, applied = _replay(image)
        assert applied == 2
        assert replayed._journal_seq == 2
        assert_same_state(expected, replayed)

    def test_log_records_conversation_lifecycle_and_delivery(self, tmp_path):
        """create_cmd + send_instruction 的对话创建、投递、调度都能重放。"""
        responses = [
            ("", [{"call_id": "c1", "cmd_type": "create_cmd",
                   "args": {"system_ref": "$MEM.programs.main",
                            "para_ref": "$MEM.model_params",
                            "member_name": "child"}},
                  {"call_id": "c2", "cmd_type": "send_instruction",
                   "args": {"target": "child", "content": "子对话任务"}}]),
            ("parent done", []),
            ("child done", []),
        ]
        image = write_image(tmp_path)
        mine = _run(image, responses)
        assert len(mine._live_by_uid) == 2
        child = mine.get_conversation_by_path("child")
        assert [m.content for m in child.messages][-1] == "child done"

        replayed, applied = _replay(image)
        assert applied == 3
        assert len(replayed._live_by_uid) == 2
        assert_same_state(mine, replayed)

    def test_event_config_apply_and_remove_replay(self, tmp_path):
        mem = {
            "model_params": {
                "kind": "dict", "ctrl": {"type": "para"},
                "value": {"provider": {"kind": "str", "value": "default"}, "model": {"kind": "str", "value": "test-model"}},
            },
            "programs": {
                "kind": "dict", "value": {"main": {
                    "kind": "dict", "ctrl": {"type": "settingup"},
                    "value": {"content": {"kind": "str", "value": "sys"}},
                }},
            },
        }
        responses = [
            ("", [{"call_id": "c1", "cmd_type": "listen_event",
                   "args": {"action": "apply", "changes": [
                       {"op": "add", "parent": "memory_write.request", "role": "bus", "name": "audit"}]}}]),
            ("", [{"call_id": "c2", "cmd_type": "listen_event",
                   "args": {"action": "apply", "changes": [
                       {"op": "remove", "ref": "memory_write.request.audit"}]}}]),
            ("done", []),
        ]
        image = write_image(tmp_path, mem=mem)
        mine = _run(image, responses)
        assert not any(n.get("name") == "audit" for n in mine.events.tree.nodes)
        restored, _ = _replay(image)
        assert not any(n.get("name") == "audit" for n in restored.events.tree.nodes)
        assert restored.events.serialize_config() == mine.events.serialize_config()

    def test_no_journal_means_no_records(self, tmp_path):
        image = write_image(tmp_path, journal=False)
        core = load_core(image, THREE_TURNS)
        run_turns(core, 3)
        assert core.journal is None
        assert core._turn_effects == []
        assert not os.path.exists(out_path(image, "run.journal"))

    def test_detach_journal_stops_recording(self, tmp_path):
        image = write_image(tmp_path)
        core = load_core(image, THREE_TURNS)
        core.attach_journal(core.journal_path)
        run_turns(core, 1)
        assert core.journal.last_seq() == 1
        core.detach_journal()
        run_turns(core, 1)
        assert Journal(core.journal_path).last_seq() == 1


class TestApplyErrors:
    def test_missing_conversation_raises(self, tmp_path):
        from avm.persistence.journal import apply

        image = write_image(tmp_path)
        core = load_core(image, THREE_TURNS)
        core.attach_journal(core.journal_path)
        run_turns(core, 1)
        record = core.journal.read()[0]
        record["uid"] = "u-missing"
        with pytest.raises(JournalError, match="不存在"):
            apply(core, record)

    def test_unknown_effect_raises(self, tmp_path):
        from avm.persistence.journal import apply

        image = write_image(tmp_path)
        core = load_core(image, THREE_TURNS)
        core.attach_journal(core.journal_path)
        run_turns(core, 1)
        record = core.journal.read()[0]
        record["changes"] = [{"kind": "effect", "effect": {"kind": "no_such_effect"}}]
        with pytest.raises(JournalError, match="未知效果"):
            apply(core, record)


class TestSubConversationLifecycle:
    def test_create_sub_return_and_delete_replay(self, tmp_path):
        """亚对话创建 → 返回写回父批次 → 用完即删，整条链路可重放。"""
        from avm.types import ToolMessage

        responses = [
            ("", [{"call_id": "c1", "cmd_type": "create_sub",
                   "args": {"system_ref": "$MEM.programs.main",
                            "user_ref": "$MEM.src",
                            "para_ref": "$MEM.model_params"}}]),
            ("子对话结果", []),
            ("父对话收尾", []),
        ]
        image = write_image(tmp_path)
        mine = _run(image, responses)
        assert len(mine._live_by_uid) == 1
        root = next(iter(mine._live_by_uid.values()))
        tool_msgs = [m for m in root.messages if isinstance(m, ToolMessage)]
        assert tool_msgs[-1].content == "子对话结果"

        replayed, applied = _replay(image)
        assert applied == 3
        assert len(replayed._live_by_uid) == 1
        assert_same_state(mine, replayed)

    def test_close_conversation_replay(self, tmp_path):
        responses = [
            ("", [{"call_id": "c1", "cmd_type": "create_cmd",
                   "args": {"system_ref": "$MEM.programs.main",
                            "para_ref": "$MEM.model_params",
                            "member_name": "child"}}]),
            ("", [{"call_id": "c2", "cmd_type": "close_conversation",
                   "args": {"target": "child"}}]),
            ("done", []),
        ]
        image = write_image(tmp_path)
        mine = _run(image, responses)
        assert mine.get_conversation_by_path("child") is None
        assert len(mine._finished) == 1
        replayed, applied = _replay(image)
        assert applied == 3
        assert len(replayed._finished) == 1
        assert replayed.get_conversation_by_path("child") is None
        assert_same_state(mine, replayed)


class TestImagePersistenceFields:
    def test_paths_resolve_relative_to_image_dir(self, tmp_path):
        image = write_image(tmp_path)
        core = load_core(image)
        assert core.journal_path == out_path(image, "run.journal")
        assert core.snapshot_path == out_path(image, "run.snapshot.json")

    def test_bad_journal_to_is_rejected(self, tmp_path):
        from avm.image import ImageError, load_image
        from avm.core import Core
        import json as _json

        image = _json.loads(open(write_image(tmp_path), encoding="utf-8").read())
        image["journal_to"] = 3
        path = tmp_path / "bad.json"
        path.write_text(_json.dumps(image), encoding="utf-8")
        with pytest.raises(ImageError, match="journal_to"):
            load_image(Core(), str(path))

    def test_bad_snapshot_to_is_rejected(self, tmp_path):
        from avm.image import ImageError, load_image
        from avm.core import Core
        import json as _json

        image = _json.loads(open(write_image(tmp_path), encoding="utf-8").read())
        image["snapshot_to"] = ""
        path = tmp_path / "bad.json"
        path.write_text(_json.dumps(image), encoding="utf-8")
        with pytest.raises(ImageError, match="snapshot_to"):
            load_image(Core(), str(path))

    def test_restore_skips_init_and_conflicts_with_checkpoint_in(self, tmp_path):
        from avm.image import ImageError, load_image
        from avm.core import Core

        image = write_image(tmp_path)
        core = load_image(Core(), image, restore=True)
        assert core._live_by_uid == {}
        with pytest.raises(ImageError, match="不能同时使用"):
            load_image(Core(), image, restore=True, checkpoint_in="cp.json")


class TestFailedTurnsAreNotCommitted:
    def test_api_error_retry_commits_only_successful_turn(self, tmp_path):
        from avm.exceptions import APIError
        from persist_helpers import ScriptedLMU

        class FlakyLMU(ScriptedLMU):
            def __init__(self, responses):
                super().__init__(responses)
                self.fail_next = True

            def exec(self, conversation, para):
                if self.fail_next:
                    self.fail_next = False
                    raise APIError("模拟外部失败")
                return super().exec(conversation, para)

        image = write_image(tmp_path)
        core = load_core(image)
        core.lmu = FlakyLMU([
            ("", [{"call_id": "c1", "cmd_type": "memory_write",
                   "args": {"ref": "$MEM.src", "content": "v1"}}]),
            ("done", []),
        ])
        core.api_error_policy = lambda error, attempt: "retry"
        core.attach_journal(core.journal_path)
        run_turns(core, 2)

        records = core.journal.read()
        assert [record["seq"] for record in records] == [1, 2]
        effects = [
            change["effect"] for change in records[0]["changes"]
            if change["kind"] == "effect"
        ]
        assert effects[0]["kind"] == "memory_set"

        replayed, applied = _replay(image)
        assert applied == 2
        assert_same_state(core, replayed)


class TestReservedConversationRecord:
    """保留对话（cid -1）的回合：按普通回合重放，对话随快照/日志恢复。"""

    def test_operator_turn_replays_into_reserved_conversation(self, tmp_path):
        from avm.console import OperatorChannel
        from avm.core import PANEL_UID

        image = write_image(tmp_path)
        core = load_core(image)
        core.attach_journal(core.journal_path)
        channel = OperatorChannel()
        channel.submit_action({
            "tool": "memory_write",
            "arguments": {"ref": "$MEM.dst", "content": "hi"},
        })
        panel = core.bind_console_conversation(channel)
        assert panel.uid == PANEL_UID
        core.set_active(panel.uid)
        core.advance_conversation()

        records = core.journal.read()
        assert len(records) == 1
        assert records[0]["uid"] == PANEL_UID

        restored = load_core(image)
        restored.attach_journal(restored.journal_path)
        assert restored.replay_journal() == 1
        assert restored.mem["dst"] == "hi"
        conv = restored.get_conversation(PANEL_UID)
        assert conv is not None and restored.is_hidden_uid(PANEL_UID)
        assert conv.attrs.get("hidden") == "1", "补建出来的保留对话要带宿主隐藏标记"

    def test_reserved_conversation_survives_snapshot_and_journal_tail(self, tmp_path):
        import json as _json

        from avm.console import OperatorChannel
        from avm.core import Core, PANEL_UID
        from avm.image import load_image

        image = write_image(tmp_path)
        core = load_core(image)
        core.attach_journal(core.journal_path)
        channel = OperatorChannel()
        panel = core.bind_console_conversation(channel)
        assert panel.uid == PANEL_UID

        def act(ref, value):
            channel.submit_action({
                "tool": "memory_write",
                "arguments": {"ref": ref, "content": value},
            })
            core.set_active(panel.uid)
            core.advance_conversation()

        act("$MEM.dst", "in-snapshot")
        snap_path = tmp_path / "snap.json"
        snap_path.write_text(_json.dumps(snapshot(core), ensure_ascii=False), encoding="utf-8")
        act("$MEM.dst", "in-tail")

        restored = load_image(Core(), image, restore=True)
        restored.attach_journal(restored.journal_path)
        restored.restore_from(str(snap_path))
        assert restored.mem["dst"] == "in-snapshot"
        assert restored.replay_journal() == 1
        assert restored.mem["dst"] == "in-tail"
        conv = restored.get_conversation(PANEL_UID)
        assert conv is not None and restored.is_hidden_uid(PANEL_UID)
        assert conv.attrs.get("hidden") == "1", "补建出来的保留对话要带宿主隐藏标记"


FOUR_TURNS = [
    ("", [{"call_id": "c1", "cmd_type": "memory_write",
           "args": {"ref": "$MEM.src", "content": "v1"}}]),
    ("", [{"call_id": "c2", "cmd_type": "memory_write",
           "args": {"ref": "$MEM.src", "content": "v2"}}]),
    ("", [{"call_id": "c3", "cmd_type": "memory_write",
           "args": {"ref": "$MEM.src", "content": "v3"}}]),
    ("done", []),
]


def _image_with_snapshot_every(tmp_path, every):
    image = write_image(tmp_path)
    with open(image, encoding="utf-8") as f:
        doc = json.load(f)
    doc.setdefault("meta", {})["snapshot_every"] = every
    with open(image, "w", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False)
    return image


class TestRecordShape:
    def test_records_are_ordered_changes(self, tmp_path):
        image = write_image(tmp_path)
        core = _run(image, THREE_TURNS)
        records = core.journal.read()
        assert records
        allowed_kinds = {"message", "effect", "batch", "scheduler"}
        scheduler_keys = {
            "kind", "active", "ready_add", "ready_remove", "dormant_add",
            "dormant_remove", "finished_add", "finished_remove",
            "activation_instructions",
        }
        for record in records:
            assert record["v"] == 6
            for legacy in ("history", "call", "batch", "scheduler", "effects"):
                assert legacy not in record
            assert isinstance(record["changes"], list)
            for change in record["changes"]:
                assert change["kind"] in allowed_kinds
                if change["kind"] == "scheduler":
                    assert set(change) <= scheduler_keys
            assert any(c["kind"] in ("message", "effect") for c in record["changes"])

    def test_old_format_record_is_rejected(self, tmp_path):
        image = write_image(tmp_path)
        core = load_core(image)
        core.attach_journal(core.journal_path)
        core.journal.append({"cid": 0, "history": [], "effects": []})
        with pytest.raises(JournalError, match="不支持的记录版本"):
            core.replay_journal()

    def test_v2_record_is_rejected(self, tmp_path):
        image = write_image(tmp_path)
        core = load_core(image)
        core.attach_journal(core.journal_path)
        core.journal.append({"v": 2, "generation": 1, "cid": 0, "changes": []})
        with pytest.raises(JournalError, match="不支持的记录版本"):
            core.replay_journal()


class TestDeviceMountReplay:
    def test_mount_effect_without_sha256_is_rejected(self, tmp_path):
        from avm.persistence.journal import apply

        image = write_image(tmp_path)
        core = load_core(image)
        started = core.start("sys", "user", para_ref="$MEM.model_params")
        record = {
            "v": 6, "generation": 1, "seq": 1, "uid": started.uid,
            "changes": [{"kind": "effect", "effect": {
                "kind": "device_mount", "mount": "echo",
                "spec": {"path": "echo.py", "class": "EchoDevice", "args": {}},
            }}],
        }
        with pytest.raises(JournalError, match="sha256"):
            apply(core, record)


class TestPeriodicSnapshot:
    def test_snapshot_written_every_n_committed_turns(self, tmp_path):
        from avm.persistence.snapshot import read_snapshot

        image = _image_with_snapshot_every(tmp_path, 2)
        core = load_core(image, FOUR_TURNS)
        core.attach_journal(core.journal_path)
        run_turns(core, 4)
        doc = read_snapshot(core.snapshot_path)
        assert doc["seq"] == 4
        assert core.journal.last_seq() == 4

    def test_snapshot_plus_tail_replays_to_same_state(self, tmp_path):
        image = write_image(tmp_path)
        core = load_core(image, FOUR_TURNS)
        core.attach_journal(core.journal_path)
        run_turns(core, 2)
        snap_path = str(tmp_path / "snap.json")
        core.snapshot_to(snap_path)
        run_turns(core, 2)

        restored = load_core(image)
        restored.restore_from(snap_path)
        restored.attach_journal(restored.journal_path)
        assert restored.replay_journal() == 2
        assert_same_state(core, restored)
        assert restored._journal_seq == core._journal_seq


def _user_image(tmp_path):
    """根对话（LLM 脚本） + 一个用户态程序节点：用于动态授予根的日志测试。"""
    mem = {
        "model_params": {
            "kind": "dict", "ctrl": {"type": "para"},
            "value": {"provider": {"kind": "str", "value": "default"}, "model": {"kind": "str", "value": "test-model"}},
        },
        "programs": {"kind": "dict", "value": {
            "main": {
                "kind": "dict", "ctrl": {"type": "settingup"},
                "value": {"content": {"kind": "str", "value": "sys"}},
            },
            "worker": {
                "kind": "dict", "ctrl": {"type": "settingup"},
                "value": {
                    "content": {"kind": "str", "value": "worker sys"},
                    "caps": {"kind": "dict", "value": {
                        "mode": {"kind": "str", "value": "user"},
                    }},
                },
            },
        }},
        "src": {"kind": "str", "value": "hello"},
    }
    return write_image(tmp_path, mem=mem)


CREATE_AND_GRANT = [
    ("", [
        {"call_id": "c1", "cmd_type": "create_cmd",
         "args": {"system_ref": "$MEM.programs.worker",
                  "para_ref": "$MEM.model_params",
                  "member_name": "worker"}},
        {"call_id": "c2", "cmd_type": "memory_make",
         "args": {"ref": "$MEM", "key": "workdirs", "mem_type": "dict"}},
        {"call_id": "c3", "cmd_type": "memory_make",
         "args": {"ref": "$MEM.workdirs", "key": "w0", "mem_type": "dict"}},
        {"call_id": "c4", "cmd_type": "memory_write",
         "args": {"ref": "$MEM.control",
                  "content": json.dumps({
                      "action": "set_conversation_roots", "path": "worker",
                      "roots": {"work": "$MEM.workdirs.w0"},
                  })}},
    ]),
    ("done", []),
]

REMOVE_GRANT = [
    CREATE_AND_GRANT[0],
    ("", [{"call_id": "c5", "cmd_type": "memory_write",
           "args": {"ref": "$MEM.control",
                    "content": json.dumps({
                        "action": "set_conversation_roots", "path": "worker", "roots": {},
                    })}}]),
    ("done", []),
]


CONTROL_ACTIONS = [
    ("", [
        {"call_id": "c1", "cmd_type": "create_cmd",
         "args": {"system_ref": "$MEM.programs.worker",
                  "para_ref": "$MEM.model_params",
                  "member_name": "worker"}},
        {"call_id": "c2", "cmd_type": "memory_write",
         "args": {"ref": "$MEM.control", "content": json.dumps({
             "action": "set_conversation_groups", "path": "worker",
             "groups": ["worker"],
         })}},
        {"call_id": "c3", "cmd_type": "memory_write",
         "args": {"ref": "$MEM.control", "content": json.dumps({
             "action": "set_conversation_meta", "path": "worker",
             "meta": {"role": "admin"},
         })}},
        {"call_id": "c4", "cmd_type": "memory_write",
         "args": {"ref": "$MEM.control", "content": json.dumps({
             "action": "replace_root_registry", "roots": {"lib": "$MEM.src"},
         })}},
    ]),
    ("done", []),
]


def _effects(image_path):
    out = []
    for record in Journal(out_path(image_path, "run.journal")).read():
        for change in record.get("changes") or []:
            if change.get("kind") == "effect":
                out.append(change["effect"])
    return out


class TestControlActionsReplay:
    def test_groups_attrs_and_root_registry_replay(self, tmp_path):
        image = _user_image(tmp_path)
        mine = _run(image, CONTROL_ACTIONS)
        child = mine.get_conversation_by_path("worker")
        assert child.caps.groups == ("worker",)
        assert child.attrs == {"role": "admin"}
        assert mine.root_registry == {"lib": ("src",)}

        kinds = [e["kind"] for e in _effects(image)]
        assert "conversation_groups" in kinds
        assert "conversation_attrs" in kinds
        assert "root_registry" in kinds

        replayed, applied = _replay(image)
        assert applied == 2
        assert replayed.get_conversation_by_path("worker").caps.groups == ("worker",)
        assert replayed.get_conversation_by_path("worker").attrs == {"role": "admin"}
        assert replayed.root_registry == {"lib": ("src",)}
        assert_same_state(mine, replayed)


class TestConversationRootsReplay:
    def test_grant_effect_recorded_and_replays_from_log_only(self, tmp_path):
        image = _user_image(tmp_path)
        mine = _run(image, CREATE_AND_GRANT)
        child = mine.get_conversation_by_path("worker")
        assert child.caps.roots["work"] == ("workdirs", "w0")

        roots_effects = [e for e in _effects(image) if e["kind"] == "conversation_roots"]
        assert roots_effects == [{
            "kind": "conversation_roots", "uid": child.uid,
            "roots": {"work": ["workdirs", "w0"]},
        }]

        # 只靠日志恢复：不读快照
        replayed, applied = _replay(image)
        assert applied == 2
        assert replayed.get_conversation_by_path("worker").caps.roots["work"] == ("workdirs", "w0")
        assert "w0" in replayed.mem["workdirs"]
        assert_same_state(mine, replayed)

    def test_removal_effect_replays(self, tmp_path):
        image = _user_image(tmp_path)
        mine = _run(image, REMOVE_GRANT)
        assert "work" not in mine.get_conversation_by_path("worker").caps.roots
        roots_effects = [e for e in _effects(image) if e["kind"] == "conversation_roots"]
        assert [e["roots"] for e in roots_effects] == [
            {"work": ["workdirs", "w0"]}, {},
        ]

        replayed, applied = _replay(image)
        assert applied == 3
        assert "work" not in replayed.get_conversation_by_path("worker").caps.roots
        assert replayed.get_conversation_by_path("worker").caps.roots["caps"][0] == "caps"
        assert_same_state(mine, replayed)


class TestJournalSyncPolicy:
    def test_default_syncs_each_append(self, tmp_path, monkeypatch):
        path = str(tmp_path / "j.jsonl")
        journal = Journal(path)
        calls = []
        monkeypatch.setattr(os, "fsync", lambda fd: calls.append(fd))
        assert journal.append({"cid": 0}) == 1
        assert journal.append({"cid": 0}) == 2
        assert len(calls) == 2
        assert journal.last_seq() == 2
        assert journal.durable_seq() == 2

    def test_batch_syncs_every_n_appends(self, tmp_path, monkeypatch):
        path = str(tmp_path / "j.jsonl")
        journal = Journal(path, sync="batch", sync_turns=3)
        calls = []
        monkeypatch.setattr(os, "fsync", lambda fd: calls.append(fd))
        for _ in range(7):
            journal.append({"cid": 0})
        assert len(calls) == 2  # 第 3、6 次
        assert journal.last_seq() == 7
        assert journal.durable_seq() == 6
        journal.sync()
        assert len(calls) == 3
        assert journal.durable_seq() == 7

    def test_batch_sync_tail_is_readable_after_reopen(self, tmp_path):
        path = str(tmp_path / "j.jsonl")
        journal = Journal(path, sync="batch", sync_turns=10)
        for _ in range(3):
            journal.append({"cid": 0})
        reopened = Journal(path)
        assert reopened.last_seq() == 3
        assert [record["seq"] for record in reopened.read()] == [1, 2, 3]

    def test_snapshot_to_syncs_batch_journal_first(self, tmp_path):
        from avm.persistence.snapshot import read_snapshot

        image = write_image(tmp_path)
        core = load_core(image, THREE_TURNS)
        core.journal_sync = "batch"
        core.journal_sync_turns = 10
        core.attach_journal(core.journal_path)
        run_turns(core, 1)
        assert core.journal.last_seq() == 1
        assert core.journal.durable_seq() == 0
        target = str(tmp_path / "snap.json")
        core.snapshot_to(target)
        assert core.journal.durable_seq() == 1
        assert read_snapshot(target)["seq"] == 1

    def test_snapshot_is_not_written_when_batch_sync_fails(self, tmp_path, monkeypatch):
        image = write_image(tmp_path)
        core = load_core(image, THREE_TURNS)
        core.journal_sync = "batch"
        core.journal_sync_turns = 10
        core.attach_journal(core.journal_path)
        run_turns(core, 1)
        target = tmp_path / "snap.json"

        def fail_sync(fd):
            raise OSError("sync failed")

        monkeypatch.setattr(os, "fsync", fail_sync)
        with pytest.raises(OSError, match="sync failed"):
            core.snapshot_to(str(target))
        assert not target.exists()

    def test_record_at_reads_one_record(self, tmp_path):
        journal = Journal(str(tmp_path / "j.jsonl"))
        for index in range(3):
            journal.append({"cid": 0, "marker": index})
        assert journal.record_at(2)["marker"] == 1
        assert journal.record_at(1)["marker"] == 0
        assert journal.record_at(0) is None
        assert journal.record_at(4) is None

    def test_iter_records_after_seq_reads_only_tail(self, tmp_path, monkeypatch):
        path = str(tmp_path / "j.jsonl")
        journal = Journal(path)
        for index in range(3):
            journal.append({"cid": 0, "marker": index})
        calls = []
        real_loads = json.loads

        def counting_loads(value):
            calls.append(value)
            return real_loads(value)

        monkeypatch.setattr("avm.persistence.journal.json.loads", counting_loads)
        assert [record["marker"] for record in journal.iter_records(2)] == [2]
        assert len(calls) == 1
        assert [record["marker"] for record in journal.iter_records(0)] == [0, 1, 2]


def test_writable_reopen_confirms_readable_prefix(tmp_path, monkeypatch):
    path = str(tmp_path / "j.jsonl")
    journal = Journal(path, sync="batch", sync_turns=10)
    journal.append({"cid": 0})
    journal.append({"cid": 0})
    calls = []
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append(fd))

    reopened = Journal(path, sync="batch", sync_turns=10)

    assert calls, "可写重开应先同步已有前缀"
    assert reopened.last_seq() == 2
    assert reopened.durable_seq() == 2


def test_read_only_reopen_does_not_write(tmp_path, monkeypatch):
    path = str(tmp_path / "j.jsonl")
    Journal(path).append({"cid": 0})
    calls = []
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append(fd))

    reader = Journal(path, writable=False)

    assert calls == []
    assert reader.durable_seq() == 1


def test_reopen_sync_failure_keeps_durable_zero(tmp_path, monkeypatch):
    path = str(tmp_path / "j.jsonl")
    Journal(path, sync="batch", sync_turns=10).append({"cid": 0})

    def fail(fd):
        raise OSError("sync failed")

    monkeypatch.setattr(os, "fsync", fail)
    reopened = Journal(path, sync="batch", sync_turns=10)

    assert reopened.durable_seq() == 0
    with pytest.raises(JournalError, match="不能续写"):
        reopened.append({"cid": 0})


def test_normal_exit_syncs_journal_without_snapshot(tmp_path, monkeypatch):
    from avm.core import Core
    from avm.persistence.boot import write_snapshot

    calls = []
    core = Core()
    core.journal = Journal(str(tmp_path / "j.jsonl"), sync="batch", sync_turns=10)
    core.journal.append({"cid": 0})
    assert core.journal.durable_seq() == 0
    core.snapshot_path = None
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append(fd))

    assert write_snapshot(core) is None
    assert calls and core.journal.durable_seq() == 1
