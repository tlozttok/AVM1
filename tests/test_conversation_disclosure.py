"""对话设备的披露扩展：未消费批次、last_turn.events、scheduler 集合语义。"""

import json

from avm.core import Core, _summarize_turn_events
from avm.exceptions import APIError
from avm.types import MetaDict
from persist_helpers import ScriptedLMU


def _core(responses=None):
    core = Core()
    core.mem["p"] = MetaDict(data={"provider": "default", "model": "test"}, ctrl={"type": "para"})
    core.mem["s"] = MetaDict(data={"content": "sys"}, ctrl={"type": "settingup"})
    if responses is not None:
        core.lmu = ScriptedLMU(responses)
    root = core.start("sys", "user", para_ref="$MEM.p")
    core.set_active(root.uid)
    return core, root


class TestBatchField:
    def test_batch_reports_full_pending_content(self):
        core, root = _core()
        root.user_batch.add_user_content("hello")
        root.user_batch.add_tool_response("tool result", "call_1")
        data = json.loads(core.unwrap(f"$MEM.conversations.{root.path}.batch", for_llm=False))
        assert data["user_contents"] == ["hello"]
        assert data["tool_responses"] == [
            {"content": "tool result", "tool_call_id": "call_1"}
        ]

    def test_batch_empty_is_lists(self):
        core, root = _core()
        data = json.loads(core.unwrap(f"$MEM.conversations.{root.path}.batch", for_llm=False))
        assert data == {"user_contents": [], "tool_responses": []}


class TestLastTurnEvents:
    def test_events_are_recorded_after_committed_turn(self):
        core, root = _core([
            ("", [{"call_id": "c1", "cmd_type": "memory_read", "args": {"ref": "$MEM.p"}}]),
            ("done", []),
        ])
        core.advance_conversation()
        events = json.loads(
            core.unwrap(f"$MEM.conversations.{root.path}.last_turn.events", for_llm=False)
        )
        assert events
        assert any(e["event_type"] == "memory_read" for e in events)
        summary = json.loads(
            core.unwrap(f"$MEM.conversations.{root.path}.last_turn", for_llm=False)
        )
        assert summary["events"] == events

    def test_last_turn_is_not_serialized(self):
        core, root = _core()
        root.last_turn_events = [{"event_id": "evt-1"}]
        assert "last_turn_events" not in root.to_snapshot()
        assert "last_turn_events" not in root.to_checkpoint()

    def test_failed_turn_keeps_previous_events(self):
        core, root = _core()
        root.last_turn_events = [{"marker": 1}]

        class _Fail:
            last_call = None

            def exec(self, conversation, para):
                raise APIError("boom")

        core.lmu = _Fail()
        core.set_active(root.uid)
        core.advance_conversation()
        assert root.last_turn_events == [{"marker": 1}]
        assert core.paused is True

    def test_summary_caps_count_and_field_length(self):
        events = [
            {"event_id": f"evt-{i}", "target": "x" * 300}
            for i in range(60)
        ]
        out = _summarize_turn_events(events)
        assert len(out) == 50
        assert out[0]["event_id"] == "evt-10"
        assert out[-1]["event_id"] == "evt-59"
        assert out[-1]["target"].endswith("...")


class TestSchedulerSetSemantics:
    def test_ready_is_sorted_set(self):
        core, root = _core()
        a = core.start("sys", "a")
        b = core.start("sys", "b")
        core.restore_schedule(core.active_conversation_id(), [b.uid, a.uid], core.dormant_ids())
        expected = sorted([a.path, b.path])
        assert core.unwrap("$MEM.scheduler.ready", for_llm=False) == expected
        text = core.unwrap("$MEM.scheduler")
        assert f"ready={json.dumps(expected, ensure_ascii=False)}" in text
        assert "顺序无意义" in text

    def test_dormant_is_sorted_set(self):
        core, root = _core()
        a = core.start("sys", "a")
        b = core.start("sys", "b")
        core.restore_schedule(core.active_conversation_id(), core.ready_ids(), [b.uid, a.uid])
        assert core.unwrap("$MEM.scheduler.dormant", for_llm=False) == sorted([a.path, b.path])

    def test_fields_are_tool_readable_as_json_text(self):
        from avm.instructions import MemoryReadInstruction

        core, root = _core()
        a = core.start("sys", "a")
        b = core.start("sys", "b")
        core.restore_schedule(root.uid, [b.uid, a.uid], [])

        def read(ref):
            root.user_batch.tool_responses.clear()
            MemoryReadInstruction("r", root.uid, {"ref": ref}).execute(core, root)
            return root.user_batch.tool_responses[-1].content

        assert json.loads(read("$MEM.scheduler.active")) == root.path
        assert json.loads(read("$MEM.scheduler.ready")) == sorted([a.path, b.path])
        assert json.loads(read("$MEM.scheduler.dormant")) == []
        # 宿主直接读取仍保留设备返回的原类型。
        assert core.unwrap("$MEM.scheduler.ready", for_llm=False) == sorted([a.path, b.path])
