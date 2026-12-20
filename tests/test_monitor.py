"""变量监测器测试：帧序列、diff、trail、环形上限、全文文件、异常路径"""

import os

import pytest

from avm.core import Core, _build_conversation
from avm.exceptions import MemoryKeyNotFoundError
from avm.monitor import Monitor
from avm.types import MetaDict
from types import SimpleNamespace


class MockLMU:
    def __init__(self, responses=None):
        self.responses = list(responses) if responses else []
        self.call_index = 0
        self.last_call = None

    def _next(self, *args):
        if self.call_index >= len(self.responses):
            raise RuntimeError(f"MockLMU 第 {self.call_index} 次调用没有预设响应")
        resp = self.responses[self.call_index]
        self.call_index += 1
        if callable(resp):
            return resp(*args)
        return resp

    def exec(self, conversation, para):
        return self._next(conversation, para)


def _seed(mem, ref, value):
    """测试夹具：先 make 建链再写（memory_write 不再建节点）。"""
    try:
        return mem.set(ref, value)
    except MemoryKeyNotFoundError:
        parent, _, key = ref.rpartition(".")
        mem.make(parent, key, "str")
        return mem.set(ref, value)


def make_core(responses=None):
    core = Core()
    if responses is not None:
        core.lmu = MockLMU(responses)
    return core


def _new_root(core):
    core.mem["model_params"] = MetaDict(data={"provider": "default", "model": "test"}, ctrl={"type": "para"})
    return core.start("sys", "hello")


def _with_last_call(core, result="ok", messages=None, tool_calls=None, error=None):
    core.lmu.last_call = {
        "model": "test",
        "messages": messages or [{"role": "user", "content": "full request text"}],
        "result": result,
        "tool_calls": tool_calls or [],
        "elapsed_ms": 12.5,
        "error": error,
    }


class TestFrameSequence:
    def test_run_records_baseline_and_advance_frames(self):
        core = make_core([("done", [], None)])
        root = _new_root(core)
        core.run()

        frames = core.monitor.frames()
        assert [f.seq for f in frames] == [0, 1]
        assert frames[0].sched["active_uid"] == root.uid   # 基线：启动后第一轮推进前
        assert frames[1].sched["active_uid"] is None  # 推进后对话完成

    def test_frame_after_advance_captures_new_batch(self):
        """一次对话推进后，某个对话多了一个输入 —— 帧的 batch 应可见"""
        core = make_core([
            (None, [{"call_id": "tc1", "cmd_type": "memory_write", "args": {"ref": "$MEM.out", "content": "x"}}], None),
        ])
        _seed(core.mem, "$MEM.out", "")
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)

        core.advance_conversation()

        f = core.monitor.frame(1)
        assert f.conversations[root.uid]["batch"]["tool_responses"] == ["Success set: $MEM.out"]
        assert f.sched["active_uid"] == root.uid  # 无 create，对话保持活跃

    def test_ring_buffer_limit(self):
        core = make_core()
        core.monitor = Monitor(max_frames=3)
        for _ in range(5):
            core.monitor.record_baseline(core)

        frames = core.monitor.frames()
        assert len(frames) == 3
        assert [f.seq for f in frames] == [2, 3, 4]

    def test_conversation_state_derivation(self):
        core = make_core([
            (None, [{"call_id": "c", "cmd_type": "create_cmd", "args": {"system_ref": "$MEM.s", "para_ref": "$MEM.p"}}], None),
        ])
        root = _new_root(core)
        core.mem["s"] = MetaDict(data={"content": "x"}, ctrl={"type": "settingup"})
        core.mem["p"] = MetaDict(data={"provider": "default", "model": "test"}, ctrl={"type": "para"})
        core._pick_next_active()
        core.monitor.record_baseline(core)

        core.advance_conversation()
        child = next(c for c in core.conversations.values() if c.uid != root.uid)

        f = core.monitor.frame(1)
        assert f.conversations[root.uid]["state"] == "active"   # 父保持活跃
        assert f.conversations[child.uid]["state"] == "dormant"  # 子对话休眠等待指令
        assert child.uid in f.sched["dormant_uids"]


class TestQuery:
    def test_trail(self):
        core = make_core([("done", [], None)])
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        assert core.monitor.trail("sched.active_uid") == [(0, root.uid), (1, None)]
        assert core.monitor.trail(f"conversations.{root.uid}.msgs") == [(0, 2), (1, 2)]

    def test_diff_between_frames(self):
        core = make_core([
            (None, [{"call_id": "tc1", "cmd_type": "memory_write", "args": {"ref": "$MEM.out", "content": "x"}}], None),
        ])
        _seed(core.mem, "$MEM.out", "")
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        d = core.monitor.diff(0, 1)
        assert (f"conversations.{root.uid}.batch.tool_responses", ([], ["Success set: $MEM.out"])) in d.items()

    def test_diff_missing_frame_raises(self):
        core = make_core()
        with pytest.raises(KeyError):
            core.monitor.diff(0, 99)

    def test_find(self):
        core = make_core([("done", [], None)])
        root = _new_root(core)
        core.run()

        finished = core.monitor.find(lambda f: f.sched["active_uid"] is None)
        assert len(finished) == 1
        assert finished[0].seq == 1

    def test_lmu_fields_from_last_call(self):
        core = make_core([("ok", [], None)])
        _with_last_call(core, result="answer", tool_calls=[{"cmd_type": "memory_read", "call_id": "tc1", "args": {"ref": "$MEM.x"}}])
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        f = core.monitor.frame(1)
        assert f.lmu["result"] == "answer"
        assert f.lmu["elapsed_ms"] == 12.5
        assert f.lmu["tool_calls"][0]["cmd_type"] == "memory_read"


class TestTruncation:
    def test_result_truncated(self):
        core = make_core([("x" * 500, [], None)])
        _with_last_call(core, result="x" * 500)
        core.monitor = Monitor(max_item_len=10)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        assert core.monitor.frame(1).lmu["result"] == "x" * 10 + "..."

    def test_batch_content_truncated(self):
        core = make_core([
            (None, [{"call_id": "tc1", "cmd_type": "memory_write", "args": {"ref": "$MEM.out", "content": "y"}}], None),
        ])
        _seed(core.mem, "$MEM.out", "")
        core.monitor = Monitor(max_item_len=8)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        resp = core.monitor.frame(1).conversations[root.uid]["batch"]["tool_responses"]
        assert resp == ["Success " + "..."]  # "Success set: $MEM.out" 截断为 8 字符


class TestExceptionPath:
    def test_exception_propagates_and_records_error_frame(self):
        class BoomLMU(MockLMU):
            def exec(self, conversation, para):
                raise RuntimeError("API failed")

        core = make_core()
        core.lmu = BoomLMU()
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)

        with pytest.raises(RuntimeError):
            core.advance_conversation()

        f = core.monitor.frame(1)
        assert "API failed" in f.lmu["error"]
        assert f.sched["active_uid"] == root.uid  # 崩溃点状态保留

    def test_real_lmu_last_call_captured_on_api_error(self):
        """真实 LMU.exec：API 抛异常 → last_call 记录请求全文；内置策略重试后暂停

        没装 api_error_policy 时走内核内置策略：网络类失败归 other，重试到上限后
        暂停执行（run() 在安全点返回），不再抛 RunnerStop。
        """
        class FakeCompletions:
            @staticmethod
            def create(**kwargs):
                raise ConnectionError("network down")

        class FakeChat:
            completions = FakeCompletions

        class FakeClient:
            chat = FakeChat

        from avm.core import LMU

        lmu = LMU()
        lmu._client = FakeClient
        core = make_core()
        core.lmu = lmu
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)

        core.advance_conversation()
        assert core.paused is True
        assert core.pause_category == "other"
        assert "ConnectionError: network down" in core.pause_reason

        assert lmu.last_call["error"] == "ConnectionError: network down"
        assert lmu.last_call["messages"][-1]["role"] == "user"
        assert core.monitor.frame(1).lmu["error"] == "ConnectionError: network down"

    def test_reasoning_recorded_like_result(self):
        """真实 LMU.exec：reasoning_content 与 result 一样进帧（同截断策略）"""
        class FakeCompletions:
            @staticmethod
            def create(**kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content="final",
                    reasoning_content="链式思考内容链式思考内容",
                    tool_calls=None,
                ))])

        class FakeChat:
            completions = FakeCompletions

        class FakeClient:
            chat = FakeChat

        from avm.core import LMU

        lmu = LMU()
        lmu._client = FakeClient
        core = make_core()
        core.lmu = lmu
        core.monitor = Monitor(max_item_len=8)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)

        core.advance_conversation()

        f = core.monitor.frame(1)
        assert f.lmu["result"] == "final"
        assert f.lmu["reasoning"] == "链式思考内容链式..."

    def test_plm_executor_last_call_recorded_in_frame(self):
        """Python 对话执行后，监测器帧记录 PLM 执行器的 last_call（result/tool_calls）"""
        core = make_core()
        core.mem["prog"] = MetaDict(data={"content": ""}, ctrl={"type": "python"})
        core.mem["p"] = MetaDict(data={"model": "plm.simple"}, ctrl={"type": "para"})
        root = _build_conversation(core, "$MEM.prog", "$MEM.p", parent=None, is_sub=False)
        root.append_user_message("6 * 7")
        core.add_ready(root.uid)
        core.set_active(root.uid)
        core.monitor.record_baseline(core)

        core.advance_conversation()

        f = core.monitor.frame(1)
        assert f.lmu["result"] == "42"
        assert f.lmu["tool_calls"] == []


class TestTranscript:
    def test_transcript_sections_and_full_text(self, tmp_path):
        path = os.path.join(tmp_path, "t.txt")
        core = make_core([("ok", [], None)])
        _with_last_call(
            core,
            result="full response text",
            messages=[{"role": "user", "content": "full request text"}],
        )
        core.monitor = Monitor(transcript_path=path)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        text = open(path, encoding="utf-8").read()
        assert "===== FRAME 1 =====" in text
        assert "full request text" in text
        assert "full response text" in text

    def test_transcript_error_section(self, tmp_path):
        path = os.path.join(tmp_path, "t.txt")
        core = make_core([("ok", [], None)])
        _with_last_call(core, result=None, error="APIConnectionError: boom")
        core.monitor = Monitor(transcript_path=path)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)
        core.advance_conversation()

        text = open(path, encoding="utf-8").read()
        assert "--- error ---" in text
        assert "APIConnectionError: boom" in text

    def test_transcript_append_multiple_sections(self, tmp_path):
        path = os.path.join(tmp_path, "t.txt")
        core = make_core([
            (None, [{"call_id": "tc1", "cmd_type": "memory_write", "args": {"ref": "$MEM.a", "content": "1"}}], None),
            (None, [{"call_id": "tc2", "cmd_type": "memory_write", "args": {"ref": "$MEM.b", "content": "2"}}], None),
        ])
        core.monitor = Monitor(transcript_path=path)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)

        for i in range(2):
            _with_last_call(core, result=f"resp{i}")
            core.advance_conversation()

        text = open(path, encoding="utf-8").read()
        assert text.count("===== FRAME") == 2
        assert "===== FRAME 1 =====" in text
        assert "===== FRAME 2 =====" in text

    def test_no_transcript_without_last_call(self, tmp_path):
        path = os.path.join(tmp_path, "t.txt")
        core = make_core([("ok", [], None)])
        core.monitor = Monitor(transcript_path=path)
        root = _new_root(core)
        core._pick_next_active()
        core.advance_conversation()

        assert not os.path.exists(path)


    def test_transcript_serialize_failure_degrades_without_raising(self, tmp_path, capsys):
        """序列化失败必须降级成占位，并且绝不能让 record() 抛异常。

        这里曾经漏写 `import sys`：降级分支里的 print(..., file=sys.stderr)
        自己抛 NameError，于是"观测面不得成为内核退出路径"这条约定被降级
        路径本身违反了——越是出错的时候越会崩。
        """
        path = os.path.join(tmp_path, "t.txt")
        core = make_core([("ok", [], None)])
        core.monitor = Monitor(transcript_path=path)
        root = _new_root(core)
        core._pick_next_active()
        core.monitor.record_baseline(core)

        # object() 不能 JSON 序列化，用来命中 messages 那一次 dumps 的降级分支
        _with_last_call(core, messages=[{"role": "user", "content": object()}])
        core.advance_conversation()

        err = capsys.readouterr().err
        assert "监测全文序列化失败" in err
        text = open(path, encoding="utf-8").read()
        assert "===== FRAME 1 =====" in text
        assert "<序列化失败" in text
