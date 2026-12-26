"""Python 执行器接入 Core 的集成测试：创建计算器对话 → 发送表达式 → 返回结果"""

from avm.core import Core
from avm.types import MetaDict


class MockLMU:
    def __init__(self, responses=None):
        self.responses = list(responses) if responses else []
        self.call_index = 0

    def exec(self, conversation, para):
        if self.call_index >= len(self.responses):
            raise RuntimeError(f"MockLMU 第 {self.call_index} 次调用没有预设响应")
        resp = self.responses[self.call_index]
        self.call_index += 1
        return resp


def _batch(core, cid):
    conv = core._live_by_uid[cid]
    return [(r.content, r.tool_call_id) for r in conv.user_batch.tool_responses]


def _setup():
    core = Core()
    core.mem["model_params"] = MetaDict(data={"provider": "default", "model": "gpt-4o-mini"}, ctrl={"type": "para"})
    core.mem["calc_program"] = MetaDict(data={"name": "calc", "content": ""}, ctrl={"type": "python"})
    core.mem["calc_params"] = MetaDict(data={"model": "plm.simple"}, ctrl={"type": "para"})
    root = core.start("sys", "hello", "$MEM.model_params")
    root.name = "init"
    core.restore_schedule(core.active_conversation_id(), [], core.dormant_ids())
    core.set_active(root.uid)
    return core, root


def test_create_cmd_then_send_instruction_flow():
    core, root = _setup()
    core.lmu = MockLMU([
        (None, [{"call_id": "cc", "cmd_type": "create_cmd", "args": {"system_ref": "$MEM.calc_program", "para_ref": "$MEM.calc_params", "member_name": "calc"}}], None),
        (None, [{"call_id": "si", "cmd_type": "send_instruction", "args": {"target": "calc", "content": "2 + 3"}}], None),
        ("done", [], None),
    ])

    # root: create_cmd → 计算器对话休眠（Python 执行器已接入），root 保持活跃
    core.advance_conversation()
    calc = core.get_conversation_by_path("calc")
    assert calc.para_ref == "$MEM.calc_params"
    assert calc.messages[0].content == ""  # calc_program 节点的 content 作为系统提示词
    assert ("Success created: calc", "cc") in _batch(core, root.uid)
    assert core.active_conversation_id() == root.uid

    # root: send_instruction（简单投递）→ 计算器唤醒进就绪，root 收到确认、继续执行
    core.advance_conversation()
    assert core.active_conversation_id() == root.uid
    assert root.uid not in core.dormant_ids()
    assert ("已投递到 calc", "si") in _batch(core, root.uid)
    assert calc.uid in core.ready_ids()

    # root: 无工具收尾 → 休眠，计算器被调度
    core.advance_conversation()
    assert core.active_conversation_id() == calc.uid
    assert root.uid in core.dormant_ids()

    # 计算器（SimplePLM）把收到的内容直接当表达式求值：输出 5，无工具调用 → 交互结束休眠
    core.advance_conversation()
    assert calc.uid in core._executors  # PLM 执行器由 Core 按 uid 惰性创建并缓存
    assert core.active_conversation_id() is None  # 计算器输出结果后休眠，无返回、无唤醒
    assert calc.uid in core.dormant_ids()

    # 没有 return_result：结果不自动回传给 root（root 的 batch 已随其收尾轮清空，无"5"投递）
    assert _batch(core, root.uid) == []


def test_llm_conversation_uses_core_lmu():
    """普通 LLM 对话仍走 core.lmu（executor 为 None）"""
    core, root = _setup()
    recorded = []

    class RecordingLMU(MockLMU):
        def exec(self, conversation, para):
            recorded.append((conversation.uid, para.get("model")))
            return "ok", [], conversation

    core.lmu = RecordingLMU()
    core.advance_conversation()
    assert recorded == [(root.uid, "gpt-4o-mini")]  # root 用自己的 para_ref
    assert core.active_conversation_id() is None


def test_python_conversation_wrong_model_rejected_at_creation():
    """Python 程序的 model 不是 PLM 注册名：在创建时就报错，不静默回退到 lmu。

    2026-10-16 起这条走模型目录的命名空间校验（输入边界），不再等第一次推理。
    """
    core, root = _setup()
    core.mem["calc_params"] = MetaDict(data={"provider": "default", "model": "not_a_plm"}, ctrl={"type": "para"})
    core.lmu = MockLMU([
        (None, [{"call_id": "cc", "cmd_type": "create_cmd", "args": {"system_ref": "$MEM.calc_program", "para_ref": "$MEM.calc_params"}}], None),
    ])

    core.advance_conversation()  # root: create_cmd
    assert core.get_conversation(1) is None, "校验失败不得创建对话"
    (content, call_id), = _batch(core, root.uid)
    assert content.startswith("Illegal:") and "不是 PLM 注册名" in content
    assert call_id == "cc"


def test_python_conversation_model_changed_after_creation_skips():
    """创建后把 para 的 model 改成非法值：记录监测帧与配置失败，跳过该对话。"""
    core, root = _setup()
    core.lmu = MockLMU([
        (None, [{"call_id": "cc", "cmd_type": "create_cmd", "args": {"system_ref": "$MEM.calc_program", "para_ref": "$MEM.calc_params", "member_name": "calc"}}], None),
    ])
    core.advance_conversation()  # root: create_cmd → 计算器就绪
    calc = core.get_conversation_by_path("calc")
    assert calc.is_python is True
    # 创建时 para 是合法的 plm.simple；创建后把 model 改坏，执行器缓存还没建立
    core.mem.set("$MEM.calc_params.model", "not_a_plm")

    core.monitor.record_baseline(core)
    before = len(core.monitor.frames())
    core.set_active(calc.uid)
    core.advance_conversation()
    frames = core.monitor.frames()
    assert len(frames) == before + 1, "错误应当留下监测帧"
    assert "PLM_REGISTRY" in frames[-1].lmu["error"]
    assert calc.last_api_error["category"] == "config_invalid"
    assert "PLM_REGISTRY" in calc.last_api_error["message"]
    assert calc.uid in core.dormant_ids()


def test_python_conversation_missing_para_skips_and_schedules_next():
    """运行期删掉 para：跳过该对话，不结束进程，其他就绪对话继续被调度。"""
    core, root = _setup()
    core.lmu = MockLMU([
        (None, [{"call_id": "cc", "cmd_type": "create_cmd", "args": {"system_ref": "$MEM.calc_program", "para_ref": "$MEM.calc_params", "member_name": "calc"}}], None),
    ])
    core.advance_conversation()
    calc = core.get_conversation_by_path("calc")
    other = core.build_conversation("$MEM.calc_program", "$MEM.calc_params", root, is_sub=False)
    core.scheduler.add_ready(other.uid)
    core.mem.delete("$MEM.calc_params.model")
    core.mem.delete("$MEM.calc_params")

    core.monitor.record_baseline(core)
    before = len(core.monitor.frames())
    core.set_active(calc.uid)
    core.advance_conversation()

    assert calc.last_api_error["category"] == "config_invalid"
    assert "$MEM.calc_params" in calc.last_api_error["message"]
    assert calc.uid in core.dormant_ids()
    assert core.active_conversation_id() == other.uid
    assert len(core.monitor.frames()) == before + 1


def test_sub_conversation_missing_para_answers_parent_and_is_removed():
    """亚对话的 para 失效：父对话收到错误响应，亚对话从运行表删除。"""
    core, root = _setup()
    core.mem["task"] = "1 + 1"
    core.lmu = MockLMU([
        (None, [{"call_id": "cs", "cmd_type": "create_sub", "args": {
            "system_ref": "$MEM.calc_program", "user_ref": "$MEM.task",
            "para_ref": "$MEM.calc_params"}}], None),
    ])
    core.advance_conversation()
    sub = next(c for c in core._live_by_uid.values() if c.is_sub)
    assert core.active_conversation_id() == sub.uid
    core.mem.delete("$MEM.calc_params.model")
    core.mem.delete("$MEM.calc_params")

    core.advance_conversation()

    assert sub.uid not in core._live_by_uid
    responses = [r for r in root.user_batch.tool_responses if r.tool_call_id == "cs"]
    assert responses and responses[0].content.startswith("Error: 亚对话（")
    assert "对话配置失效" in responses[0].content
    assert core.active_conversation_id() == root.uid


def test_run_loop_survives_missing_para_in_ready_conversation():
    """core.run() 调度到 para 已删除的 Python 对话：跳过它并返回，不抛异常。"""
    core, root = _setup()
    core.lmu = MockLMU([
        (None, [{"call_id": "cc", "cmd_type": "create_cmd", "args": {"system_ref": "$MEM.calc_program", "para_ref": "$MEM.calc_params", "member_name": "calc"}}], None),
    ])
    core.advance_conversation()
    calc = core.get_conversation_by_path("calc")
    core.mem.delete("$MEM.calc_params.model")
    core.mem.delete("$MEM.calc_params")
    core.lmu = MockLMU([
        (None, [{"call_id": "si", "cmd_type": "send_instruction", "args": {"target": "calc", "content": "1 + 1"}}], None),
        ("done", [], None),
    ])

    core.run()

    assert calc.last_api_error["category"] == "config_invalid"
    assert calc.uid in core.dormant_ids()
    assert core.active_conversation_id() is None
