"""PLM 实现接口：消息转换、OpenAI 兼容返回形状与跨轮恢复入口（L4）。

从 `avm/execution/python_server.py` 拆出（计划 plan-plm-package-boundary-2026-12-14）。
接口只依赖 `avm.types` 与宿主环境；具体实现见 `avm.plm.builtin`。
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Protocol, runtime_checkable

from .env import host_env
from ..types import (
    AssistantMessage, Message, SystemMessage, ToolMessage, UserMessage,
)



@runtime_checkable
class PLMAdapter(Protocol):
    """宿主看到的 PLM 实现形状：一次输入对应一次 OpenAI 兼容返回。

    外部实现（跨进程的代理、其他解释器适配器）满足这个方法即可；镜像声明的类
    仍按 `PLMServer` 校验。`restore_state(raw_messages, params=None)` 是可选能力，
    `PLMExecutor.warm_restore` 用 `getattr` 探测。
    """

    def handle_messages(self, raw_messages, params) -> dict:
        ...


def message_list_from_api_dict(messages: List[dict]) -> List[Message]:
    """把 OpenAI 格式的原始消息列表转换成 Message 列表（message_to_api_dict 的逆操作）"""
    result = []
    for d in messages:
        role = d.get("role")
        content = d.get("content", "")
        if role == "assistant" and content is None:
            # assistant 无内容（仅工具调用）时不出现，只有后续的 tool 消息
            continue
        if role == "system":
            result.append(SystemMessage(content=content))
        elif role == "user":
            result.append(UserMessage(content=content))
        elif role == "assistant":
            result.append(AssistantMessage(
                content=content or "",
                tool_calls=d.get("tool_calls"),
                reasoning_content=d.get("reasoning_content"),
            ))
        elif role == "tool":
            result.append(ToolMessage(content=content, tool_call_id=d.get("tool_call_id", "")))
        else:
            result.append(Message(content=content, role=role or ""))
    return result


class PLMServer(ABC):
    """Python 执行器：OpenAI 兼容的 chat 服务器。

    每次调用收到完整的原始消息列表（历史只增不减）；
    通过比较上一次输入与本次输入，取出最新新增的输入消息列表。
    约束：
    - Python 程序输出是确定性的，AI 端角色消息（assistant）不处理；
    - 用户端角色消息有三种：system、user、tool（tool 返回值也是用户端消息）；
    - Python 程序与 AI 一样，只能通过设备访问外部（网络/OS/IO 被封锁），不直接触碰系统。
    """

    def __init__(self, env=None):
        self.env = env or host_env()
        self._prev_input: List[dict] = []
        self._tools: dict = {}  # 工具定义：name → {"description", "parameters"}
        self._tools_declared: bool = False  # params 里是否显式给了 tools（空列表表示"没有工具"）
        self._call_records: dict = {}  # 基类保证的函数调用记录：call_id → {"name", "arguments"}，用于返回与调用配对
        # 导入白名单与实例视图缓存：白名单由 Core 每次调用经 params["imports"] 传入
        # （= 基线 ∪ caps.imports）；默认只有基线，旧行为不变。
        self._imports: frozenset = frozenset(self.env.base_modules)
        self._module_cache: dict = {}

    def _new_input_messages(self, raw_messages: List[dict]) -> List[dict]:
        """比较上一次输入与本次输入，返回本次新增的消息（共同前缀之后的切片）"""
        prev = self._prev_input
        i = 0
        while i < len(prev) and i < len(raw_messages) and prev[i] == raw_messages[i]:
            i += 1
        return raw_messages[i:]

    def _capture_tools(self, params: dict) -> None:
        """解析工具定义（OpenAI 格式的 tools 列表，通常来自 params），按名字存入实例字段。"""
        self._tools_declared = "tools" in params
        self._tools = {}
        for t in params.get("tools") or []:
            fn = t.get("function") or {}
            name = fn.get("name")
            if name:
                self._tools[name] = {
                    "description": fn.get("description"),
                    "parameters": fn.get("parameters"),
                }

    def _tool_allowed(self, name) -> bool:
        """当前对话工具集是否允许该指令名（未声明 tools 时缺省允许）。"""
        if not self._tools_declared:
            return True
        return name in self._tools

    # ------------------------------------------------------------------
    # 导入白名单（沙箱）
    # ------------------------------------------------------------------

    def _capture_imports(self, params: dict) -> None:
        """解析本次调用允许导入的模块名（Core 经 params["imports"] 传入）。

        缺省只有基线模块；白名单在对话生命周期内稳定，变化只可能发生在实例第一次
        调用（或旧路径直接调用 PLM 的测试里），届时通过 `_on_imports_changed` 让子类
        重建命名空间。
        """
        declared = params.get("imports")
        new_imports = frozenset(declared) if declared is not None else frozenset(self.env.base_modules)
        if new_imports != self._imports:
            self._imports = new_imports
            self._on_imports_changed()

    def _on_imports_changed(self) -> None:
        """白名单变化钩子；需要重建命名空间的执行器覆写。"""
        return None

    def _sandbox_globals(self, extra=None) -> dict:
        """本实例的受限命名空间：安全 builtins + 基线视图 + 实例 __import__。"""
        return self.env.sandbox_globals(extra, self._imports, self._module_cache)

    def _check_code(self, code: str, mode: str = "exec") -> None:
        """静态检查：在基类规则之上按本实例白名单检查 import。"""
        self.env.check_code(code, mode=mode, allow_import=True,
                            imports=self._imports, exports=self.env.catalog_exports())

    def _dispatch(self, msg) -> None:
        """按消息类型派发执行；system 不返回，user/tool 可以返回消息。"""
        if isinstance(msg, SystemMessage):
            self._execute_system_message(msg.content)
            return None
        if isinstance(msg, UserMessage):
            return self._execute_user_message(msg.content)
        if isinstance(msg, ToolMessage):
            return self._execute_tool_message(msg.content, msg.tool_call_id)
        return None

    @abstractmethod
    def _execute_system_message(self, content: str):
        """抽象：处理系统消息（导入模块、设置可复用背景等），由子类实现"""
        raise NotImplementedError

    @abstractmethod
    def _execute_user_message(self, content: str):
        """抽象：处理用户消息（解析指令字符串、处理并产出结果），由子类实现。
        返回一条原始消息（字符串或 Message），入口 handle_messages 会把它包装成 Response。"""
        raise NotImplementedError

    @abstractmethod
    def _execute_tool_message(self, content: str, call_id: str):
        """抽象：处理工具返回消息（content + call_id），由子类实现。
        返回一条原始消息（字符串或 Message），入口 handle_messages 会把它包装成 Response。"""
        raise NotImplementedError

    def make_response(self, message=None, tool_calls=None) -> dict:
        """把消息包装成 OpenAI 兼容的 Response 形式（{"content": ..., "tool_calls": ...}）。

        message 可以是字符串、Message 对象，或已经是 Response 的字典（直接透传）；
        tool_calls 结构与 OpenAI 一致：
        [{"id", "type", "function": {"name", "arguments"}}]。
        """
        if isinstance(message, dict):
            response = dict(message)
            if tool_calls:
                response["tool_calls"] = tool_calls
            return response
        if isinstance(message, Message):
            content = message.content
            if tool_calls is None:
                tool_calls = getattr(message, "tool_calls", None)
        else:
            content = message if message is not None else ""
        response = {"content": content}
        if tool_calls:
            response["tool_calls"] = tool_calls
        return response

    def handle_messages(self, raw_messages, params):
        # 解析工具定义与导入白名单，放到实例字段（供程序了解可用工具/可导入模块）
        self._capture_tools(params)
        self._capture_imports(params)
        # 通过比较上一次的输入和这一次的输入，获取最新的输入消息列表
        new_messages = message_list_from_api_dict(self._new_input_messages(raw_messages))
        self._prev_input = raw_messages
        # 逐个执行；只有最后一个消息的返回被保留（程序确定性：同样输入序列只有同样输出）
        last_result = None
        for i, msg in enumerate(new_messages):
            result = self._dispatch(msg)
            if i == len(new_messages) - 1:
                last_result = result
        response = self.make_response(last_result)
        # 基类保证：Response 里的 tool_calls 记入调用记录，供工具返回与调用行为配对
        for tc in response.get("tool_calls") or []:
            fn = tc.get("function") or {}
            self._call_records[tc.get("id")] = {
                "name": fn.get("name"),
                "arguments": fn.get("arguments"),
            }
        return response

    # ------------------------------------------------------------------
    # 重启快照恢复
    # ------------------------------------------------------------------

    def restore_state(self, raw_messages: List[dict], params: Optional[dict] = None) -> None:
        """从已有历史恢复执行器状态（重启快照恢复用）。

        - 重放 system 消息（setup 代码）：执行器重建后程序要重新进入可用状态；
        - 把当前历史标记为"已处理"（`_prev_input`）：下一次调用的新增输入只从批次
          开始，历史里的 user/tool 消息不会被重新执行——副作用不能重复发生。

        跨轮状态不在这里恢复：Python 程序的跨轮状态必须落在 `$MEM`（见
        docs/runtime.md 的"Python 程序"一节）。
        """
        if params is not None:
            self._capture_tools(params)
            self._capture_imports(params)
        for item in raw_messages:
            if isinstance(item, dict) and item.get("role") == "system":
                self._execute_system_message(item.get("content") or "")
        self._prev_input = list(raw_messages)
