"""PLM 服务（L4）：执行器适配、注册表门面、模型目录项与恢复预热。

从 core.py 抽出（计划 plan-service-layer-2026-11-17 批次 S4）。PLM 实现已在
`avm.plm`（计划 plan-plm-package-boundary-2026-12-14）；本模块是服务层门面，
Core 只通过它接触 PLM，注册表由构造参数注入。
"""

from typing import Optional

from .executor import assemble_messages, commit_round, parse_json_args
from ..instructions import build_imports, build_tools
from ..plm import (
    HOST_ONLY_PLMS, PLM_REGISTRY, PLMServer, PLMRegistry, create_plm, default_registry,
)
from ..plm.process import PLMProcess
from ..types import Conversation, MetaDict

_PLM_PARAMS_NOTE = "只有 model 有效；tools 由内核注入；LLM 参数无效"
_PLM_OPERATOR_NOTE = "只能由宿主创建（plm.operator 需要注入操作员通道）；不能由镜像声明"


def _first_line(text: str, limit: int = 72) -> str:
    """取文档串首行，超长截断——目录里的说明要能一眼看完。"""
    line = (text or "").strip().split("\n", 1)[0].strip()
    return line if len(line) <= limit else line[: limit - 1] + "…"


class PLMExecutor:
    """把 PLMServer 适配成与 LMU 相同的 exec 接口，供 Core 统一调度。

    输入：Conversation + para；内部组装消息调用 PLM，
    输出：(result, return_calls, conversation)，与 LMU.exec 形状一致。
    """

    def __init__(self, plm):
        self.plm = plm
        self.last_call: Optional[dict] = None
        self._closed = False

    def exec(self, conversation: Conversation, para: MetaDict):
        messages = assemble_messages(conversation)

        params = para.to_dict()
        params["tools"] = build_tools(conversation)
        # 覆盖 para 里可能同名出现的字段：白名单只由对话 caps 决定（防 para 伪造）。
        params["imports"] = build_imports(conversation)
        response = self.plm.handle_messages(messages, params)
        result = response.get("content", "") or ""
        return_calls = self._parse_tool_calls(response.get("tool_calls") or [])
        self.last_call = {
            "messages": messages,
            "result": result,
            "tool_calls": return_calls,
        }

        # 提交历史：工具响应 → 用户内容 → 新的 assistant 消息
        tc_list = [
            {"id": t.get("id"), "type": t.get("type", "function"), "function": t.get("function")}
            for t in (response.get("tool_calls") or [])
        ] or None
        commit_round(conversation, result, tool_calls=tc_list)
        return result, return_calls, conversation

    def close(self) -> None:
        """释放执行器；进程型实现会回收 worker。幂等在适配器自身完成。"""
        if self._closed:
            return
        self._closed = True
        close = getattr(self.plm, "close", None)
        if callable(close):
            close()

    def warm_restore(self, messages: list, params: Optional[dict] = None) -> None:
        """恢复出来的 Python 对话：重放 system 消息并把历史标记为已处理。

        只在 PLM 实现提供 `restore_state` 时生效；跨轮状态必须由程序落在 `$MEM`。
        """
        restore_state = getattr(self.plm, "restore_state", None)
        if not callable(restore_state):
            return
        restore_state(messages, params or {})

    @staticmethod
    def _parse_tool_calls(tool_calls: list) -> list:
        out = []
        for tc in tool_calls:
            fn = tc.get("function") or {}
            args, error = parse_json_args(fn.get("arguments", "{}"), fn.get("name"), tc.get("id"))
            if error is not None:
                out.append(error)
                continue
            out.append({"call_id": tc.get("id"), "cmd_type": fn.get("name"), "args": args})
        return out


class PLMService:
    """PLM 侧服务门面：可用名单、执行器创建、宿主独占判定、模型目录项。

    注册表由构造参数注入；默认使用进程内建集合。镜像装载与模型目录都经这里查询，
    不再直接读模块全局字典。
    """

    def __init__(self, registry: Optional[PLMRegistry] = None,
                 external_models=frozenset(), process_timeout: float = 60.0):
        self.registry = registry if registry is not None else default_registry()
        self.external_models = frozenset(external_models)
        self.process_timeout = float(process_timeout)

    def available(self, extra: Optional[dict] = None) -> list:
        """可用 PLM 名（内建注册表在前，镜像声明的按字典序附后）。"""
        return self.registry.available(extra)

    def is_host_only(self, model) -> bool:
        return self.registry.is_host_only(model)

    def has_builtin(self, model) -> bool:
        """镜像装载判重用：该名字是否已被内建注册表占用。"""
        return self.registry.has_builtin(model)

    def create_executor(self, model: str, extra: Optional[dict] = None, **kwargs) -> PLMExecutor:
        if model in self.external_models:
            if self.registry.is_host_only(model):
                raise ValueError(f"PLM {model!r} 是宿主独占实现，不能在子进程中运行")
            builtin = self.registry.builtin_class(model)
            if builtin is None:
                raise ValueError(f"PLM {model!r} 不是内建实现，暂不支持子进程执行")
            if self.registry.get(model) is not builtin:
                raise ValueError(
                    f"PLM {model!r} 在宿主注册表里不是内建实现，子进程会执行不同的程序"
                )
            if kwargs:
                raise ValueError(
                    f"PLM {model!r} 的子进程模式不接受构造参数：{sorted(kwargs)}"
                )
            return PLMExecutor(PLMProcess(model, timeout=self.process_timeout))
        return PLMExecutor(self.registry.create(model, extra=extra, **kwargs))

    def catalog_entries(self, extra: Optional[dict] = None) -> list:
        """对话可见的 PLM 目录项：内建（除宿主独占）+ 镜像声明的。"""
        extra = extra or {}
        entries = [_catalog_entry(name, cls) for name, cls in self.registry.items()
                   if not self.registry.is_host_only(name)]
        entries += [_catalog_entry(name, cls) for name, cls in extra.items()
                    if not self.registry.has_builtin(name)]
        return entries


def _catalog_entry(name: str, cls) -> MetaDict:
    entry = MetaDict(
        data={"name": name, "required": "model"},
        metadata=_first_line(getattr(cls, "__doc__", "")) or name,
    )
    entry["params"] = _PLM_OPERATOR_NOTE if name == "plm.operator" else _PLM_PARAMS_NOTE
    return entry


__all__ = [
    "HOST_ONLY_PLMS", "PLM_REGISTRY", "PLMServer", "create_plm",
    "PLMExecutor", "PLMService",
]
