"""PLM 注册表：内建名字到实现的映射与构造入口（L4）。

从 `avm/execution/python_server.py` 拆出（计划 plan-plm-package-boundary-2026-12-14）。
注册表实例可注入 `PLMService`；模块级 `PLM_REGISTRY` 保留为默认映射。
"""

from typing import Optional

from .base import PLMServer
from .builtin import (
    CommandPLM, FunctionPLM, OperatorPLM, PythonPLM, SimplePLM, StateMachinePLM,
)


PLM_REGISTRY = {
    "plm.simple": SimplePLM,      # 仅测试调试，暂存；不推荐使用，不维护
    "plm.python": PythonPLM,      # 图灵完备兜底
    "plm.function": FunctionPLM,
    "plm.machine": StateMachinePLM,
    "plm.command": CommandPLM,    # 字符串 IO 命令行：setup 是程序，user 是命令与参数
    "plm.operator": OperatorPLM,  # 操作员：调试控制台持有的假对话（需注入通道）
}

# 宿主独占的 PLM：需要宿主注入外部资源，对话既看不到（模型目录不列）也创建不了。
HOST_ONLY_PLMS = frozenset({"plm.operator"})

# 模块导入时的内建实现快照。worker 是独立进程，只能拿到这份表；运行期对
# `PLM_REGISTRY` 的增改不会出现在 worker 里。外置时用它对比宿主注册表。
_BUILTIN_PLM_CLASSES = dict(PLM_REGISTRY)


class PLMRegistry:
    """内建 PLM 名字到实现类的映射。

    服务层持有一个实例；镜像装载、模型目录与执行器创建都经它查询。

    不传 `mapping` 时直接持有模块级 `PLM_REGISTRY`（不复制），这样旧入口
    `create_plm` 与默认服务看到同一份表，运行期改表仍然生效；显式传入映射时
    复制一份，自建实例与全局隔离。要一个空的隔离实例传 `mapping={}`。
    """

    def __init__(self, mapping=None, host_only=None):
        self._mapping = PLM_REGISTRY if mapping is None else dict(mapping)
        self._host_only = frozenset(HOST_ONLY_PLMS if host_only is None else host_only)

    def get(self, model):
        return self._mapping.get(model)

    def names(self) -> list:
        return list(self._mapping)

    def items(self):
        return list(self._mapping.items())

    def has_builtin(self, model) -> bool:
        return model in self._mapping

    def builtin_class(self, model):
        """worker 会用的内建实现类（导入时快照，不含运行期改表）。"""
        return _BUILTIN_PLM_CLASSES.get(model)

    def is_host_only(self, model) -> bool:
        return isinstance(model, str) and model in self._host_only

    def available(self, extra: Optional[dict] = None) -> list:
        """可用名字：内建在前，镜像声明的按字典序附后。"""
        extra = extra or {}
        return list(self._mapping) + sorted(set(extra) - set(self._mapping))

    def create(self, model: str, extra: Optional[dict] = None, **kwargs) -> PLMServer:
        cls = self._mapping.get(model) or (extra or {}).get(model)
        if cls is None:
            raise ValueError(f"未知 PLM 类型: {model}（可用: {self.available(extra)}）")
        return cls(**kwargs)


_default_registry = PLMRegistry()


def default_registry() -> PLMRegistry:
    """进程默认注册表；测试与外部包可以自建 `PLMRegistry(mapping=...)` 注入服务。"""
    return _default_registry


def create_plm(model: str, extra: Optional[dict] = None, **kwargs) -> PLMServer:
    """按 model 参数创建 PLM 实例（默认注册表）。

    extra：调用方额外的 name → 类表（Core.plms，镜像里声明的 PLM）。内建注册表优先；
    名字在两处都不存在时报错，不静默回退。
    """
    return _default_registry.create(model, extra=extra, **kwargs)
