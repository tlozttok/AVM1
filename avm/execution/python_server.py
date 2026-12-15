"""兼容 shim：PLM 实现已移到 `avm.plm`（计划 plan-plm-package-boundary-2026-12-14）。

保留旧路径的导入面：镜像装载、服务门面与既有测试从这里取名字。新代码应直接
import `avm.plm`。
"""

from ..plm.base import PLMAdapter, PLMServer, message_list_from_api_dict
from ..plm.builtin import (
    COMMAND_TOOLS,
    PYTHON_TOOL_SPECS,
    CommandPLM,
    FunctionPLM,
    OperatorPLM,
    PythonPLM,
    SimplePLM,
    StateMachinePLM,
)
from ..plm.registry import HOST_ONLY_PLMS, PLM_REGISTRY, PLMRegistry, create_plm

__all__ = [
    "PLMAdapter", "PLMServer", "message_list_from_api_dict",
    "COMMAND_TOOLS", "PYTHON_TOOL_SPECS", "CommandPLM", "FunctionPLM",
    "OperatorPLM", "PythonPLM", "SimplePLM", "StateMachinePLM",
    "HOST_ONLY_PLMS", "PLM_REGISTRY", "PLMRegistry", "create_plm",
]
