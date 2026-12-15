"""PLM 实现包：接口、内建实现、宿主环境与注册表。

计划 plan-plm-package-boundary-2026-12-14：把实现从 `avm.execution.python_server`
拆到本包；内核只经 `avm.execution.plm.PLMService` 与这里接触。
"""

from .base import PLMAdapter, PLMServer, message_list_from_api_dict
from .env import PLMHostEnv, host_env
from .builtin import (
    COMMAND_TOOLS,
    PYTHON_TOOL_SPECS,
    CommandPLM,
    FunctionPLM,
    OperatorPLM,
    PythonPLM,
    SimplePLM,
    StateMachinePLM,
)
from .registry import (
    HOST_ONLY_PLMS, PLM_REGISTRY, PLMRegistry, create_plm, default_registry,
)

__all__ = [
    "PLMAdapter", "PLMServer", "message_list_from_api_dict",
    "COMMAND_TOOLS", "PYTHON_TOOL_SPECS", "CommandPLM", "FunctionPLM",
    "OperatorPLM", "PythonPLM", "SimplePLM", "StateMachinePLM",
    "HOST_ONLY_PLMS", "PLM_REGISTRY", "PLMRegistry", "create_plm", "default_registry",
    "PLMHostEnv", "host_env",
]
