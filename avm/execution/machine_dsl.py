"""兼容 shim：状态机 DSL 解析器已移到 `avm.plm.machine_dsl`。

计划 plan-plm-package-boundary-2026-12-14。新代码应从 `avm.plm.machine_dsl` 导入。
"""

from ..plm.machine_dsl import MachineParseError, MachineParser

__all__ = ["MachineParseError", "MachineParser"]
