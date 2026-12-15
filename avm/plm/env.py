"""PLM 的宿主环境：实现层通过它访问沙箱检查与模块目录（L4）。

计划 plan-plm-package-boundary-2026-12-14 S2。本文件是 `avm.plm` 内唯一 import
`avm.modules` 与 `avm.sandbox` 的地方；其余实现只接收 `PLMHostEnv` 实例，默认值为
宿主实现，测试或跨进程适配器可以换成自己的。
"""

from dataclasses import dataclass
from typing import Callable

from .. import modules, sandbox
from ..sandbox import SecurityError


@dataclass(frozen=True)
class PLMHostEnv:
    """PLM 实现向宿主索取的四项能力。"""

    check_code: Callable
    sandbox_globals: Callable
    catalog_exports: Callable
    base_modules: tuple


_HOST_ENV = PLMHostEnv(
    check_code=sandbox.check_code,
    sandbox_globals=modules.sandbox_globals,
    catalog_exports=modules.catalog_exports,
    base_modules=modules.BASE_MODULES,
)


def host_env() -> PLMHostEnv:
    """默认宿主环境：与拆包前的模块级调用等价。"""
    return _HOST_ENV


__all__ = ["PLMHostEnv", "host_env", "SecurityError"]
