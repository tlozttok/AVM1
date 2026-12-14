"""服务层组合根（L4）：把 LLM 服务与 PLM 服务装到一起。

计划 plan-service-layer-2026-11-17 批次 S5。Core 通过构造参数拿到 `Services`；
默认实例由 `default_services()` 装配。这是唯一同时 import llm 与 plm 的模块，
`avm/execution/llm.py` 与 `avm/execution/plm.py` 互不 import。
"""

from .llm import LLMService
from .plm import PLMService


class Services:
    """服务层容器。测试可注入假实现（`Core(services=...)`）。"""

    def __init__(self, llm=None, plm=None):
        self.llm = llm if llm is not None else LLMService()
        self.plm = plm if plm is not None else PLMService()


def default_services() -> Services:
    return Services()


def services_from_env(load_env: bool = True) -> Services:
    """旧的宿主装配入口：按环境变量每接口装一个 provider（id 固定 "default"）。"""
    return Services(llm=LLMService.from_env(load_env=load_env))


def services_from_host(config_path=None, load_env: bool = True) -> Services:
    """宿主启动时用：有 LLM 供应方配置则按配置装配，否则回退旧的 env 单 provider。

    配置错误抛 `LLMConfigError`（由宿主打印并退出）；配置文件路径优先级见
    `avm/execution/llm_config.py`。
    """
    from .llm_config import load_providers

    providers, static = load_providers(config_path, load_env=load_env)
    if providers is None:
        return Services(llm=LLMService.from_env(load_env=False))
    return Services(llm=LLMService.from_providers(providers, static_models=static))
