"""宿主 LLM 供应方配置（JSON）：解析、校验、路径优先级。

计划 plan-multi-provider-2026-11-26。配置文件是**宿主事实**：只定义
provider（端点 + 凭据环境变量 + 可选静态模型清单），不进镜像、不进 $MEM、
不写 journal/snapshot。密钥只允许通过 `api_key_env` 引用的环境变量提供。

路径优先级：`--llm-config PATH` > `AVM_LLM_CONFIG` > `./llm_providers.json`
（存在时）> 无配置（走旧的单 provider `"default"` 装配）。
"""

import json
import os
import re

KNOWN_APIS = ("chat", "responses", "anthropic", "gemini")
_PROVIDER_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_DEFAULT_FILENAME = "llm_providers.json"


class LLMConfigError(Exception):
    """宿主 LLM 配置错误：启动前直接报给运行者，不进入 VM。"""


def add_llm_config_arg(parser) -> None:
    parser.add_argument(
        "--llm-config", metavar="PATH",
        help="宿主 LLM 供应方配置（JSON）；缺省依次读 AVM_LLM_CONFIG、./llm_providers.json",
    )


def resolve_config_path(config_path=None, env=None):
    """返回要读的配置路径；没有任何配置时返回 None（走 legacy 行为）。"""
    env = os.environ if env is None else env
    if config_path:
        return config_path
    from_env = env.get("AVM_LLM_CONFIG")
    if from_env:
        return from_env
    if os.path.isfile(_DEFAULT_FILENAME):
        return _DEFAULT_FILENAME
    return None


def load_providers(config_path=None, env=None, load_env: bool = True):
    """读并校验配置。

    返回 `(provider_specs, static_models)`：
    - `provider_specs = {api: {provider: {"api_key", "base_url"?, "version"?, "timeout"?}}}`
    - `static_models = {api: {provider: [model_id, ...]}}`
    没有配置时返回 `(None, None)`。
    配置错误抛 `LLMConfigError`（文本面向运行者；不包含密钥值）。
    """
    if load_env:
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except Exception:
            pass
    env = os.environ if env is None else env
    path = resolve_config_path(config_path, env)
    if path is None:
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except OSError as e:
        raise LLMConfigError(f"读不到 LLM 配置 {path!r}：{e}") from e
    except ValueError as e:
        raise LLMConfigError(f"LLM 配置 {path!r} 不是合法 JSON：{e}") from e
    return _validate(doc, env, path)


def _validate(doc, env, path: str):
    where = f"LLM 配置 {path!r}"
    if not isinstance(doc, dict):
        raise LLMConfigError(f"{where} 根节点必须是对象")
    if doc.get("version") != 1:
        raise LLMConfigError(f"{where} 的 version 必须为 1")
    raw_providers = doc.get("providers")
    if not isinstance(raw_providers, list) or not raw_providers:
        raise LLMConfigError(f"{where} 的 providers 必须是非空数组")
    specs = {}
    static = {}
    seen = set()
    for index, raw in enumerate(raw_providers):
        subject = f"{where} 的 providers[{index}]"
        if not isinstance(raw, dict):
            raise LLMConfigError(f"{subject} 必须是对象")
        provider = raw.get("id")
        if not isinstance(provider, str) or not _PROVIDER_ID_RE.match(provider):
            raise LLMConfigError(
                f"{subject}.id 必须是 {_PROVIDER_ID_RE.pattern}（不能含点号）：{provider!r}")
        env_name = raw.get("api_key_env")
        if not isinstance(env_name, str) or not env_name:
            raise LLMConfigError(f"{subject}.api_key_env 必须是非空字符串（环境变量名）")
        api_key = env.get(env_name)
        if not api_key:
            raise LLMConfigError(
                f"{subject}（provider {provider!r}）的 api_key_env {env_name!r} "
                f"在环境里没有值；请先设置该环境变量")
        interfaces = raw.get("interfaces")
        if not isinstance(interfaces, dict) or not interfaces:
            raise LLMConfigError(f"{subject}.interfaces 必须是非空对象")
        for api, iface in interfaces.items():
            if api not in KNOWN_APIS:
                raise LLMConfigError(
                    f"{subject}.interfaces 的接口 {api!r} 未知（可用：{list(KNOWN_APIS)}）")
            if not isinstance(iface, dict):
                raise LLMConfigError(f"{subject}.interfaces.{api} 必须是对象")
            key = (api, provider)
            if key in seen:
                raise LLMConfigError(f"{where} 里接口 {api!r} 的 provider {provider!r} 重复")
            seen.add(key)
            spec = {"api_key": api_key}
            base_url = iface.get("base_url")
            if base_url is not None:
                if not isinstance(base_url, str) or not base_url:
                    raise LLMConfigError(
                        f"{subject}.interfaces.{api}.base_url 必须是非空字符串")
                spec["base_url"] = base_url
            version = iface.get("version")
            if version is not None:
                if not isinstance(version, str) or not version:
                    raise LLMConfigError(
                        f"{subject}.interfaces.{api}.version 必须是非空字符串")
                spec["version"] = version
            timeout = iface.get("timeout")
            if timeout is not None:
                if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                    raise LLMConfigError(
                        f"{subject}.interfaces.{api}.timeout 必须是正数")
                spec["timeout"] = timeout
            models = iface.get("models")
            if models is not None:
                if (not isinstance(models, list)
                        or any(not isinstance(m, str) or not m for m in models)):
                    raise LLMConfigError(
                        f"{subject}.interfaces.{api}.models 必须是非空字符串数组")
                static.setdefault(api, {})[provider] = list(models)
            specs.setdefault(api, {})[provider] = spec
    return specs, static
