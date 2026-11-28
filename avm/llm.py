"""LLM 服务入口（L4）：供应方（provider）× 接口（api）分派、流式事件汇合与 last_call。

计划 plan-multi-provider-2026-11-26：服务层内部形状是
`providers: {api: {provider: adapter}}`。一个 api 可以有多个 provider（同协议、
不同端点/凭据）；`para.provider` 选择供应方，`para.api` 选择接口。

- 非流式路径（observer 未装）：直接调用适配器的 `exec`；
- 流式路径（observer 已装）：迭代适配器 `stream()` 的统一事件，交给
  `executor.assistant_from_events` 组装 assistant IR 消息并提交。
- 兼容面：`LLMService(adapters={api: adapter})` 自动包成单 provider `"default"`；
  `interfaces()` / `chat` / `_client` / `fetch_models_raw` 保留给旧调用与测试。

Core 通过 `services.llm` 使用本服务（`core.lmu` 是它的兼容属性）。
"""

import time
from typing import Optional

from .api_errors import classify_api_error
from .exceptions import APIError
from .executor import assistant_from_events, return_calls_from_assistant
from .llm_chat import LMU
from .types import Conversation, MetaDict


def _adapter_error(message: str) -> APIError:
    return APIError(
        message, category="other",
        detail={"category": "other", "message": message,
                "status_code": None, "context_limit": None},
    )


class LLMService:
    """LLM 服务：把「一次推理」分派到 (api, provider) 对应的协议适配器。"""

    def __init__(self, adapters: Optional[dict] = None, observer=None,
                 providers: Optional[dict] = None,
                 static_models: Optional[dict] = None):
        if providers is None:
            if adapters is None:
                adapters = {"chat": LMU()}
            providers = {api: {"default": adapter} for api, adapter in adapters.items()}
        self._providers = {api: dict(mapping) for api, mapping in providers.items()}
        self._static_models = {
            api: {provider: list(models) for provider, models in mapping.items()}
            for api, mapping in (static_models or {}).items()
        }
        self.observer = observer
        self.last_call: Optional[dict] = None

    # ------------------------------------------------------------------
    # 兼容面（单 provider / chat 适配器 = 拆分前的 LMU）
    # ------------------------------------------------------------------

    def interfaces(self) -> dict:
        """每 api 的一个适配器视图（有 `"default"` 优先，否则第一个）。"""
        out = {}
        for api, mapping in self._providers.items():
            out[api] = mapping.get("default") or next(iter(mapping.values()))
        return out

    @property
    def adapters(self) -> dict:
        """兼容旧属性：每 api 的适配器视图（等同 `interfaces()`）。"""
        return self.interfaces()

    def providers(self) -> dict:
        """provider 矩阵副本：`{api: {provider: adapter}}`。"""
        return {api: dict(mapping) for api, mapping in self._providers.items()}

    def provider_names(self, api: str) -> list:
        return sorted(self._providers.get(api, {}))

    def static_models(self, api: str, provider: str) -> list:
        return list(self._static_models.get(api, {}).get(provider, []))

    @property
    def chat(self):
        return self.interfaces().get("chat")

    @property
    def _client(self):
        """兼容：测试与旧代码通过 core.lmu._client 注入假客户端。"""
        return self.chat._client

    @_client.setter
    def _client(self, value):
        self.chat._client = value

    @property
    def client(self):
        return self.chat.client

    def reset_client(self) -> None:
        for mapping in self._providers.values():
            for adapter in mapping.values():
                reset = getattr(adapter, "reset_client", None)
                if callable(reset):
                    reset()

    def api_param_names(self) -> tuple:
        return self.chat.api_param_names()

    def numeric_param_names(self) -> tuple:
        return self.chat.numeric_param_names()

    def fetch_models_raw(self, timeout: float = 10.0) -> dict:
        return self.chat.fetch_models_raw(timeout)

    # ------------------------------------------------------------------
    # 分派
    # ------------------------------------------------------------------

    def _resolve(self, api: str, provider):
        mapping = self._providers.get(api)
        if not mapping:
            raise _adapter_error(
                f"LLM 接口 {api!r} 未配置（可用：{sorted(self._providers)}）")
        if provider is None or provider == "":
            if len(mapping) == 1:
                return next(iter(mapping.values()))
            raise _adapter_error(
                f"LLM 调用缺少 provider：接口 {api!r} 有多个 provider"
                f"（{sorted(mapping)}），请显式指定")
        if provider not in mapping:
            raise _adapter_error(
                f"LLM provider {provider!r} 未配置（接口 {api!r} 可用：{sorted(mapping)}）")
        return mapping[provider]

    def adapter_for(self, para: MetaDict):
        api = (para.get("api") or "chat") if hasattr(para, "get") else "chat"
        return self._resolve(api, para.get("provider") if hasattr(para, "get") else None)

    def exec(self, conversation: Conversation, para: MetaDict):
        api = para.get("api") or "chat"
        provider = para.get("provider")
        adapter = self._resolve(api, provider)
        if self.observer is None and hasattr(adapter, "exec"):
            result = adapter.exec(conversation, para)
            self.last_call = adapter.last_call
            if isinstance(self.last_call, dict):
                self.last_call.setdefault("api", api)
                self.last_call.setdefault("provider", provider or "default")
            return result
        return self._exec_stream(conversation, para, adapter, api, provider)

    def _exec_stream(self, conversation: Conversation, para: MetaDict, adapter,
                     api: str, provider):
        events = []
        start = time.time()
        try:
            for event in adapter.stream(conversation, para):
                events.append(event)
                if self.observer is not None:
                    self.observer(event)
            assistant, usage, stop_reason = assistant_from_events(events)
            return_calls = return_calls_from_assistant(assistant)
            from .executor import commit_round
            commit_round(conversation, assistant=assistant)
        except Exception as e:
            self._record_failure(adapter, para, e, start, api, provider)
            if isinstance(e, APIError):
                raise
            category, detail = classify_api_error(e)
            raise APIError(
                f"{type(e).__name__}: {e}",
                category=category,
                status_code=detail["status_code"],
                detail=detail,
            ) from e

        request = getattr(adapter, "last_request", None) or {}
        self.last_call = {
            "api": api,
            "provider": provider or "default",
            "model": request.get("model", para.get("model")),
            "messages": request.get("messages", []),
            "result": assistant.content,
            "reasoning": assistant.reasoning_content,
            "tool_calls": return_calls,
            "elapsed_ms": (time.time() - start) * 1000,
            "error": None,
            "usage": usage,
            "stop_reason": stop_reason,
            "dropped_parts": list(getattr(adapter, "last_dropped", [])),
        }
        return assistant.content, return_calls, conversation

    def _record_failure(self, adapter, para, error, start: float,
                        api: str = "chat", provider=None) -> None:
        request = getattr(adapter, "last_request", None) or {}
        self.last_call = {
            "api": api,
            "provider": provider or "default",
            "model": request.get("model", para.get("model")),
            "messages": request.get("messages", []),
            "result": None,
            "tool_calls": [],
            "elapsed_ms": (time.time() - start) * 1000,
            "error": f"{type(error).__name__}: {error}",
        }

    # ------------------------------------------------------------------
    # 装配
    # ------------------------------------------------------------------

    @staticmethod
    def _build_adapter(api: str, spec: dict):
        """按接口类型构造适配器；spec 来自宿主配置（已解析 api_key）。"""
        from .llm_anthropic import AnthropicAdapter
        from .llm_gemini import GeminiAdapter
        from .llm_responses import ResponsesAdapter

        api_key = spec.get("api_key")
        base_url = spec.get("base_url")
        version = spec.get("version")
        timeout = spec.get("timeout")
        if api == "chat":
            return LMU(api_key=api_key, base_url=base_url, timeout=timeout)
        if api == "responses":
            return ResponsesAdapter(api_key=api_key, base_url=base_url, timeout=timeout)
        if api == "anthropic":
            return AnthropicAdapter(api_key=api_key, base_url=base_url, version=version)
        if api == "gemini":
            return GeminiAdapter(api_key=api_key, base_url=base_url, version=version)
        raise ValueError(f"未知 LLM 接口 {api!r}")

    @classmethod
    def from_providers(cls, provider_specs: dict, static_models: Optional[dict] = None,
                       observer=None) -> "LLMService":
        """从宿主配置构造：`{api: {provider: {api_key, base_url, ...}}}`。"""
        providers = {}
        for api, mapping in provider_specs.items():
            providers[api] = {
                provider: cls._build_adapter(api, spec)
                for provider, spec in mapping.items()
            }
        return cls(providers=providers, static_models=static_models, observer=observer)

    @classmethod
    def from_env(cls, env=None, load_env: bool = True) -> "LLMService":
        """按宿主环境变量装配适配器（每接口单 provider，id 固定 `"default"`）。

        chat 永远装配（保持旧行为）；responses 复用 OPENAI_*，anthropic/gemini
        各自需要 ANTHROPIC_API_KEY / GEMINI_API_KEY。配置读取在宿主层完成，
        镜像与 $MEM 里不出现凭据。
        """
        import os
        if load_env:
            try:
                from dotenv import load_dotenv
                load_dotenv()
            except Exception:
                pass
        env = os.environ if env is None else env
        providers = {"chat": {"default": LMU()}}
        if env.get("OPENAI_API_KEY"):
            from .llm_responses import ResponsesAdapter
            providers["responses"] = {"default": ResponsesAdapter()}
        if env.get("ANTHROPIC_API_KEY"):
            from .llm_anthropic import AnthropicAdapter
            providers["anthropic"] = {"default": AnthropicAdapter()}
        if env.get("GEMINI_API_KEY"):
            from .llm_gemini import GeminiAdapter
            providers["gemini"] = {"default": GeminiAdapter()}
        return cls(providers=providers)


def _raw_response_json(raw):  # pragma: no cover - 兼容旧导入路径
    from .llm_chat import _raw_response_json as impl
    return impl(raw)


__all__ = ["LLMService", "LMU"]
