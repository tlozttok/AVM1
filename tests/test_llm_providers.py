"""LLM 供应方（provider）配置与分派（计划 plan-multi-provider-2026-11-26 P1–P2）。

全部离线：fake 配置 + 构造期即可断言，不发请求。
"""

import json

import pytest

from avm.execution.llm import LLMService
from avm.execution.llm_config import (
    LLMConfigError, load_providers, resolve_config_path,
)
from avm.execution.services import services_from_host
from avm.types import MetaDict


def _write(path, doc):
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _config_one(provider_id="acme", env_name="ACME_KEY", **iface):
    chat = {"base_url": "https://acme.test"}
    chat.update(iface)
    return {
        "version": 1,
        "providers": [{"id": provider_id, "api_key_env": env_name,
                       "interfaces": {"chat": chat}}],
    }


def _para(**extra):
    data = {"model": "m"}
    data.update(extra)
    return MetaDict(data=data, ctrl={"type": "para"})


class TestConfig:
    def test_valid_config_parses_into_specs(self, tmp_path):
        path = _write(tmp_path / "cfg.json", {
            "version": 1,
            "providers": [
                {"id": "a", "api_key_env": "K1", "interfaces": {
                    "chat": {"base_url": "https://a.test", "models": ["m1", "m2"]},
                    "anthropic": {"base_url": "https://a.test/anthropic",
                                  "version": "2026-10-21"}}},
                {"id": "b", "api_key_env": "K2", "interfaces": {
                    "gemini": {}}},
            ],
        })
        specs, static = load_providers(path, env={"K1": "key-1", "K2": "key-2"},
                                       load_env=False)
        assert specs["chat"]["a"]["api_key"] == "key-1"
        assert specs["chat"]["a"]["base_url"] == "https://a.test"
        assert specs["anthropic"]["a"]["version"] == "2026-10-21"
        assert specs["gemini"]["b"]["api_key"] == "key-2"
        assert static == {"chat": {"a": ["m1", "m2"]}}

    @pytest.mark.parametrize("mutate, match", [
        (lambda doc: doc.update(version=2), "version"),
        (lambda doc: doc["providers"][0].update(id="a.b"), "不能含点"),
        (lambda doc: doc["providers"][0].update(api_key_env=""), "api_key_env"),
        (lambda doc: doc["providers"][0]["interfaces"].update(bogus={}), "未知"),
        (lambda doc: doc["providers"][0]["interfaces"]["chat"].update(models=[1]), "models"),
        (lambda doc: doc["providers"][0]["interfaces"]["chat"].update(timeout=0), "timeout"),
    ])
    def test_invalid_configs_raise(self, tmp_path, mutate, match):
        doc = _config_one()
        mutate(doc)
        path = _write(tmp_path / "cfg.json", doc)
        with pytest.raises(LLMConfigError, match=match):
            load_providers(path, env={"ACME_KEY": "k"}, load_env=False)

    def test_missing_env_key_raises(self, tmp_path):
        path = _write(tmp_path / "cfg.json", _config_one())
        with pytest.raises(LLMConfigError, match="ACME_KEY"):
            load_providers(path, env={}, load_env=False)

    def test_duplicate_provider_interface_raises(self, tmp_path):
        doc = _config_one()
        doc["providers"].append(json.loads(json.dumps(doc["providers"][0])))
        path = _write(tmp_path / "cfg.json", doc)
        with pytest.raises(LLMConfigError, match="重复"):
            load_providers(path, env={"ACME_KEY": "k"}, load_env=False)

    def test_bad_json_raises(self, tmp_path):
        path = tmp_path / "cfg.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(LLMConfigError, match="JSON"):
            load_providers(str(path), env={}, load_env=False)

    def test_path_precedence(self, tmp_path, monkeypatch):
        default_cfg = _write(tmp_path / "llm_providers.json", _config_one("d"))
        explicit_cfg = _write(tmp_path / "explicit.json", _config_one("e"))
        env_cfg = _write(tmp_path / "env.json", _config_one("v"))
        monkeypatch.chdir(tmp_path)
        env = {"ACME_KEY": "k", "AVM_LLM_CONFIG": env_cfg}
        assert resolve_config_path(None, env=env) == env_cfg
        assert resolve_config_path(explicit_cfg, env=env) == explicit_cfg
        env2 = {"ACME_KEY": "k"}
        assert resolve_config_path(None, env=env2) == "llm_providers.json"
        specs, _ = load_providers(None, env=env2, load_env=False)
        assert "d" in specs["chat"]
        assert default_cfg.endswith("llm_providers.json")

    def test_no_config_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        specs, static = load_providers(None, env={}, load_env=False)
        assert specs is None and static is None


class TestServiceProviders:
    def test_provider_matrix_and_dispatch(self):
        service = LLMService.from_providers({
            "chat": {
                "a": {"api_key": "ka", "base_url": "https://a.test"},
                "b": {"api_key": "kb", "base_url": "https://b.test"},
            },
            "anthropic": {"a": {"api_key": "ka"}},
        })
        assert service.provider_names("chat") == ["a", "b"]
        assert service.provider_names("anthropic") == ["a"]
        adapter_a = service.adapter_for(_para(provider="a"))
        adapter_b = service.adapter_for(_para(provider="b"))
        assert adapter_a is not adapter_b
        assert adapter_a._api_key == "ka"
        assert adapter_b._api_key == "kb"
        assert adapter_a._base_url == "https://a.test"
        assert service.adapter_for(_para(api="anthropic", provider="a"))._api_key == "ka"

    def test_multi_provider_requires_explicit_provider(self):
        service = LLMService.from_providers({
            "chat": {"a": {"api_key": "ka"}, "b": {"api_key": "kb"}},
        })
        with pytest.raises(Exception, match="缺少 provider"):
            service.adapter_for(_para())

    def test_unknown_provider_lists_available(self):
        service = LLMService.from_providers({
            "chat": {"a": {"api_key": "ka"}, "b": {"api_key": "kb"}},
        })
        with pytest.raises(Exception, match=r"\['a', 'b'\]"):
            service.adapter_for(_para(provider="zzz"))

    def test_single_provider_still_requires_explicit_provider(self):
        service = LLMService.from_providers({"chat": {"a": {"api_key": "ka"}}})
        with pytest.raises(Exception, match="缺少 provider"):
            service.adapter_for(_para())
        assert service.adapter_for(_para(provider="a"))._api_key == "ka"

    def test_from_env_uses_default_provider_id(self):
        service = LLMService.from_env(env={"OPENAI_API_KEY": "k"}, load_env=False)
        assert service.provider_names("chat") == ["default"]
        assert service.provider_names("responses") == ["default"]

    def test_legacy_adapters_constructor_wraps_default(self):
        from avm.execution.llm_chat import LMU
        adapter = LMU()
        service = LLMService(adapters={"chat": adapter})
        assert service.provider_names("chat") == ["default"]
        assert service.adapter_for(_para(provider="default")) is adapter

    def test_services_from_host_uses_config(self, tmp_path, monkeypatch):
        monkeypatch.setenv("K1", "k")
        path = _write(tmp_path / "cfg.json", {
            "version": 1,
            "providers": [
                {"id": "a", "api_key_env": "K1",
                 "interfaces": {"chat": {"base_url": "https://a.test"}}},
            ],
        })
        services = services_from_host(path, load_env=False)
        assert services.llm.provider_names("chat") == ["a"]

    def test_services_from_host_without_config_is_legacy(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        services = services_from_host(None, load_env=False)
        assert services.llm.provider_names("chat") == ["default"]


class TestHostArguments:
    def test_main_and_console_accept_llm_config(self):
        import main
        from avm import console

        assert main._build_parser().parse_args([]).llm_config is None
        assert main._build_parser().parse_args(
            ["--llm-config", "x.json"]).llm_config == "x.json"
        assert console._build_parser().parse_args([]).llm_config is None
        assert console._build_parser().parse_args(
            ["--llm-config", "x.json"]).llm_config == "x.json"
