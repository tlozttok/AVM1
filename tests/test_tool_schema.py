"""内核工具描述配置：avm/tool_schema.json 覆盖 function.description，不动结构。"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import avm.instructions as instr
from avm.capabilities import ALL_TOOL_NAMES, Capability
from avm.instructions import MemoryReadInstruction, build_tools, _load_tool_descriptions
from avm.types import Conversation

SCHEMA_PATH = Path(instr.__file__).with_name("tool_schema.json")


def _configured():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _by_name(name, conv=None):
    return next(t for t in build_tools(conv) if t["function"]["name"] == name)


class TestConfiguredDescriptions:
    @pytest.mark.parametrize("fallback", [False, True])
    @pytest.mark.parametrize("name", sorted(ALL_TOOL_NAMES))
    def test_single_tool_needs_no_other_tool_or_non_universal_root(self, name, fallback, monkeypatch):
        if fallback:
            monkeypatch.delitem(instr._TOOL_DESCRIPTIONS, name)
        conv = Conversation(caps=Capability(
            mode="user", roots={"stock": ("private",)}, tools=[name],
        ))
        tool, = build_tools(conv)
        text = json.dumps(tool["function"], ensure_ascii=False)
        for ref in ("$MEM", "$caps", "$stock", "$private"):
            assert ref not in text
        for other in ALL_TOOL_NAMES - {name}:
            assert other not in text
        if name == "memory_read":
            assert "$whoami" in text
        else:
            assert "$whoami" not in text
        if name in {"memory_read", "memory_write"}:
            assert "监听" not in text and "handler" not in text

    def test_file_covers_all_ten_tools(self):
        assert set(_configured()) == set(instr._instruction_registry())

    def test_build_tools_uses_configured_text(self):
        data = _configured()
        for tool in build_tools():
            name = tool["function"]["name"]
            assert tool["function"]["description"] == data[name]

    def test_override_does_not_touch_structure(self):
        baseline = _configured()["memory_read"]
        original = MemoryReadInstruction.tool_def["function"]["description"]
        instr._TOOL_DESCRIPTIONS["memory_read"] = "替换后的描述"
        try:
            tool = _by_name("memory_read")
            assert tool["function"]["description"] == "替换后的描述"
            assert tool["function"]["name"] == "memory_read"
            assert "ref" in tool["function"]["parameters"]["properties"]
            # 类属性没有被改
            assert MemoryReadInstruction.tool_def["function"]["description"] == original
        finally:
            instr._TOOL_DESCRIPTIONS["memory_read"] = baseline

    def test_missing_key_falls_back_to_code_text(self):
        original = dict(instr._TOOL_DESCRIPTIONS)
        instr._TOOL_DESCRIPTIONS.clear()
        try:
            tool = _by_name("memory_read")
            assert tool["function"]["description"] == \
                MemoryReadInstruction.tool_def["function"]["description"]
        finally:
            instr._TOOL_DESCRIPTIONS.update(original)

    def test_caps_filtering_keeps_descriptions(self):
        data = _configured()

        class _Conv:
            caps = Capability(tools={"memory_read", "send_instruction"})

        tools = build_tools(_Conv())
        assert [t["function"]["name"] for t in tools] == [
            "memory_read", "send_instruction"]
        for tool in tools:
            assert tool["function"]["description"] == data[tool["function"]["name"]]

    def test_returned_tools_are_copies(self):
        data = _configured()
        tool = _by_name("memory_read")
        tool["function"]["description"] = "临时改动"
        assert _by_name("memory_read")["function"]["description"] == data["memory_read"]


class TestDescriptionVisibility:
    @staticmethod
    def _user(*names):
        return SimpleNamespace(caps=Capability(mode="user", roots={"work": ("private",)}, tools=names))

    @pytest.mark.parametrize("use_defaults", [False, True])
    def test_each_tool_can_stand_alone(self, monkeypatch, use_defaults):
        if use_defaults:
            monkeypatch.setattr(instr, "_TOOL_DESCRIPTIONS", {})
        names = set(instr.instruction_registry())
        for name in names:
            tool, = build_tools(self._user(name))
            text = json.dumps(tool, ensure_ascii=False)
            assert tool["function"]["name"] == name
            assert not any(other in text for other in names - {name}), name
            for term in ("$MEM", "private", "AVMRepo", "宿主", "内核", "kernel", "调度", "中断"):
                assert term not in text, (name, term)
            if name != "listen_event":
                for term in ("监听", "事件", "handler", "listener", "notify", "before", "after"):
                    assert term not in text, (name, term)

    def test_read_write_explains_outcome_without_other_tools(self):
        conv = self._user("memory_read", "memory_write")
        read, write = [tool["function"] for tool in build_tools(conv)]
        assert "str" in read["description"]
        assert ".-1" in write["description"]
        assert "最终内容" in write["description"]
        assert "memory_make" not in json.dumps(build_tools(conv))

    def test_listener_surface_exposes_only_the_current_contract(self):
        host = _by_name("listen_event")
        user = _by_name("listen_event", self._user("listen_event"))
        text = json.dumps(user, ensure_ascii=False)
        fields = user["function"]["parameters"]["properties"]
        assert fields["action"]["enum"] == ["query", "apply", "final"]
        assert set(fields) == {
            "action", "ref", "log", "changes", "op", "phase",
            "target", "handler_ref", "params",
        }
        assert "内核" not in text and "只有内核" not in fields["target"]["description"]
        assert "target_full" not in text and "source_context" not in text
        assert "subtree" not in text and "inbox" not in text
        assert "notify" in text and "普通对话" in user["function"]["description"]
        kernel = SimpleNamespace(caps=Capability(tools=["listen_event"]))
        assert _by_name("listen_event", kernel) == host == user


class TestLoadValidation:
    def test_missing_file_is_empty(self, tmp_path):
        assert _load_tool_descriptions(tmp_path / "missing.json") == {}

    def test_bad_json_rejected(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json", encoding="utf-8")
        with pytest.raises(ValueError, match="读取失败"):
            _load_tool_descriptions(path)

    def test_non_object_rejected(self, tmp_path):
        path = tmp_path / "list.json"
        path.write_text("[]", encoding="utf-8")
        with pytest.raises(ValueError, match="JSON 对象"):
            _load_tool_descriptions(path)

    def test_unknown_tool_rejected(self, tmp_path):
        path = tmp_path / "unknown.json"
        path.write_text(json.dumps({"nope": "x"}), encoding="utf-8")
        with pytest.raises(ValueError, match="未知工具名"):
            _load_tool_descriptions(path)

    @pytest.mark.parametrize("text", [3, None, "", "   "])
    def test_non_string_or_empty_rejected(self, tmp_path, text):
        path = tmp_path / "bad-value.json"
        path.write_text(json.dumps({"memory_read": text}), encoding="utf-8")
        with pytest.raises(ValueError, match="非空字符串"):
            _load_tool_descriptions(path)

    def test_valid_file_returns_text(self, tmp_path):
        path = tmp_path / "ok.json"
        path.write_text(json.dumps({"memory_read": "读"}), encoding="utf-8")
        assert _load_tool_descriptions(path) == {"memory_read": "读"}
