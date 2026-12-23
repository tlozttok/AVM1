"""MemExportDevice 测试：运行时选源、显式节点 JSON、落点边界与原子写。"""

import importlib.util
import json
import os
import tempfile
from pathlib import Path

import pytest

from avm.core import Core
from avm.exceptions import MemoryTypeError, VMMemoryError
from avm.memory.codec import deserialize_node, serialize_node
from avm.types import LinkNode, MetaDict, MetaList, StrNode

DEVICE_FILE = Path(__file__).resolve().parents[1] / "images" / "devices" / "mem_export.py"


def _device_class():
    spec = importlib.util.spec_from_file_location("_test_mem_export", DEVICE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MemExportDevice


def _symlinks_supported() -> bool:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        target = base / "target.txt"
        link = base / "link.txt"
        try:
            target.write_text("probe\n", encoding="utf-8")
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            return False
    return True


HAS_SYMLINK = _symlinks_supported()
requires_symlink = pytest.mark.skipif(
    not HAS_SYMLINK,
    reason="当前环境不允许创建符号链接（Windows 需管理员或开发者模式）",
)


def _core(tmp_path) -> Core:
    core = Core()
    core.image_dir = str(tmp_path)
    return core


def _case_node() -> MetaDict:
    return MetaDict(
        data={
            "title": StrNode("例子", ctrl={"type": "case"}),
            "items": MetaList(data=[StrNode("a"), MetaDict(data={"b": StrNode("c")})]),
            "link": LinkNode(target="$MEM.secret"),
        },
        metadata="案例",
        ctrl={"type": "case_root"},
    )


def _mount(core: Core, root: str = "out"):
    device = _device_class()(root=root)
    core.mem.mount("mem_export", device)
    device.mount_path = "mem_export"
    device.attach_core(core)
    return device


def _write(core: Core, source: str, file: str) -> None:
    core.mem.set(
        "$MEM.mem_export",
        json.dumps({"source": source, "file": file}, ensure_ascii=False),
    )


@pytest.fixture
def mounted(tmp_path):
    core = _core(tmp_path)
    core.mem.root["case"] = _case_node()
    core.mem.root["secret"] = StrNode("不应通过链接被读出来")
    device = _mount(core)
    return core, device, tmp_path / "out"


class TestManualAndReads:
    def test_root_returns_manual(self, mounted):
        core, _device, root = mounted
        text = core.unwrap("$MEM.mem_export", for_llm=True)
        assert "mem_export[root=" in text
        assert "last: 无" in text
        assert "$MEM.mem_export.last" in text
        assert "$MEM.mem_export.export" in text
        assert '"source":"$MEM.case"' in text

    def test_export_action_returns_usage(self, mounted):
        core, _device, _root = mounted
        text = core.unwrap("$MEM.mem_export.export", for_llm=True)
        assert "source" in text and "file" in text
        assert '"$MEM.case"' in text

    def test_last_initially_empty(self, mounted):
        core, _device, _root = mounted
        assert "尚未导出" in core.unwrap("$MEM.mem_export.last", for_llm=True)

    def test_unknown_subpath_rejected(self, mounted):
        core, _device, _root = mounted
        with pytest.raises(VMMemoryError):
            core.unwrap("$MEM.mem_export.nope", for_llm=True)

    def test_subpath_get_rejected(self, mounted):
        _core_, device, _root = mounted
        with pytest.raises(MemoryTypeError):
            device["last"]


class TestExport:
    def test_dict_subtree_is_explicit_node_json(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case", "case.json")
        target = root / "case.json"
        assert target.is_file()
        exported = json.loads(target.read_text(encoding="utf-8"))
        assert exported == serialize_node(core.mem.root["case"])
        assert deserialize_node(exported).get_metadata() == "案例"

    def test_meta_and_str_ctrl_survive(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case", "case.json")
        exported = json.loads((root / "case.json").read_text(encoding="utf-8"))
        assert exported["meta"] == "案例"
        assert exported["ctrl"] == {"type": "case_root"}
        assert exported["value"]["title"]["ctrl"] == {"type": "case"}

    def test_unicode_is_not_ascii_escaped(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case", "case.json")
        text = (root / "case.json").read_text(encoding="utf-8")
        assert "例子" in text
        assert "\\u4f8b" not in text

    def test_link_is_exported_as_link_not_followed(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case", "case.json")
        exported = json.loads((root / "case.json").read_text(encoding="utf-8"))
        link = exported["value"]["link"]
        assert link["kind"] == "link"
        assert link["target"] == "$MEM.secret"
        assert "不应通过链接被读出来" not in json.dumps(exported, ensure_ascii=False)

    def test_source_itself_can_be_link(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case.link", "link.json")
        exported = json.loads((root / "link.json").read_text(encoding="utf-8"))
        assert exported["kind"] == "link"
        assert exported["target"] == "$MEM.secret"

    def test_list_index_and_nested_dict(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case.items.1", "item.json")
        exported = json.loads((root / "item.json").read_text(encoding="utf-8"))
        assert exported["kind"] == "dict"
        assert exported["value"]["b"]["value"] == "c"

    def test_last_summary_matches_file(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case", "case.json")
        last = json.loads(core.unwrap("$MEM.mem_export.last", for_llm=False))
        data = (root / "case.json").read_bytes()
        assert last["source"] == "$MEM.case"
        assert last["path"] == "case.json"
        assert last["file"] == str((root / "case.json").resolve())
        assert last["bytes"] == len(data)
        assert last["nodes"] == 7
        assert last["sha256"] == __import__("hashlib").sha256(data).hexdigest()

    def test_second_export_overwrites(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case.title", "x.json")
        first = (root / "x.json").read_text(encoding="utf-8")
        _write(core, "$MEM.case.items", "x.json")
        second = (root / "x.json").read_text(encoding="utf-8")
        assert first != second
        assert json.loads(second)["kind"] == "list"

    def test_parent_directories_are_created(self, mounted):
        core, _device, root = mounted
        _write(core, "$MEM.case", "a/b/c.json")
        assert (root / "a" / "b" / "c.json").is_file()

    def test_root_is_created_on_first_export(self, tmp_path):
        core = _core(tmp_path)
        core.mem.root["case"] = StrNode("v")
        _mount(core, root="deep/export")
        out = tmp_path / "deep" / "export"
        assert not out.exists()
        _write(core, "$MEM.case", "v.json")
        assert (out / "v.json").is_file()


class TestSourceBoundaries:
    def test_missing_source(self, mounted):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match="源路径不存在"):
            _write(core, "$MEM.missing", "x.json")
        assert not (root / "x.json").exists()

    def test_intermediate_link_is_rejected(self, mounted):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match="链接节点"):
            _write(core, "$MEM.case.link.x", "x.json")
        assert not (root / "x.json").exists()

    def test_intermediate_string_is_rejected(self, mounted):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match="字符串节点"):
            _write(core, "$MEM.case.title.x", "x.json")
        assert not (root / "x.json").exists()

    def test_negative_list_index_is_rejected(self, mounted):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match="负下标"):
            _write(core, "$MEM.case.items.-1", "x.json")
        assert not (root / "x.json").exists()

    def test_list_index_out_of_range(self, mounted):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match="越界"):
            _write(core, "$MEM.case.items.2", "x.json")
        assert not (root / "x.json").exists()

    def test_root_source_is_rejected(self, mounted):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match=r"\$MEM"):
            _write(core, "$MEM", "x.json")
        assert not (root / "x.json").exists()

    def test_empty_segment_is_rejected(self, mounted):
        core, _device, _root = mounted
        for source in ("$MEM.", "$MEM..case", "$MEM.case."):
            with pytest.raises(VMMemoryError, match="空段"):
                _write(core, source, "x.json")


class TestCommandBoundaries:
    @pytest.mark.parametrize(
        "content",
        [
            "",
            "   ",
            "not json",
            "[]",
            '{"source": "$MEM.case"}',
            '{"file": "x.json"}',
            '{"source": "$MEM.case", "file": "x.json", "extra": 1}',
            '{"source": 1, "file": "x.json"}',
            '{"source": "$MEM.case", "file": 1}',
            '{"source": "$MEM", "file": "x.json"}',
            '{"source": "$MEM.case", "file": ""}',
        ],
    )
    def test_bad_command_is_rejected(self, mounted, content):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError):
            core.mem.set("$MEM.mem_export", content)
        assert not (root / "x.json").exists()

    def test_multiline_json_is_accepted(self, mounted):
        core, _device, root = mounted
        content = '{\n  "source": "$MEM.case",\n  "file": "pretty.json"\n}'
        core.mem.set("$MEM.mem_export", content)
        assert (root / "pretty.json").is_file()

    def test_subpath_write_is_rejected(self, mounted):
        core, _device, _root = mounted
        with pytest.raises(VMMemoryError):
            core.mem.set("$MEM.mem_export.file", "x.json")

    def test_subpath_set_rejected(self, mounted):
        _core_, device, _root = mounted
        with pytest.raises(MemoryTypeError):
            device["file"] = "x.json"

    def test_root_must_be_nonempty_string(self):
        with pytest.raises(VMMemoryError):
            _device_class()(root="")
        with pytest.raises(VMMemoryError):
            _device_class()(root=None)


class TestDestinationBoundaries:
    def test_absolute_path_is_rejected(self, mounted):
        core, _device, _root = mounted
        with pytest.raises(VMMemoryError, match="相对 root"):
            _write(core, "$MEM.case", "/tmp/escape.json")

    @pytest.mark.skipif(os.name != "nt", reason="Windows 的根、盘符和 UNC 路径语义")
    @pytest.mark.parametrize("file", [
        r"\tmp\escape.json",
        "C:/escape.json",
        "C:escape.json",
        "//server/share/escape.json",
    ])
    def test_windows_rooted_paths_are_rejected(self, mounted, file):
        core, _device, root = mounted
        with pytest.raises(VMMemoryError, match="相对 root"):
            _write(core, "$MEM.case", file)
        assert not (root / "escape.json").exists()

    def test_dotdot_is_rejected(self, mounted):
        core, _device, _root = mounted
        with pytest.raises(VMMemoryError, match=r"\.\."):
            _write(core, "$MEM.case", "../escape.json")

    def test_target_directory_is_rejected(self, mounted):
        core, _device, root = mounted
        (root / "dir").mkdir(parents=True)
        with pytest.raises(VMMemoryError, match="指向目录"):
            _write(core, "$MEM.case", "dir")

    @requires_symlink
    def test_symlink_escape_is_rejected(self, mounted, tmp_path):
        core, _device, root = mounted
        root.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        (root / "link").symlink_to(outside, target_is_directory=True)
        with pytest.raises(VMMemoryError, match="越出 root"):
            _write(core, "$MEM.case", "link/escape.json")
        assert not (outside / "escape.json").exists()

    def test_root_that_is_a_file_is_rejected(self, tmp_path):
        target = tmp_path / "not_a_dir"
        target.write_text("x", encoding="utf-8")
        core = _core(tmp_path)
        core.mem.root["case"] = StrNode("v")
        _mount(core, root="not_a_dir")
        with pytest.raises(VMMemoryError, match="不是目录"):
            core.unwrap("$MEM.mem_export", for_llm=True)

    def test_failed_write_keeps_old_file_and_last(self, mounted, monkeypatch):
        core, _device, root = mounted
        _write(core, "$MEM.case.title", "x.json")
        old = (root / "x.json").read_bytes()
        old_last = core.unwrap("$MEM.mem_export.last", for_llm=False)

        # 设备模块由 importlib 单独加载，不能直接 monkeypatch 全局 os.replace；
        # 通过让目标父路径变成一个文件来制造写失败，同时保留同名旧文件不可能。
        # 这里改为直接调用设备内部写入函数，验证临时文件清理与旧文件不变。
        def boom(src, dst):
            raise OSError("boom")

        monkeypatch.setattr("os.replace", boom)
        with pytest.raises(VMMemoryError, match="写入失败"):
            _write(core, "$MEM.case.items", "x.json")
        assert (root / "x.json").read_bytes() == old
        assert core.unwrap("$MEM.mem_export.last", for_llm=False) == old_last
        assert not list(root.glob(".mem_export-*.tmp"))

    def test_failed_command_does_not_update_last(self, mounted):
        core, _device, _root = mounted
        _write(core, "$MEM.case", "ok.json")
        before = core.unwrap("$MEM.mem_export.last", for_llm=False)
        with pytest.raises(VMMemoryError):
            _write(core, "$MEM.missing", "bad.json")
        assert core.unwrap("$MEM.mem_export.last", for_llm=False) == before


class TestRootResolution:
    def test_relative_root_uses_image_dir(self, tmp_path, monkeypatch):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        core = _core(tmp_path)
        core.mem.root["case"] = StrNode("v")
        _mount(core, root="out")
        _write(core, "$MEM.case", "v.json")
        assert (tmp_path / "out" / "v.json").is_file()
        assert not (elsewhere / "out" / "v.json").exists()

    def test_absolute_root_ignores_image_dir(self, tmp_path):
        absolute = tmp_path / "absolute"
        core = _core(tmp_path)
        core.mem.root["case"] = StrNode("v")
        _mount(core, root=str(absolute))
        _write(core, "$MEM.case", "v.json")
        assert (absolute / "v.json").is_file()
