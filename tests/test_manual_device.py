"""`$MEM.manual` 手册设备：索引、章节、搜索、只读。"""

import pytest

from avm.core import Core
from avm.exceptions import MemoryTypeError, VMMemoryError
from avm.image import mount_device_entry

MANUAL_DEVICE = {
    "path": "manual",
    "file": "images/devices/manual.py",
    "class": "ManualDevice",
    "args": {},
}


def _core_with_manual():
    core = Core()
    mount_device_entry(core, dict(MANUAL_DEVICE))
    return core


def test_index_lists_every_chapter_and_reading_rules():
    core = _core_with_manual()
    index = core.unwrap("$MEM.manual", for_llm=True)
    assert "AVM 手册" in index
    assert '$MEM.manual.find."<搜索词>"' in index
    for key in ("start", "memory", "tools", "programs", "events", "errors",
                "devices", "os", "lifecycle", "recipes", "limits", "dev"):
        assert f"  {key}" in index


def test_every_chapter_reads_and_is_nonempty():
    core = _core_with_manual()
    for key in ("start", "world", "memory", "tools", "programs", "conversations",
                "events", "errors", "devices", "os", "lifecycle", "recipes",
                "limits", "dev"):
        text = core.unwrap(f"$MEM.manual.{key}", for_llm=True)
        assert isinstance(text, str) and text.strip(), key
        assert text.startswith("# "), key


def test_search_returns_locations_and_pages():
    core = _core_with_manual()
    found = core.unwrap('$MEM.manual.find."memory_make"', for_llm=True)
    assert "处" in found
    assert "memory" in found
    # 搜索词可以带点号：Core 按点号切段，设备把引号区间接回来。
    dotted = core.unwrap('$MEM.manual.find."plm.python"', for_llm=True)
    assert "plm.python" in dotted or "plm" in dotted
    empty = core.unwrap('$MEM.manual.find."不存在的词xyzzy"', for_llm=True)
    assert "没有找到" in empty


def test_bad_paths_report_available_chapters():
    core = _core_with_manual()
    with pytest.raises(VMMemoryError) as excinfo:
        core.unwrap("$MEM.manual.no_such_chapter", for_llm=True)
    assert "没有章节" in str(excinfo.value)
    assert "memory" in str(excinfo.value)

    with pytest.raises(VMMemoryError):
        core.unwrap('$MEM.manual.find.memory_make', for_llm=True)


def test_manual_is_read_only():
    core = _core_with_manual()
    with pytest.raises(MemoryTypeError):
        core.mem.set("$MEM.manual", "x")
    with pytest.raises(MemoryTypeError):
        core.mem.devices["manual"].set_value("x")
