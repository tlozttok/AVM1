"""只读宿主采集器及其目录元数据。

采集器只返回固定字段的字典，不接触 AVM 状态，也不接受参数。进程采集在调用时
才导入 psutil，使服务在未安装该可选依赖时仍可提供其他采集器。
"""

from __future__ import annotations

import sys
from typing import Any


class CollectorError(Exception):
    """采集器无法提供结果的稳定错误类别。"""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


_EMPTY_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
}

_PROCESS_COUNT_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["count"],
    "properties": {
        "count": {"type": "integer", "minimum": 0},
    },
    "additionalProperties": False,
}

_SYSTEM_INFO_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["os"],
    "properties": {
        "os": {
            "type": "string",
            "enum": ["windows", "linux", "macos"],
        },
    },
    "additionalProperties": False,
}


# 键为 (采集器标识, 版本)。目录与调用校验都以这份定义作为服务事实。
COLLECTORS: dict[tuple[str, int], dict[str, Any]] = {
    ("process.count", 1): {
        "id": "process.count",
        "version": 1,
        "read_only": True,
        "description": "本次枚举中服务账户可见的不同进程标识数",
        "input": _EMPTY_INPUT_SCHEMA,
        "output": _PROCESS_COUNT_OUTPUT_SCHEMA,
    },
    ("system.info", 1): {
        "id": "system.info",
        "version": 1,
        "read_only": True,
        "description": "服务所在系统的类别",
        "input": _EMPTY_INPUT_SCHEMA,
        "output": _SYSTEM_INFO_OUTPUT_SCHEMA,
    },
}


def _collect_process_count() -> dict[str, int]:
    try:
        import psutil
    except ImportError as exc:
        raise CollectorError("unavailable_collector") from exc
    try:
        return {"count": len(set(psutil.pids()))}
    except (PermissionError, psutil.AccessDenied) as exc:
        raise CollectorError("permission_denied") from exc


def _collect_system_info() -> dict[str, str]:
    if sys.platform.startswith("win"):
        os_name = "windows"
    elif sys.platform.startswith("linux"):
        os_name = "linux"
    elif sys.platform == "darwin":
        os_name = "macos"
    else:
        raise CollectorError("unavailable_collector")
    return {"os": os_name}


def collect(collector_id: str) -> dict:
    """执行一次采集，返回该采集器的 value 字典。

    未知采集器报告不可用；采集过程中的异常向上传播，由调用方映射为
    collection_failed。
    """

    if collector_id == "process.count":
        return _collect_process_count()
    if collector_id == "system.info":
        return _collect_system_info()
    raise CollectorError("unavailable_collector")
