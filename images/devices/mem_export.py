"""MemExportDevice：把运行时指定的一个 $MEM 数据子树导出为宿主文件系统上的 JSON 文件。

地址语法（设备内部空间，与内存树的点号路径无关）：

    $MEM.mem_export                    设备说明书
    $MEM.mem_export.last               最近一次成功导出的摘要（JSON 字符串）
    $MEM.mem_export.export             导出命令的用法
    写 $MEM.mem_export                 写入 JSON 命令，触发一次导出：
                                       {"source": "$MEM.case", "file": "case.json"}

导出内容是 `memory_codec.serialize_node(源节点)` 的结果：UTF-8、indent=2、末尾换行，
与镜像 `mem` 段、`persist_to`、快照使用同一种显式节点格式。文件没有外层包装，可以
直接当作镜像 mem 段里一个键的节点值，或交给 `memory_codec.deserialize_node`。

边界：

- **源按命令选择**：`source` 必须以 `$MEM.` 开头、段非空，不能是 `$MEM` 根本身。
  设备按真实段路径从 `core.mem.root` 逐段走树；`MetaList` 下标必须是非负整数。
- **不跟随链接、不读取设备**：中间经过 `LinkNode` 报错；源节点本身是 `LinkNode` 时
  原样导出成 `{"kind": "link", "target": ...}`。这样导出不会阻塞在设备的读接口上，
  也不会因为链接产生副作用。
- **落点关在 root 内**：`file` 必须是相对 root 的路径；拒绝带根、盘符或 UNC
  起点的路径、`..` 段、解析后越出 root 的符号链接。父目录按需创建，目标是已存在目录时拒绝。
- **原子替换**：先写同目录临时文件（权限 0600），fsync 后 `os.replace`；失败时清理
  临时文件，旧文件与 `last` 都不变。
- **子路径只读**：除根地址的导出命令外，子路径写入一律 `MemoryTypeError`。
- 设备不发布事件（不实现 `after_event`），也不参与监听授权（保持基类拒绝）。

`root` 参数：相对路径相对 `core.image_dir` 解析，没有接入 Core 时相对进程 cwd；
不存在时首次导出创建。设备内部状态（`last`）不进快照与 journal。

本文件不提供镜像。镜像里的声明形状：

    {"path": "mem_export", "file": "devices/mem_export.py",
     "class": "MemExportDevice", "args": {"root": "out/export"}}
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, List, Optional, Tuple

from avm.exceptions import MemoryKeyNotFoundError, MemoryTypeError, VMMemoryError
from avm.memory_codec import serialize_node
from avm.memory_device import MemoryDevice
from avm.types import LinkNode, MetaDict, MetaList

DEVICE_NAME = "mem_export"
_COMMAND_KEYS = frozenset({"source", "file"})


def _shown_mem_path(segments: List[str]) -> str:
    return "$MEM." + ".".join(segments) if segments else "$MEM"


class MemExportDevice(MemoryDevice):
    """把运行时选定的 `$MEM` 数据子树导出成宿主上的单个显式节点 JSON 文件。

    写入（根地址）是一条命令，不是数据写入：内容必须是 JSON 对象
    `{"source": "$MEM.<路径>", "file": "<相对 root 的路径>"}`。成功后将摘要放进
    `$MEM.mem_export.last`；失败返回 `Error: ...`，上一次成功摘要保持不变。

    参数：
        root：宿主落点根目录。相对路径相对 `core.image_dir`（由 `attach_core` 注入），
            未接入 Core 时相对进程 cwd；不存在时首次导出创建。
    """

    def __init__(self, root: str):
        if not isinstance(root, str) or not root.strip():
            raise VMMemoryError("mem_export 的 root 必须是非空字符串")
        self._root_arg = root.strip()
        self._root_resolved: Optional[Path] = None
        self._core = None
        self._last: Optional[dict] = None

    def attach_core(self, core) -> None:
        self._core = core
        # root 的相对基准是 core.image_dir；注入 Core 后重新解析一次。
        self._root_resolved = None

    # ------------------------------------------------------------------
    # 宿主落点
    # ------------------------------------------------------------------

    def _root_dir(self) -> Path:
        if self._root_resolved is not None:
            return self._root_resolved
        image_dir = getattr(self._core, "image_dir", None) if self._core is not None else None
        base = Path(image_dir) if image_dir else Path.cwd()
        raw = Path(self._root_arg).expanduser()
        candidate = raw if raw.is_absolute() else base / raw
        try:
            resolved = candidate.resolve()
        except OSError as e:
            raise VMMemoryError(
                f"mem_export 的 root 无法解析：{self._root_arg!r}（{e}）"
            ) from None
        if resolved.exists() and not resolved.is_dir():
            raise VMMemoryError(f"mem_export 的 root 不是目录：{resolved}")
        self._root_resolved = resolved
        return resolved

    def _resolve_dest(self, relative: str) -> Tuple[Path, str]:
        if not isinstance(relative, str):
            raise MemoryTypeError(
                f"mem_export 的 file 必须是字符串，得到 {type(relative).__name__}"
            )
        text = relative.strip()
        if not text:
            raise VMMemoryError("mem_export 的 file 不能为空")
        if "\n" in text or "\r" in text:
            raise VMMemoryError("mem_export 的 file 不能含换行")
        rel = Path(text)
        if rel.anchor:
            raise VMMemoryError(f"mem_export 的 file 必须是相对 root 的路径：{text!r}")
        if any(part == ".." for part in rel.parts):
            raise VMMemoryError(f"mem_export 的 file 不允许 .. 段：{text!r}")
        root = self._root_dir()
        try:
            target = (root / rel).resolve()
        except OSError as e:
            raise VMMemoryError(f"mem_export 的 file 无法解析：{text!r}（{e}）") from None
        try:
            rel_resolved = target.relative_to(root)
        except ValueError:
            raise VMMemoryError(
                f"mem_export 的 file 越出 root：{text!r}（root={root}）"
            ) from None
        if target == root:
            raise VMMemoryError("mem_export 的 file 不能指向 root 本身")
        if target.exists() and target.is_dir():
            raise VMMemoryError(f"mem_export 的 file 指向目录：{target}")
        return target, str(rel_resolved)

    @staticmethod
    def _write_atomic(target: Path, data: bytes) -> None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise VMMemoryError(
                f"mem_export 无法创建目标目录 {target.parent}: {e}"
            ) from None
        fd = None
        tmp_name = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=".mem_export-", suffix=".tmp", dir=str(target.parent)
            )
            with os.fdopen(fd, "wb") as f:
                fd = None
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, target)
            tmp_name = None
        except OSError as e:
            raise VMMemoryError(f"mem_export 写入失败：{target}: {e}") from None
        finally:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # 源树与命令
    # ------------------------------------------------------------------

    @staticmethod
    def _source_segments(source: str) -> List[str]:
        if not isinstance(source, str) or not source.startswith("$MEM."):
            raise VMMemoryError(
                f"mem_export 的 source 必须形如 $MEM.<段>...：{source!r}"
            )
        segments = source[len("$MEM."):].split(".")
        if not segments or any(seg == "" for seg in segments):
            raise VMMemoryError(f"mem_export 的 source 不能有空段：{source!r}")
        return segments

    def _read_source(self, source: str) -> Any:
        if self._core is None:
            raise VMMemoryError("mem_export 未接入 Core，无法读取源子树")
        segments = self._source_segments(source)
        node: Any = self._core.mem.root
        walked: List[str] = []
        for seg in segments:
            if isinstance(node, LinkNode):
                raise VMMemoryError(
                    f"源路径经过链接节点 {_shown_mem_path(walked)}，链接不跟随：{source}"
                )
            if isinstance(node, (dict, MetaDict)):
                if seg not in node:
                    raise MemoryKeyNotFoundError(
                        f"源路径不存在：{source}（{_shown_mem_path(walked)} 下没有键 {seg!r}）"
                    )
                node = node[seg]
            elif isinstance(node, (list, MetaList)):
                try:
                    index = int(seg)
                except (TypeError, ValueError):
                    raise VMMemoryError(
                        f"源路径的列表下标必须是整数：{source}（{seg!r}）"
                    ) from None
                if index < 0:
                    raise VMMemoryError(
                        f"源路径不支持负下标：{source}（{seg!r}）"
                    )
                if index >= len(node):
                    raise VMMemoryError(
                        f"源路径下标越界：{_shown_mem_path(walked)} 的长度为 {len(node)}，"
                        f"不能取 {index}：{source}"
                    )
                node = node[index]
            elif isinstance(node, str):
                raise VMMemoryError(
                    f"源路径经过字符串节点 {_shown_mem_path(walked)}：{source}"
                )
            else:
                raise VMMemoryError(
                    f"源路径经过不支持的类型 {type(node).__name__}：{source}"
                )
            walked.append(seg)
        return node

    @staticmethod
    def _parse_command(value: Any) -> Tuple[str, str]:
        if not isinstance(value, str):
            raise MemoryTypeError(
                f"mem_export 的写入必须是 JSON 字符串，得到 {type(value).__name__}"
            )
        text = value.strip()
        if not text:
            raise VMMemoryError(MemExportDevice._usage())
        try:
            command = json.loads(text)
        except ValueError as e:
            raise VMMemoryError(
                f"mem_export 的写入不是合法 JSON：{e}；命令形状见 .export"
            ) from None
        if not isinstance(command, dict):
            raise VMMemoryError("mem_export 的写入必须是 JSON 对象，不能是数组或标量")
        extra = sorted(set(command) - _COMMAND_KEYS)
        if extra:
            raise VMMemoryError(
                f"mem_export 不认识的命令字段：{extra}（只接受 source 与 file）"
            )
        source = command.get("source")
        file = command.get("file")
        if not isinstance(source, str) or not source:
            raise VMMemoryError("mem_export 的 source 必须是非空字符串")
        if not isinstance(file, str) or not file.strip():
            raise VMMemoryError("mem_export 的 file 必须是非空字符串")
        MemExportDevice._source_segments(source)
        return source, file.strip()

    @staticmethod
    def _count_nodes(payload: Any) -> int:
        if isinstance(payload, dict) and "kind" in payload:
            kind = payload.get("kind")
            if kind == "dict":
                return 1 + sum(
                    MemExportDevice._count_nodes(v)
                    for v in (payload.get("value") or {}).values()
                )
            if kind == "list":
                return 1 + sum(
                    MemExportDevice._count_nodes(v)
                    for v in (payload.get("value") or [])
                )
        return 1

    def _export(self, value: Any) -> None:
        source, file = self._parse_command(value)
        node = self._read_source(source)
        target, shown_path = self._resolve_dest(file)
        try:
            payload = serialize_node(node)
            text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        except (TypeError, ValueError) as e:
            raise VMMemoryError(f"mem_export 的源子树无法序列化为 JSON：{e}") from None
        data = text.encode("utf-8")
        self._write_atomic(target, data)
        self._last = {
            "source": source,
            "path": shown_path,
            "file": str(target),
            "bytes": len(data),
            "nodes": self._count_nodes(payload),
            "sha256": hashlib.sha256(data).hexdigest(),
            "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------------
    # MemoryDevice 接口
    # ------------------------------------------------------------------

    def set_value(self, value: Any) -> None:
        """根地址写入 = 一条导出命令；成功后才更新 last。"""
        self._export(value)

    def resolve_path(self, path: List[str]) -> Any:
        if not path:
            return self.to_llm_string()
        if len(path) == 1 and path[0] == "last":
            if self._last is None:
                return "mem_export 尚未导出：向 $MEM.mem_export 写入 JSON 导出命令。"
            return json.dumps(self._last, ensure_ascii=False, indent=2)
        if len(path) == 1 and path[0] == "export":
            return self._usage()
        raise VMMemoryError(
            "mem_export 支持 $MEM.mem_export / .last / .export；"
            "导出请向 $MEM.mem_export 写入 JSON 命令"
        )

    def __getitem__(self, key: str) -> Any:
        raise MemoryTypeError(
            "mem_export 的子路径只读（.last / .export）；"
            "导出请向 $MEM.mem_export 写入 JSON 命令"
        )

    def __setitem__(self, key: str, value: Any) -> None:
        raise MemoryTypeError(
            "mem_export 的子路径不允许写入；"
            "导出请向 $MEM.mem_export 写入 JSON 命令"
        )

    @staticmethod
    def _usage() -> str:
        return (
            "mem_export.export：向 $MEM.mem_export 写入一个 JSON 对象触发导出\n"
            '  例：{"source": "$MEM.case", "file": "case/2026-11-27.json"}\n'
            "  source 必填：$MEM.<段>...，不能是 $MEM 根；链接节点原样导出、不跟随\n"
            "  file 必填：相对 root 的路径；拒绝带根、盘符或 UNC 的路径、.. 与越出 root 的符号链接\n"
            "  只接受 source 与 file 两个键；成功后可读 $MEM.mem_export.last"
        )

    def to_llm_string(self) -> str:
        root = self._root_dir()
        if self._last is None:
            last = "last: 无"
        else:
            last = (
                f"last: {self._last.get('source')} -> {self._last.get('path')} "
                f"({self._last.get('bytes')}B)"
            )
        return (
            f"mem_export[root={root}]\n"
            f"{last}\n"
            "把运行时指定的一个 $MEM 数据子树一次性写成宿主文件系统上的显式节点 JSON。\n"
            "  $MEM.mem_export.last     最近一次成功导出的摘要（JSON）\n"
            "  $MEM.mem_export.export   导出命令的用法\n"
            "写入（触发导出，内容是一个 JSON 对象）：\n"
            '  {"source":"$MEM.case","file":"case/2026-11-27.json"}\n'
            "  source：$MEM.<段>...，不能是 $MEM 根；按内存树逐段走，链接节点原样导出、不跟随\n"
            "  file：相对 root 的路径；拒绝带根、盘符或 UNC 的路径、.. 与越出 root 的符号链接；父目录按需创建\n"
            "输出：单文件显式节点 JSON（与镜像 mem 段同格式），meta/ctrl 保留；原子替换。\n"
        )
