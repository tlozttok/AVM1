"""ManualDevice：把 `manual/` 下的章节作为只读设备挂给对话。

地址语法（设备内部空间，与内存树的点号路径无关）：

    $MEM.manual                         索引（标题、承诺、读法、章节表）
    $MEM.manual.index                   同上
    $MEM.manual.<章节>                  整章原文
    $MEM.manual.find."<搜索词>"          在全部章节里找子串（不区分大小写）
    $MEM.manual.find."<搜索词>".<页>     搜索分页；页从 0 开始，每页 20 条

章节由 `manual/manifest.json` 声明（key/file/title/summary），文件是 UTF-8 Markdown。
读设备本身与读章节都现读文件：作者改文件后不需要重启内核；文件缺失/格式坏按
`VMMemoryError` 报错，不返回半份手册。

本设备只读：根与子路径写入都抛 `MemoryTypeError`。它不发布事件，不参与监听授权。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from avm.exceptions import MemoryTypeError, VMMemoryError
from avm.memory_device import MemoryDevice

_HERE = Path(__file__).resolve().parent
_DEFAULT_DIR = _HERE / "manual"
_SEARCH_PAGE_SIZE = 20
_MAX_QUERY_CHARS = 200


def _unescape(text: str) -> str:
    out: List[str] = []
    index = 0
    while index < len(text):
        ch = text[index]
        if ch == "\\" and index + 1 < len(text) and text[index + 1] in ('"', "\\"):
            out.append(text[index + 1])
            index += 2
            continue
        out.append(ch)
        index += 1
    return "".join(out)


def _ends_with_unescaped_quote(text: str) -> bool:
    if len(text) < 2 or not text.endswith('"'):
        return False
    backslashes = 0
    index = len(text) - 2
    while index >= 0 and text[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 0


def _take_quoted(segments: List[str], subject: str) -> Tuple[str, List[str]]:
    """还原引号区间：Core 按点号切段，`"a.b"` 到设备是 ['"a', 'b"']。

    返回（去掉引号的字符串，引号之后的段）。首个参数段没有引号或引号未闭合都报错。
    """
    if not segments or not segments[0].startswith('"'):
        raise VMMemoryError(f'{subject} 的参数必须用双引号包裹，例如 .find."memory_make"')
    buf = segments[0]
    index = 1
    while not _ends_with_unescaped_quote(buf):
        if index >= len(segments):
            raise VMMemoryError(f"{subject} 的参数引号未闭合")
        buf = buf + "." + segments[index]
        index += 1
    return _unescape(buf[1:-1]), segments[index:]


class ManualDevice(MemoryDevice):
    """只读手册设备。

    参数：
        directory：章节目录。相对路径按本设备文件所在目录解析；缺省 `manual`。
    """

    def __init__(self, directory: str = "manual"):
        if not isinstance(directory, str) or not directory.strip():
            raise VMMemoryError("manual 的 directory 必须是非空字符串")
        base = Path(__file__).resolve().parent
        candidate = Path(directory)
        self._directory = candidate if candidate.is_absolute() else base / candidate
        self._manifest = self._load_manifest()

    # ------------------------------------------------------------------
    # 清单与文件
    # ------------------------------------------------------------------

    def _load_manifest(self) -> dict:
        path = self._directory / "manifest.json"
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except OSError as e:
            raise VMMemoryError(f"manual 清单不可读：{path}（{e}）") from None
        except ValueError as e:
            raise VMMemoryError(f"manual 清单不是合法 JSON：{path}（{e}）") from None
        if not isinstance(raw, dict):
            raise VMMemoryError("manual 清单必须是 JSON 对象")
        title = raw.get("title")
        version = raw.get("version")
        intro = raw.get("intro")
        promise = raw.get("promise")
        chapters = raw.get("chapters")
        if not isinstance(title, str) or not title.strip():
            raise VMMemoryError("manual 清单缺少非空 title")
        if not isinstance(version, str) or not version.strip():
            raise VMMemoryError("manual 清单缺少非空 version")
        if not isinstance(intro, str) or not intro.strip():
            raise VMMemoryError("manual 清单缺少非空 intro")
        if not isinstance(promise, str) or not promise.strip():
            raise VMMemoryError("manual 清单缺少非空 promise")
        if not isinstance(chapters, list) or not chapters:
            raise VMMemoryError("manual 清单 chapters 必须是非空数组")
        seen = set()
        normalized = []
        for index, item in enumerate(chapters):
            if not isinstance(item, dict):
                raise VMMemoryError(f"manual 清单 chapters[{index}] 必须是对象")
            key = item.get("key")
            filename = item.get("file")
            chapter_title = item.get("title")
            summary = item.get("summary")
            if not isinstance(key, str) or not key or "." in key:
                raise VMMemoryError(f"manual 章节 key 非法：{key!r}")
            if key in seen:
                raise VMMemoryError(f"manual 章节 key 重复：{key!r}")
            if not isinstance(filename, str) or not filename:
                raise VMMemoryError(f"manual 章节 {key} 缺少 file")
            if not isinstance(chapter_title, str) or not chapter_title:
                raise VMMemoryError(f"manual 章节 {key} 缺少 title")
            if not isinstance(summary, str) or not summary:
                raise VMMemoryError(f"manual 章节 {key} 缺少 summary")
            seen.add(key)
            normalized.append({
                "key": key,
                "file": filename,
                "title": chapter_title,
                "summary": summary,
            })
        return {
            "title": title,
            "version": version,
            "intro": intro,
            "promise": promise,
            "chapters": normalized,
        }

    def _chapter_path(self, chapter: dict) -> Path:
        path = Path(chapter["file"])
        return path if path.is_absolute() else self._directory / path

    def _read_chapter(self, chapter: dict) -> str:
        path = self._chapter_path(chapter)
        try:
            return path.read_text(encoding="utf-8")
        except OSError as e:
            raise VMMemoryError(
                f"手册章节文件不可读：{chapter['key']}（{path}）：{e}"
            ) from None
        except UnicodeDecodeError as e:
            raise VMMemoryError(
                f"手册章节文件不是 UTF-8：{chapter['key']}（{path}）：{e}"
            ) from None

    # ------------------------------------------------------------------
    # 索引
    # ------------------------------------------------------------------

    def _index_text(self) -> str:
        chapters = self._manifest["chapters"]
        lines = [
            f"{self._manifest['title']}（{self._manifest['version']}）",
            "",
            self._manifest["intro"],
            "",
            "承诺：" + self._manifest["promise"],
            "",
            "读法：",
            "  $MEM.manual                       这份索引",
            "  $MEM.manual.<章节>                读整章（例如 $MEM.manual.memory）",
            '  $MEM.manual.find."<搜索词>"        在全部章节里搜索（可加 .<页>，每页 20 条）',
            "",
            "章节（按常用程度排序）：",
        ]
        for chapter in chapters:
            lines.append(f"  {chapter['key']:<13} {chapter['title']} —— {chapter['summary']}")
        lines.extend([
            "",
            "说明：$MEM.sys.manual 是作者前言（哲学与总则）；$MEM.sys.handbook 是 base 的短约定。"
            "技术细节以本设备为准。",
        ])
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 搜索
    # ------------------------------------------------------------------

    @staticmethod
    def _section_of(lines: List[str], line_index: int) -> str:
        """向上找最近的 Markdown 标题；没有就返回空串。"""
        for index in range(line_index, -1, -1):
            text = lines[index].strip()
            if text.startswith("#"):
                return text.lstrip("#").strip()
        return ""

    def _search_text(self, query: str) -> List[dict]:
        needle = query.lower()
        matches = []
        for chapter in self._manifest["chapters"]:
            text = self._read_chapter(chapter)
            lines = text.splitlines()
            for number, line in enumerate(lines, start=1):
                if needle in line.lower():
                    matches.append({
                        "chapter": chapter["key"],
                        "title": chapter["title"],
                        "section": self._section_of(lines, number - 1),
                        "line": number,
                        "text": line.strip(),
                    })
        return matches

    def _search(self, query: str, page: int) -> str:
        query = query.strip()
        if not query:
            raise VMMemoryError("搜索词不能为空")
        if len(query) > _MAX_QUERY_CHARS:
            raise VMMemoryError(f"搜索词不能超过 {_MAX_QUERY_CHARS} 字符")
        matches = self._search_text(query)
        total = len(matches)
        if total == 0:
            return f'没有找到 "{query}"（在 {len(self._manifest["chapters"])} 章里搜索）'
        pages = (total + _SEARCH_PAGE_SIZE - 1) // _SEARCH_PAGE_SIZE
        page = max(0, page)
        if page >= pages:
            return f'"{query}" 共 {total} 处，第 {page} 页为空（共 {pages} 页）'
        start = page * _SEARCH_PAGE_SIZE
        chunk = matches[start:start + _SEARCH_PAGE_SIZE]
        lines = [f'"{query}" 共 {total} 处，第 {page}/{pages - 1} 页：']
        for item in chunk:
            where = item["chapter"]
            if item["section"]:
                where += " · " + item["section"]
            lines.append(
                f'  {where} · L{item["line"]}\n    {item["text"][:240]}'
            )
        if page + 1 < pages:
            lines.append(f'下一页：$MEM.manual.find."{query}".{page + 1}')
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 设备接口
    # ------------------------------------------------------------------

    def attach_core(self, core) -> None:
        self._core = core

    def pretend_as_type(self) -> str:
        return "str"

    def to_llm_string(self) -> str:
        return self._index_text()

    def resolve_path(self, path):
        if not path:
            return self._index_text()
        head = path[0]
        if head == "index" and len(path) == 1:
            return self._index_text()
        if head == "find":
            query, rest = _take_quoted(path[1:], "find")
            page = 0
            if rest:
                if len(rest) != 1:
                    raise VMMemoryError('find 只接受一个可选页码：.find."词".<页>')
                try:
                    page = int(rest[0])
                except (TypeError, ValueError):
                    raise VMMemoryError(f"find 的页码必须是整数，得到 {rest[0]!r}") from None
                if page < 0:
                    raise VMMemoryError("find 的页码不能为负")
            return self._search(query, page)
        if len(path) == 1:
            for chapter in self._manifest["chapters"]:
                if chapter["key"] == head:
                    return self._read_chapter(chapter)
            keys = ", ".join(chapter["key"] for chapter in self._manifest["chapters"])
            raise VMMemoryError(f"没有章节 {head!r}（可用：{keys}）")
        raise VMMemoryError(
            "manual 支持根/索引、<章节>、find.\"<词>\"[.<页>]；"
            "章节内部小节不可单独寻址，用 find 定位后读整章"
        )

    def set_value(self, value) -> None:
        raise MemoryTypeError("manual 是只读设备，不允许写入")

    def __setitem__(self, key, value) -> None:
        raise MemoryTypeError("manual 是只读设备，不允许写入")

    def authorize_listener(self, event_type, remainder, owner_cid) -> bool:
        # 手册没有设备内部动作，监听它没有副作用；不额外授权（由 Guard 统一裁决）。
        return True
