"""对话能力（caps）：模式、组、根表、工具集、导入白名单与自述字段集合。

权限体系的机制层数据。本模块不依赖 Core 与 Conversation，供两者引用：

- 模式（mode）：kernel / user。内核态持有真实 `MEM` 根；用户态只持有自己的根表。
- 组（groups）：镜像层权限策略使用的标签，事件载荷会带上它。
- 根表（roots）：根名 -> `$MEM` 之后的真实段序列。解析引用时第一段按本表匹配；
  每个能力另含固定的 `whoami` 自述根。
- 工具集（tools）：本对话可调用的指令名集合，是 ALL_TOOL_NAMES 的子集。
- 导入白名单（imports）：本对话额外可 import 的模块名，是宿主模块目录
  （`avm/modules.py` 的 grantable_module_names()）的子集；基线模块 math/json/re
  不可裁剪、也不需要声明。
- 自述字段集合（whoami_fields）：`$whoami` 允许披露的字段名。

`AddressSpace` 是一次解析的地址上下文，含可选的调用者 uid；`Memory` 的公开方法
接受它，None 表示只允许 `MEM` 根（宿主与旧路径）。设计见：

    docs/private/Agents/implemented/design-permission-system-2026-10-27.md
    docs/private/Agents/implemented/design-event-layer-permission-2026-10-28.md
"""
from typing import Dict, Iterable, Mapping, Optional, Tuple

from .exceptions import IllegalOperationError, VMMemoryError
from .modules import grantable_module_names

MODE_KERNEL = "kernel"
WHOAMI_ROOT_NAME = "whoami"
# `$whoami` 当前可披露字段。缺省集合是固定的创建设置；以后增加字段时，旧对话不会
# 自动获得新字段，需要程序显式列出或由父对话允许。
WHOAMI_FIELDS = frozenset({
    "identity", "name", "mode", "groups", "roots", "tools", "imports", "event_scopes",
})
WHOAMI_DEFAULT_FIELDS = frozenset(WHOAMI_FIELDS)
# 内核保留设备（挂载在 $MEM 下）：它们的路径是保留区，不能被镜像根注册表
# 或运行期授予根指向（设备本身也不可作为普通根授予）。control 是唯一写入口；
# module_loader 是单一用途命令设备，也不交给 guest 根。
CONTROL_DEVICE_ROOTS = frozenset(
    {"conversations", "roots", "caps", "control", "module_loader",
     WHOAMI_ROOT_NAME}
)
MODE_USER = "user"
MODES = (MODE_KERNEL, MODE_USER)

MEM_ROOT_NAME = "MEM"

# 指令集的工具名。与 core._instruction_registry() 的键必须一致；
# tests/test_capabilities.py 钉住这条，避免两处清单漂移。
ALL_TOOL_NAMES = frozenset({
    "memory_read",
    "memory_write",
    "memory_make",
    "memory_delete",
    "edit_metadata",
    "create_cmd",
    "create_sub",
    "send_instruction",
    "close_conversation",
    "listen_event",
})

# 根命名空间的保留名：MEM 是物理空间根，conv/batch 是 Core.unwrap 的伪根，
# whoami 是每个能力自带的自述根。
RESERVED_ROOT_NAMES = frozenset({MEM_ROOT_NAME, "conv", "batch", "caps", WHOAMI_ROOT_NAME})
EVENT_INBOUND_SEND = "inbound_send"
EVENT_OWN_REQUESTS = "own_requests"
EVENT_SCOPES = frozenset({EVENT_INBOUND_SEND, EVENT_OWN_REQUESTS})
# 内部根表允许出现的保留根：MEM 由内核态持有，caps 由 Core 绑定到能力自述设备，
# whoami 由 Capability 固定指向自述设备。
INTERNAL_RESERVED_ROOTS = frozenset({MEM_ROOT_NAME, "caps", WHOAMI_ROOT_NAME})


def check_mode(mode) -> None:
    if mode not in MODES:
        raise IllegalOperationError(f"模式必须是 {list(MODES)} 之一，得到 {mode!r}")


def check_root_name(name, allow_reserved: frozenset = frozenset()) -> None:
    """根名规则：字符串、非空、不含点号、不以 $ 开头、不占用保留名。

    `allow_reserved` 给内部根表用：根表可以包含 MEM（内建根），但新声明的根不行。
    """
    if not isinstance(name, str):
        raise IllegalOperationError(f"根名必须是字符串，得到 {type(name).__name__}")
    if not name:
        raise IllegalOperationError("根名不能为空字符串")
    if "." in name:
        raise IllegalOperationError(f"根名不能包含点号（点号是路径分隔符）：{name!r}")
    if name.startswith("$"):
        raise IllegalOperationError(f"根名不能以 $ 开头：{name!r}")
    if name in RESERVED_ROOT_NAMES and name not in allow_reserved:
        raise IllegalOperationError(f"根名不能占用保留名：{name!r}（保留：{sorted(RESERVED_ROOT_NAMES)}）")


def _normalize_roots(roots: Optional[Mapping[str, Iterable[str]]]) -> Dict[str, Tuple[str, ...]]:
    if roots is None:
        return {MEM_ROOT_NAME: ()}
    if not isinstance(roots, Mapping):
        raise IllegalOperationError(f"根表必须是映射（根名 -> 段序列），得到 {type(roots).__name__}")
    table: Dict[str, Tuple[str, ...]] = {}
    for name, segments in roots.items():
        check_root_name(name, allow_reserved=INTERNAL_RESERVED_ROOTS)
        if isinstance(segments, str) or not isinstance(segments, (tuple, list)):
            raise IllegalOperationError(
                f"根 {name!r} 的目标必须是段序列（字符串列表），得到 {type(segments).__name__}"
            )
        segs = tuple(str(s) for s in segments)
        if any(seg == "" for seg in segs):
            raise IllegalOperationError(f"根 {name!r} 的目标不能有空段：{segs!r}")
        table[name] = segs
    return table


def _normalize_tools(tools: Optional[Iterable[str]]) -> frozenset:
    if tools is None:
        return ALL_TOOL_NAMES
    toolset = frozenset(tools)
    unknown = toolset - ALL_TOOL_NAMES
    if unknown:
        raise IllegalOperationError(
            f"未知工具名：{sorted(unknown)}（允许：{sorted(ALL_TOOL_NAMES)}）"
        )
    return toolset


def _normalize_imports(imports: Optional[Iterable[str]]) -> frozenset:
    """模块导入白名单：非空字符串、不含点号（与 import 的顶层模块语义一致）。

    目录成员资格由 Core 在创建对话时校验（capabilities 不依赖目录内容）。
    """
    if imports is None:
        return frozenset()
    names = []
    for name in imports:
        if not isinstance(name, str) or not name:
            raise IllegalOperationError(f"导入白名单项必须是非空字符串，得到 {name!r}")
        if "." in name:
            raise IllegalOperationError(f"导入白名单项不能包含点号（只支持顶层模块）：{name!r}")
        names.append(name)
    return frozenset(names)


def _normalize_event_scopes(scopes: Optional[Iterable[str]] = None) -> frozenset:
    if scopes is None:
        return EVENT_SCOPES
    if isinstance(scopes, str) or not isinstance(scopes, Iterable):
        raise IllegalOperationError("event_scopes 必须是字符串集合")
    out = frozenset(scopes)
    unknown = sorted(out - EVENT_SCOPES)
    if unknown:
        raise IllegalOperationError(f"未知事件范围：{unknown}")
    return out


def _normalize_whoami_fields(fields: Optional[Iterable[str]]) -> frozenset:
    """`$whoami` 允许披露的字段集合；None 用固定缺省集合。"""
    if fields is None:
        return WHOAMI_DEFAULT_FIELDS
    if isinstance(fields, str):
        raise IllegalOperationError("自述字段必须是字段名字符串列表，得到单个字符串")
    names = set()
    for field in fields:
        if not isinstance(field, str) or not field:
            raise IllegalOperationError(f"自述字段名必须是非空字符串，得到 {field!r}")
        names.add(field)
    unknown = names - WHOAMI_FIELDS
    if unknown:
        raise IllegalOperationError(
            f"未知自述字段：{sorted(unknown)}（允许：{sorted(WHOAMI_FIELDS)}）"
        )
    return frozenset(names)


class AddressSpace:
    """一次引用解析的地址上下文：根名 -> 真实段序列，以及可选的调用者 uid。

    None 或只含 MEM 的空上下文表示"只允许 `$MEM` 根"；`Memory` 的 `space=None`
    即此形态。调用者 uid 用于设备判断一次读取来自哪个对话，不参与根展开；
    对象按只读使用。
    """

    __slots__ = ("_roots", "caller_uid")

    def __init__(self, roots: Optional[Mapping[str, Iterable[str]]] = None,
                 *, caller_uid: Optional[str] = None):
        self._roots = _normalize_roots(roots) if roots is not None else {MEM_ROOT_NAME: ()}
        self.caller_uid = caller_uid

    def root(self, name: str) -> Optional[Tuple[str, ...]]:
        return self._roots.get(name)

    def names(self) -> Tuple[str, ...]:
        return tuple(self._roots)

    def has_mem(self) -> bool:
        return MEM_ROOT_NAME in self._roots

    def as_roots(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self._roots)

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, AddressSpace)
            and self._roots == other._roots
            and self.caller_uid == other.caller_uid
        )

    def __repr__(self) -> str:
        if self.caller_uid is None:
            return f"AddressSpace({self._roots!r})"
        return f"AddressSpace({self._roots!r}, caller_uid={self.caller_uid!r})"


class Capability:
    """对话能力：模式、组、根表、工具集、模块导入白名单与 `$whoami` 字段集合。

    对象创建后按只读使用；需要变体时用 `copy()` 重建。每个能力自带固定目标
    `whoami -> ("whoami",)` 的只读自述根。
    """

    __slots__ = ("mode", "groups", "roots", "tools", "imports", "whoami_fields", "event_scopes")

    def __init__(
        self,
        mode: str = MODE_KERNEL,
        groups: Iterable[str] = (),
        roots: Optional[Mapping[str, Iterable[str]]] = None,
        tools: Optional[Iterable[str]] = None,
        imports: Optional[Iterable[str]] = None,
        whoami_fields: Optional[Iterable[str]] = None,
        event_scopes: Optional[Iterable[str]] = None,
    ):
        check_mode(mode)
        self.mode = mode
        group_list = []
        for g in groups or ():
            if not isinstance(g, str) or not g:
                raise IllegalOperationError(f"组名必须是非空字符串，得到 {g!r}")
            group_list.append(g)
        self.groups: Tuple[str, ...] = tuple(group_list)
        self.roots: Dict[str, Tuple[str, ...]] = _normalize_roots(roots)
        if mode == MODE_USER and MEM_ROOT_NAME in self.roots:
            raise IllegalOperationError("用户态根表不能包含 MEM 根")
        self_roots = self.roots.get(WHOAMI_ROOT_NAME)
        if self_roots is not None and self_roots != (WHOAMI_ROOT_NAME,):
            raise IllegalOperationError(
                f"根 {WHOAMI_ROOT_NAME!r} 由内核固定指向自述设备，不能改写目标"
            )
        self.roots[WHOAMI_ROOT_NAME] = (WHOAMI_ROOT_NAME,)
        self.tools: frozenset = _normalize_tools(tools)
        self.imports: frozenset = _normalize_imports(imports)
        self.whoami_fields: frozenset = _normalize_whoami_fields(whoami_fields)
        self.event_scopes: frozenset = _normalize_event_scopes(event_scopes)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def root_segments(self, name: str) -> Optional[Tuple[str, ...]]:
        return self.roots.get(name)

    def has_mem(self) -> bool:
        return MEM_ROOT_NAME in self.roots

    def tool_allowed(self, name: str) -> bool:
        return name in self.tools

    def import_allowed(self, name: str) -> bool:
        return name in self.imports

    def space(self, caller_uid: Optional[str] = None) -> AddressSpace:
        return AddressSpace(self.roots, caller_uid=caller_uid)

    def copy(
        self,
        *,
        mode: Optional[str] = None,
        groups: Optional[Iterable[str]] = None,
        roots: Optional[Mapping[str, Iterable[str]]] = None,
        tools: Optional[Iterable[str]] = None,
        imports: Optional[Iterable[str]] = None,
        whoami_fields: Optional[Iterable[str]] = None,
        event_scopes: Optional[Iterable[str]] = None,
    ) -> "Capability":
        return Capability(
            mode=self.mode if mode is None else mode,
            groups=self.groups if groups is None else groups,
            roots=self.roots if roots is None else roots,
            tools=self.tools if tools is None else tools,
            imports=self.imports if imports is None else imports,
            whoami_fields=self.whoami_fields if whoami_fields is None else whoami_fields,
            event_scopes=self.event_scopes if event_scopes is None else event_scopes,
        )

    # ------------------------------------------------------------------
    # 比较与表示
    # ------------------------------------------------------------------

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Capability)
            and self.mode == other.mode
            and self.groups == other.groups
            and self.roots == other.roots
            and self.tools == other.tools
            and self.imports == other.imports
            and self.whoami_fields == other.whoami_fields
            and self.event_scopes == other.event_scopes
        )

    def __repr__(self) -> str:
        return (
            f"Capability(mode={self.mode!r}, groups={self.groups!r}, "
            f"roots={self.roots!r}, tools={sorted(self.tools)!r}, "
            f"imports={sorted(self.imports)!r}, "
            f"whoami_fields={sorted(self.whoami_fields)!r})"
        )

    # ------------------------------------------------------------------
    # 便捷
    # ------------------------------------------------------------------

    @classmethod
    def kernel_full(cls) -> "Capability":
        """默认内核态全能力：MEM 与 whoami 根、全部工具、无组、模块目录全部可授予项。"""
        return cls(imports=grantable_module_names())


def default_kernel_caps() -> Capability:
    return Capability.kernel_full()


# ----------------------------------------------------------------------
# 序列化（检查点、内核转储、控制台）
# ----------------------------------------------------------------------

def caps_to_dict(cap: Capability) -> dict:
    """JSON 安全、字段顺序固定（检查点与转储用）。"""
    return {
        "mode": cap.mode,
        "groups": list(cap.groups),
        "roots": {name: list(segs) for name, segs in cap.roots.items()},
        "tools": sorted(cap.tools),
        "imports": sorted(cap.imports),
        "whoami_fields": sorted(cap.whoami_fields),
        "event_scopes": sorted(cap.event_scopes),
    }


def caps_from_dict(data) -> Capability:
    if not isinstance(data, dict):
        raise IllegalOperationError(f"caps 必须是对象，得到 {type(data).__name__}")
    mode = data.get("mode", MODE_KERNEL)
    groups = data.get("groups") or ()
    roots = data.get("roots")
    tools = data.get("tools")
    imports = data.get("imports")
    whoami_fields = data.get("whoami_fields")
    event_scopes = data.get("event_scopes")
    # 旧检查点不迁移；新记录缺失 event_scopes 按缺省两项恢复。
    return Capability(mode=mode, groups=groups, roots=roots, tools=tools, imports=imports,
                      whoami_fields=whoami_fields, event_scopes=event_scopes)

# ----------------------------------------------------------------------
# 路径前缀与授予根目标
# ----------------------------------------------------------------------

def path_is_prefix(prefix: tuple, path: tuple) -> bool:
    """段序列前缀关系：prefix 是 path 的祖先或相等。"""
    return len(prefix) <= len(path) and tuple(path[:len(prefix)]) == tuple(prefix)


def grant_target_segments(ref) -> tuple:
    """把授予根的目标 `$MEM...` 引用转成真实段序列（不含 MEM 根）。"""
    if not isinstance(ref, str) or not ref.startswith("$"):
        raise IllegalOperationError(f"授予根的目标必须是 $MEM 引用：{ref!r}")
    parts = ref[1:].split(".")
    if not parts or parts[0] != MEM_ROOT_NAME:
        raise IllegalOperationError(f"授予根的目标必须是 $MEM 引用：{ref!r}")
    segments = parts[1:]
    if not segments:
        raise VMMemoryError("授予根的目标不能是 $MEM 根本身（会暴露整棵树）")
    if any(seg == "" for seg in segments):
        raise IllegalOperationError(f"授予根的目标不能有空段：{ref!r}")
    if any(seg.startswith("-") and seg[1:].isdigit() for seg in segments):
        raise IllegalOperationError(f"授予根的目标不能含负下标：{ref!r}")
    return tuple(segments)


def targets_prefix_free(existing, new_target) -> bool:
    """`new_target` 与 `existing` 里的每个目标都不可前缀比较（相等也算冲突）。"""
    for target in existing:
        if path_is_prefix(tuple(target), tuple(new_target)) or path_is_prefix(tuple(new_target), tuple(target)):
            return False
    return True
