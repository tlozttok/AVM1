"""内核信息与控制设备。

观测面：$MEM.conversations / scheduler / memory / monitor / history / listeners /
roots / caps / whoami / module_catalog / spaces（只读）。
控制面：$MEM.control 是唯一写入口（命令设备：一条 JSON 命令、一个动作、默认拒绝）；
conversations / listeners / roots 的旧字段写路径已关闭，写入返回 Error。
设备只做结构校验，授权由镜像层事件监听器承担。
"""

import json

from .capabilities import grant_target_segments
from .exceptions import IllegalOperationError, VMMemoryError
from .memory_device import MemoryDevice
from .modules import BASE_MODULES
from .spaces import SpaceView
from .types import message_to_api_dict

# 监听器 priority 的结构上限（非负整数）
MAX_LISTENER_PRIORITY = 10000


def _caller_is_kernel(core, owner_cid) -> bool:
    conv = core.get_conversation(owner_cid)
    return conv is not None and conv.caps.mode == "kernel"


def _parse_json_field(value, field: str):
    """控制面写入值都是 memory_write 的字符串内容：解析 JSON 文本。"""
    if not isinstance(value, str):
        raise IllegalOperationError(f"{field} 必须是 JSON 文本（memory_write 的 content 是字符串）")
    try:
        return json.loads(value)
    except ValueError as e:
        raise IllegalOperationError(f"{field} 不是合法 JSON：{e}")


def _state_of(core, cid):
    if core.active_conversation_id() == cid:
        return "active"
    if core.is_dormant(cid):
        return "dormant"
    if core.is_ready(cid):
        return "ready"
    return "finished"


def _raise_read_only(name: str) -> None:
    raise VMMemoryError(f"{name} 是只读设备；写走 $MEM.control")


def _get_conversation_for_device(core, cid):
    """设备侧取存活对话：不存在/已关闭/隐藏都按不可见处理。"""
    conv = core.get_conversation(cid)
    if conv is None or core.is_hidden_cid(cid):
        uid = core.closed_uid(cid)
        if uid:
            raise VMMemoryError(f"对话 {cid} 已关闭（uid={uid}）")
        raise VMMemoryError(f"对话 {cid} 不存在")
    return conv


def _get_conversation_for_caller(core, cid):
    """按调用者 cid 取对话；由上下文指定自身，不按查询目标的隐藏规则过滤。"""
    conv = core.get_conversation(cid)
    if conv is None:
        uid = core.closed_uid(cid)
        if uid:
            raise VMMemoryError(f"对话 {cid} 已关闭（uid={uid}）")
        raise VMMemoryError(f"对话 {cid} 不存在")
    return conv


class _MetaProxy:
    """$MEM.conversations.<cid>.meta 的只读单键代理。"""

    def __init__(self, device, cid):
        self._device = device
        self._cid = cid

    def __setitem__(self, key, value):
        _raise_read_only("$MEM.conversations")

    def __getitem__(self, key):
        return self._device._read_meta_key(self._cid, key)


class _ConversationProxy:
    """$MEM.conversations.<cid> 的只读字段代理（set_by_path 的设备入口）。"""

    def __init__(self, device, cid):
        self._device = device
        self._cid = cid

    def __getitem__(self, field):
        if field == "meta":
            return _MetaProxy(self._device, self._cid)
        return self._device._read_field(self._cid, field)

    def __setitem__(self, field, value):
        _raise_read_only("$MEM.conversations")


class ConversationsDevice(MemoryDevice):
    """$MEM.conversations：只读对话列表/详情；写走 $MEM.control。"""

    READABLE_FIELDS = ("uid", "groups", "roots", "meta", "mode", "tools", "context", "messages", "batch", "last_turn")

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def to_llm_string(self):
        """按状态分组列出存活对话；finished 与运行态分开，cid 空洞不做伪造补全。"""
        groups = {}
        for cid, conv in self._core.conversations.items():
            if self._core.is_hidden_cid(cid):
                continue
            groups.setdefault(_state_of(self._core, cid), []).append((cid, conv))
        lines = [
            "对话列表（按状态分组；cid 空洞表示已关闭或已回收的个体，不保留记录）：",
            "字段：identity=名字（没有 name 时为父身份#cid）、para=参数档、python=是否 PLM "
            "程序、mode=kernel/user、groups=组标签；隐藏的宿主对话不在列表里。"
            "单对话可读 .context / .messages / .batch / .last_turn.events。",
        ]
        for state in ("active", "ready", "dormant", "finished"):
            entries = groups.get(state)
            if not entries:
                continue
            lines.append(f"  {state}:")
            for cid, conv in entries:
                lines.append(
                    f"    cid={cid} {conv.identity} uid={conv.uid} para={conv.para_ref} "
                    f"python={conv.is_python} mode={conv.caps.mode} groups={list(conv.caps.groups)}"
                )
        return "\n".join(lines)

    def _conv_read(self, cid: int):
        return _get_conversation_for_device(self._core, cid)

    @staticmethod
    def _parse_cid(raw):
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise VMMemoryError(f"cid 必须是数字: {raw}")

    def core_roots(self, conv):
        """Core 拥有的根：能力自述根 caps 与固定的 `$whoami`。"""
        return self._core.core_roots(conv)

    def _read_roots_json(self, conv) -> str:
        core_roots = self.core_roots(conv)
        data = {}
        for name, target in conv.caps.roots.items():
            if name == "MEM":
                continue
            data[name] = {
                "target": "$MEM." + ".".join(target),
                "core": name in core_roots,
            }
        return json.dumps(data, ensure_ascii=False, sort_keys=True)

    def _read_field(self, cid: int, field: str):
        conv = self._conv_read(cid)
        if field == "uid":
            return conv.uid or ""
        if field == "groups":
            return json.dumps(list(conv.caps.groups), ensure_ascii=False)
        if field == "roots":
            return self._read_roots_json(conv)
        if field == "meta":
            return json.dumps(dict(conv.attrs or {}), ensure_ascii=False, sort_keys=True)
        if field == "mode":
            return conv.caps.mode
        if field == "tools":
            return json.dumps(sorted(conv.caps.tools), ensure_ascii=False)
        if field == "context":
            return self._read_context_json(conv)
        if field == "messages":
            return self._read_messages_json(conv)
        if field == "batch":
            return self._read_batch_json(conv)
        if field == "last_turn":
            return json.dumps(
                {"events": list(getattr(conv, "last_turn_events", []))},
                ensure_ascii=False,
            )
        raise VMMemoryError(
            f"$MEM.conversations.<cid> 字段只支持 {list(self.READABLE_FIELDS)}，得到 {field!r}"
        )

    def _read_context_json(self, conv) -> str:
        """对话上下文摘要：消息量、最近一次 API 失败与上下文上限。

        全部从运行态计算，不写内存树；last_error 在成功一轮后由 Core 清掉。

        TODO: 模型目录还没有上下文窗口字段，`context_limit` 目前只能从最近一次
        API 错误里解析；上游清单能给出模型窗口后应补进 `$MEM.model_catalog`，让
        回收软件不依赖一次失败也能判断上下文占比。
        """
        last_error = getattr(conv, "last_api_error", None)
        context_limit = None
        if isinstance(last_error, dict):
            last_error = dict(last_error)
            context_limit = last_error.get("context_limit")
        elif last_error is not None:
            last_error = None
        data = {
            "messages": len(conv.messages),
            "chars": sum(len(m.content or "") for m in conv.messages),
            "tool_messages": sum(1 for m in conv.messages if m.role == "tool"),
            "last_error": last_error,
            "context_limit": context_limit,
        }
        return json.dumps(data, ensure_ascii=False, sort_keys=True)

    def _read_messages_json(self, conv) -> str:
        """对话历史全文（只读）：给总结/回收软件读的 transcript。

        只含已进入历史的 messages，不含未消费的待发批次；字段随消息类型变化
        （assistant 带 tool_calls / reasoning_content，tool 带 tool_call_id）。
        """
        return json.dumps(
            [message_to_api_dict(m) for m in conv.messages],
            ensure_ascii=False,
        )

    def _read_batch_json(self, conv) -> str:
        """未消费批次全文（只读）：投递内容 + 工具响应；不截断。"""
        return json.dumps({
            "user_contents": list(conv.user_batch.user_contents),
            "tool_responses": [
                {"content": r.content, "tool_call_id": r.tool_call_id}
                for r in conv.user_batch.tool_responses
            ],
        }, ensure_ascii=False)

    def _read_meta_key(self, cid: int, key: str) -> str:
        conv = self._conv_read(cid)
        attrs = dict(conv.attrs or {})
        if key not in attrs:
            raise VMMemoryError(f"meta 中没有键 {key!r}")
        return str(attrs[key])

    # 写入已关闭：控制面统一走 $MEM.control（2026-12-12 定夺）。

    # ------------------------------------------------------------------
    # 设备接口
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        return _ConversationProxy(self, self._parse_cid(key))

    def resolve_path(self, path):
        if not path:
            raise VMMemoryError("$MEM.conversations 根路径请直接读设备自述")
        cid = self._parse_cid(path[0])
        if len(path) == 1:
            conv = self._conv_read(cid)
            return (
                f"cid={cid} name={conv.name} identity={conv.identity} "
                f"state={_state_of(self._core, cid)} is_sub={conv.is_sub} "
                f"is_python={conv.is_python} para={conv.para_ref} messages={len(conv.messages)} "
                f"mode={conv.caps.mode} groups={list(conv.caps.groups)} "
                f"roots={sorted(conv.caps.roots)} tools={len(conv.caps.tools)} "
                f"meta_keys={sorted((conv.attrs or {}))}"
            )
        if len(path) == 2:
            return self._read_field(cid, path[1])
        if len(path) == 3 and path[1] == "meta":
            return self._read_meta_key(cid, path[2])
        if len(path) == 3 and path[1] == "last_turn" and path[2] == "events":
            return json.dumps(
                list(getattr(self._conv_read(cid), "last_turn_events", [])),
                ensure_ascii=False,
            )
        raise VMMemoryError(
            "$MEM.conversations 支持 <cid>、<cid>.groups/roots/meta/mode/tools/context/"
            "batch、<cid>.meta.<key>、<cid>.last_turn.events"
        )

    def set_value(self, value):
        _raise_read_only("$MEM.conversations")

    def authorize_listener(self, event_type, remainder, owner_cid):
        return _caller_is_kernel(self._core, owner_cid)


class SpacesDevice(MemoryDevice):
    """$MEM.spaces：由活对话归属路径投影出的只读虚拟空间树。

    空间不保存节点；目录只包含当前活对话路径形成的空间和成员。成员的局部名和
    归属路径由对话记录提供。读取返回 JSON；写入一律拒绝。设备不返回 cid，
    现有 $MEM.conversations 与 send_instruction 仍保留 cid。
    """

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _visible_conversations(self):
        return [
            conv for cid, conv in self._core.conversations.items()
            if not self._core.is_hidden_cid(cid)
        ]

    def _member_summary(self, conv):
        return {
            "member": conv.member_name,
            "uid": conv.uid,
            "name": conv.name,
            "state": _state_of(self._core, conv.cid),
            "para_ref": conv.para_ref,
            "is_python": bool(conv.is_python),
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
        }

    def _render(self, path):
        view = SpaceView(self._visible_conversations())
        space_path = tuple(path)
        kind, payload = view.resolve(space_path)
        if kind == "member":
            data = {"kind": "member"}
            data.update(self._member_summary(payload))
            return json.dumps(data, ensure_ascii=False, sort_keys=True)
        data = {
            "kind": "space",
            "name": space_path[-1] if space_path else None,
            "spaces": view.child_spaces(space_path),
            "members": [
                self._member_summary(conv)
                for conv in view.direct_members(space_path)
            ],
        }
        return json.dumps(data, ensure_ascii=False, sort_keys=True)

    def resolve_path(self, path):
        return self._render(path)

    def resolve_path_with_context(self, path, context):
        return self._render(path)

    def to_llm_string(self):
        return self._render([])

    def set_value(self, value):
        raise VMMemoryError("$MEM.spaces 是只读设备，空间结构由活对话的归属路径决定")

    def write_path(self, path, value, context):
        raise VMMemoryError("$MEM.spaces 是只读设备，空间结构由活对话的归属路径决定")


class SchedulerDevice(MemoryDevice):
    """$MEM.scheduler：调度状态（活跃/就绪/休眠 + 指令预算）。"""

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _visible(self, cid):
        return None if self._core.is_hidden_cid(cid) else cid

    def _visible_list(self, cids):
        return [cid for cid in cids if not self._core.is_hidden_cid(cid)]

    def to_llm_string(self):
        return (
            f"active={self._visible(self._core.active_conversation_id())}\n"
            f"ready={sorted(self._visible_list(self._core.ready_ids()))} "
            f"(集合，顺序无意义)\n"
            f"dormant={sorted(self._visible_list(self._core.dormant_ids()))} "
            f"(集合，顺序无意义)\n"
            f"instruction_budget={self._core.instruction_budget} "
            f"(当前链计数={self._core.activation_instructions})\n"
            f"shutdown_budget={self._core.shutdown_budget} "
            f"(shutdown_cid={self._core.shutdown_cid})"
        )

    def _field_value(self, path):
        if len(path) != 1 or path[0] not in ("active", "ready", "dormant", "budget", "shutdown_budget"):
            raise VMMemoryError("$MEM.scheduler 支持 active/ready/dormant/budget/shutdown_budget")
        return {
            "active": self._visible(self._core.active_conversation_id()),
            "ready": sorted(self._visible_list(self._core.ready_ids())),
            "dormant": sorted(self._visible_list(self._core.dormant_ids())),
            "budget": f"{self._core.activation_instructions}/{self._core.instruction_budget}",
            "shutdown_budget": self._core.shutdown_budget,
        }[path[0]]

    def resolve_path(self, path):
        return self._field_value(path)

    def resolve_path_with_context(self, path, context):
        value = self._field_value(path)
        if context.for_llm and not isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        return value


class MemorySummaryDevice(MemoryDevice):
    """$MEM.memory：内存树摘要（顶层键 + 节点统计）。"""

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def to_llm_string(self):
        from .types import MetaDict, MetaList, LinkNode

        root = self._core.mem.root
        counts = {"dict": 0, "list": 0, "str": 0, "link": 0}

        def walk(v):
            if isinstance(v, MetaDict):
                counts["dict"] += 1
                for x in v.values():
                    walk(x)
            elif isinstance(v, MetaList):
                counts["list"] += 1
                for x in v:
                    walk(x)
            elif isinstance(v, LinkNode):
                # 链接只计数，不跟随：摘要是只读展示，跟随会带来寻址副作用
                counts["link"] += 1
            else:
                counts["str"] += 1

        walk(root)
        return f"内存树: 顶层键={list(root.keys())} 节点统计={counts}"

    def resolve_path(self, path):
        raise VMMemoryError("$MEM.memory 只读摘要；读取具体路径请用 memory_read")


class _ListenerProxy:
    """$MEM.listeners.<id> 的字段写代理。"""

    def __init__(self, device, listener_id):
        self._device = device
        self._listener_id = listener_id

    def __getitem__(self, field):
        return self._device._read_field(self._listener_id, field)

    def __setitem__(self, field, value):
        _raise_read_only("$MEM.listeners")


class ListenersDevice(MemoryDevice):
    """$MEM.listeners：只读监听器列表/详情；写走 $MEM.control。"""

    READABLE_FIELDS = ("priority", "enabled", "event_type", "target", "phase", "tier", "handler_ref")

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    @staticmethod
    def _format(l):
        text = (
            f"listener_id={l['listener_id']} owner_cid={l['owner_cid']} "
            f"event_type={l['event_type']} phase={l.get('phase', 'all')} "
            f"target={l['target']} handler_ref={l['handler_ref']} "
            f"enabled={l.get('enabled', True)} "
            f"priority={l.get('priority', 0)} tier={l.get('tier', 'normal')}"
        )
        if l.get("error_count"):
            text += f" error_count={l['error_count']} last_error={l.get('last_error', '')}"
        return text

    def to_llm_string(self):
        lines = ["  " + self._format(l) for l in self._core.events.listeners]
        return "监听器列表:\n" + ("\n".join(lines) if lines else "（无）")

    def _record(self, listener_id: int) -> dict:
        for l in self._core.events.listeners:
            if l["listener_id"] == listener_id:
                return l
        raise VMMemoryError(f"监听器 {listener_id} 不存在")

    @staticmethod
    def _parse_id(raw):
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise VMMemoryError(f"listener_id 必须是数字: {raw}")

    def _read_field(self, listener_id: int, field: str):
        record = self._record(listener_id)
        if field == "priority":
            return str(record.get("priority", 0))
        if field == "enabled":
            return "true" if record.get("enabled", True) else "false"
        if field in ("event_type", "target", "phase", "tier", "handler_ref"):
            return str(record.get(field, ""))
        raise VMMemoryError(
            f"$MEM.listeners.<id> 字段只支持 {list(self.READABLE_FIELDS)}，得到 {field!r}"
        )

    # ------------------------------------------------------------------
    # 设备接口
    # ------------------------------------------------------------------

    def __getitem__(self, key):
        return _ListenerProxy(self, self._parse_id(key))

    def resolve_path(self, path):
        if not path:
            raise VMMemoryError("$MEM.listeners 根路径请直接读设备自述")
        listener_id = self._parse_id(path[0])
        if len(path) == 1:
            return self._format(self._record(listener_id))
        if len(path) == 2:
            return self._read_field(listener_id, path[1])
        raise VMMemoryError("$MEM.listeners 支持 <id> 与 <id>.<字段>")

    def set_value(self, value):
        _raise_read_only("$MEM.listeners")

    def authorize_listener(self, event_type, remainder, owner_cid):
        return _caller_is_kernel(self._core, owner_cid)


class RootsDevice(MemoryDevice):
    """$MEM.roots：只读根注册表；写走 $MEM.control。"""

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    @staticmethod
    def _target_ref(target) -> str:
        return "$MEM." + ".".join(target)

    def _table(self) -> dict:
        return {name: self._target_ref(target)
                for name, target in self._core.root_registry.items()}

    def to_llm_string(self):
        return json.dumps(self._table(), ensure_ascii=False, sort_keys=True)

    def resolve_path(self, path):
        if not path:
            return self.to_llm_string()
        if len(path) != 1:
            raise VMMemoryError("$MEM.roots.<根名> 只支持单段子路径")
        name = path[0]
        target = self._core.root_registry.get(name)
        if target is None:
            raise VMMemoryError(f"根注册表中没有 {name!r}")
        return self._target_ref(target)

    def __getitem__(self, name):
        return self.resolve_path([name])

    def __setitem__(self, name, value):
        _raise_read_only("$MEM.roots")

    def set_value(self, value):
        _raise_read_only("$MEM.roots")

    def authorize_listener(self, event_type, remainder, owner_cid):
        return _caller_is_kernel(self._core, owner_cid)


def _control_int(data, key):
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise IllegalOperationError(f"{key} 必须是整数，得到 {value!r}")
    return value


def _control_str(data, key):
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise IllegalOperationError(f"{key} 必须是非空字符串，得到 {value!r}")
    return value


def _control_groups(raw):
    if not isinstance(raw, list):
        raise IllegalOperationError("groups 必须是 JSON 字符串数组")
    groups = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise IllegalOperationError(f"组名必须是非空字符串，得到 {item!r}")
        name = item.strip()
        if name not in groups:
            groups.append(name)
    return groups


def _control_roots(raw):
    if not isinstance(raw, dict):
        raise IllegalOperationError("roots 必须是 JSON 对象（根名 -> $MEM 路径）")
    spec = {}
    for name, ref in raw.items():
        if not isinstance(name, str) or not name:
            raise IllegalOperationError(f"根名必须是非空字符串，得到 {name!r}")
        if not isinstance(ref, str):
            raise IllegalOperationError(f"根 {name!r} 的目标必须是 $MEM 引用字符串")
        spec[name] = grant_target_segments(ref)
    return spec


def _control_meta(raw):
    if not isinstance(raw, dict):
        raise IllegalOperationError("meta 必须是 JSON 对象（字符串 -> 字符串）")
    attrs = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise IllegalOperationError("meta 的键和值都必须是字符串")
        attrs[key] = value
    return attrs


class ControlDevice(MemoryDevice):
    """$MEM.control：内核唯一控制写入口（命令设备，默认拒绝）。

    一次写入一个 JSON 动作；未知动作/未知字段/类型错误返回 Illegal:，
    目标不存在/已关闭返回 Error:。旧字段写路径已关闭。
    """

    ACTIONS = {
        "set_conversation_groups": ("cid", "groups"),
        "set_conversation_roots": ("cid", "roots"),
        "set_conversation_meta": ("cid", "meta"),
        "set_conversation_meta_key": ("cid", "key", "value"),
        "set_listener_priority": ("listener_id", "priority"),
        "set_listener_enabled": ("listener_id", "enabled"),
        "replace_root_registry": ("roots",),
        "set_root": ("name", "target"),
    }

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def to_llm_string(self):
        return (
            "$MEM.control：内核唯一控制写入口（命令设备）。\n"
            "写入一个 JSON 对象，一次一个动作：{\"action\": \"...\", ...}\n"
            "动作：\n"
            "  set_conversation_groups {cid, groups}         # groups 是字符串数组\n"
            "  set_conversation_roots {cid, roots}           # roots 是 {根名: \"$MEM...\"}\n"
            "  set_conversation_meta {cid, meta}             # meta 是 {字符串: 字符串}\n"
            "  set_conversation_meta_key {cid, key, value}\n"
            "  set_listener_priority {listener_id, priority} # 0..10000\n"
            "  set_listener_enabled {listener_id, enabled}   # true/false\n"
            "  replace_root_registry {roots}                 # 整体替换根注册表\n"
            "  set_root {name, target}                       # 单条根注册表\n"
            "conversations / listeners / roots 的字段写已关闭；未知动作默认拒绝。"
        )

    def resolve_path(self, path):
        raise VMMemoryError("$MEM.control 只接受根路径写入，没有子路径")

    def set_value(self, value):
        data = _parse_json_field(value, "control")
        if not isinstance(data, dict):
            raise IllegalOperationError("control 命令必须是 JSON 对象")
        action = data.get("action")
        if not isinstance(action, str) or action not in self.ACTIONS:
            raise IllegalOperationError(
                f"未知控制动作 {action!r}（允许：{sorted(self.ACTIONS)}）"
            )
        allowed = set(self.ACTIONS[action])
        extra = set(data) - {"action"} - allowed
        if extra:
            raise IllegalOperationError(
                f"控制动作 {action} 不接受字段 {sorted(extra)}"
            )
        missing = allowed - set(data)
        if missing:
            raise IllegalOperationError(
                f"控制动作 {action} 缺少字段 {sorted(missing)}"
            )
        getattr(self, f"_do_{action}")(data)

    def after_event(self, event_type, remainder, result):
        if event_type != "memory_write" or remainder:
            return None
        content = (result or {}).get("content")
        try:
            data = json.loads(content)
        except (TypeError, ValueError):
            return None
        if not isinstance(data, dict):
            return None
        action = data.get("action")
        payload = {"action": action}
        if action in ("set_conversation_groups", "set_conversation_roots",
                      "set_conversation_meta", "set_conversation_meta_key"):
            payload["cid"] = data.get("cid")
        elif action in ("set_listener_priority", "set_listener_enabled"):
            payload["listener_id"] = data.get("listener_id")
        elif action == "set_root":
            payload["name"] = data.get("name")
        return payload

    def authorize_listener(self, event_type, remainder, owner_cid):
        return _caller_is_kernel(self._core, owner_cid)

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------

    def _do_set_conversation_groups(self, data):
        cid = _control_int(data, "cid")
        conv = _get_conversation_for_device(self._core, cid)
        groups = _control_groups(data.get("groups"))
        conv.caps = conv.caps.copy(groups=tuple(groups))
        self._core.note_effect("conversation_groups", cid=cid, groups=list(groups))

    def _do_set_conversation_roots(self, data):
        cid = _control_int(data, "cid")
        conv = _get_conversation_for_device(self._core, cid)
        roots = _control_roots(data.get("roots"))
        self._core.set_conversation_roots(conv.cid, roots)

    def _do_set_conversation_meta(self, data):
        cid = _control_int(data, "cid")
        conv = _get_conversation_for_device(self._core, cid)
        attrs = _control_meta(data.get("meta"))
        conv.attrs = attrs
        self._core.note_effect("conversation_attrs", cid=cid, attrs=dict(attrs))

    def _do_set_conversation_meta_key(self, data):
        cid = _control_int(data, "cid")
        conv = _get_conversation_for_device(self._core, cid)
        key = _control_str(data, "key")
        value = data.get("value")
        if not isinstance(value, str):
            raise IllegalOperationError("value 必须是字符串")
        attrs = dict(conv.attrs or {})
        attrs[key] = value
        conv.attrs = attrs
        self._core.note_effect("conversation_attrs", cid=cid, attrs=dict(attrs))

    def _do_set_listener_priority(self, data):
        listener_id = _control_int(data, "listener_id")
        priority = data.get("priority")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise IllegalOperationError(f"priority 必须是非负整数，得到 {priority!r}")
        if priority < 0 or priority > MAX_LISTENER_PRIORITY:
            raise IllegalOperationError(
                f"priority 必须在 0..{MAX_LISTENER_PRIORITY}，得到 {priority}"
            )
        self._core.events.admin_update(listener_id, priority=priority)

    def _do_set_listener_enabled(self, data):
        listener_id = _control_int(data, "listener_id")
        enabled = data.get("enabled")
        if not isinstance(enabled, bool):
            raise IllegalOperationError(f"enabled 必须是布尔值，得到 {enabled!r}")
        self._core.events.admin_update(listener_id, enabled=enabled)

    def _do_replace_root_registry(self, data):
        spec = _control_roots(data.get("roots"))
        try:
            self._core.replace_root_registry(spec)
        except VMMemoryError as e:
            raise IllegalOperationError(str(e))
        self._note_root_registry()

    def _do_set_root(self, data):
        name = _control_str(data, "name")
        target = grant_target_segments(_control_str(data, "target"))
        new = dict(self._core.root_registry)
        new[name] = target
        try:
            self._core.replace_root_registry(new)
        except VMMemoryError as e:
            raise IllegalOperationError(str(e))
        self._note_root_registry()

    def _note_root_registry(self):
        self._core.note_effect(
            "root_registry",
            roots={name: list(target) for name, target in self._core.root_registry.items()},
        )


class CapsDevice(MemoryDevice):
    """$MEM.caps：只读能力自述。用户态对话经保留根 `caps` 绑定到 $MEM.caps.<cid>。"""

    _FIELD_NAMES = frozenset({
        "cid", "identity", "name", "mode", "groups", "roots", "tools", "imports",
    })

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _conv(self, cid: int):
        conv = self._core.get_conversation(cid)
        if conv is None or self._core.is_hidden_cid(cid):
            raise VMMemoryError(f"对话 {cid} 不存在")
        return conv

    def _summary(self, conv) -> dict:
        core_roots = self._core.core_roots(conv)
        roots = {}
        for name, target in conv.caps.roots.items():
            if name == "MEM":
                continue
            roots[name] = {"core": name in core_roots}
        return {
            "cid": conv.cid,
            "identity": conv.identity,
            "name": getattr(conv, "name", None),
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
            "roots": roots,
            "tools": sorted(conv.caps.tools),
            "imports": {
                "base": list(BASE_MODULES),
                "granted": sorted(conv.caps.imports),
            },
        }

    def to_llm_string(self):
        cids = [cid for cid in sorted(self._core.conversations)
                if not self._core.is_hidden_cid(cid)]
        return "能力自述：读 $MEM.caps.<cid> 查询（可用 cid：" + str(cids) + "）"

    def _resolve(self, path, allowed_fields):
        if not path:
            return self.to_llm_string()
        try:
            cid = int(path[0])
        except (TypeError, ValueError):
            raise VMMemoryError(f"cid 必须是数字: {path[0]}")
        conv = self._conv(cid)
        data = self._summary(conv)
        if allowed_fields is not None:
            data = {name: value for name, value in data.items() if name in allowed_fields}
        if len(path) == 1:
            return json.dumps(data, ensure_ascii=False, sort_keys=True)
        if len(path) == 2:
            key = path[1]
            if key in data:
                value = data[key]
                return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            if key in self._FIELD_NAMES:
                raise VMMemoryError(f"能力自述没有字段 {key!r}")
            if "roots" in data and key in conv.caps.roots and key != "MEM":
                return "$" + key
            raise VMMemoryError(f"能力自述没有字段 {key!r}")
        if len(path) == 3 and path[1] == "roots":
            name = path[2]
            if "roots" not in data:
                raise VMMemoryError("能力自述没有字段 'roots'")
            if name in conv.caps.roots and name != "MEM":
                return "$" + name
            raise VMMemoryError(f"对话没有根 {name!r}")
        raise VMMemoryError("能力自述只支持单个字段或 roots.<根名>")

    def resolve_path(self, path):
        return self._resolve(path, None)

    def resolve_path_with_context(self, path, context):
        if not path:
            return self
        try:
            cid = int(path[0])
        except (TypeError, ValueError):
            raise VMMemoryError(f"cid 必须是数字: {path[0]}")
        allowed = None
        if context is not None and context.caller_cid == cid:
            allowed = self._conv(cid).caps.whoami_fields
        return self._resolve(path, allowed)

    def authorize_listener(self, event_type, remainder, owner_cid):
        return _caller_is_kernel(self._core, owner_cid)


class WhoamiDevice(MemoryDevice):
    """$MEM.whoami：只读自述设备，按读取上下文的调用者回答自己的摘要。"""

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _conv(self, caller_cid: int):
        return _get_conversation_for_caller(self._core, caller_cid)

    def _summary(self, conv) -> dict:
        core_roots = self._core.core_roots(conv)
        roots = {}
        for name, target in conv.caps.roots.items():
            if name == "MEM":
                continue
            roots[name] = {"core": name in core_roots}
        return {
            "cid": conv.cid,
            "uid": conv.uid or "",
            "identity": conv.identity,
            "name": conv.name or "",
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
            "roots": roots,
            "tools": sorted(conv.caps.tools),
            "imports": {
                "base": list(BASE_MODULES),
                "granted": sorted(conv.caps.imports),
            },
        }

    def to_llm_string(self):
        return "只读自述设备：对话经自己的 `$whoami` 根读取基础信息摘要。"

    def resolve_path(self, path):
        raise VMMemoryError("$whoami 的读取需要对话上下文")

    def resolve_path_with_context(self, path, context):
        if context is None or context.caller_cid is None:
            raise VMMemoryError("$whoami 的读取需要对话上下文")
        conv = self._conv(context.caller_cid)
        allowed = conv.caps.whoami_fields
        data = self._summary(conv)
        data = {name: value for name, value in data.items() if name in allowed}
        if not path:
            return json.dumps(data, ensure_ascii=False, sort_keys=True)
        if len(path) == 1:
            field = path[0]
            if field not in data:
                raise VMMemoryError(f"对话自述没有可查询字段 {field!r}")
            value = data[field]
            return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
        raise VMMemoryError("对话自述只支持单个字段")

    def authorize_listener(self, event_type, remainder, owner_cid):
        return _caller_is_kernel(self._core, owner_cid)


class HistoryDevice(MemoryDevice):
    """$MEM.history：按 UID 查询本代际的对话历史；日志是权威存储。

    不复制消息到内存树：按日志的已提交位置维护索引，只处理新增记录，再按需返回摘要或消息。
    读根得到摘要；读 `.recent` 得到最近的 UID 列表；读 `.by_uid.<uid>` 得到 JSON
    摘要；读 `.by_uid.<uid>.messages` 得到消息 JSON。
    """

    def __init__(self, core):
        self._core = core
        self._cache = None
        self._cache_seq = None
        self._cache_journal = None
        self._cache_version = None
        self._cid_uid = {}
        self._closed_uids = []

    def pretend_as_type(self):
        return "str"

    @staticmethod
    def _item(index, uid, seq):
        return index.setdefault(uid, {
            "uid": uid, "cid": None, "cid_at_close": None, "name": None,
            "parent_uid": None, "para_ref": None, "is_python": None,
            "mode": None, "created_seq": seq, "closed_seq": None,
            "end": None, "messages": [],
        })

    def _apply_record(self, index, cid_uid, closed_uids, record) -> None:
        """把一条已提交记录并入索引；重建与增量更新共用同一份解释。"""
        if not isinstance(record, dict):
            return
        seq = record.get("seq")
        uid = record.get("uid")
        for change in record.get("changes") or []:
            if not isinstance(change, dict):
                continue
            kind = change.get("kind")
            if kind == "message" and isinstance(uid, str):
                self._item(index, uid, seq)["messages"].append(change.get("message"))
            elif kind == "effect":
                effect = change.get("effect") or {}
                ekind = effect.get("kind")
                if ekind == "conversation_create":
                    doc = effect.get("conversation") or {}
                    conv_uid = doc.get("uid") or uid
                    if not isinstance(conv_uid, str):
                        continue
                    data = self._item(index, conv_uid, seq)
                    data["cid"] = doc.get("cid")
                    data["name"] = doc.get("name")
                    data["parent_uid"] = doc.get("parent_uid")
                    data["para_ref"] = doc.get("para_ref")
                    data["is_python"] = doc.get("is_python")
                    caps = doc.get("caps") or {}
                    data["mode"] = caps.get("mode")
                    data["messages"] = list(doc.get("messages") or [])
                    if isinstance(doc.get("cid"), int):
                        cid_uid[doc["cid"]] = conv_uid
                elif ekind in ("conversation_close", "conversation_delete"):
                    conv_uid = effect.get("uid") or cid_uid.get(effect.get("cid"))
                    if not isinstance(conv_uid, str):
                        continue
                    data = self._item(index, conv_uid, seq)
                    data["end"] = "closed" if ekind == "conversation_close" else "deleted"
                    data["closed_seq"] = seq
                    data["cid_at_close"] = effect.get("cid", data.get("cid"))
                    if conv_uid in closed_uids:
                        closed_uids.remove(conv_uid)
                    closed_uids.append(conv_uid)

    def _rebuild_index(self):
        journal = self._core.journal
        index = {}
        cid_uid = {}
        closed_uids = []
        for record in journal.iter_records(0):
            self._apply_record(index, cid_uid, closed_uids, record)
        index["__recent__"] = list(reversed(closed_uids[-20:]))
        self._cache = index
        self._cache_seq = journal.last_seq()
        self._cache_journal = journal
        self._cache_version = journal.version() if hasattr(journal, "version") else None
        self._cid_uid = cid_uid
        self._closed_uids = closed_uids
        return index

    def _index(self):
        journal = self._core.journal
        if journal is None:
            self._cache = None
            self._cache_journal = None
            self._cache_version = None
            return None
        last = journal.last_seq()
        version = journal.version() if hasattr(journal, "version") else None
        if (self._cache is None or self._cache_journal is not journal
                or self._cache_seq is None or last < self._cache_seq
                or version != self._cache_version):
            return self._rebuild_index()
        if last > self._cache_seq:
            for record in journal.iter_records(after_seq=self._cache_seq):
                self._apply_record(
                    self._cache, self._cid_uid, self._closed_uids, record,
                )
            self._cache_seq = last
            self._cache["__recent__"] = list(reversed(self._closed_uids[-20:]))
        return self._cache

    def to_llm_string(self):
        index = self._index()
        if index is None:
            return "history：未挂载日志（镜像没有 journal_to），没有历史记录"
        records = [uid for uid in index if uid != "__recent__"]
        recent = index.get("__recent__") or []
        return (
            f"history：本代际 {len(records)} 个对话记录；最近结束：{recent or '（无）'}\n"
            "读 .recent 看最近 UID；读 .by_uid.<uid> 看摘要；"
            "读 .by_uid.<uid>.messages 看完整消息（UID 来自 $MEM.conversations 或 close 响应）。"
        )

    def resolve_path(self, path):
        index = self._index()
        if index is None:
            raise VMMemoryError("history：没有挂载日志")
        if path == ["recent"]:
            return json.dumps(index.get("__recent__") or [], ensure_ascii=False)
        if len(path) >= 2 and path[0] == "by_uid":
            uid = path[1]
            data = index.get(uid)
            if not isinstance(data, dict):
                raise VMMemoryError(f"history 里没有 uid {uid!r}")
            if len(path) == 2:
                summary = {key: value for key, value in data.items() if key != "messages"}
                summary["message_count"] = len(data.get("messages") or [])
                return json.dumps(summary, ensure_ascii=False, sort_keys=True)
            if len(path) == 3 and path[2] == "messages":
                return json.dumps(data.get("messages") or [], ensure_ascii=False)
        raise VMMemoryError(
            "history 支持 .recent、.by_uid.<uid>、.by_uid.<uid>.messages"
        )
