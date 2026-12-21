"""内核信息与控制设备。

观测面：$MEM.conversations / scheduler / memory / monitor / history / roots /
roots / caps / whoami / module_catalog / spaces（只读）。
控制面：$MEM.control 是唯一写入口（命令设备：一条 JSON 命令、一个动作、默认拒绝）；
conversations / roots 的旧字段写路径已关闭，写入返回 Error。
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


class ConversationsDevice(MemoryDevice):
    """$MEM.conversations：只读对话列表/详情；成员以空间路径区分，写走 $MEM.control。"""

    READABLE_FIELDS = ("identity", "name", "groups", "roots", "meta", "mode", "tools", "context", "messages", "batch", "last_turn", "event_scopes")

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _convs(self):
        return [
            (uid, conv) for uid, conv in self._core.conversations.items()
            if not self._core.is_hidden_uid(uid)
        ]

    def to_llm_string(self):
        groups = {}
        for uid, conv in self._convs():
            groups.setdefault(_state_of(self._core, uid), []).append(conv)
        lines = [
            "对话列表（按状态分组；成员用空间规范路径表示）：",
            "字段：path=空间路径、para=参数档、python=是否 PLM 程序、mode=kernel/user、groups=组标签；"
            "隐藏的宿主对话不在列表里。单对话可读 <路径>.<字段>，字段有 context/messages/batch/last_turn.events。",
        ]
        for state in ("active", "ready", "dormant", "finished"):
            entries = groups.get(state)
            if not entries:
                continue
            lines.append(f"  {state}:")
            for conv in sorted(entries, key=lambda c: c.path):
                lines.append(
                    f"    path={conv.path} name={conv.name or ''} para={conv.para_ref} "
                    f"python={conv.is_python} mode={conv.caps.mode} groups={list(conv.caps.groups)}"
                )
        return "\n".join(lines)

    def _find(self, path):
        for i in range(len(path), 0, -1):
            conv = self._core.get_conversation_by_path(".".join(path[:i]))
            if conv is not None and not self._core.is_hidden_uid(conv.uid):
                return conv, list(path[i:])
        return None, []

    def core_roots(self, conv):
        return self._core.core_roots(conv)

    def _read_roots_json(self, conv) -> str:
        core_roots = self.core_roots(conv)
        data = {}
        for name, target in conv.caps.roots.items():
            if name == "MEM":
                continue
            data[name] = {"target": "$MEM." + ".".join(target), "core": name in core_roots}
        return json.dumps(data, ensure_ascii=False, sort_keys=True)

    def _summary(self, conv):
        return {
            "path": conv.path,
            "identity": conv.identity,
            "name": conv.name,
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
            "roots": self._read_roots_json(conv),
            "tools": sorted(conv.caps.tools),
            "event_scopes": sorted(conv.caps.event_scopes),
            "python": conv.is_python,
            "is_sub": conv.is_sub,
            "para": conv.para_ref,
            "state": _state_of(self._core, conv.uid),
            "messages": len(conv.messages),
            "meta": dict(conv.attrs or {}),
        }

    def _read_field(self, conv, field):
        if field in ("identity", "path"):
            return conv.path
        if field == "name":
            return conv.name or ""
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
        if field == "event_scopes":
            return json.dumps(sorted(conv.caps.event_scopes), ensure_ascii=False)
        if field == "context":
            return self._read_context_json(conv)
        if field == "messages":
            return self._read_messages_json(conv)
        if field == "batch":
            return self._read_batch_json(conv)
        if field == "last_turn":
            return json.dumps({"events": list(getattr(conv, "last_turn_events", []))}, ensure_ascii=False)
        raise VMMemoryError(
            f"$MEM.conversations.<路径> 字段只支持 {list(self.READABLE_FIELDS)}，得到 {field!r}"
        )

    def _read_context_json(self, conv) -> str:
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
        return json.dumps([message_to_api_dict(m) for m in conv.messages], ensure_ascii=False)

    def _read_batch_json(self, conv) -> str:
        return json.dumps({
            "user_contents": list(conv.user_batch.user_contents),
            "tool_responses": [
                {"content": r.content, "tool_call_id": r.tool_call_id}
                for r in conv.user_batch.tool_responses
            ],
        }, ensure_ascii=False)

    def resolve_path(self, path):
        if not path:
            return self.to_llm_string()
        conv, rest = self._find(path)
        if conv is None:
            raise VMMemoryError(f"对话路径不存在：{'.'.join(path)}")
        if not rest:
            return json.dumps(self._summary(conv), ensure_ascii=False, sort_keys=True)
        if len(rest) == 1:
            return self._read_field(conv, rest[0])
        if len(rest) == 2 and rest[0] == "meta":
            attrs = dict(conv.attrs or {})
            if rest[1] not in attrs:
                raise VMMemoryError(f"meta 中没有键 {rest[1]!r}")
            return str(attrs[rest[1]])
        if len(rest) == 2 and rest == ["last_turn", "events"]:
            return json.dumps(list(getattr(conv, "last_turn_events", [])), ensure_ascii=False)
        raise VMMemoryError(
            "$MEM.conversations 支持 <路径>、<路径>.<字段>、<路径>.meta.<键>、<路径>.last_turn.events"
        )

    def set_value(self, value):
        _raise_read_only("$MEM.conversations")

    def write_path(self, path, value, context):
        _raise_read_only("$MEM.conversations")

    def __setitem__(self, name, value):
        _raise_read_only("$MEM.conversations")

    def authorize_listener(self, event_type, remainder, owner_uid):
        return _caller_is_kernel(self._core, owner_uid)


class SpacesDevice(MemoryDevice):
    """$MEM.spaces：由活对话归属路径投影出的只读虚拟空间树。

    空间不保存节点；目录只包含当前活对话路径形成的空间和成员。成员的局部名和
    归属路径由对话记录提供。读取返回 JSON；写入一律拒绝。设备不返回内部 uid。
    """

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _visible_conversations(self):
        return [
            conv for uid, conv in self._core.conversations.items()
            if not self._core.is_hidden_uid(uid)
        ]

    def _member_summary(self, conv):
        return {
            "member": conv.member_name,
            "path": conv.path,
            "name": conv.name,
            "state": _state_of(self._core, conv.uid),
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
    """$MEM.scheduler：调度状态（活跃/就绪/休眠 + 指令预算），成员以空间路径表示。"""

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _path(self, uid):
        conv = self._core.get_conversation(uid)
        if conv is None or self._core.is_hidden_uid(uid):
            return None
        return conv.path

    def _paths(self, uids):
        out = [self._path(uid) for uid in uids]
        return sorted(p for p in out if p is not None)

    def to_llm_string(self):
        active = self._path(self._core.active_conversation_id())
        ready = self._paths(self._core.ready_ids())
        dormant = self._paths(self._core.dormant_ids())
        return (
            f"active={json.dumps(active, ensure_ascii=False)}\n"
            f"ready={json.dumps(ready, ensure_ascii=False)} (集合，顺序无意义)\n"
            f"dormant={json.dumps(dormant, ensure_ascii=False)} (集合，顺序无意义)\n"
            f"instruction_budget={self._core.instruction_budget} "
            f"(当前链计数={self._core.activation_instructions})\n"
            f"shutdown_budget={self._core.shutdown_budget}"
        )

    def _field_value(self, path):
        if len(path) != 1 or path[0] not in ("active", "ready", "dormant", "budget", "shutdown_budget"):
            raise VMMemoryError("$MEM.scheduler 支持 active/ready/dormant/budget/shutdown_budget")
        field = path[0]
        if field == "active":
            return self._path(self._core.active_conversation_id())
        if field == "ready":
            return self._paths(self._core.ready_ids())
        if field == "dormant":
            return self._paths(self._core.dormant_ids())
        if field == "budget":
            return f"{self._core.activation_instructions}/{self._core.instruction_budget}"
        return self._core.shutdown_budget

    def resolve_path(self, path):
        return self._field_value(path)

    def resolve_path_with_context(self, path, context):
        value = self._field_value(path)
        if context.for_llm:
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

    def write_path(self, path, value, context):
        _raise_read_only("$MEM.roots")

    def authorize_listener(self, event_type, remainder, owner_uid):
        return _caller_is_kernel(self._core, owner_uid)


def _control_int(data, key):
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise IllegalOperationError(f"{key} 必须是整数，得到 {value!r}")
    return value


def _conversation_device_by_path(core, raw):
    if not isinstance(raw, str) or not raw:
        raise IllegalOperationError("path 必须是非空空间路径")
    conv = core.get_conversation_by_path(raw)
    if conv is None or core.is_hidden_uid(conv.uid):
        raise VMMemoryError(f"对话 {raw} 不存在")
    return conv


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
        "set_conversation_groups": ("path", "groups"),
        "set_conversation_roots": ("path", "roots"),
        "set_conversation_meta": ("path", "meta"),
        "set_conversation_meta_key": ("path", "key", "value"),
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
            "  set_conversation_groups {path, groups}        # groups 是字符串数组\n"
            "  set_conversation_roots {path, roots}          # roots 是 {根名: \"$MEM...\"}\n"
            "  set_conversation_meta {path, meta}            # meta 是 {字符串: 字符串}\n"
            "  set_conversation_meta_key {path, key, value}\n"
            "  replace_root_registry {roots}                 # 整体替换根注册表\n"
            "  set_root {name, target}                       # 单条根注册表\n"
            "conversations / roots 的字段写已关闭；未知动作默认拒绝。"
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
            payload["path"] = data.get("path")
        elif action == "set_root":
            payload["name"] = data.get("name")
        return payload

    def authorize_listener(self, event_type, remainder, owner_uid):
        return _caller_is_kernel(self._core, owner_uid)

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------

    def _do_set_conversation_groups(self, data):
        conv = _conversation_device_by_path(self._core, data.get("path"))
        groups = _control_groups(data.get("groups"))
        conv.caps = conv.caps.copy(groups=tuple(groups))
        self._core.note_effect("conversation_groups", uid=conv.uid, groups=list(groups))

    def _do_set_conversation_roots(self, data):
        conv = _conversation_device_by_path(self._core, data.get("path"))
        roots = _control_roots(data.get("roots"))
        self._core.set_conversation_roots(conv.uid, roots)

    def _do_set_conversation_meta(self, data):
        conv = _conversation_device_by_path(self._core, data.get("path"))
        attrs = _control_meta(data.get("meta"))
        conv.attrs = attrs
        self._core.note_effect("conversation_attrs", uid=conv.uid, attrs=dict(attrs))

    def _do_set_conversation_meta_key(self, data):
        conv = _conversation_device_by_path(self._core, data.get("path"))
        key = _control_str(data, "key")
        value = data.get("value")
        if not isinstance(value, str):
            raise IllegalOperationError("value 必须是字符串")
        attrs = dict(conv.attrs or {})
        attrs[key] = value
        conv.attrs = attrs
        self._core.note_effect("conversation_attrs", uid=conv.uid, attrs=dict(attrs))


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
    """$MEM.caps：只读能力自述，按对话空间路径查询。"""

    _FIELD_NAMES = frozenset({
        "identity", "name", "mode", "groups", "roots", "tools", "imports", "event_scopes",
    })

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _find(self, path):
        """把路径前缀解析为活的对话；返回 (conv, 剩余字段)。"""
        for i in range(len(path), 0, -1):
            conv = self._core.get_conversation_by_path(".".join(path[:i]))
            if conv is not None and not self._core.is_hidden_uid(conv.uid):
                return conv, list(path[i:])
        return None, []

    def _summary(self, conv) -> dict:
        core_roots = self._core.core_roots(conv)
        roots = {}
        for name, target in conv.caps.roots.items():
            if name == "MEM":
                continue
            roots[name] = {"core": name in core_roots}
        return {
            "identity": conv.path,
            "name": getattr(conv, "name", None),
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
            "roots": roots,
            "tools": sorted(conv.caps.tools),
            "imports": {
                "base": list(BASE_MODULES),
                "granted": sorted(conv.caps.imports),
            },
            "event_scopes": sorted(conv.caps.event_scopes),
        }

    def to_llm_string(self):
        paths = sorted(conv.path for conv in self._core.conversations.values()
                       if conv.path and not self._core.is_hidden_uid(conv.uid))
        return "能力自述：读 $MEM.caps.<空间路径> 查询（可用路径：" + str(paths) + "）"

    def _resolve(self, path, allowed_fields):
        if not path:
            return self.to_llm_string()
        conv, rest = self._find(path)
        if conv is None:
            raise VMMemoryError(f"对话路径不存在：{'.'.join(path)}")
        data = self._summary(conv)
        if allowed_fields is not None:
            data = {name: value for name, value in data.items() if name in allowed_fields}
        if not rest:
            return json.dumps(data, ensure_ascii=False, sort_keys=True)
        if len(rest) == 1:
            key = rest[0]
            if key in data:
                value = data[key]
                return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            if key in self._FIELD_NAMES:
                raise VMMemoryError(f"能力自述没有字段 {key!r}")
            if "roots" in data and key in conv.caps.roots and key != "MEM":
                return "$" + key
            raise VMMemoryError(f"能力自述没有字段 {key!r}")
        if len(rest) == 2 and rest[0] == "roots":
            name = rest[1]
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
            return self.to_llm_string()
        allowed = None
        if context is not None and context.caller_uid is not None:
            caller = self._core.get_conversation(context.caller_uid)
            conv, rest = self._find(path)
            if caller is not None and conv is caller:
                allowed = caller.caps.whoami_fields
        return self._resolve(path, allowed)

    def authorize_listener(self, event_type, remainder, owner_uid):
        return _caller_is_kernel(self._core, owner_uid)


def _get_conversation_for_caller(core, uid):
    """按上下文里的调用者 uid 取对话；调用者自身不受可见性过滤。"""
    conv = core.get_conversation(uid)
    if conv is None:
        raise VMMemoryError(f"对话 {uid} 不存在")
    return conv


class WhoamiDevice(MemoryDevice):
    """$MEM.whoami：只读自述设备，按读取上下文的调用者回答自己的摘要。"""

    def __init__(self, core):
        self._core = core

    def pretend_as_type(self):
        return "str"

    def _conv(self, caller_uid: str):
        return _get_conversation_for_caller(self._core, caller_uid)

    def _summary(self, conv) -> dict:
        core_roots = self._core.core_roots(conv)
        roots = {}
        for name, target in conv.caps.roots.items():
            if name == "MEM":
                continue
            roots[name] = {"core": name in core_roots}
        return {
            "identity": conv.path or conv.identity,
            "name": conv.name or "",
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
            "roots": roots,
            "tools": sorted(conv.caps.tools),
            "imports": {
                "base": list(BASE_MODULES),
                "granted": sorted(conv.caps.imports),
            },
            "event_scopes": sorted(conv.caps.event_scopes),
        }

    def to_llm_string(self):
        return "只读自述设备：对话经自己的 `$whoami` 根读取基础信息摘要。"

    def resolve_path(self, path):
        raise VMMemoryError("$whoami 的读取需要对话上下文")

    def resolve_path_with_context(self, path, context):
        if context is None or context.caller_uid is None:
            raise VMMemoryError("$whoami 的读取需要对话上下文")
        conv = self._conv(context.caller_uid)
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

    def authorize_listener(self, event_type, remainder, owner_uid):
        return _caller_is_kernel(self._core, owner_uid)


class HistoryDevice(MemoryDevice):
    """$MEM.history：按空间路径查询本代际对话历史；日志是权威存储。"""

    def __init__(self, core):
        self._core = core
        self._cache = None
        self._cache_seq = None
        self._cache_journal = None
        self._cache_version = None
        self._uid_path = {}
        self._recent = []

    def pretend_as_type(self):
        return "str"

    def _apply_record(self, index, record) -> None:
        if not isinstance(record, dict):
            return
        seq = record.get("seq")
        uid = record.get("uid")
        for change in record.get("changes") or []:
            if not isinstance(change, dict):
                continue
            kind = change.get("kind")
            if kind == "message" and isinstance(uid, str):
                path = self._uid_path.get(uid)
                if path is not None:
                    index[path]["messages"].append(change.get("message"))
            elif kind == "effect":
                effect = change.get("effect") or {}
                ekind = effect.get("kind")
                if ekind == "conversation_create":
                    doc = effect.get("conversation") or {}
                    conv_uid = doc.get("uid")
                    if not isinstance(conv_uid, str):
                        continue
                    home = doc.get("space_path") or []
                    member = doc.get("member_name")
                    path = ".".join(list(home) + [member]) if member else (doc.get("name") or conv_uid)
                    caps = doc.get("caps") or {}
                    data = {
                        "path": path, "name": doc.get("name"),
                        "parent": self._uid_path.get(doc.get("parent_uid")),
                        "para_ref": doc.get("para_ref"),
                        "is_python": bool(doc.get("is_python", False)),
                        "mode": caps.get("mode"),
                        "created_seq": seq, "closed_seq": None, "end": None,
                        "messages": list(doc.get("messages") or []),
                    }
                    index[path] = data
                    self._uid_path[conv_uid] = path
                elif ekind in ("conversation_close", "conversation_delete"):
                    conv_uid = effect.get("uid")
                    path = self._uid_path.get(conv_uid)
                    if path is None or path not in index:
                        continue
                    data = index[path]
                    data["end"] = "closed" if ekind == "conversation_close" else "deleted"
                    data["closed_seq"] = seq
                    if path in self._recent:
                        self._recent.remove(path)
                    self._recent.append(path)

    def _rebuild_index(self):
        journal = self._core.journal
        index = {}
        self._uid_path = {}
        self._recent = []
        for record in journal.iter_records(0):
            self._apply_record(index, record)
        index["__recent__"] = list(reversed(self._recent[-20:]))
        self._cache = index
        self._cache_seq = journal.last_seq()
        self._cache_journal = journal
        self._cache_version = journal.version() if hasattr(journal, "version") else None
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
                self._apply_record(self._cache, record)
            self._cache_seq = last
            self._cache["__recent__"] = list(reversed(self._recent[-20:]))
        return self._cache

    def to_llm_string(self):
        index = self._index()
        if index is None:
            return "history：未挂载日志（镜像没有 journal_to），没有历史记录"
        paths = [p for p in index if p != "__recent__"]
        recent = index.get("__recent__") or []
        return (
            f"history：本代际 {len(paths)} 个对话记录；最近结束：{recent or '（无）'}\n"
            "读 .recent 看最近路径；读 .by_path.<路径> 看摘要；读 .by_path.<路径>.messages 看完整消息（路径来自空间目录或运行中的对话）。"
        )

    def resolve_path(self, path):
        index = self._index()
        if index is None:
            raise VMMemoryError("history：没有挂载日志")
        if path == ["recent"]:
            return json.dumps(index.get("__recent__") or [], ensure_ascii=False)
        if len(path) >= 2 and path[0] == "by_path":
            rest = list(path[1:])
            key = ".".join(rest)
            data = index.get(key)
            if isinstance(data, dict):
                summary = {k: v for k, v in data.items() if k != "messages"}
                summary["message_count"] = len(data.get("messages") or [])
                return json.dumps(summary, ensure_ascii=False, sort_keys=True)
            if rest and rest[-1] == "messages":
                key = ".".join(rest[:-1])
                data = index.get(key)
                if isinstance(data, dict):
                    return json.dumps(data.get("messages") or [], ensure_ascii=False)
            raise VMMemoryError(f"history 里没有空间路径 {key!r}")
        raise VMMemoryError("history 支持 .recent、.by_path.<路径>、.by_path.<路径>.messages")
