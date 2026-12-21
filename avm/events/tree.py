"""事件树节点、命名空间、访问人群、范围窗口与配置查询。

节点只保存定义和代码/导入快照；不存在逐处理器运行状态。分支求值在 runtime。
"""

import copy
from ..exceptions import IllegalOperationError
from ..capabilities import EVENT_INBOUND_SEND, EVENT_OWN_REQUESTS
from ..modules import BASE_MODULES
from . import handlers, schema


ROOT_NAMES = tuple(schema.root_names())
_MAX_ORDER = 1_000_000


def _aud(kind, **extra):
    out = {"kind": kind}
    out.update(extra)
    return out


def default_access():
    return {"kind": "owner"}


def default_attach():
    return {"kind": "owner"}


def audience_allows(aud, uid, groups, owner_uid):
    """aud 所指人群是否纳入 subject（uid/groups）。owner 无人（OS）时仅内核可见。"""
    audio = aud or {"kind": "owner"}
    kind = audio.get("kind")
    if kind == "all":
        return True
    if kind == "owner":
        return uid is not None and owner_uid is not None and uid == owner_uid
    if kind == "uids":
        return uid in (audio.get("uids") or [])
    if kind == "groups":
        return bool(set(audio.get("groups") or []) & set(groups or []))
    return False


def validate_access(aud, what="access"):
    if not isinstance(aud, dict):
        raise IllegalOperationError(f"{what} 必须是对象")
    kind = aud.get("kind")
    if kind in ("all", "owner"):
        if set(aud) != {"kind"}:
            raise IllegalOperationError(f"{what} 的 kind={kind} 不接受额外字段")
        return {"kind": kind}
    if kind == "uids":
        vals = aud.get("uids")
        if (set(aud) != {"kind", "uids"} or not isinstance(vals, list)
                or any(not isinstance(x, str) or not x for x in vals)):
            raise IllegalOperationError(f"{what}.uids 必须是非空字符串列表")
        return {"kind": "uids", "uids": list(dict.fromkeys(vals))}
    if kind == "groups":
        vals = aud.get("groups")
        if (set(aud) != {"kind", "groups"} or not isinstance(vals, list)
                or any(not isinstance(x, str) or not x for x in vals)):
            raise IllegalOperationError(f"{what}.groups 必须是非空字符串列表")
        return {"kind": "groups", "groups": list(dict.fromkeys(vals))}
    raise IllegalOperationError(f"{what}.kind 必须是 all/owner/uids/groups，得到 {kind!r}")


def audience_subset(child, parent):
    """结构包含检查：child 的人群静态不宽于 parent。"""
    ck, pk = child.get("kind"), parent.get("kind")
    if ck == "owner":
        return True
    if pk == "all":
        return True
    if pk == "owner":
        return False
    if pk == "uids":
        return ck == "uids" and set(child.get("uids") or []) <= set(parent.get("uids") or [])
    if pk == "groups":
        return ck == "groups" and set(child.get("groups") or []) <= set(parent.get("groups") or [])
    return False


def validate_scope(scope, what="scope"):
    if scope is None:
        return None
    if not isinstance(scope, dict):
        raise IllegalOperationError(f"{what} 必须是对象")
    if set(scope) - {"target", "source"}:
        raise IllegalOperationError(f"{what} 只支持 target/source")
    target = scope.get("target")
    if target is not None:
        if not isinstance(target, dict) or not isinstance(target.get("kind"), str):
            raise IllegalOperationError(f"{what}.target 必须是对象")
        kind = target["kind"]
        if kind in ("any", "self"):
            if set(target) != {"kind"}:
                raise IllegalOperationError(f"{what}.target kind={kind} 不接受额外字段")
        elif kind in ("exact", "subtree"):
            ref = target.get("ref")
            if (set(target) != {"kind", "ref"} or not isinstance(ref, str)
                    or not ref.startswith("$")):
                raise IllegalOperationError(f"{what}.target {kind} 需要 $ 开头的 ref")
        elif kind == "path":
            path = target.get("path")
            if set(target) != {"kind", "path"} or not isinstance(path, str) or not path:
                raise IllegalOperationError(f"{what}.target path 需要非空空间路径")
        elif kind == "paths":
            vals = target.get("paths")
            if (set(target) != {"kind", "paths"} or not isinstance(vals, list)
                    or any(not isinstance(x, str) or not x for x in vals)):
                raise IllegalOperationError(f"{what}.target paths 需要空间路径列表")
        else:
            raise IllegalOperationError(f"{what}.target.kind 未知：{kind!r}")
    source = scope.get("source")
    if source is not None:
        if not isinstance(source, dict) or set(source) - {"mode", "groups"}:
            raise IllegalOperationError(f"{what}.source 只支持 mode/groups")
        mode = source.get("mode")
        if mode is not None and mode not in ("kernel", "user"):
            raise IllegalOperationError(f"{what}.source.mode 必须是 kernel/user")
        groups = source.get("groups")
        if groups is not None and (not isinstance(groups, list)
                or any(not isinstance(x, str) or not x for x in groups)):
            raise IllegalOperationError(f"{what}.source.groups 必须是字符串列表")
    return copy.deepcopy(scope)


def _match_target(target_cond, target, self_uid):
    if not target_cond:
        return True
    kind = target_cond.get("kind", "any")
    if kind == "any":
        return True
    if not isinstance(target, dict):
        return False
    if kind == "self":
        return target.get("kind") == "conversation" and self_uid is not None and target.get("uid") == self_uid
    if kind == "exact":
        return target.get("kind") == "memory" and target.get("ref") == target_cond.get("ref")
    if kind == "subtree":
        ref = target_cond.get("ref", "")
        return (target.get("kind") == "memory"
                and (target.get("ref") == ref or str(target.get("ref", "")).startswith(ref + ".")))
    if kind == "path":
        return target.get("kind") == "conversation" and target.get("path") == target_cond.get("path")
    if kind == "paths":
        return (target.get("kind") == "conversation"
                and target.get("path") in (target_cond.get("paths") or []))
    return False


def _match_source(src_cond, source):
    if not src_cond:
        return True
    if not isinstance(source, dict):
        return False
    mode = src_cond.get("mode")
    if mode is not None and source.get("mode") != mode:
        return False
    groups = src_cond.get("groups")
    if groups is not None:
        if not (set(groups) & set(source.get("groups") or [])):
            return False
    return True


def scope_matches(scope, event, self_uid=None):
    if not scope:
        return True
    if not _match_target(scope.get("target"), event.get("target"), self_uid):
        return False
    if not _match_source(scope.get("source"), event.get("source")):
        return False
    return True


def _now_json(obj):
    # 校验 JSON 可序列化由调用方的数据决定；这里只深拷贝。
    return copy.deepcopy(obj)


class TreeConfig:
    def __init__(self, core):
        self.core = core
        self.nodes = []
        self.next_listener_id = 1

    # -- 基础读取 -----------------------------------------------------
    def _node(self, node_id):
        for node in self.nodes:
            if node.get("listener_id") == node_id:
                return node
        return None

    def _node_by_id(self, node_id):
        node = self._node(node_id)
        if node is None:
            raise IllegalOperationError(f"节点不存在：listener:{node_id}")
        return node

    def _parent_node(self, parent):
        if isinstance(parent, int):
            return self._node(parent)
        if isinstance(parent, str) and parent.startswith("listener:"):
            try:
                return self._node(int(parent.split(":", 1)[1]))
            except ValueError:
                return None
        return None

    def is_root(self, parent):
        return isinstance(parent, str) and parent in ROOT_NAMES

    def parent_root(self, node):
        parent = node.get("parent")
        while isinstance(parent, int):
            p = self._node(parent)
            if p is None:
                return None
            parent = p.get("parent")
        return parent if isinstance(parent, str) and parent in ROOT_NAMES else None

    def stage_of(self, parent):
        if isinstance(parent, str):
            if parent in ROOT_NAMES:
                return schema.stage_for_root(parent)
            if parent.startswith("listener:"):
                p = self._parent_node(parent)
                if p is None:
                    raise IllegalOperationError(f"父来源不存在：{parent}")
                return self.stage_of(p.get("parent"))
        elif isinstance(parent, int):
            p = self._node(parent)
            if p is None:
                raise IllegalOperationError(f"父来源不存在：listener:{parent}")
            return self.stage_of(p.get("parent"))
        raise IllegalOperationError(f"未知父来源：{parent!r}")

    def op_of(self, parent):
        root = self.parent_root({"parent": parent})
        if root is None:
            raise IllegalOperationError(f"无法确定操作的根来源：{parent!r}")
        return root.rsplit(".", 1)[0]

    def children(self, parent):
        pid = parent if isinstance(parent, (int, str)) else parent.get("listener_id")
        return [n for n in self.nodes if n.get("parent") == pid]

    # -- 可见性与路径 -------------------------------------------------
    @staticmethod
    def _is_kernel(conv):
        return getattr(getattr(conv, "caps", None), "mode", None) == "kernel"

    @staticmethod
    def _subject(conv):
        return conv.uid, tuple(getattr(conv.caps, "groups", ()) or ())

    def _chain(self, node):
        chain = []
        cur = node
        while cur is not None:
            chain.append(cur)
            parent = cur.get("parent")
            cur = self._parent_node(parent)
        return chain

    def access_allows(self, node, conv):
        if self._is_kernel(conv):
            return True
        if node.get("owner_uid") is not None and node.get("owner_uid") == conv.uid:
            return True
        uid, groups = self._subject(conv)
        for entry in self._chain(node):
            if not audience_allows(entry.get("access"), uid, groups, entry.get("owner_uid")):
                return False
        return True

    def _visible_node(self, node, conv, *, manage=False):
        if self._is_kernel(conv):
            return True
        if manage and node.get("owner_uid") == conv.uid:
            return True
        return self.access_allows(node, conv)

    def _parents_access_ok(self, parent, subject_uid, subject_groups, *, manage_owner=None):
        """事件边/管理使用：subject 是否在父节点及祖先的人群内。OS 节点（None）直接通过。"""
        if subject_uid is None:
            return True
        if not self.is_root(parent):
            p = self._parent_node(parent)
            if p is None:
                return False
            for entry in self._chain(p):
                if not audience_allows(entry.get("access"), subject_uid, subject_groups, entry.get("owner_uid")):
                    return False
        return True

    @staticmethod
    def allowed_roots(conv):
        if TreeConfig._is_kernel(conv):
            return set(ROOT_NAMES)
        scopes = getattr(getattr(conv, "caps", None), "event_scopes", ()) or ()
        out = set()
        if EVENT_OWN_REQUESTS in scopes:
            out.update(f"{op}.request" for op in schema.OPERATIONS)
        if EVENT_INBOUND_SEND in scopes:
            out.add("send_instruction.request")
        return out

    def _root_attach_allowed(self, conv, root=None):
        if self._is_kernel(conv):
            return True
        allowed = self.allowed_roots(conv)
        if root is None:
            return bool(allowed)
        return root in allowed

    @staticmethod
    def _self_event_allowed(conv, event, owner_uid):
        if conv is None:
            return False
        scopes = getattr(getattr(conv, "caps", None), "event_scopes", ()) or ()
        source = event.get("source") or {}
        target = event.get("target") or {}
        if EVENT_OWN_REQUESTS in scopes and source.get("uid") == owner_uid:
            return True
        if (EVENT_INBOUND_SEND in scopes and event.get("op") == "send_instruction"
                and event.get("stage") == "request" and target.get("uid") == owner_uid):
            return True
        return False

    def _path_segments(self, node):
        out = []
        cur = node
        while cur is not None:
            name = cur.get("name")
            if not isinstance(name, str) or not name:
                return None
            out.append(name)
            cur = self._parent_node(cur.get("parent"))
        root = self.parent_root(node)
        out.reverse()
        return ([root] if root else []) + out

    def path_of(self, node):
        root = self.parent_root(node)
        if root is None:
            return None
        names = []
        cur = node
        while cur is not None:
            name = cur.get("name")
            if not isinstance(name, str) or not name:
                return None
            names.append(name)
            cur = self._parent_node(cur.get("parent"))
        return ".".join([root] + list(reversed(names)))

    def _resolve_path(self, path, conv):
        if path in ROOT_NAMES:
            return ("root", path)
        if "." not in path:
            raise IllegalOperationError(f"引用不可用：{path}")
        parts = path.split(".")
        if len(parts) < 3:
            raise IllegalOperationError(f"引用不可用：{path}")
        root = ".".join(parts[:2])
        if root not in ROOT_NAMES:
            raise IllegalOperationError(f"引用不可用：{path}")
        parent = root
        for name in parts[2:]:
            cands = [n for n in self.children(parent) if n.get("name") == name]
            if not self._is_kernel(conv):
                cands = [n for n in cands if self.access_allows(n, conv)]
            if not cands:
                raise IllegalOperationError(f"引用不可用：{path}")
            if len(cands) > 1:
                raise IllegalOperationError(f"引用有歧义：{path}（{len(cands)} 个可访问节点）")
            parent = cands[0]["listener_id"]
        return ("node", self._node(parent))

    def resolve(self, ref, conv, *, manage=False, require_node=False):
        if isinstance(ref, int):
            node = self._node(ref)
            if node is None or not self._visible_node(node, conv, manage=manage):
                raise IllegalOperationError("引用不可用")
            return ("node", node)
        if not isinstance(ref, str) or not ref:
            raise IllegalOperationError("ref 必须是非空字符串")
        if ref.startswith("listener:"):
            try:
                node_id = int(ref[len("listener:"):])
            except ValueError:
                raise IllegalOperationError("引用不可用")
            node = self._node(node_id)
            if node is None or not self._visible_node(node, conv, manage=manage):
                raise IllegalOperationError("引用不可用")
            return ("node", node)
        if ref in ROOT_NAMES:
            return ("root", ref)
        kind, obj = self._resolve_path(ref, conv)
        if kind == "node" and not self._visible_node(obj, conv, manage=manage):
            raise IllegalOperationError("引用不可用")
        return kind, obj

    def resolve_node(self, ref, conv, *, manage=False):
        kind, obj = self.resolve(ref, conv, manage=manage)
        if kind != "node":
            raise IllegalOperationError("需要节点引用，不能是根来源")
        return obj

    # -- 构造/校验 ----------------------------------------------------
    def _snapshot(self, conv, handler_ref, space):
        try:
            return handlers.snapshot(self.core, handler_ref, space=space, conv=conv)
        except Exception as e:
            raise IllegalOperationError(str(e))

    def _check_handler_role(self, role, handler_ref, conv, space, current=None):
        if role == "bus":
            if handler_ref is not None:
                raise IllegalOperationError("bus 节点不能有处理器")
            return None
        if role not in ("process", "observe"):
            raise IllegalOperationError(f"未知节点角色：{role!r}")
        if handler_ref is None:
            # update 时可仅换参数，沿用已有处理器代码
            if current is not None and current.get("handler_code") is not None:
                return {"handler_ref": current.get("handler_ref"),
                        "handler_code": current.get("handler_code"),
                        "imports": list(current.get("imports") or [])}
            raise IllegalOperationError(f"{role} 节点必须提供 handler_ref")
        return self._snapshot(conv, handler_ref, space)

    def _default_roles(self, stage):
        return list(schema.stage_roles(stage))

    def _validate_params(self, params):
        if params is None:
            return {}
        if not isinstance(params, dict):
            raise IllegalOperationError("params 必须是对象")
        return copy.deepcopy(params)

    def _validate_common(self, conv, parent, role, spec, *, current=None, space=None):
        if not isinstance(spec, dict):
            raise IllegalOperationError("节点规格必须是对象")
        allowed = {"parent", "name", "role", "handler_ref", "params", "scope", "enabled",
                   "order", "access", "attach", "allow_roles", "child_window",
                   "can_republish", "notify_to"}
        unknown = set(spec) - allowed
        if unknown:
            raise IllegalOperationError(f"节点字段不支持：{sorted(unknown)}")
        stage = self.stage_of(parent)
        if role not in schema.stage_roles(stage):
            raise IllegalOperationError(f"阶段 {stage} 只允许角色 {schema.stage_roles(stage)}，得到 {role!r}")
        if not self._is_kernel(conv):
            if self.is_root(parent):
                if not self._root_attach_allowed(conv, parent):
                    raise IllegalOperationError("当前 caps 不允许操作这个事件入口")
                p = None
            else:
                p = self._parent_node(parent)
            if p is not None:
                # 父节点当前有效人群与接入人群
                if not self.access_allows(p, conv):
                    raise IllegalOperationError("引用不可用")
                uid, groups = self._subject(conv)
                if not audience_allows(p.get("attach"), uid, groups, p.get("owner_uid")):
                    raise IllegalOperationError("该来源不允许当前调用者接入")
        if not self.is_root(parent):
            p = self._parent_node(parent)
            if p is None:
                raise IllegalOperationError("父来源不存在")
            if role not in (p.get("allow_roles") or []):
                raise IllegalOperationError(f"父节点不允许角色 {role!r}")
            parent_access = p.get("access")
            ancestors = list(self._chain(p))
        else:
            parent_access = {"kind": "all"}
            ancestors = []
        name = spec.get("name", current.get("name") if current is not None else None)
        if name is not None and (not isinstance(name, str) or "." in name):
            raise IllegalOperationError("name 必须是不含点的字符串或空")
        if name == "":
            name = None
        scope = validate_scope(spec.get("scope", current.get("scope") if current else None), "scope")
        child_window = validate_scope(spec.get("child_window", current.get("child_window") if current else None),
                                      "child_window")
        params = self._validate_params(spec.get("params", current.get("params") if current else {}))
        enabled = spec.get("enabled", current.get("enabled", True) if current else True)
        if not isinstance(enabled, bool):
            raise IllegalOperationError("enabled 必须是布尔值")
        order = spec.get("order", current.get("order", 0) if current else 0)
        if isinstance(order, bool) or not isinstance(order, int) or not (0 <= order <= _MAX_ORDER):
            raise IllegalOperationError("order 必须是非负整数")
        allow_roles = spec.get("allow_roles", current.get("allow_roles",
                                                            self._default_roles(stage)) if current else self._default_roles(stage))
        if (not isinstance(allow_roles, list) or any(r not in schema.stage_roles(stage) for r in allow_roles)):
            raise IllegalOperationError(f"allow_roles 只能包含 {schema.stage_roles(stage)}")
        allow_roles = list(dict.fromkeys(allow_roles))
        access = validate_access(spec.get("access", current.get("access") if current else default_access()), "access")
        attach = validate_access(spec.get("attach", current.get("attach") if current else default_attach()), "attach")
        can_republish = spec.get("can_republish", current.get("can_republish", False) if current else False)
        if not isinstance(can_republish, bool):
            raise IllegalOperationError("can_republish 必须是布尔值")
        if not self._is_kernel(conv) and not self.is_root(parent):
            # 子节点可见人群不能超过父节点；不可再公开时只能 owner
            p = self._parent_node(parent)
            if p is None:
                raise IllegalOperationError("父来源不存在")
            if not p.get("can_republish", False) and access.get("kind") != "owner":
                raise IllegalOperationError("父节点未允许再公开，子节点只能使用 owner 人群")
            if not audience_subset(access, p.get("access")):
                raise IllegalOperationError("子节点可见人群不能超过父节点")
            for ancestor in ancestors:
                if not audience_subset(access, ancestor.get("access")):
                    raise IllegalOperationError("子节点可见人群不能超过祖先节点")
        preserve_handler = (
            current is not None
            and role == current.get("role")
            and "handler_ref" not in spec
            and current.get("handler_code") is not None
        )
        if preserve_handler:
            handler = {
                "handler_ref": current.get("handler_ref"),
                "handler_code": current.get("handler_code"),
                "imports": list(current.get("imports") or []),
            }
        else:
            handler_ref = spec.get("handler_ref") if "handler_ref" in spec else (
                current.get("handler_ref") if current is not None else None
            )
            handler = self._check_handler_role(role, handler_ref, conv, space, current=current)
        if role == "observe":
            preserve_notify = (
                current is not None
                and current.get("role") == "observe"
                and "notify_to" not in spec
                and current.get("notify_uid") is not None
            )
            if preserve_notify:
                notify_to = current.get("notify_uid")
            else:
                raw_notify = spec.get("notify_to")
                if raw_notify is None:
                    raw_notify = conv.path
                if not isinstance(raw_notify, str) or not raw_notify:
                    raise IllegalOperationError("notify_to 必须是空间路径")
                target = self.core.get_conversation_by_path(raw_notify)
                if target is None:
                    raise IllegalOperationError(f"notify_to 目标不存在：{raw_notify}")
                if not self._is_kernel(conv) and target.uid != conv.uid:
                    raise IllegalOperationError("用户态观察节点只能通知自己")
                notify_to = target.uid
        else:
            if spec.get("notify_to") is not None:
                raise IllegalOperationError("只有 observe 节点支持 notify_to")
            notify_to = None
        return {
            "name": name,
            "role": role,
            "handler_ref": handler.get("handler_ref") if handler else None,
            "handler_code": handler.get("handler_code") if handler else None,
            "imports": list(handler.get("imports") or []) if handler else [],
            "params": params,
            "scope": scope,
            "child_window": child_window,
            "enabled": enabled,
            "order": order,
            "access": access,
            "attach": attach,
            "allow_roles": allow_roles,
            "can_republish": can_republish,
            "notify_uid": notify_to,
        }

    def add(self, conv, spec, space=None):
        if not isinstance(spec, dict):
            raise IllegalOperationError("add 需要节点规格")
        if "parent" not in spec:
            raise IllegalOperationError("add 缺少 parent")
        parent = spec["parent"]
        if isinstance(parent, str) and parent.startswith("listener:"):
            try:
                parent = int(parent.split(":", 1)[1])
            except ValueError:
                raise IllegalOperationError("父来源无效")
        elif isinstance(parent, int):
            pass
        elif isinstance(parent, str) and parent in ROOT_NAMES:
            pass
        elif isinstance(parent, str):
            kind, obj = self.resolve(parent, conv, manage=True)
            if kind == "root":
                parent = obj
            elif kind == "node":
                parent = obj["listener_id"]
        else:
            raise IllegalOperationError("父来源无效")
        role = spec.get("role")
        if not isinstance(role, str):
            raise IllegalOperationError("add 缺少 role")
        data = self._validate_common(conv, parent, role, spec, space=space)
        node_id = self.next_listener_id
        self.next_listener_id += 1
        node = {"listener_id": node_id, "parent": parent,
                "owner_uid": None if self._is_kernel(conv) else conv.uid,
                "role": role}
        node.update(data)
        self.nodes.append(node)
        return copy.deepcopy(node)

    def update(self, conv, ref, fields):
        node = self.resolve_node(ref, conv, manage=True)
        if not self._is_kernel(conv) and node.get("owner_uid") != conv.uid:
            raise IllegalOperationError("只有节点所有者或内核态可以修改节点")
        if "parent" in fields:
            raise IllegalOperationError("不能修改节点 parent")
        if not isinstance(fields, dict):
            raise IllegalOperationError("update 字段必须是对象")
        allowed = {"name", "role", "handler_ref", "params", "scope", "enabled", "order",
                   "access", "attach", "allow_roles", "child_window", "can_republish", "notify_to"}
        unknown = set(fields) - allowed
        if unknown:
            raise IllegalOperationError(f"不可修改字段：{sorted(unknown)}")
        role = fields.get("role", node.get("role"))
        parent = node.get("parent")
        if role != node.get("role"):
            p = self._parent_node(parent)
            if p is not None and role not in (p.get("allow_roles") or []):
                raise IllegalOperationError(f"父节点不允许角色 {role!r}")
        data = self._validate_common(conv, parent, role, fields, current=node, space=conv.space())
        node.update(data)
        node["role"] = role
        return copy.deepcopy(node)

    def _collect_subtree_ids(self, node_id):
        ids = [node_id]
        for child in list(self.children(node_id)):
            ids.extend(self._collect_subtree_ids(child["listener_id"]))
        return ids

    def remove(self, conv, ref):
        node = self.resolve_node(ref, conv, manage=True)
        if not self._is_kernel(conv) and node.get("owner_uid") != conv.uid:
            raise IllegalOperationError("只有节点所有者或内核态可以移除节点")
        ids = set(self._collect_subtree_ids(node["listener_id"]))
        self.nodes = [n for n in self.nodes if n["listener_id"] not in ids]
        return sorted(ids)

    def remove_owner(self, owner_uid):
        ids = set()
        for node in list(self.nodes):
            if node.get("owner_uid") == owner_uid:
                ids.update(self._collect_subtree_ids(node["listener_id"]))
        if not ids:
            return []
        self.nodes = [n for n in self.nodes if n["listener_id"] not in ids]
        return sorted(ids)

    # -- 查询 ---------------------------------------------------------
    def _summary(self, node, conv):
        own = self._is_kernel(conv) or node.get("owner_uid") == conv.uid
        out = {
            "ref": f"listener:{node['listener_id']}",
            "path": self.path_of(node),
            "parent": (f"listener:{node['parent']}" if isinstance(node.get("parent"), int)
                       else node.get("parent")),
            "name": node.get("name"),
            "role": node.get("role"),
            "scope": copy.deepcopy(node.get("scope")),
            "enabled": bool(node.get("enabled", True)),
            "order": int(node.get("order", 0)),
            "access": copy.deepcopy(node.get("access")),
            "attach": copy.deepcopy(node.get("attach")),
            "allow_roles": list(node.get("allow_roles") or []),
            "child_window": copy.deepcopy(node.get("child_window")),
            "can_republish": bool(node.get("can_republish", False)),
        }
        if own:
            out["handler_ref"] = node.get("handler_ref")
            out["params"] = copy.deepcopy(node.get("params") or {})
            out["imports"] = list(node.get("imports") or [])
            if node.get("role") == "observe":
                target = self.core.get_conversation_by_uid(node.get("notify_uid"))
                out["notify"] = target.path if target is not None else None
        return out

    def _root_summary(self, root, conv=None):
        stage = schema.stage_for_root(root)
        kernel = conv is None or self._is_kernel(conv)
        return {
            "ref": root,
            "op": root.rsplit(".", 1)[0],
            "stage": stage,
            "roles": list(schema.stage_roles(stage)),
            "access": {"kind": "all"},
            "attach": "kernel" if kernel else "self",
            "allow_roles": list(schema.stage_roles(stage)),
            "child_window": None,
            "can_republish": True,
        }

    def root_has_access(self, conv):
        return bool(self.allowed_roots(conv))

    def visible_roots(self, conv):
        allowed = self.allowed_roots(conv)
        return [self._root_summary(r, conv) for r in ROOT_NAMES if r in allowed]

    def _event_matches_default_scope(self, parent, child, event):
        if not self.is_root(parent):
            return True
        owner_uid = child.get("owner_uid")
        if owner_uid is None:
            return True
        owner = self.core.get_conversation_by_uid(owner_uid)
        return self._self_event_allowed(owner, event, owner_uid)

    def visible_children(self, parent, conv):
        if isinstance(parent, str) and parent in ROOT_NAMES:
            if not self._is_kernel(conv) and parent not in self.allowed_roots(conv):
                return []
            children = self.children(parent)
        else:
            p = parent if isinstance(parent, int) else self._node(parent["listener_id"] if isinstance(parent, dict) else parent)
            children = self.children(p["listener_id"]) if p else []
        return [self._summary(n, conv) for n in children if self._visible_node(n, conv)]

    def query(self, conv, ref=None):
        if ref is None:
            return {"roots": self.visible_roots(conv)}
        kind, obj = self.resolve(ref, conv)
        if kind == "root":
            if not self._is_kernel(conv) and obj not in self.allowed_roots(conv):
                raise IllegalOperationError("当前 caps 不允许查询这个事件入口")
            return {"root": self._root_summary(obj, conv), "children": self.visible_children(obj, conv)}
        return {"node": self._summary(obj, conv), "children": self.visible_children(obj, conv)}

    # -- 序列化 -------------------------------------------------------
    def serialize(self):
        return {
            "version": 1,
            "next_listener_id": self.next_listener_id,
            "nodes": copy.deepcopy(self.nodes),
        }

    def load(self, data, *, strict=True):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("事件树配置版本不受支持")
        nodes = data.get("nodes")
        if not isinstance(nodes, list):
            raise ValueError("事件树 nodes 必须是数组")
        next_id = data.get("next_listener_id", 1)
        if not isinstance(next_id, int) or isinstance(next_id, bool) or next_id < 1:
            raise ValueError("next_listener_id 非法")
        loaded = copy.deepcopy(nodes)
        ids = set()
        for n in loaded:
            if not isinstance(n, dict) or not isinstance(n.get("listener_id"), int):
                raise ValueError("节点记录不合法")
            if n["listener_id"] in ids:
                raise ValueError("节点 id 重复")
            ids.add(n["listener_id"])
        # 父子引用必须都在树里或根上
        for n in loaded:
            p = n.get("parent")
            if isinstance(p, str) and p.startswith("listener:"):
                try:
                    p = int(p.split(":", 1)[1])
                    n["parent"] = p
                except ValueError:
                    raise ValueError("节点父来源不合法")
            if isinstance(p, int) and p not in ids:
                raise ValueError("节点父来源不存在")
            if not (isinstance(p, int) or (isinstance(p, str) and p in ROOT_NAMES)):
                raise ValueError("节点父来源不合法")
        # 检测环
        by_id = {n["listener_id"]: n for n in loaded}
        for n in loaded:
            seen, cur = set(), n
            while isinstance(cur.get("parent"), int):
                if cur["parent"] in seen:
                    raise ValueError("节点父子关系成环")
                seen.add(cur["parent"])
                cur = by_id.get(cur["parent"])
                if cur is None:
                    raise ValueError("节点父来源不存在")
        self.nodes = loaded
        self.next_listener_id = max(next_id, 1 + max(ids, default=0))
