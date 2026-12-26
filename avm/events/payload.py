"""事件载荷解包：把处理器不能自己查询的内存树事实放进事件视图。

处理器在受限沙箱中执行，拿不到 Core、内存或设备。事件构造时由这里做只读
解包：目标摘要（节点类型/meta/ctrl、对话能力、不存在的状态）与操作派生事实。
设备只标出边界，不调用设备的方法；解析失败转成状态字段，不让事件构造失败。
"""

import copy

from ..exceptions import (
    IllegalOperationError,
    MemoryIndexOutOfRangeError,
    MemoryKeyNotFoundError,
    VMMemoryError,
)
from ..memory_device import MemoryDevice
from ..types import LinkNode, MetaDict, MetaList


def _node_type(node):
    if isinstance(node, MemoryDevice):
        return "device"
    if isinstance(node, LinkNode):
        return "link"
    if isinstance(node, MetaDict):
        return "dict"
    if isinstance(node, MetaList):
        return "list"
    if isinstance(node, str):
        return "str"
    return type(node).__name__


def _node_meta(node):
    getter = getattr(node, "get_metadata", None)
    if not callable(getter):
        return None
    try:
        value = getter()
    except Exception:
        return None
    return value if isinstance(value, str) else None


def _node_ctrl(node):
    getter = getattr(node, "get_ctrl", None)
    if not callable(getter):
        return {}
    try:
        value = getter()
    except Exception:
        return {}
    return dict(value) if isinstance(value, dict) else {}


def _empty_memory_summary(status: str) -> dict:
    return {
        "exists": False,
        "node_type": None,
        "meta": None,
        "ctrl": {},
        "status": status,
    }


def _peek_node(core, space, ref):
    """返回纯内存节点；设备、缺失或解析失败返回 None。"""
    if not isinstance(ref, str) or not ref.startswith("$"):
        return None
    try:
        result = core.mem.peek(ref, space=space, follow_final=True)
    except Exception:
        return None
    if result[0] != "node":
        return None
    return result[1]


def _memory_summary(core, space, ref, *, follow_final: bool = True) -> dict:
    """目标节点的只读摘要。不调用设备方法。"""
    if not isinstance(ref, str) or not ref.startswith("$"):
        return _empty_memory_summary("invalid")
    try:
        result = core.mem.peek(ref, space=space, follow_final=follow_final)
    except (MemoryKeyNotFoundError, MemoryIndexOutOfRangeError):
        return _empty_memory_summary("missing")
    except IllegalOperationError:
        return _empty_memory_summary("invalid")
    except (VMMemoryError, TypeError, ValueError, KeyError, IndexError):
        return _empty_memory_summary("unavailable")
    if result[0] == "device":
        return {
            "exists": None,
            "node_type": "device",
            "meta": None,
            "ctrl": {},
            "status": "device",
        }
    if result[0] == "missing":
        return _empty_memory_summary("missing")
    node = result[1]
    return {
        "exists": True,
        "node_type": _node_type(node),
        "meta": _node_meta(node),
        "ctrl": _node_ctrl(node),
        "status": "ok",
    }


def _conversation_state(core, conv) -> str:
    uid = conv.uid
    try:
        if core.active_conversation_id() == uid:
            return "active"
        if core.is_dormant(uid):
            return "dormant"
        if core.is_ready(uid):
            return "ready"
        if core.is_finished(uid):
            return "finished"
    except Exception:
        pass
    return "unknown"


def conversation_summary(core, conv) -> dict:
    """对话摘要：身份用空间路径，不出现内部 uid。"""
    parent = getattr(conv, "parent", None)
    parent_path = None
    if parent is not None and not core.is_hidden_uid(parent.uid):
        parent_path = getattr(parent, "path", None)
    caps = conv.caps
    return {
        "path": getattr(conv, "path", ""),
        "display_name": getattr(conv, "name", "") or "",
        "mode": caps.mode,
        "groups": list(caps.groups),
        "is_sub": bool(conv.is_sub),
        "is_python": bool(conv.is_python),
        "parent_path": parent_path,
        "state": _conversation_state(core, conv),
        "para_ref": getattr(conv, "para_ref", None),
        "tools": sorted(caps.tools),
        "event_scopes": sorted(caps.event_scopes),
    }


def _enrich_conversation_target(core, target) -> None:
    uid = target.get("uid")
    conv = core.get_conversation_by_uid(uid) if isinstance(uid, str) else None
    if conv is None:
        return
    target.update(conversation_summary(core, conv))


def _container_has_key(node, key):
    if not isinstance(key, str):
        return None
    if isinstance(node, (dict, MetaDict)):
        return key in node
    if isinstance(node, (list, MetaList)):
        if key == "-1":
            return False
        try:
            index = int(key)
        except (TypeError, ValueError):
            return None
        return 0 <= index < len(node)
    return None


def _caps_summary(cap) -> dict:
    return {
        "mode": cap.mode,
        "groups": list(cap.groups),
        "roots": sorted(cap.roots.keys()),
        "tools": sorted(cap.tools),
        "imports": sorted(cap.imports),
        "whoami_fields": sorted(cap.whoami_fields),
        "event_scopes": sorted(cap.event_scopes),
    }


def _child_text(node, key):
    value = node.get(key)
    return str(value) if isinstance(value, str) else None


def _program_details(core, conv, system_ref, space, is_sub):
    node = _peek_node(core, space, system_ref)
    if not isinstance(node, MetaDict):
        return None
    ctrl = _node_ctrl(node)
    caps_decl = None
    child_caps = None
    try:
        from ..core import _derive_child_caps, _program_caps_spec
        caps_decl = _program_caps_spec(node)
    except Exception:
        pass
    else:
        try:
            child_caps = _caps_summary(_derive_child_caps(core, conv, node, is_sub))
        except Exception:
            child_caps = None
    return {
        "type": ctrl.get("type"),
        "name": _child_text(node, "name"),
        "caps_decl": caps_decl,
        "child_caps": child_caps,
    }


def _para_details(core, space, para_ref):
    node = _peek_node(core, space, para_ref)
    if not isinstance(node, MetaDict):
        return None
    return {key: _child_text(node, key) for key in ("model", "api", "provider")}


def _creation_facts(core, conv, op, facts, space) -> dict:
    system_ref = facts.get("system_ref")
    para_ref = facts.get("para_ref")
    is_sub = op == "create_sub"
    out = {
        "program": _program_details(core, conv, system_ref, space, is_sub),
        "para": _para_details(core, space, para_ref),
    }
    try:
        home = core.plan_creation_space(
            conv, facts.get("space_path"), facts.get("member_name")
        )
        out["home_space"] = list(home)
    except Exception:
        out["home_space"] = None
    if is_sub:
        node = _peek_node(core, space, facts.get("user_ref"))
        out["user_content"] = str(node) if isinstance(node, str) else None
    return out


def _listen_final_facts(core, conv, facts, space) -> dict:
    if facts.get("action") != "final":
        return {}
    handler_ref = facts.get("handler_ref")
    if isinstance(handler_ref, str) and handler_ref:
        handler = _memory_summary(core, space, handler_ref, follow_final=True)
        handler["ref"] = handler_ref
    else:
        handler = None
    out = {"handler": handler}
    if facts.get("op") == "send_instruction":
        target_path = facts.get("target")
        if isinstance(target_path, str) and target_path:
            target_conv = core.get_conversation_by_path(target_path)
        else:
            target_conv = conv
        if target_conv is not None and core.is_hidden_uid(target_conv.uid):
            target_conv = None
        out["target_conversation"] = (
            conversation_summary(core, target_conv) if target_conv is not None else None
        )
    return out


def _apply_append_summary(core, space, op, target, facts) -> bool:
    """列表末尾追加的请求：目标尚不存在，摘要给父列表与 key_exists。"""
    ref = target.get("ref")
    if op == "memory_make":
        if facts.get("key") != "-1":
            return False
        parent_ref = facts.get("ref")
    elif op == "memory_write" and isinstance(ref, str) and ref.endswith(".-1"):
        parent_ref = ref[:-3]
    else:
        return False
    if not isinstance(parent_ref, str) or not parent_ref.startswith("$"):
        return False
    parent = _memory_summary(core, space, parent_ref)
    if parent.get("node_type") != "list":
        return False
    parent["ref"] = parent_ref
    target.update(_empty_memory_summary("missing"))
    target["parent"] = parent
    target["key_exists"] = False
    return True


def enrich_request(core, op, conv, target, facts, space):
    """在请求事件派发前补齐目标摘要与操作派生事实。"""
    target = copy.deepcopy(target)
    facts = copy.deepcopy(facts or {})
    if not isinstance(target, dict):
        return target, facts
    kind = target.get("kind")
    if kind == "memory":
        ref = target.get("ref")
        if op in ("memory_make", "memory_write") and _apply_append_summary(
            core, space, op, target, facts
        ):
            pass
        elif op == "memory_make":
            target.update(_memory_summary(core, space, ref))
            parent_ref = facts.get("ref")
            if isinstance(parent_ref, str) and parent_ref.startswith("$"):
                parent = _memory_summary(core, space, parent_ref)
                parent["ref"] = parent_ref
                target["parent"] = parent
                if parent.get("status") == "ok":
                    node = _peek_node(core, space, parent_ref)
                    target["key_exists"] = _container_has_key(node, facts.get("key"))
                else:
                    target["key_exists"] = None
            else:
                target["parent"] = None
                target["key_exists"] = None
        elif op == "memory_delete":
            target.update(_memory_summary(core, space, ref, follow_final=False))
        else:
            target.update(_memory_summary(core, space, ref, follow_final=True))
        if op in ("create_cmd", "create_sub"):
            facts.update(_creation_facts(core, conv, op, facts, space))
    elif kind == "conversation":
        _enrich_conversation_target(core, target)
    elif kind == "event_tree" and op == "listen_event":
        facts.update(_listen_final_facts(core, conv, facts, space))
    return target, facts


def enrich_result(core, prep, target, facts):
    """在结果事件派发前补齐提交后的目标摘要；不重新解包参数事实。"""
    facts = copy.deepcopy(facts or {})
    if target is None:
        target = copy.deepcopy(prep.target)
    else:
        target = copy.deepcopy(target)
    if not isinstance(target, dict):
        return target, facts
    op = prep.op
    space = getattr(prep, "space", None)
    kind = target.get("kind")
    if kind == "memory":
        if op == "memory_delete":
            return copy.deepcopy(prep.target), facts
        if op == "memory_read":
            return copy.deepcopy(prep.target), facts
        if op == "memory_write" and isinstance(facts.get("address"), str):
            target["ref"] = facts["address"]
        if op in ("memory_make", "memory_write", "edit_metadata"):
            ref = target.get("ref") or prep.target.get("ref")
            target.update(_memory_summary(core, space, ref, follow_final=True))
    elif kind == "conversation":
        if op == "close_conversation":
            target = copy.deepcopy(prep.target)
        else:
            _enrich_conversation_target(core, target)
    return target, facts
