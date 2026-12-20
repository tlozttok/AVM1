"""处理器解析、代码/导入快照和受限执行。四种角色共享沙箱，返回形状各自校验。"""

import copy
from ..modules import BASE_MODULES, catalog_exports, import_function, shared_view
from ..sandbox import check_code, safe_globals
from ..types import MetaDict


class HandlerError(Exception):
    """处理器代码或返回形状错误；由调用方按角色决定 fail-closed / 忽略。"""


def resolve_handler(core, handler_ref: str, space=None, conv=None) -> dict:
    if not isinstance(handler_ref, str) or not handler_ref:
        raise ValueError("handler_ref 必须是字符串引用")
    try:
        node = core.unwrap(handler_ref, for_llm=False, space=space)
    except Exception as e:
        raise ValueError(f"handler_ref 不存在：{handler_ref}（{e}）")
    if not isinstance(node, MetaDict):
        raise ValueError("handler_ref 必须指向 ctrl.type='handler' 的 dict 节点")
    if (node.get_ctrl() or {}).get("type") != "handler":
        raise ValueError("handler_ref 必须指向 ctrl.type='handler' 的 dict 节点")
    content = node.get("content")
    if not isinstance(content, str):
        raise ValueError("handler_ref 节点的 content 必须是字符串")
    imports = sorted(set(BASE_MODULES) | set(getattr(getattr(conv, "caps", None), "imports", ()) or ()))
    return {"handler_ref": handler_ref, "handler_code": content, "imports": imports}


def snapshot(core, handler_ref, space=None, conv=None) -> dict:
    return resolve_handler(core, handler_ref, space=space, conv=conv)


def _namespace(allowed):
    ns = safe_globals({
        "math": shared_view("math"),
        "json": shared_view("json"),
        "re": shared_view("re"),
    })
    ns["__builtins__"]["__import__"] = import_function(allowed, {})
    return ns


def execute(snapshot_record: dict, view):
    """在全新受限命名空间运行 def handle(view)。任何异常都变成 HandlerError。"""
    code = snapshot_record.get("handler_code")
    allowed = snapshot_record.get("imports") or list(BASE_MODULES)
    if not isinstance(code, str):
        raise HandlerError("处理器缺少代码快照")
    ns = _namespace(allowed)
    try:
        check_code(code, allow_import=True, imports=allowed, exports=catalog_exports())
        exec(compile(code, "<handler>", "exec"), ns)
    except Exception as e:
        raise HandlerError(f"{type(e).__name__}: {e}")
    handle = ns.get("handle")
    if not callable(handle):
        raise HandlerError(f"处理器未定义可调用的 handle，得到 {type(handle).__name__}")
    try:
        out = handle(copy.deepcopy(view))
    except Exception as e:
        raise HandlerError(f"{type(e).__name__}: {e}")
    if not isinstance(out, dict):
        raise HandlerError(f"处理器返回值必须是对象，得到 {type(out).__name__}")
    return out


def validate_process_output(out: dict, op: str, mutable: set):
    """process 输出：{} / {values?, flags?} / {drop: True}。未知键视为非法。"""
    allowed = {"values", "flags", "drop"}
    if not isinstance(out, dict) or set(out) - allowed:
        raise HandlerError(f"process 返回包含未知键：{sorted(set(out) - allowed)}")
    if "drop" in out:
        if out["drop"] is not True or set(out) != {"drop"}:
            raise HandlerError("process 的 drop 必须单独为 true")
        return {"drop": True}
    vals = out.get("values", {})
    flags = out.get("flags", {})
    if not isinstance(vals, dict) or not isinstance(flags, dict):
        raise HandlerError("process 的 values/flags 必须是对象")
    if set(vals) - set(mutable):
        raise HandlerError(f"process 修改了不可写字段：{sorted(set(vals) - set(mutable))}")
    for key, value in vals.items():
        if not isinstance(value, str):
            raise HandlerError(f"values.{key} 必须是字符串")
    for key, value in flags.items():
        if not isinstance(key, str) or not key:
            raise HandlerError("flag 名必须是非空字符串")
        try:
            import json
            json.dumps(value, ensure_ascii=False)
        except Exception as e:
            raise HandlerError(f"flag {key} 不能序列化：{e}")
    return {"values": dict(vals), "flags": dict(flags)}


def validate_observe_output(out: dict):
    if not isinstance(out, dict) or set(out) - {"notify"}:
        raise HandlerError("observe 只能返回 {} 或 {'notify': [...]}")
    notes = out.get("notify", [])
    if not isinstance(notes, list) or any(not isinstance(x, str) or not x for x in notes):
        raise HandlerError("observe 的 notify 必须是非空字符串列表")
    return list(notes)


def validate_decision(out: dict):
    if not isinstance(out, dict) or set(out) - {"decision", "reason"}:
        raise HandlerError("裁决必须返回 {'decision': allow|reject, 'reason'?}")
    decision = out.get("decision")
    if decision not in ("allow", "reject"):
        raise HandlerError(f"decision 必须是 allow/reject，得到 {decision!r}")
    reason = out.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise HandlerError("reason 必须是字符串")
    return {"decision": decision, "reason": reason or ""}
