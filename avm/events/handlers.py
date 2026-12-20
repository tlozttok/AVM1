"""处理器解析、代码/导入快照和受限沙箱执行；返回契约在 contracts.py。"""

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
    return out
