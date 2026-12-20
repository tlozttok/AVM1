"""事件树与内核操作共享的静态形状：操作、阶段、角色、可改写字段和视图键。"""

from .contracts import EVENT_TYPES

OPERATIONS = tuple(EVENT_TYPES)
REQUEST_ROLES = ("bus", "process")
RESULT_ROLES = ("bus", "observe")
MUTABLE_FIELDS = {
    "memory_write": ("content",),
    "edit_metadata": ("value",),
    "send_instruction": ("content",),
}
NO_VALUE_OPS = tuple(op for op in OPERATIONS if op not in MUTABLE_FIELDS)


def stage_roles(stage: str):
    if stage == "request":
        return REQUEST_ROLES
    if stage == "result":
        return RESULT_ROLES
    raise ValueError(f"未知阶段：{stage!r}")


def stage_for_root(root: str) -> str:
    if root.endswith(".request"):
        return "request"
    if root.endswith(".result"):
        return "result"
    raise ValueError(f"未知根来源：{root!r}")


def root_names():
    return [f"{op}.{stage}" for op in OPERATIONS for stage in ("request", "result")]


def mutable_fields(op: str):
    return MUTABLE_FIELDS.get(op, ())


def default_values(op: str, values=None):
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError("values 必须是对象")
    allowed = set(mutable_fields(op))
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"操作 {op} 不可改写字段：{unknown}")
    return {k: values[k] for k in values}


def check_values(op: str, values: dict, *, require_all: bool = False):
    if not isinstance(values, dict):
        raise ValueError("values 必须是对象")
    allowed = set(mutable_fields(op))
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"操作 {op} 不可改写字段：{unknown}")
    for key, value in values.items():
        if not isinstance(value, str):
            raise ValueError(f"values.{key} 必须是字符串，得到 {type(value).__name__}")
    if require_all:
        missing = sorted(allowed - set(values))
        if missing:
            raise ValueError(f"操作 {op} 缺少值：{missing}")
    return dict(values)


def check_flags(flags):
    if flags is None:
        return {}
    if not isinstance(flags, dict):
        raise ValueError("flags 必须是对象")
    for key in flags:
        if not isinstance(key, str) or not key:
            raise ValueError("flag 名必须是非空字符串")
    return dict(flags)
