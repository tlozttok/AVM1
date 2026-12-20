"""输入采用位置绑定与每操作评分/最终策略配置。"""

import copy
from ..exceptions import IllegalOperationError
from . import handlers, schema
from .tree import validate_scope


def inbox_port(uid):
    return f"send_instruction.content@{uid}"


def internal_port(op, field):
    return f"{op}.{field}"


def event_port(op):
    return f"{op}.request"


def valid_port(port):
    if not isinstance(port, str) or not port:
        return False
    if port.startswith("send_instruction.content@"):
        return len(port.split("@", 1)[1]) > 0
    for op, fields in schema.MUTABLE_FIELDS.items():
        if op == "send_instruction":
            continue
        for field in fields:
            if port == internal_port(op, field):
                return True
    return port in {event_port(op) for op in schema.NO_VALUE_OPS}


class PortTable:
    def __init__(self):
        self.bindings = {}  # port -> {"source": "original" | node_id}

    def binding_for(self, op, uid=None):
        """本次操作读取的采用位置键；没有可改写字段时用事件 flags 位置。"""
        if op == "send_instruction":
            return inbox_port(uid) if uid is not None else None
        fields = schema.mutable_fields(op)
        if fields:
            return internal_port(op, fields[0])
        return event_port(op)

    def source_for(self, op, uid=None):
        key = self.binding_for(op, uid)
        data = self.bindings.get(key)
        if data is None:
            return "original"
        return data.get("source", "original")

    def _normalize_bind_port(self, conv, port):
        if port is None or port == "inbox":
            if not isinstance(conv.uid, str) or not conv.uid:
                raise IllegalOperationError("当前对话没有可绑定的输入位置")
            return inbox_port(conv.uid)
        if not isinstance(port, str) or not valid_port(port):
            raise IllegalOperationError(f"未知输入采用位置：{port!r}")
        return port

    def bind(self, conv, port, source, tree, space=None, *, kernel=False):
        key = self._normalize_bind_port(conv, port)
        # 所有者：收件箱属于 UID，内部位置属于 OS
        if key.startswith("send_instruction.content@"):
            uid = key.split("@", 1)[1]
            if not kernel and conv.uid != uid:
                raise IllegalOperationError("只能绑定自己的收件位置")
        elif not kernel:
            raise IllegalOperationError("内部操作字段的采用位置只有内核态 OS 可以绑定")
        # 操作和阶段校验
        if key.startswith("send_instruction.content@"):
            op = "send_instruction"
        elif key.endswith(".request"):
            op = key[:-len(".request")]
        else:
            op = key.split(".", 1)[0]
        if source is None or source == "original":
            stored = "original"
        else:
            node = tree.resolve_node(source, conv, manage=False)
            root = tree.parent_root(node)
            if root != f"{op}.request":
                raise IllegalOperationError("采用来源必须是同一操作请求树中的分支节点")
            stored = int(node["listener_id"])
        candidate = dict(self.bindings)
        candidate[key] = {"source": stored}
        self.bindings = candidate
        return key

    def reset_removed(self, node_ids):
        ids = set(node_ids)
        changed = False
        out = {}
        for key, data in self.bindings.items():
            src = data.get("source", "original")
            if isinstance(src, int) and src in ids:
                out[key] = {"source": "original"}
                changed = True
            else:
                out[key] = dict(data)
        if changed:
            self.bindings = out
        return changed

    def serialize(self):
        return {"version": 1, "bindings": copy.deepcopy(self.bindings)}

    def load(self, data):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("采用位置配置版本不受支持")
        raw = data.get("bindings")
        if not isinstance(raw, dict):
            raise ValueError("采用位置 bindings 必须是对象")
        out = {}
        for key, val in raw.items():
            if not valid_port(key) or not isinstance(val, dict) or set(val) != {"source"}:
                raise ValueError(f"采用位置记录不合法：{key!r}")
            src = val["source"]
            if src != "original" and (not isinstance(src, int) or isinstance(src, bool)):
                raise ValueError(f"采用来源不合法：{key!r}")
            out[key] = {"source": src}
        self.bindings = out


class PolicyTable:
    def __init__(self):
        self.configs = {}  # op -> {"policy": None|dict, "assessors": list}

    def config_for(self, op):
        return self.configs.get(op) or {"policy": None, "assessors": []}

    def _snapshot(self, core, handler_ref, conv, space):
        try:
            return handlers.snapshot(core, handler_ref, space=space, conv=conv)
        except Exception as e:
            raise IllegalOperationError(str(e))

    def _validate_params(self, params):
        if params is None:
            return {}
        if not isinstance(params, dict):
            raise IllegalOperationError("策略 params 必须是对象")
        return copy.deepcopy(params)

    def normalize_policy(self, core, op, spec, conv, space=None):
        if op not in schema.OPERATIONS:
            raise IllegalOperationError(f"未知操作：{op!r}")
        if spec is None:
            return None
        if not isinstance(spec, dict) or set(spec) - {"handler_ref", "params"}:
            raise IllegalOperationError("policy 必须是 {'handler_ref', 'params'?} 或 null")
        href = spec.get("handler_ref")
        if href is None:
            return None
        if not isinstance(href, str) or not href:
            raise IllegalOperationError("policy.handler_ref 必须是非空字符串或 null")
        snap = self._snapshot(core, href, conv, space)
        snap["params"] = self._validate_params(spec.get("params"))
        return snap

    def normalize_assessors(self, core, op, specs, conv, space=None):
        if specs is None:
            specs = []
        if not isinstance(specs, list):
            raise IllegalOperationError("assessors 必须是数组")
        out, names = [], set()
        for item in specs:
            if not isinstance(item, dict) or set(item) - {"name", "handler_ref", "params", "scope"}:
                raise IllegalOperationError("assessor 项只支持 name/handler_ref/params/scope")
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise IllegalOperationError("assessor.name 必须是非空字符串")
            if name in names:
                raise IllegalOperationError(f"assessor 名称重复：{name}")
            names.add(name)
            href = item.get("handler_ref")
            if not isinstance(href, str) or not href:
                raise IllegalOperationError(f"assessor {name} 缺少 handler_ref")
            snap = self._snapshot(core, href, conv, space)
            out.append({
                "name": name,
                "handler_ref": href,
                "handler_code": snap["handler_code"],
                "imports": list(snap["imports"]),
                "params": self._validate_params(item.get("params")),
                "scope": validate_scope(item.get("scope"), f"assessor {name}.scope"),
            })
        return out

    def replace(self, core, op, policy_spec, assessor_specs, conv, space=None):
        policy = self.normalize_policy(core, op, policy_spec, conv, space)
        assessors = self.normalize_assessors(core, op, assessor_specs, conv, space)
        candidate = copy.deepcopy(self.configs)
        candidate[op] = {"policy": policy, "assessors": assessors}
        self.configs = candidate
        return copy.deepcopy(candidate[op])

    def summary(self, op=None):
        configs = [op] if op is not None else list(self.configs)
        out = {}
        for name in configs:
            data = self.config_for(name)
            pol = data.get("policy")
            out[name] = {
                "policy": None if pol is None else {
                    "handler_ref": pol.get("handler_ref"),
                    "params": copy.deepcopy(pol.get("params") or {}),
                    "imports": list(pol.get("imports") or []),
                },
                "assessors": [{
                    "name": a["name"], "handler_ref": a.get("handler_ref"),
                    "params": copy.deepcopy(a.get("params") or {}),
                    "scope": copy.deepcopy(a.get("scope")),
                    "imports": list(a.get("imports") or []),
                } for a in data.get("assessors") or []],
            }
        return out

    def serialize(self):
        return {"version": 1, "configs": copy.deepcopy(self.configs)}

    def load(self, data):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("策略配置版本不受支持")
        raw = data.get("configs")
        if not isinstance(raw, dict):
            raise ValueError("策略 configs 必须是对象")
        out = {}
        for op, cfg in raw.items():
            if op not in schema.OPERATIONS or not isinstance(cfg, dict):
                raise ValueError(f"策略配置不合法：{op!r}")
            if set(cfg) != {"policy", "assessors"}:
                raise ValueError(f"策略配置字段不合法：{op!r}")
            pol = cfg.get("policy")
            if pol is not None:
                if (not isinstance(pol, dict)
                        or not isinstance(pol.get("handler_code"), str)
                        or not isinstance(pol.get("imports"), list)
                        or not isinstance(pol.get("params"), dict)):
                    raise ValueError(f"最终策略快照不合法：{op!r}")
                if "handler_ref" in pol and pol["handler_ref"] is not None and not isinstance(pol["handler_ref"], str):
                    raise ValueError(f"最终策略 handler_ref 不合法：{op!r}")
            assessors = cfg.get("assessors")
            if not isinstance(assessors, list):
                raise ValueError(f"assessors 必须是数组：{op!r}")
            names = set()
            for a in assessors:
                if (not isinstance(a, dict) or not isinstance(a.get("name"), str)
                        or not isinstance(a.get("handler_code"), str)
                        or not isinstance(a.get("imports"), list)
                        or not isinstance(a.get("params"), dict)):
                    raise ValueError(f"assessor 快照不合法：{op!r}")
                validate_scope(a.get("scope"), f"assessor {a.get('name')}.scope")
                if a["name"] in names:
                    raise ValueError(f"assessor 名称重复：{a['name']}")
                names.add(a["name"])
            out[op] = copy.deepcopy(cfg)
        self.configs = out
