"""事件内核运行时：不可变分支传播、输入采用、评分与最终策略、结果观察和 listen_event 管理。"""

import copy
import json
import sys
from dataclasses import dataclass

from ..exceptions import IllegalOperationError
from . import handlers, schema
from .relations import PolicyTable, PortTable, valid_port
from .tree import TreeConfig, scope_matches


DEFAULT_REJECT = "事件被最终策略拒绝"


@dataclass
class PreparedRequest:
    allowed: bool
    error: str
    event_id: str
    op: str
    source: dict
    target: dict
    facts: dict
    values: dict
    flags: dict
    adopted: dict
    verdicts: dict
    policy: str
    branches: list
    result_tree: object
    actor_uid: str


class EventSystem:
    def __init__(self, core):
        self._core = core
        self.tree = TreeConfig(core)
        self.ports = PortTable()
        self.policies = PolicyTable()
        self._observers = []
        self._next_event_id = 1
        self._next_occurrence = 1

    # ------------------------------------------------------------------
    # 观察和轨迹
    # ------------------------------------------------------------------
    def add_observer(self, observer):
        if observer not in self._observers:
            self._observers.append(observer)

    def remove_observer(self, observer):
        if observer in self._observers:
            self._observers.remove(observer)

    @property
    def observers(self):
        return list(self._observers)

    def _note(self, summary: dict):
        self._core.note_turn_event(summary)
        for obs in list(self._observers):
            try:
                obs(summary)
            except Exception as e:
                print(f"[AVM] 事件观察者处理失败: {type(e).__name__}: {e}", file=sys.stderr)

    @staticmethod
    def source_of(conv):
        return {
            "uid": getattr(conv, "uid", None),
            "name": getattr(conv, "name", None),
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
        }

    # ------------------------------------------------------------------
    # 配置快照、持久化和所有者清理
    # ------------------------------------------------------------------
    def serialize_config(self):
        return {
            "version": 1,
            "tree": self.tree.serialize(),
            "ports": self.ports.serialize(),
            "policies": self.policies.serialize(),
        }

    def _clone_tree(self):
        data = self.tree.serialize()
        clone = TreeConfig(self._core)
        clone.load(data)
        return clone

    def load_config(self, data):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("事件配置版本不受支持")
        tree = TreeConfig(self._core)
        ports = PortTable()
        policies = PolicyTable()
        try:
            tree.load(data.get("tree"))
            ports.load(data.get("ports"))
            policies.load(data.get("policies"))
        except Exception as e:
            raise ValueError(f"事件配置不合法：{e}") from e
        ids = {n["listener_id"] for n in tree.nodes}
        for key, entry in ports.bindings.items():
            src = entry.get("source")
            if isinstance(src, int) and src not in ids:
                raise ValueError(f"采用位置 {key} 引用了不存在的节点 {src}")
        self.tree, self.ports, self.policies = tree, ports, policies

    def _config_before(self):
        return (copy.deepcopy(self.tree.nodes), self.tree.next_listener_id,
                copy.deepcopy(self.ports.bindings), copy.deepcopy(self.policies.configs))

    def _restore_config(self, snap):
        nodes, next_id, bindings, configs = copy.deepcopy(snap)
        self.tree.nodes = nodes
        self.tree.next_listener_id = next_id
        self.ports.bindings = bindings
        self.policies.configs = configs

    def _journal_if_changed(self, before_serialized):
        after = self.serialize_config()
        if after != before_serialized and self._core.is_journaling():
            self._core.note_effect("event_config_replace", config=after)

    def cancel_all_for_owner(self, uid):
        if not isinstance(uid, str):
            return
        before = self.serialize_config()
        removed = self.tree.remove_owner(uid)
        if removed:
            self.ports.reset_removed(removed)
        self._journal_if_changed(before)

    # ------------------------------------------------------------------
    # 分支传播
    # ------------------------------------------------------------------
    def _edge_ok(self, tree, parent, child):
        if child.get("enabled", True) is False:
            return False
        stage = tree.stage_of(child.get("parent"))
        if child.get("role") not in schema.stage_roles(stage):
            return False
        if isinstance(parent, str) and parent in schema.root_names():
            allowed_roles = schema.stage_roles(stage)
        else:
            pnode = parent if isinstance(parent, dict) else tree._node(parent)
            if pnode is None:
                return False
            allowed_roles = pnode.get("allow_roles") or []
            owner_uid = child.get("owner_uid")
            if owner_uid is not None:
                owner = self._core.get_conversation_by_uid(owner_uid)
                groups = tuple(getattr(getattr(owner, "caps", None), "groups", ()) or ())
                if not tree._parents_access_ok(pnode["listener_id"], owner_uid, groups):
                    return False
        if child.get("role") not in allowed_roles:
            return False
        return True

    def _event_matches_node(self, parent, child, event):
        tree_owner = child.get("owner_uid")
        if not scope_matches(child.get("scope"), event, tree_owner):
            return False
        if isinstance(parent, dict):
            window = parent.get("child_window")
            if window and not scope_matches(window, event, tree_owner):
                return False
        return True

    def _handler_view(self, role, event, node):
        view = {
            "role": role,
            "op": event["op"],
            "source": copy.deepcopy(event["source"]),
            "target": copy.deepcopy(event["target"]),
            "facts": copy.deepcopy(event["facts"]),
            "flags": copy.deepcopy(event["flags"]),
            "params": copy.deepcopy(node.get("params") or {}),
        }
        if role == "process":
            view["values"] = copy.deepcopy(event["values"])
        return view

    def _walk(self, tree, root, event, trace):
        """从根或节点向下遍历；返回 (按节点 id 的输出表, 结果通知列表)。"""
        outputs = {}
        notifications = []

        def children_of(parent_key):
            if isinstance(parent_key, str) and parent_key in schema.root_names():
                kids = tree.children(parent_key)
            else:
                pnode = parent_key if isinstance(parent_key, dict) else tree._node(parent_key)
                kids = tree.children(pnode["listener_id"]) if pnode else []
            return sorted(kids, key=lambda n: (int(n.get("order", 0)), n["listener_id"]))

        def visit(parent_key, parent_event):
            for child in children_of(parent_key):
                cid = child["listener_id"]
                if not self._edge_ok(tree, parent_key, child):
                    outputs[cid] = None
                    trace.append({"node": f"listener:{cid}", "role": child.get("role"),
                                  "outcome": "skip_access"})
                    continue
                if not self._event_matches_node(parent_key, child, parent_event):
                    outputs[cid] = None
                    trace.append({"node": f"listener:{cid}", "role": child.get("role"),
                                  "outcome": "skip_scope"})
                    continue
                role = child.get("role")
                out_event = copy.deepcopy(parent_event)
                if role == "bus":
                    outputs[cid] = out_event
                    trace.append({"node": f"listener:{cid}", "role": "bus", "outcome": "pass"})
                    visit(child, out_event)
                    continue
                if role == "process":
                    snap = {"handler_code": child.get("handler_code"),
                            "imports": child.get("imports") or []}
                    try:
                        raw = handlers.execute(snap, self._handler_view("process", parent_event, child))
                        patch = handlers.validate_process_output(
                            raw, event["op"], set(schema.mutable_fields(event["op"])))
                    except handlers.HandlerError as e:
                        outputs[cid] = None
                        trace.append({"node": f"listener:{cid}", "role": "process",
                                      "outcome": "error", "reason": str(e)})
                        continue
                    if patch.get("drop") is True:
                        outputs[cid] = None
                        trace.append({"node": f"listener:{cid}", "role": "process", "outcome": "drop"})
                        continue
                    out_event["values"].update(patch.get("values") or {})
                    out_event["flags"].update(patch.get("flags") or {})
                    trace.append({"node": f"listener:{cid}", "role": "process", "outcome": "pass"})
                    outputs[cid] = out_event
                    visit(child, out_event)
                    continue
                if role == "observe":
                    snap = {"handler_code": child.get("handler_code"),
                            "imports": child.get("imports") or []}
                    try:
                        raw = handlers.execute(snap, self._handler_view("observe", parent_event, child))
                        notes = handlers.validate_observe_output(raw)
                    except handlers.HandlerError as e:
                        trace.append({"node": f"listener:{cid}", "role": "observe",
                                      "outcome": "error", "reason": str(e)})
                        notes = []
                    else:
                        trace.append({"node": f"listener:{cid}", "role": "observe",
                                      "outcome": "pass", "notify": len(notes)})
                    notify_uid = child.get("notify_uid")
                    for note in notes:
                        notifications.append({"uid": notify_uid, "content": note})
                    outputs[cid] = out_event
                    visit(child, out_event)
                    continue
                outputs[cid] = None
                trace.append({"node": f"listener:{cid}", "role": role, "outcome": "skip_role"})

        visit(root, event)
        return outputs, notifications

    # ------------------------------------------------------------------
    # 请求准备
    # ------------------------------------------------------------------
    def _make_target(self, target_kind, target, target_uid=None, target_name=None):
        if target_kind == "conversation":
            return {"kind": "conversation", "uid": target_uid, "name": target_name}
        if target_kind == "memory":
            return {"kind": "memory", "ref": target}
        if target_kind == "event_tree":
            return {"kind": "event_tree", "op": "listen_event"}
        return {"kind": target_kind, "ref": target}

    def _target_display(self, target):
        if target.get("kind") == "memory":
            return target.get("ref") or ""
        if target.get("kind") == "conversation":
            return f"uid:{target.get('uid')}" if target.get("name") is None else str(target.get("name"))
        return str(target)

    def request(self, op, conv, *, target="", target_kind="memory", target_uid=None,
                target_name=None, facts=None, values=None, space=None):
        if op not in schema.OPERATIONS:
            raise IllegalOperationError(f"未知事件操作：{op!r}")
        occurrence = self._next_occurrence
        self._next_occurrence += 1
        event_id = f"evt-{occurrence}-request"
        source = self.source_of(conv)
        target_desc = self._make_target(target_kind, target, target_uid, target_name)
        try:
            init_values = schema.default_values(op, values or {})
        except ValueError as e:
            raise IllegalOperationError(str(e))
        facts = copy.deepcopy(facts or {})
        if not isinstance(facts, dict):
            raise IllegalOperationError("facts 必须是对象")
        raw_event = {
            "op": op, "stage": "request", "source": source, "target": target_desc,
            "facts": facts, "values": init_values, "flags": {},
        }
        root = f"{op}.request"
        # 本次请求求值用的是开始时的配置；结果观察也用这份树（见 complete）。
        frozen_tree = self._clone_tree()
        trace = []
        outputs, _ = self._walk(frozen_tree, root, raw_event, trace)
        # 输入采用位置：资料/标志最终取自哪条分支。
        port_uid = target_uid if op == "send_instruction" else None
        source_binding = self.ports.source_for(op, port_uid)
        adopted = {"source": "original", "requested": "original", "fallback": False}
        final_values = copy.deepcopy(init_values)
        final_flags = {}
        if isinstance(source_binding, int):
            requested = f"listener:{source_binding}"
            adopted["requested"] = requested
            allowed_branch = True
            if op == "send_instruction":
                owner = self._core.get_conversation_by_uid(target_uid)
                bound_node = frozen_tree._node(source_binding)
                allowed_branch = (owner is not None and bound_node is not None
                                  and frozen_tree.access_allows(bound_node, owner))
            node_out = outputs.get(source_binding) if allowed_branch else None
            if node_out is None:
                adopted["fallback"] = True
            else:
                final_values = copy.deepcopy(node_out["values"])
                final_flags = copy.deepcopy(node_out["flags"])
                adopted["source"] = requested
        else:
            # 未绑定分支：采用原始事件；process 分支不影响原文/flags。
            final_values = copy.deepcopy(init_values)
            final_flags = {}
        try:
            schema.check_values(op, final_values)
        except ValueError as e:
            blocked = PreparedRequest(
                False, f"Error: {e}", event_id, op, source, target_desc, facts,
                final_values, final_flags, adopted, {}, "error", trace, frozen_tree,
                conv.uid,
            )
            self._trace_request(blocked, "error", str(e))
            return blocked
        final_event = {
            "op": op, "stage": "request", "source": source, "target": target_desc,
            "facts": facts, "values": final_values, "flags": final_flags,
        }
        # 评分处理器：先收集所有配置项的独立裁决记录。
        config = self.policies.config_for(op)
        verdicts = {}
        for assessor in config.get("assessors") or []:
            name = assessor["name"]
            if not scope_matches(assessor.get("scope"), final_event, conv.uid):
                verdicts[name] = {"status": "skipped", "reason": ""}
                continue
            view = {
                "role": "assessor", "op": op,
                "source": copy.deepcopy(source), "target": copy.deepcopy(target_desc),
                "facts": copy.deepcopy(facts), "values": copy.deepcopy(final_values),
                "flags": copy.deepcopy(final_flags), "adopted": copy.deepcopy(adopted),
                "params": copy.deepcopy(assessor.get("params") or {}),
            }
            try:
                out = handlers.execute(assessor, view)
                decision = handlers.validate_decision(out)
                status = decision["decision"]
                reason = decision["reason"]
            except handlers.HandlerError as e:
                status, reason = "error", str(e)
            verdicts[name] = {"status": status, "reason": reason}
        # 唯一最终策略：策略程序自己解释评分表。
        policy = config.get("policy")
        policy_status = "default_allow"
        allowed = True
        error = ""
        if policy is None:
            allowed = True
        else:
            view = {
                "role": "policy", "op": op,
                "source": copy.deepcopy(source), "target": copy.deepcopy(target_desc),
                "facts": copy.deepcopy(facts), "values": copy.deepcopy(final_values),
                "flags": copy.deepcopy(final_flags), "adopted": copy.deepcopy(adopted),
                "params": copy.deepcopy(policy.get("params") or {}),
                "verdicts": copy.deepcopy(verdicts),
            }
            try:
                out = handlers.execute(policy, view)
                decision = handlers.validate_decision(out)
            except handlers.HandlerError as e:
                allowed = False
                policy_status = "error"
                error = f"Error: 最终策略处理器失败：{e}"
            else:
                if decision["decision"] == "reject":
                    allowed = False
                    policy_status = "reject"
                    reason = decision["reason"]
                    error = f"Error: 最终策略拒绝：{reason}" if reason else f"Error: {DEFAULT_REJECT}"
                else:
                    policy_status = "allow"
        prep = PreparedRequest(
            allowed, error, event_id, op, source, target_desc, facts, final_values,
            final_flags, adopted, verdicts, policy_status, trace, frozen_tree, conv.uid,
        )
        self._trace_request(prep, "allow" if allowed else policy_status, error)
        return prep

    def _trace_request(self, prep, action, error):
        summary = {
            "event_id": prep.event_id,
            "event_type": prep.op,
            "phase": "request",
            "action": action,
            "source": copy.deepcopy(prep.source),
            "target": copy.deepcopy(prep.target),
            "facts": copy.deepcopy(prep.facts),
            "values": copy.deepcopy(prep.values),
            "flags": copy.deepcopy(prep.flags),
            "adopted": copy.deepcopy(prep.adopted),
            "verdicts": copy.deepcopy(prep.verdicts),
            "policy": prep.policy,
            "branches": copy.deepcopy(prep.branches),
        }
        if error:
            summary["error"] = error
        self._note(summary)

    # ------------------------------------------------------------------
    # 结果观察与通知
    # ------------------------------------------------------------------
    def complete(self, prep: PreparedRequest, facts=None, *, target=None):
        """原操作提交后发送结果事件并观察；通知入队失败不回滚。"""
        if prep is None:
            return None
        occurrence = prep.event_id.split("-")[1] if "-" in prep.event_id else "0"
        result_event_id = f"evt-{occurrence}-result"
        result_target = copy.deepcopy(target) if target is not None else copy.deepcopy(prep.target)
        result_event = {
            "op": prep.op, "stage": "result", "source": copy.deepcopy(prep.source),
            "target": result_target, "facts": copy.deepcopy(facts or {}),
            "values": {}, "flags": copy.deepcopy(prep.flags),
        }
        trace = []
        try:
            _, notifications = self._walk(prep.result_tree, f"{prep.op}.result", result_event, trace)
        except Exception as e:
            notifications = []
            trace.append({"outcome": "result_walk_error", "reason": f"{type(e).__name__}: {e}"})
        self._deliver_notifications(notifications)
        summary = {
            "event_id": result_event_id,
            "event_type": prep.op,
            "phase": "result",
            "action": "result",
            "source": copy.deepcopy(prep.source),
            "target": copy.deepcopy(result_target),
            "facts": copy.deepcopy(facts or {}),
            "flags": copy.deepcopy(prep.flags),
            "branches": trace,
            "notifications": copy.deepcopy(notifications),
        }
        self._note(summary)
        return summary

    def _deliver_notifications(self, notifications):
        core = self._core
        for item in notifications:
            uid = item.get("uid")
            conv = core.get_conversation_by_uid(uid) if isinstance(uid, str) else None
            if conv is None or core.is_finished(conv.cid):
                print(f"[AVM] 事件通知投递失败：对话 uid={uid!r} 不存在或已关闭", file=sys.stderr)
                continue
            conv.user_batch.add_user_content(item["content"])
            if core.is_waiting_for_return(conv):
                continue
            core.wake(conv.cid)

    # ------------------------------------------------------------------
    # listen_event 管理动作
    # ------------------------------------------------------------------
    def _validate_query_port(self, conv, port):
        if port is None:
            return port
        if port == "inbox":
            if not isinstance(conv.uid, str) or not conv.uid:
                raise IllegalOperationError("当前对话没有可查询的收件位置")
            return f"send_instruction.content@{conv.uid}"
        if not isinstance(port, str) or not valid_port(port):
            raise IllegalOperationError(f"未知输入采用位置：{port!r}")
        return port

    def query(self, conv, ref=None):
        kernel = conv.caps.mode == "kernel"
        data = self.tree.query(conv, ref)
        bindings = copy.deepcopy(self.ports.bindings)
        ports = {}
        if kernel:
            for op in schema.OPERATIONS:
                if op == "send_instruction":
                    keys = [k for k in bindings if k.startswith("send_instruction.content@")]
                elif schema.mutable_fields(op):
                    keys = [f"{op}.{schema.mutable_fields(op)[0]}"]
                else:
                    keys = [f"{op}.request"]
                for k in keys:
                    ports[k] = bindings.get(k, {"source": "original"})
            data["ports"] = ports
            data["policies"] = self.policies.summary()
        else:
            key = f"send_instruction.content@{conv.uid}"
            data["ports"] = {key: bindings.get(key, {"source": "original"})}
        return data

    def listen_event(self, conv, args):
        if not isinstance(args, dict):
            raise IllegalOperationError("listen_event 参数必须是对象")
        action = args.get("action")
        if action == "query":
            try:
                return json.dumps(self.query(conv, args.get("ref")), ensure_ascii=False)
            except IllegalOperationError as e:
                return f"Error: {e}"
        if action not in ("apply", "bind", "policy"):
            raise IllegalOperationError("listen_event action 必须是 query/apply/bind/policy")
        kernel = conv.caps.mode == "kernel"
        facts = {"action": action}
        if action == "apply":
            facts["changes"] = copy.deepcopy(args.get("changes"))
        elif action == "bind":
            facts["port"] = args.get("port")
            facts["source"] = args.get("source")
        else:
            if not kernel:
                raise IllegalOperationError("只有内核态 OS 可以设置事件策略")
            facts["op"] = args.get("op")
            facts["policy"] = copy.deepcopy(args.get("policy"))
            facts["assessors"] = copy.deepcopy(args.get("assessors"))
        prep = self.request(
            "listen_event", conv, target_kind="event_tree",
            facts=facts, values={}, space=conv.space(),
        )
        if not prep.allowed:
            return prep.error
        before_snapshot = self._config_before()
        before_serialized = self.serialize_config()
        try:
            if action == "apply":
                response, changed = self._apply_changes(conv, args.get("changes"), prep.result_tree)
            elif action == "bind":
                source = args.get("source")
                if source is None:
                    raise IllegalOperationError("bind 需要 source（original 或节点引用）")
                key = self.ports.bind(conv, args.get("port"), source, self.tree,
                                      space=conv.space(), kernel=kernel)
                changed = True
                response = f"采用位置 {key} 已绑定到 {source}"
            else:
                target_op = args.get("op")
                data = self.policies.replace(
                    self._core, target_op, args.get("policy"), args.get("assessors", []),
                    conv, space=conv.space(),
                )
                changed = True
                response = f"操作 {target_op} 的评分与最终策略已更新"
        except IllegalOperationError as e:
            self._restore_config(before_snapshot)
            return f"Error: {e}"
        except Exception as e:
            self._restore_config(before_snapshot)
            raise
        self._journal_if_changed(before_serialized)
        self.complete(prep, facts={"action": action, "changed": changed})
        return response

    def _apply_changes(self, conv, changes, current_tree):
        if not isinstance(changes, list):
            raise IllegalOperationError("apply 需要 changes 数组")
        before = self.serialize_config()
        # 在当前树上逐项修改；调用方在异常时恢复整份配置。
        for change in changes:
            if not isinstance(change, dict):
                raise IllegalOperationError("change 必须是对象")
            kind = change.get("op")
            if kind == "add":
                spec = change.get("node") if isinstance(change.get("node"), dict) else {
                    k: v for k, v in change.items() if k != "op"
                }
                self.tree.add(conv, spec, space=conv.space())
            elif kind == "update":
                ref = change.get("ref")
                fields = change.get("fields")
                if fields is None:
                    fields = {k: v for k, v in change.items() if k not in ("op", "ref")}
                self.tree.update(conv, ref, fields)
            elif kind == "remove":
                removed = self.tree.remove(conv, change.get("ref"))
                self.ports.reset_removed(removed)
            else:
                raise IllegalOperationError(f"未知 apply 操作：{kind!r}")
        after = self.serialize_config()
        return ("事件树已更新", after != before)
