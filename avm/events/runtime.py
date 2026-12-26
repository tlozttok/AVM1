"""事件内核运行时：不可变分支传播、唯一最终处理器、结果观察、行为日志和 listen_event 管理。"""

import copy
import json
import sys
from dataclasses import dataclass, field

from ..exceptions import IllegalOperationError
from . import contracts, handlers, payload, schema
from .finalizers import FinalizerTable, slot_key
from .logs import BehaviorLogs, MAX_QUERY
from .runner import ProcessorRunner
from .tree import TreeConfig, scope_matches


DEFAULT_REJECT = "最终处理器拒绝"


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
    final: dict
    branches: list
    result_tree: object
    result_finalizers: object
    finalizer_target_uid: object
    actor_uid: str
    space: object = None


class EventSystem:
    def __init__(self, core):
        self._core = core
        self.tree = TreeConfig(core)
        self.finalizers = FinalizerTable()
        self.logs = BehaviorLogs()
        self.runner = ProcessorRunner(self.logs)
        self._observers = []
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
            "path": getattr(conv, "path", ""),
            "mode": conv.caps.mode,
            "groups": list(conv.caps.groups),
        }

    # ------------------------------------------------------------------
    # 配置快照、持久化和所有者清理
    # ------------------------------------------------------------------
    def serialize_config(self):
        return {
            "version": 2,
            "tree": self.tree.serialize(),
            "finalizers": self.finalizers.serialize(),
        }

    def _clone_tree(self, source=None):
        data = (source or self.tree).serialize()
        clone = TreeConfig(self._core)
        clone.load(data)
        return clone

    def _clone_finalizers(self, source=None):
        return (source or self.finalizers).clone()

    def load_config(self, data):
        if not isinstance(data, dict) or data.get("version") != 2:
            raise ValueError("事件配置版本不受支持")
        tree = TreeConfig(self._core)
        finalizers = FinalizerTable()
        try:
            tree.load(data.get("tree"))
            finalizers.load(data.get("finalizers"))
        except Exception as e:
            raise ValueError(f"事件配置不合法：{e}") from e
        self.tree, self.finalizers = tree, finalizers
        self.logs.clear_many(self.logs.refs())

    def _config_before(self):
        return {
            "nodes": copy.deepcopy(self.tree.nodes),
            "next_listener_id": self.tree.next_listener_id,
            "slots": copy.deepcopy(self.finalizers.slots),
            "next_slot_id": self.finalizers.next_slot_id,
        }

    def _restore_config(self, snap):
        self.tree.nodes = copy.deepcopy(snap["nodes"])
        self.tree.next_listener_id = snap["next_listener_id"]
        self.finalizers.slots = copy.deepcopy(snap["slots"])
        self.finalizers.next_slot_id = snap["next_slot_id"]

    def _journal_if_changed(self, before_serialized):
        after = self.serialize_config()
        if after != before_serialized and self._core.is_journaling():
            self._core.note_effect("event_config_replace", config=after)

    def cancel_all_for_owner(self, uid):
        if not isinstance(uid, str):
            return
        before = self.serialize_config()
        removed = self.tree.remove_owner(uid)
        self.logs.clear_many(f"listener:{n}" for n in removed)
        old_slots = [entry for key, entry in self.finalizers.items() if key[2] == uid]
        self.finalizers.remove_target(uid)
        self.logs.clear_many(f"final:{entry['slot_id']}" for entry in old_slots)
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

    def _event_matches_node(self, parent, child, event, tree):
        tree_owner = child.get("owner_uid")
        if not tree._event_matches_default_scope(parent, child, event):
            return False
        if not scope_matches(child.get("scope"), event, tree_owner):
            return False
        if isinstance(parent, dict):
            window = parent.get("child_window")
            if window and not scope_matches(window, event, tree_owner):
                return False
        return True

    def _walk(self, tree, root, event, trace, event_id):
        """从根或节点向下遍历，返回 (输出表, 通知列表, 分支候选表)。"""
        outputs, notifications, candidates, delivery_groups = {}, [], {}, {}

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
                ref = f"listener:{cid}"
                if not self._edge_ok(tree, parent_key, child):
                    outputs[cid] = None
                    trace.append({"node": ref, "role": child.get("role"), "outcome": "skip_access"})
                    continue
                if not self._event_matches_node(parent_key, child, parent_event, tree):
                    outputs[cid] = None
                    trace.append({"node": ref, "role": child.get("role"), "outcome": "skip_scope"})
                    continue
                role = child.get("role")
                out_event = copy.deepcopy(parent_event)
                if role == "bus":
                    outputs[cid] = out_event
                    trace.append({"node": ref, "role": "bus", "outcome": "pass"})
                    visit(child, out_event)
                    continue
                if role == "process":
                    snap = {"handler_ref": child.get("handler_ref"),
                            "handler_code": child.get("handler_code"),
                            "imports": child.get("imports") or []}
                    run = self.runner.run_process(
                        snap, parent_event, child.get("params"),
                        processor_ref=ref, event_id=event_id,
                        mutable=schema.mutable_fields(event["op"]),
                    )
                    patch = run.outcome
                    if patch is None:
                        outputs[cid] = None
                        trace.append({"node": ref, "role": "process",
                                      "outcome": "error", "reason": run.error})
                        continue
                    if patch.drop:
                        outputs[cid] = None
                        trace.append({"node": ref, "role": "process", "outcome": "drop"})
                        continue
                    out_event["values"].update(patch.values)
                    out_event["flags"].update(patch.flags)
                    outputs[cid] = out_event
                    candidates[ref] = {
                        "values": copy.deepcopy(out_event["values"]),
                        "flags": copy.deepcopy(out_event["flags"]),
                    }
                    trace.append({"node": ref, "role": "process", "outcome": "pass"})
                    visit(child, out_event)
                    continue
                if role == "observe":
                    snap = {"handler_ref": child.get("handler_ref"),
                            "handler_code": child.get("handler_code"),
                            "imports": child.get("imports") or []}
                    run = self.runner.run_observe(
                        snap, parent_event, child.get("params"),
                        processor_ref=ref, event_id=event_id,
                    )
                    if run.outcome is None:
                        notes = []
                        trace.append({"node": ref, "role": "observe",
                                      "outcome": "error", "reason": run.error})
                    else:
                        notes = list(run.outcome.notifications)
                        trace.append({"node": ref, "role": "observe",
                                      "outcome": "pass", "notify": len(notes)})
                    notify_uid = child.get("notify_uid")
                    for note in notes:
                        notifications.append({"uid": notify_uid, "content": note})
                    candidates[ref] = {"notifications": list(notes)}
                    delivery_groups[ref] = [
                        {"uid": notify_uid, "content": note} for note in notes
                    ]
                    outputs[cid] = out_event
                    visit(child, out_event)
                    continue
                outputs[cid] = None
                trace.append({"node": ref, "role": role, "outcome": "skip_role"})

        visit(root, event)
        return outputs, notifications, candidates, delivery_groups

    # ------------------------------------------------------------------
    # 请求准备
    # ------------------------------------------------------------------
    def _make_target(self, target_kind, target, target_uid=None, target_name=None):
        if target_kind == "conversation":
            return {"kind": "conversation", "uid": target_uid,
                    "path": target_name, "name": target_name}
        if target_kind == "memory":
            return {"kind": "memory", "ref": target}
        if target_kind == "event_tree":
            return {"kind": "event_tree", "op": "listen_event"}
        return {"kind": target_kind, "ref": target}

    def _target_display(self, target):
        if target.get("kind") == "memory":
            return target.get("ref") or ""
        if target.get("kind") == "conversation":
            return target.get("name") or ""
        return str(target)

    def _finalizer_target(self, op, target_uid):
        return target_uid if op == "send_instruction" else None

    def _finish_request(self, frozen_finalizers, event_id, event, original, branches, trace,
                        initial_values, target_uid):
        entry = frozen_finalizers.find("request", event["op"], target_uid)
        final_info = {"decision": "allow", "source": "original", "fallback": False}
        if entry is None:
            return final_info, initial_values, {}, trace
        snap = {"handler_ref": entry.get("handler_ref"),
                "handler_code": entry.get("handler_code"),
                "imports": entry.get("imports") or []}
        run = self.runner.run_final(
            snap, event, entry.get("params"), processor_ref=f"final:{entry['slot_id']}",
            event_id=event_id, original={"values": copy.deepcopy(original),
                                         "flags": {}},
            branches=branches,
        )
        decision = run.outcome
        final_info = {
            "decision": decision.decision,
            "source": decision.source,
            "fallback": decision.fallback,
        }
        if decision.reason:
            final_info["reason"] = decision.reason
        if decision.fallback:
            final_info["error"] = decision.error
        if decision.decision == "reject":
            return final_info, initial_values, {}, trace
        if decision.source == "original":
            return final_info, initial_values, {}, trace
        cand = branches.get(decision.source)
        if not isinstance(cand, dict) or not isinstance(cand.get("values"), dict):
            final_info.update({"decision": "allow", "source": "original", "fallback": True,
                               "error": "最终处理器的来源分支不可用"})
            return final_info, initial_values, {}, trace
        return (final_info, copy.deepcopy(cand["values"]),
                copy.deepcopy(cand.get("flags") or {}), trace)

    def request(self, op, conv, *, target="", target_kind="memory", target_uid=None,
                target_name=None, facts=None, values=None, space=None):
        if op not in schema.OPERATIONS:
            raise IllegalOperationError(f"未知事件操作：{op!r}")
        occurrence = self._next_occurrence
        self._next_occurrence += 1
        event_id = f"evt-{occurrence}-request"
        source = self.source_of(conv)
        target_desc = self._make_target(target_kind, target, target_uid, target_name)
        space = space if space is not None else conv.space()
        try:
            init_values = schema.default_values(op, values or {})
        except ValueError as e:
            raise IllegalOperationError(str(e))
        facts = copy.deepcopy(facts or {})
        if not isinstance(facts, dict):
            raise IllegalOperationError("facts 必须是对象")
        target_desc, facts = payload.enrich_request(
            self._core, op, conv, target_desc, facts, space
        )
        raw_event = {
            "op": op, "stage": "request", "source": source, "target": target_desc,
            "facts": facts, "values": init_values, "flags": {},
        }
        frozen_tree = self._clone_tree()
        frozen_finalizers = self._clone_finalizers()
        trace = []
        _, _, candidates, _ = self._walk(frozen_tree, f"{op}.request", raw_event, trace, event_id)
        finalizer_target = self._finalizer_target(op, target_uid)
        final_info, values_out, flags_out, _ = self._finish_request(
            frozen_finalizers, event_id, raw_event, init_values, candidates, trace,
            init_values, finalizer_target,
        )
        allowed = final_info["decision"] != "reject"
        error = ""
        try:
            schema.check_values(op, values_out)
        except ValueError as e:
            allowed = False
            error = f"Error: {e}"
            final_info = dict(final_info, decision="error")
        if not allowed and not error:
            reason = final_info.get("reason", "")
            error = f"Error: {DEFAULT_REJECT}：{reason}" if reason else f"Error: {DEFAULT_REJECT}"
        prep = PreparedRequest(
            allowed=allowed, error=error, event_id=event_id, op=op, source=source,
            target=target_desc, facts=facts, values=values_out, flags=flags_out,
            final=final_info, branches=trace, result_tree=frozen_tree,
            result_finalizers=frozen_finalizers, finalizer_target_uid=finalizer_target,
            actor_uid=conv.uid, space=space,
        )
        self._trace_request(prep, "allow" if allowed else ("reject" if final_info.get("decision") == "reject" else "error"), error)
        return prep

    def _trace_request(self, prep, action, error):
        summary = {
            "event_id": prep.event_id,
            "event_type": prep.op,
            "phase": "request",
            "action": action,
            "source": contracts.public_source(prep.source),
            "target": contracts.public_target(prep.target),
            "facts": copy.deepcopy(prep.facts),
            "values": copy.deepcopy(prep.values),
            "flags": copy.deepcopy(prep.flags),
            "final": copy.deepcopy(prep.final),
            "branches": copy.deepcopy(prep.branches),
        }
        if error:
            summary["error"] = error
        self._note(summary)

    # ------------------------------------------------------------------
    # 结果观察与通知
    # ------------------------------------------------------------------
    def complete(self, prep: PreparedRequest, facts=None, *, target=None):
        """原操作提交后发送结果事件并观察；处理器与通知失败不回滚。"""
        if prep is None:
            return None
        occurrence = prep.event_id.split("-")[1] if "-" in prep.event_id else "0"
        result_event_id = f"evt-{occurrence}-result"
        result_target, result_facts = payload.enrich_result(
            self._core, prep, target, facts
        )
        result_event = {
            "op": prep.op, "stage": "result", "source": copy.deepcopy(prep.source),
            "target": result_target, "facts": copy.deepcopy(result_facts),
            "values": {}, "flags": copy.deepcopy(prep.flags),
        }
        trace = []
        notifications = []
        final_info = {"decision": "allow", "source": "original", "fallback": False}
        try:
            _, notifications, candidates, delivery_groups = self._walk(
                prep.result_tree, f"{prep.op}.result", result_event, trace, result_event_id)
            entry = prep.result_finalizers.find(
                "result", prep.op, prep.finalizer_target_uid)
            if entry is not None:
                snap = {"handler_ref": entry.get("handler_ref"),
                        "handler_code": entry.get("handler_code"),
                        "imports": entry.get("imports") or []}
                run = self.runner.run_final(
                    snap, result_event, entry.get("params"),
                    processor_ref=f"final:{entry['slot_id']}",
                    event_id=result_event_id,
                    original={"notifications": [item["content"] for item in notifications]},
                    branches=candidates,
                )
                decision = run.outcome
                final_info = {
                    "decision": decision.decision,
                    "source": decision.source,
                    "fallback": decision.fallback,
                }
                if decision.reason:
                    final_info["reason"] = decision.reason
                if decision.fallback:
                    final_info["error"] = decision.error
                if decision.decision == "reject":
                    notifications = []
                elif decision.source != "original":
                    if decision.source in delivery_groups:
                        notifications = list(delivery_groups[decision.source])
                    else:
                        final_info.update({"decision": "allow", "source": "original",
                                           "fallback": True, "error": "结果最终处理器的来源分支不可用"})
        except Exception as e:
            notifications = []
            trace.append({"outcome": "result_walk_error", "reason": f"{type(e).__name__}: {e}"})
        self._deliver_notifications(notifications)
        summary = {
            "event_id": result_event_id,
            "event_type": prep.op,
            "phase": "result",
            "action": "result",
            "source": contracts.public_source(prep.source),
            "target": contracts.public_target(result_target),
            "facts": copy.deepcopy(result_facts),
            "flags": copy.deepcopy(prep.flags),
            "final": copy.deepcopy(final_info),
            "branches": copy.deepcopy(trace),
            "notifications": [copy.deepcopy(item["content"]) for item in notifications],
        }
        self._note(summary)
        return summary

    def _deliver_notifications(self, notifications):
        core = self._core
        for item in notifications:
            uid = item.get("uid")
            conv = core.get_conversation_by_uid(uid) if isinstance(uid, str) else None
            if conv is None or core.is_finished(conv.uid):
                print(f"[AVM] 事件通知投递失败：对话不存在或已关闭", file=sys.stderr)
                continue
            conv.user_batch.add_user_content(item["content"])
            if core.is_waiting_for_return(conv):
                continue
            core.wake(conv.uid)

    # ------------------------------------------------------------------
    # listen_event 管理动作与查询
    # ------------------------------------------------------------------
    def _permitted_finalizer(self, conv, key):
        if conv.caps.mode == "kernel":
            return True
        stage, op, target_uid = key
        allowed_scopes = getattr(conv.caps, "event_scopes", ()) or ()
        return (stage == "request" and op == "send_instruction"
                and target_uid == conv.uid and "inbound_send" in allowed_scopes)

    def _finalizer_summary(self, conv, key, entry):
        stage, op, target_uid = key
        out = {
            "ref": f"final:{entry['slot_id']}",
            "phase": stage,
            "op": op,
            "handler_ref": entry.get("handler_ref"),
            "params": copy.deepcopy(entry.get("params") or {}),
            "imports": list(entry.get("imports") or []),
        }
        if op == "send_instruction":
            target = self._core.get_conversation_by_uid(target_uid)
            out["target"] = None if target is None else self._conversation_path(target)
        return out

    def _conversation_path(self, conv):
        home = tuple(conv.home_space or ())
        return ".".join(home + (conv.member_name,)) if getattr(conv, "member_name", None) else ""

    def _check_log_count(self, log):
        if log is None:
            return 0
        if isinstance(log, bool) or not isinstance(log, int) or log < 0 or log > MAX_QUERY:
            raise IllegalOperationError(f"log 必须是 0..{MAX_QUERY} 的整数")
        return log

    def _log_permitted_node(self, conv, node):
        return conv.caps.mode == "kernel" or node.get("owner_uid") == conv.uid

    def query(self, conv, ref=None, log=0):
        log = self._check_log_count(log)
        if ref is None:
            return {
                "roots": self.tree.visible_roots(conv),
                "finalizers": [
                    self._finalizer_summary(conv, key, entry)
                    for key, entry in self.finalizers.items()
                    if self._permitted_finalizer(conv, key)
                ],
            }
        if isinstance(ref, str) and ref.startswith("final:"):
            key, entry = self.finalizers.by_ref(ref)
            if entry is None:
                raise IllegalOperationError(f"未知最终处理器引用：{ref!r}")
            if not self._permitted_finalizer(conv, key):
                raise IllegalOperationError("不能查询该最终处理器")
            data = {"finalizer": self._finalizer_summary(conv, key, entry)}
            if log:
                data["log"] = self.logs.query(ref, log)
            return data
        data = self.tree.query(conv, ref)
        if log:
            node = data.get("node") or (data if "ref" in data else None)
            if node is None:
                raise IllegalOperationError("日志查询需要一个处理器节点引用")
            kind, obj = self.tree.resolve(ref, conv)
            if kind != "node":
                raise IllegalOperationError("日志查询需要一个处理器节点引用")
            if not self._log_permitted_node(conv, obj):
                raise IllegalOperationError("无权读取该处理器日志")
            if obj.get("role") not in ("process", "observe"):
                raise IllegalOperationError("该节点没有可查询日志的处理器")
            data["log"] = self.logs.query(node.get("ref"), log)
        return data

    def _snapshot_handler(self, conv, handler_ref):
        return handlers.snapshot(self._core, handler_ref, space=conv.space(), conv=conv)

    def _resolve_final_target(self, conv, target):
        """把最终处理器目标解析成对话。target 为空表示调用者自己的收件槽位。"""
        if target is None or target == "":
            return conv
        if not isinstance(target, str):
            raise IllegalOperationError("target 必须是空间路径字符串")
        target_conv = self._core.get_conversation_by_path(target)
        if target_conv is None:
            raise IllegalOperationError(f"目标对话不存在：{target}")
        return target_conv

    def listen_event(self, conv, args):
        if not isinstance(args, dict):
            raise IllegalOperationError("listen_event 参数必须是对象")
        action = args.get("action")
        if action == "query":
            try:
                return json.dumps(self.query(conv, args.get("ref"), args.get("log", 0)),
                                  ensure_ascii=False)
            except IllegalOperationError as e:
                return f"Error: {e}"
        if action not in ("apply", "final"):
            raise IllegalOperationError("listen_event action 必须是 query/apply/final")
        kernel = conv.caps.mode == "kernel"
        facts = {"action": action}
        if action == "apply":
            facts["changes"] = copy.deepcopy(args.get("changes"))
        else:
            facts["op"] = args.get("op")
            facts["phase"] = args.get("phase", "request")
            facts["target"] = args.get("target")
            facts["handler_ref"] = args.get("handler_ref")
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
            else:
                response, changed = self._apply_final(conv, args, kernel)
        except IllegalOperationError as e:
            self._restore_config(before_snapshot)
            return f"Error: {e}"
        except Exception:
            self._restore_config(before_snapshot)
            raise
        self._journal_if_changed(before_serialized)
        self.complete(prep, facts={"action": action, "changed": changed})
        return response

    def _apply_final(self, conv, args, kernel):
        op = args.get("op")
        if op not in schema.OPERATIONS:
            raise IllegalOperationError(f"未知操作：{op!r}")
        phase = args.get("phase", "request")
        if phase not in schema.STAGES:
            raise IllegalOperationError(f"phase 必须是 request/result，得到 {phase!r}")
        target_arg = args.get("target")
        target_uid = None
        target_conv = None
        if op == "send_instruction":
            target_conv = self._resolve_final_target(conv, target_arg)
            target_uid = target_conv.uid
            if not kernel and (phase != "request" or target_conv.uid != conv.uid):
                raise IllegalOperationError("普通对话只能修改自己的 send_instruction.request 最终处理器")
            if (not kernel and "inbound_send" not in getattr(conv.caps, "event_scopes", ())):
                raise IllegalOperationError("当前 caps 不允许管理这个事件入口")
        else:
            if target_arg not in (None, ""):
                raise IllegalOperationError("只有 send_instruction 的最终处理器按收件人配置")
            if not kernel:
                raise IllegalOperationError("只有内核态 OS 可以配置该事件的最终处理器")
        key = slot_key(phase, op, target_uid)
        handler_present = "handler_ref" in args
        handler_ref = args.get("handler_ref")
        old = self.finalizers.slots.get(key)
        if handler_present and handler_ref is None:
            if old is not None:
                self.finalizers.clear_slot(key)
                self.logs.clear(f"final:{old['slot_id']}")
                return "最终处理器已清除", True
            return "最终处理器原本为 original", False
        if not handler_present:
            if old is None:
                raise IllegalOperationError("设置最终处理器需要 handler_ref")
            params = args.get("params", old.get("params") or {})
            if params is None:
                params = old.get("params") or {}
            if not isinstance(params, dict):
                raise IllegalOperationError("params 必须是对象")
            snap = {
                "handler_ref": old.get("handler_ref"),
                "handler_code": old.get("handler_code"),
                "imports": list(old.get("imports") or []),
            }
            self.finalizers.set_slot(key, snap, params)
            return "最终处理器已更新", True
        if not isinstance(handler_ref, str) or not handler_ref:
            raise IllegalOperationError("handler_ref 必须是非空字符串或 null")
        params = args.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            raise IllegalOperationError("params 必须是对象")
        snap = self._snapshot_handler(conv, handler_ref)
        snap["params"] = copy.deepcopy(params)
        if old is not None:
            self.logs.clear(f"final:{old['slot_id']}")
        self.finalizers.set_slot(key, snap, params)
        return "最终处理器已更新", True

    def _apply_changes(self, conv, changes, current_tree):
        if not isinstance(changes, list):
            raise IllegalOperationError("apply 需要 changes 数组")
        before = self.serialize_config()
        removed_ids = []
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
                removed_ids.extend(self.tree.remove(conv, change.get("ref")))
            else:
                raise IllegalOperationError(f"未知 apply 操作：{kind!r}")
        if removed_ids:
            self.logs.clear_many(f"listener:{n}" for n in removed_ids)
        after = self.serialize_config()
        return ("事件树已更新", after != before)
