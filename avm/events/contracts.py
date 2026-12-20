"""事件处理器契约：视图、返回形状、回退和日志摘要。

运行时只消费这里产生的规范化结果。改变字段名、默认值、校验规则或回退时，
修改本模块及对应契约测试；事件树遍历、配置序列化和指令代码不读取处理器的
原始返回对象。
"""

import copy
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

EVENT_TYPES = [
    "memory_read",
    "memory_write",
    "memory_make",
    "memory_delete",
    "edit_metadata",
    "send_instruction",
    "create_cmd",
    "create_sub",
    "close_conversation",
    "listen_event",
]

STAGES = ("request", "result")
ROLE_PROCESS = "process"
ROLE_OBSERVE = "observe"
ROLE_FINAL = "final"
REQUEST_ROLES = ("bus", ROLE_PROCESS)
RESULT_ROLES = ("bus", ROLE_OBSERVE)
ROLE_CONTRACTS = {}

LOG_TEXT_LIMIT = 300
FINAL_SOURCE_ORIGINAL = "original"


class ContractError(ValueError):
    """处理器返回不符合当前契约。由调用方按角色的回退处理。"""


@dataclass
class BranchOutcome:
    values: Dict[str, str] = field(default_factory=dict)
    flags: Dict[str, object] = field(default_factory=dict)
    drop: bool = False


@dataclass
class ObserveOutcome:
    notifications: List[str] = field(default_factory=list)


@dataclass
class FinalDecision:
    decision: str = "allow"
    source: str = FINAL_SOURCE_ORIGINAL
    reason: str = ""
    fallback: bool = False
    error: str = ""


@dataclass
class HandlerRun:
    outcome: object = None
    status: str = ""
    error: str = ""


def public_source(source) -> dict:
    out = copy.deepcopy(source or {})
    out.pop("uid", None)
    return out


def public_target(target) -> dict:
    out = copy.deepcopy(target or {})
    out.pop("uid", None)
    return out


def _copy_common(event: dict, param: object, role: str) -> dict:
    return {
        "role": role,
        "op": event["op"],
        "stage": event.get("stage"),
        "source": public_source(event.get("source")),
        "target": public_target(event.get("target")),
        "facts": copy.deepcopy(event.get("facts") or {}),
        "flags": copy.deepcopy(event.get("flags") or {}),
        "params": copy.deepcopy(param or {}),
    }


class ProcessorContract:
    role = ""

    def build_view(self, event: dict, params: object) -> dict:
        raise NotImplementedError

    def parse(self, raw: object, *, context: dict) -> object:
        raise NotImplementedError

    def summarize(self, result: HandlerRun) -> dict:
        entry = {"outcome": result.status}
        if result.error:
            entry["error"] = result.error[:LOG_TEXT_LIMIT]
            entry["fallback"] = True
        return entry


class ProcessContract(ProcessorContract):
    role = ROLE_PROCESS

    def build_view(self, event: dict, params: object) -> dict:
        view = _copy_common(event, params, self.role)
        view["values"] = copy.deepcopy(event.get("values") or {})
        return view

    def parse(self, raw: object, *, context: dict) -> BranchOutcome:
        if not isinstance(raw, dict):
            raise ContractError(f"process 返回值必须是对象，得到 {type(raw).__name__}")
        unknown = set(raw) - {"values", "flags", "drop"}
        if unknown:
            raise ContractError(f"process 返回包含未知键：{sorted(unknown)}")
        if "drop" in raw:
            if raw["drop"] is not True or set(raw) != {"drop"}:
                raise ContractError("process 的 drop 必须单独为 true")
            return BranchOutcome(drop=True)
        vals = raw.get("values", {})
        flags = raw.get("flags", {})
        if not isinstance(vals, dict) or not isinstance(flags, dict):
            raise ContractError("process 的 values/flags 必须是对象")
        mutable = set(context.get("mutable") or ())
        if set(vals) - mutable:
            raise ContractError(f"process 修改了不可写字段：{sorted(set(vals) - mutable)}")
        for key, value in vals.items():
            if not isinstance(value, str):
                raise ContractError(f"values.{key} 必须是字符串")
        for key, value in flags.items():
            if not isinstance(key, str) or not key:
                raise ContractError("flag 名必须是非空字符串")
            try:
                json.dumps(value, ensure_ascii=False)
            except Exception as e:
                raise ContractError(f"flag {key} 不能序列化：{e}")
        return BranchOutcome(values=dict(vals), flags=dict(flags))

    def summarize(self, result: HandlerRun) -> dict:
        entry = {"outcome": "drop" if getattr(result.outcome, "drop", False) else "pass"}
        if result.error:
            entry["outcome"] = "error"
            entry["error"] = result.error[:LOG_TEXT_LIMIT]
            entry["fallback"] = True
        return entry


class ObserveContract(ProcessorContract):
    role = ROLE_OBSERVE

    def build_view(self, event: dict, params: object) -> dict:
        return _copy_common(event, params, self.role)

    def parse(self, raw: object, *, context: dict) -> ObserveOutcome:
        if not isinstance(raw, dict):
            raise ContractError(f"observe 返回值必须是对象，得到 {type(raw).__name__}")
        unknown = set(raw) - {"notify"}
        if unknown:
            raise ContractError(f"observe 返回包含未知键：{sorted(unknown)}")
        notes = raw.get("notify", [])
        if not isinstance(notes, list) or any(not isinstance(x, str) or not x for x in notes):
            raise ContractError("observe 的 notify 必须是非空字符串列表")
        return ObserveOutcome(notifications=list(notes))

    def summarize(self, result: HandlerRun) -> dict:
        entry = {"outcome": "error" if result.error else "pass"}
        if result.error:
            entry["error"] = result.error[:LOG_TEXT_LIMIT]
            entry["fallback"] = True
        return entry


class FinalContract(ProcessorContract):
    role = ROLE_FINAL

    def build_view(self, event: dict, params: object, *, original: dict,
                   branches: Dict[str, dict]) -> dict:
        view = {
            "role": self.role,
            "op": event["op"],
            "stage": event.get("stage"),
            "source": public_source(event.get("source")),
            "target": public_target(event.get("target")),
            "facts": copy.deepcopy(event.get("facts") or {}),
            "original": copy.deepcopy(original),
            "branches": copy.deepcopy(branches),
            "params": copy.deepcopy(params or {}),
        }
        return view

    def parse(self, raw: object, *, context: dict) -> FinalDecision:
        if not isinstance(raw, dict):
            raise ContractError(f"final 返回值必须是对象，得到 {type(raw).__name__}")
        unknown = set(raw) - {"decision", "source", "reason"}
        if unknown:
            raise ContractError(f"final 返回包含未知键：{sorted(unknown)}")
        decision = raw.get("decision", "allow")
        if decision not in ("allow", "reject"):
            raise ContractError(f"final.decision 必须是 allow/reject，得到 {decision!r}")
        source = raw.get("source", FINAL_SOURCE_ORIGINAL)
        if not isinstance(source, str) or not source:
            raise ContractError("final.source 必须是非空字符串")
        if source != FINAL_SOURCE_ORIGINAL and source not in (context.get("sources") or ()):
            raise ContractError(f"final.source 不是本次事件的分支：{source!r}")
        reason = raw.get("reason", "")
        if not isinstance(reason, str):
            raise ContractError("final.reason 必须是字符串")
        return FinalDecision(decision=decision, source=source, reason=reason)

    def fallback(self, error: str) -> FinalDecision:
        return FinalDecision(decision="allow", source=FINAL_SOURCE_ORIGINAL,
                             fallback=True, error=error[:LOG_TEXT_LIMIT])

    def summarize(self, result: HandlerRun) -> dict:
        decision = result.outcome if isinstance(result.outcome, FinalDecision) else None
        entry = {"outcome": result.status}
        if decision is not None:
            if decision.reason:
                entry["reason"] = decision.reason[:LOG_TEXT_LIMIT]
            if decision.decision == "allow":
                entry["source"] = decision.source
            if decision.fallback:
                entry["fallback"] = True
        if result.error:
            entry["error"] = result.error[:LOG_TEXT_LIMIT]
        return entry


ROLE_CONTRACTS[ROLE_PROCESS] = ProcessContract()
ROLE_CONTRACTS[ROLE_OBSERVE] = ObserveContract()
ROLE_CONTRACTS[ROLE_FINAL] = FinalContract()


def contract_for(role: str) -> ProcessorContract:
    try:
        return ROLE_CONTRACTS[role]
    except KeyError:
        raise ContractError(f"未知处理器角色：{role!r}")
