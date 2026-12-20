"""统一处理器调用管线：契约视图 -> 沙箱执行 -> 契约解析/回退 -> 行为日志。"""

from . import handlers
from .contracts import (
    ContractError, HandlerRun, ROLE_FINAL, ROLE_OBSERVE, ROLE_PROCESS,
    contract_for, FinalDecision, FINAL_SOURCE_ORIGINAL,
)
from .logs import BehaviorLogs


class ProcessorRunner:
    def __init__(self, logs: BehaviorLogs = None):
        self.logs = logs or BehaviorLogs()

    def _record(self, processor_ref: str, event: dict, event_id: str, role: str, run: HandlerRun):
        contract = contract_for(role)
        entry = {"processor": processor_ref, "event_id": event_id, "op": event["op"],
                 "stage": event.get("stage"), "role": role}
        entry.update(contract.summarize(run))
        self.logs.record(processor_ref, entry)

    def run_process(self, snapshot: dict, event: dict, params, *, processor_ref: str,
                    event_id: str, mutable) -> HandlerRun:
        contract = contract_for(ROLE_PROCESS)
        try:
            view = contract.build_view(event, params)
            raw = handlers.execute(snapshot, view)
            outcome = contract.parse(raw, context={"mutable": set(mutable or ())})
            run = HandlerRun(outcome=outcome, status="pass")
        except (handlers.HandlerError, ContractError) as e:
            run = HandlerRun(outcome=None, status="error", error=f"{type(e).__name__}: {e}")
        if getattr(run.outcome, "drop", False):
            run.status = "drop"
        self._record(processor_ref, event, event_id, ROLE_PROCESS, run)
        return run

    def run_observe(self, snapshot: dict, event: dict, params, *, processor_ref: str,
                    event_id: str) -> HandlerRun:
        contract = contract_for(ROLE_OBSERVE)
        try:
            view = contract.build_view(event, params)
            raw = handlers.execute(snapshot, view)
            outcome = contract.parse(raw, context={})
            run = HandlerRun(outcome=outcome, status="pass")
        except (handlers.HandlerError, ContractError) as e:
            run = HandlerRun(outcome=None, status="error", error=f"{type(e).__name__}: {e}")
        self._record(processor_ref, event, event_id, ROLE_OBSERVE, run)
        return run

    def run_final(self, snapshot: dict, event: dict, params, *, processor_ref: str,
                  event_id: str, original: dict, branches: dict) -> HandlerRun:
        contract = contract_for(ROLE_FINAL)
        try:
            view = contract.build_view(event, params, original=original, branches=branches)
            raw = handlers.execute(snapshot, view)
            outcome = contract.parse(raw, context={"sources": set(branches)})
            status = outcome.decision
            run = HandlerRun(outcome=outcome, status=status)
        except (handlers.HandlerError, ContractError) as e:
            outcome = contract.fallback(f"{type(e).__name__}: {e}")
            run = HandlerRun(outcome=outcome, status="fallback", error=outcome.error)
        self._record(processor_ref, event, event_id, ROLE_FINAL, run)
        return run
