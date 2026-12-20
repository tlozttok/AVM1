"""调度状态与预算：活跃位置、就绪/休眠队列和指令预算的单一写入者。

调度器只持有调度决定需要的事实：当前活跃 uid、就绪队列、休眠队列、激活预算
与关机共享预算。对话历史、等待配对、调用链和终结记录不在这里；Core 在构造时
注入三组查询（`is_waiting`、`same_chain`、`is_finished`），调度器按机器规则
改变状态时使用它们，不读取对话内容，也不执行指令或事件。
"""

from typing import Callable, List, Optional


class Scheduler:
    def __init__(self, *, instruction_budget: int = 50,
                 is_waiting: Callable[[str], bool],
                 same_chain: Callable[[Optional[str], int], bool],
                 is_finished: Callable[[str], bool]):
        self._active_uid: Optional[str] = None
        self._ready_cids: List[str] = []
        self._dormant_cids: List[str] = []
        self._instruction_budget: int = int(instruction_budget)
        self._activation_instructions: int = 0
        self._shutdown_uid: Optional[str] = None
        self._shutdown_budget: int = 0
        self._shutdown_idle_handed: bool = False
        self._is_waiting = is_waiting
        self._same_chain = same_chain
        self._is_finished = is_finished

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    @property
    def active_uid(self) -> Optional[str]:
        return self._active_uid

    def schedule_state(self) -> dict:
        """调度状态快照：{active, ready, dormant}；两个队列是副本。"""
        return {
            "active": self._active_uid,
            "ready": list(self._ready_cids),
            "dormant": list(self._dormant_cids),
        }

    def is_ready(self, uid: str) -> bool:
        return uid in self._ready_cids

    def is_dormant(self, uid: str) -> bool:
        return uid in self._dormant_cids

    def ready_ids(self) -> List[str]:
        return list(self._ready_cids)

    def dormant_ids(self) -> List[str]:
        return list(self._dormant_cids)

    @property
    def instruction_budget(self) -> int:
        return self._instruction_budget

    def set_instruction_budget(self, budget: int) -> None:
        self._instruction_budget = int(budget)

    @property
    def activation_instructions(self) -> int:
        return self._activation_instructions

    def set_activation_instructions(self, count: int) -> None:
        self._activation_instructions = int(count)

    def add_activation(self, count: int) -> None:
        self._activation_instructions += int(count)

    # ------------------------------------------------------------------
    # 队列操作
    # ------------------------------------------------------------------

    def wake(self, uid: str) -> None:
        """唤醒：从休眠/就绪中摘掉后，排到就绪队列末尾。"""
        if uid in self._dormant_cids:
            self._dormant_cids.remove(uid)
        if uid in self._ready_cids:
            self._ready_cids.remove(uid)
        self._ready_cids.append(uid)

    def prioritize(self, uid: str) -> None:
        """插队：从休眠摘掉后放到就绪队列最前。"""
        if uid in self._dormant_cids:
            self._dormant_cids.remove(uid)
        if uid not in self._ready_cids:
            self._ready_cids.insert(0, uid)

    def sleep(self, uid: str) -> None:
        """置为休眠：不再参与就绪排队。"""
        if uid not in self._dormant_cids:
            self._dormant_cids.append(uid)

    def add_ready(self, uid: str) -> None:
        """只往就绪队列末尾补一个（不动休眠集合）。日志重放/恢复装载用。"""
        if uid not in self._ready_cids:
            self._ready_cids.append(uid)

    def remove_ready(self, uid: str) -> None:
        if uid in self._ready_cids:
            self._ready_cids.remove(uid)

    def add_dormant(self, uid: str) -> None:
        if uid not in self._dormant_cids:
            self._dormant_cids.append(uid)

    def remove_dormant(self, uid: str) -> None:
        if uid in self._dormant_cids:
            self._dormant_cids.remove(uid)

    def drop_from_schedule(self, uid: str) -> None:
        """从两个队列里彻底摘掉；不改活跃位。"""
        for queue in (self._ready_cids, self._dormant_cids):
            while uid in queue:
                queue.remove(uid)

    def set_active(self, uid: Optional[str]) -> None:
        """指定活跃对话；None 表示无活跃。"""
        self._active_uid = uid

    def clear_active(self) -> None:
        self._active_uid = None

    def activate(self, uid: str) -> None:
        """把指定对话放到活跃位置，同时把它从就绪/休眠队列摘掉。"""
        if uid in self._dormant_cids:
            self._dormant_cids.remove(uid)
        if uid in self._ready_cids:
            self._ready_cids.remove(uid)
        self._active_uid = uid

    def resume(self, uid: str) -> None:
        """直接恢复一个等待返回的父对话；已终结的对话不再激活。"""
        if self._is_finished(uid):
            return
        self.activate(uid)

    def restore_schedule(self, active, ready, dormant) -> None:
        """整体装入调度状态（日志重放 / 快照恢复用）；三个参数都是完整状态。"""
        self._active_uid = active
        self._ready_cids = list(ready)
        self._dormant_cids = list(dormant)

    # ------------------------------------------------------------------
    # 选择与抢占
    # ------------------------------------------------------------------

    def pick_next_active(self) -> Optional[str]:
        """从就绪队列选下一个活跃者；等待返回的个体退回休眠。"""
        while self._ready_cids:
            picked = self._ready_cids.pop(0)
            if self._is_waiting(picked):
                # 等亚对话返回的对话不能先跑：退回休眠，响应到了再由 resume 唤醒。
                if picked not in self._dormant_cids:
                    self._dormant_cids.append(picked)
                continue
            if picked in self._dormant_cids:
                self._dormant_cids.remove(picked)
            if not self._same_chain(self._active_uid, picked):
                self._activation_instructions = 0  # 调用链断开：新链重新给满预算
            self._active_uid = picked
            return picked
        self._active_uid = None
        return None

    def preempt(self, target: int) -> dict:
        """中断夺取执行权：活跃者插回队首，目标从队列摘出并成为活跃者。

        返回 `{"action": "noop"|"switch", "preempted": uid|None}`；目标是否
        存在、是否已终结、是否在等亚对话由中断表和调用方在进入前确认。
        """
        current = self._active_uid
        if current == target:
            return {"action": "noop", "preempted": None}
        preempted = None
        if current is not None and not self._is_finished(current):
            preempted = current
            self.prioritize(current)
        self.drop_from_schedule(target)
        if not self._same_chain(current, target):
            self._activation_instructions = 0
        self._active_uid = target
        return {"action": "switch", "preempted": preempted}

    # ------------------------------------------------------------------
    # 关机共享预算
    # ------------------------------------------------------------------

    @property
    def shutdown_uid(self) -> Optional[str]:
        return self._shutdown_uid

    @property
    def shutdown_budget(self) -> int:
        return self._shutdown_budget if self._shutdown_uid is not None else 0

    @property
    def shutdown_active(self) -> bool:
        return self._shutdown_uid is not None

    @property
    def shutdown_idle_handed(self) -> bool:
        return self._shutdown_idle_handed

    def set_shutdown_idle_handed(self, value: bool) -> None:
        self._shutdown_idle_handed = bool(value)

    def begin_shutdown_budget(self, uid: str) -> None:
        self._shutdown_uid = uid
        self._shutdown_budget = self._instruction_budget
        self._shutdown_idle_handed = False

    def end_shutdown_budget(self) -> None:
        self._shutdown_uid = None
        self._shutdown_budget = 0
        self._shutdown_idle_handed = False
        self._activation_instructions = 0

    def charge_shutdown_budget(self, count: int) -> bool:
        """扣共享预算；用尽时续满并返回 True（调用方负责补 shutdown 中断）。"""
        self._shutdown_budget -= int(count)
        if self._shutdown_budget <= 0:
            self._shutdown_budget = self._instruction_budget
            return True
        return False
