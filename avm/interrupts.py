"""中断向量表：把外部发起的控制权请求转成调度动作。

中断改变"下一个执行谁"，与事件是两回事：事件通知发生了什么，中断夺取执行权。
本模块做两件事——注册向量、在安全点派发；派发时把执行权交给目标，并把 payload
作为正文投进目标的输入批次（中断是新信息，处理对话要知道自己为什么在跑）。
优先级、屏蔽位、以及它与其他中断源（预算中断、事件 notify）的关系都不在这里。

安全点：Core 在一轮推理（含该轮产生的全部指令）执行完之后派发。这与预算中断
用的是同一个边界，已被证明是状态完整、可恢复的。
"""

import sys
import threading
from typing import Dict, List, Optional, Tuple


class InterruptTable:
    """中断向量表：中断类型 → 目标对话 cid。

    - 任意线程都可以调 `raise_` 挂起中断（控制台的后端线程就是这么做的）；
    - Core 在安全点调 `dispatch` 派发：把执行权交给向量指向的对话，
      被打断的活跃对话插回就绪队列**队首**，让出后它先跑；
    - 派发时把 payload 投进目标对话的 `user_batch`（`raise_` 不给 payload 就不投）。
      目标已是活跃对话时也投：中断是新信息，对话有必要知道。
    """

    def __init__(self, core):
        self._core = core
        self._vectors: Dict[str, int] = {}
        # 待派发：类型 → payload。入队与出队在同一个锁里，类型本身就是去重键。
        self._pending: Dict[str, Optional[str]] = {}
        self._lock = threading.Lock()
        # 目标在等亚对话返回：中断先存这里，等它能执行时再派发。
        self._deferred: Dict[str, Optional[str]] = {}
        self.last_dispatch: List[dict] = []  # 最近一次派发的记录，供控制台与监测查看

    # ------------------------------------------------------------------
    # 向量表
    # ------------------------------------------------------------------

    @property
    def vectors(self) -> Dict[str, int]:
        """向量表的只读副本。"""
        return dict(self._vectors)

    def register(self, itype: str, cid: int) -> None:
        if not isinstance(itype, str) or not itype:
            raise ValueError("中断类型必须是非空字符串")
        if not isinstance(cid, int):
            raise ValueError("中断向量的目标必须是对话 cid")
        with self._lock:
            if self._vectors.get(itype) != cid:
                # 改指别人时，原目标上的待派发与暂存请求不再有接收者。
                self._pending.pop(itype, None)
                self._deferred.pop(itype, None)
            self._vectors[itype] = cid

    def unregister(self, itype: str) -> None:
        with self._lock:
            self._vectors.pop(itype, None)
            self._pending.pop(itype, None)
            self._deferred.pop(itype, None)

    def forget_cid(self, cid: int) -> List[str]:
        """撤销指向该 cid 的向量，并丢弃针对这些类型的暂存请求。

        个体结束后角色不自动移交给复用同一 cid 的新对话；这是保守语义，
        显式移交需要另定的接口。
        """
        removed = []
        with self._lock:
            for itype, target in list(self._vectors.items()):
                if target == cid:
                    del self._vectors[itype]
                    removed.append(itype)
            for itype in removed:
                self._pending.pop(itype, None)
                self._deferred.pop(itype, None)
        return removed

    # ------------------------------------------------------------------
    # 挂起与派发
    # ------------------------------------------------------------------

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending) + len(self._deferred)

    def pending_types(self) -> List[str]:
        with self._lock:
            return sorted(set(self._pending) | set(self._deferred))

    def raise_(self, itype: str, payload: Optional[str] = None) -> None:
        """挂起一个中断。线程安全。

        同类型已有未派发的挂起中断时不重复入队：操作员连点两次暂停与点一次等价。
        payload 是要投给目标对话的正文；不给就不投。payload 怎么产生由发起方决定，
        中断表只管把它送进目标的 user_batch。
        """
        if not isinstance(itype, str) or not itype:
            raise ValueError("中断类型必须是非空字符串")
        with self._lock:
            if itype in self._pending or itype in self._deferred:
                return
            self._pending[itype] = payload

    def dispatch(self) -> List[dict]:
        """派发挂起中断，返回派发记录。只应由 Core 在安全点调用。

        先试暂存的：目标恢复可运行后按暂存顺序派发。仍在等待的保留，
        目标已关闭或向量已撤销的丢弃。
        """
        records = []
        with self._lock:
            deferred = list(self._deferred.items())
        for itype, payload in deferred:
            ready, reason = self._ready(itype)
            if ready:
                with self._lock:
                    self._deferred.pop(itype, None)
                records.append(self._deliver_now(itype, payload))
            elif reason is not None:
                with self._lock:
                    self._deferred.pop(itype, None)
                records.append(self._drop(itype, reason))
        while True:
            with self._lock:
                if not self._pending:
                    break
                itype = next(iter(self._pending))
                payload = self._pending.pop(itype)
            records.append(self._deliver(itype, payload))
        if records:
            self.last_dispatch = records
        return records

    # ------------------------------------------------------------------
    # 单条中断
    # ------------------------------------------------------------------

    def _ready(self, itype: str) -> Tuple[bool, Optional[str]]:
        """目标此刻能否接管执行权。返回 (可以, 丢弃原因)；原因 None 表示等待中。"""
        core = self._core
        cid = self._vectors.get(itype)
        if cid is None:
            return False, f"没有为 {itype!r} 注册向量"
        target = core.get_conversation(cid)
        if target is None or core.is_finished(cid):
            return False, f"目标对话 {cid} 不存在或已关闭"
        if core.is_waiting_for_return(target):
            return False, None
        return True, None

    def _deliver(self, itype: str, payload: Optional[str]) -> dict:
        ready, reason = self._ready(itype)
        if ready:
            return self._deliver_now(itype, payload)
        if reason is not None:
            return self._drop(itype, reason)
        cid = self._vectors.get(itype)
        with self._lock:
            self._deferred[itype] = payload
        return {"type": itype, "target": cid, "action": "deferred",
                "reason": "目标在等待亚对话返回"}

    def _deliver_now(self, itype: str, payload: Optional[str]) -> dict:
        core = self._core
        cid = self._vectors.get(itype)
        if cid is None:
            return self._drop(itype, f"没有为 {itype!r} 注册向量")

        target = core.get_conversation(cid)
        if target is None or core.is_finished(cid):
            return self._drop(itype, f"目标对话 {cid} 不存在或已关闭")

        # 投递放在 noop 判断之前：switch 与 noop 两条路径都投，dropped 没有目标才不投。
        # 目标已是活跃对话时，这条消息留给它下一轮消费（user_batch 每轮清空）。
        # 中断不走事件系统：它夺取执行权，若事件处理器能拦下投递，就会出现
        # "执行权已经切过去、消息却没送到"的中间态。
        # TODO(issue): payload 的类型与产生方式待作者在完善中断系统时定义；当前按正文文本处理，
        # 非字符串会被 UserMessageBatch.add_user_content 的 str() 转成 Python 字面量。
        if payload is not None:
            target.user_batch.add_user_content(payload)

        current = core.active_conversation_id()
        if current == cid:
            return {"type": itype, "target": cid, "action": "noop",
                    "reason": "目标已是活跃对话"}

        preempted = None
        if current is not None and not core.is_finished(current):
            preempted = current
            core.prioritize(current)  # 被抢占者插到队首，中断返回后立刻续跑

        # 与 _pick_next_active 取活跃对话的两步保持一致：把目标从等待队列里摘掉，
        # 并在调用链断开时重新给满指令预算（否则 _activation_instructions 会带着
        # 上一条链的计数进入被中断的对话）。中断夺取执行权改变的就是"下一个执行
        # 谁"，不摘队列会让目标在本轮结束时被当成"自己让出"而立刻交出执行权。
        core.drop_from_schedule(cid)
        if not core.same_chain(current, cid):
            core.set_activation_instructions(0)  # 断链：重新给满预算

        core.set_active(cid)
        return {"type": itype, "target": cid, "action": "switch",
                "preempted": preempted, "payload": payload}

    @staticmethod
    def _drop(itype: str, reason: str) -> dict:
        print(f"[AVM] 中断 {itype!r} 丢弃：{reason}", file=sys.stderr)
        return {"type": itype, "action": "dropped", "reason": reason}
