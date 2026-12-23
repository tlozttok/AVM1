"""调度器状态与抢占：活跃位、队列、预算和查询副本（Core 状态所有权第一阶段）。"""

from avm.scheduler import Scheduler


class Facts:
    def __init__(self):
        self.waiting = set()
        self.finished = set()
        self.chains = set()

    def is_waiting(self, cid):
        return cid in self.waiting

    def is_finished(self, cid):
        return cid in self.finished

    def same_chain(self, prev, new):
        return (prev, new) in self.chains


def _scheduler(budget=50):
    facts = Facts()
    scheduler = Scheduler(
        instruction_budget=budget,
        is_waiting=facts.is_waiting,
        same_chain=facts.same_chain,
        is_finished=facts.is_finished,
    )
    return scheduler, facts


def test_queries_return_copies_and_restore_loads_batch():
    scheduler, _ = _scheduler()
    scheduler.restore_schedule(1, [2, 3], [4])
    state = scheduler.schedule_state()
    state["active"] = 99
    state["ready"].append(9)
    state["dormant"].append(8)
    scheduler.ready_ids().append(7)
    scheduler.dormant_ids().clear()

    assert scheduler.schedule_state() == {
        "active": 1, "ready": [2, 3], "dormant": [4],
    }
    assert scheduler.active_uid == 1


def test_pick_next_skips_waiting_and_moves_it_to_dormant():
    scheduler, facts = _scheduler()
    facts.waiting.add(2)
    scheduler.restore_schedule(None, [2, 3], [])

    assert scheduler.pick_next_active() == 3
    assert scheduler.schedule_state() == {
        "active": 3, "ready": [], "dormant": [2],
    }
    assert scheduler.pick_next_active() is None
    assert scheduler.active_uid is None


def test_pick_next_keeps_budget_within_chain_and_resets_on_break():
    scheduler, facts = _scheduler()
    facts.chains.add((1, 2))
    scheduler.restore_schedule(1, [2], [])
    scheduler.set_activation_instructions(7)
    scheduler.pick_next_active()
    assert scheduler.activation_instructions == 7

    scheduler.restore_schedule(1, [3], [])
    scheduler.set_activation_instructions(7)
    scheduler.pick_next_active()
    assert scheduler.activation_instructions == 0


def test_preempt_prioritizes_current_and_drops_target_from_queues():
    scheduler, _ = _scheduler()
    scheduler.restore_schedule(1, [3], [2, 4])
    scheduler.set_activation_instructions(5)

    result = scheduler.preempt(4)

    assert result == {"action": "switch", "preempted": 1}
    assert scheduler.schedule_state() == {
        "active": 4, "ready": [1, 3], "dormant": [2],
    }
    assert scheduler.activation_instructions == 0
    assert scheduler.preempt(4) == {"action": "noop", "preempted": None}


def test_preempt_does_not_requeue_finished_current():
    scheduler, facts = _scheduler()
    facts.finished.add(1)
    scheduler.restore_schedule(1, [3], [2])

    result = scheduler.preempt(4)

    assert result == {"action": "switch", "preempted": None}
    assert scheduler.schedule_state() == {
        "active": 4, "ready": [3], "dormant": [2],
    }


def test_resume_ignores_finished_and_removes_queues():
    scheduler, facts = _scheduler()
    facts.finished.add(2)
    scheduler.restore_schedule(None, [3], [1, 2])

    scheduler.resume(2)
    assert scheduler.active_uid is None
    scheduler.resume(1)
    assert scheduler.schedule_state() == {
        "active": 1, "ready": [3], "dormant": [2],
    }


def test_shutdown_budget_charges_and_resets():
    scheduler, _ = _scheduler(budget=5)
    scheduler.begin_shutdown_budget(7)
    assert scheduler.shutdown_active
    assert scheduler.shutdown_uid == 7
    assert scheduler.shutdown_budget == 5

    scheduler.set_shutdown_idle_handed(True)
    assert scheduler.charge_shutdown_budget(4) is False
    assert scheduler.shutdown_budget == 1
    assert scheduler.charge_shutdown_budget(2) is True
    assert scheduler.shutdown_budget == 5

    scheduler.set_activation_instructions(3)
    scheduler.end_shutdown_budget()
    assert not scheduler.shutdown_active
    assert scheduler.shutdown_budget == 0
    assert scheduler.shutdown_idle_handed is False
    assert scheduler.activation_instructions == 0


def test_wake_keeps_existing_ready_position():
    scheduler, _ = _scheduler()
    scheduler.restore_schedule(None, [1, 2], [3])

    scheduler.wake(1)
    assert scheduler.schedule_state() == {
        "active": None, "ready": [1, 2], "dormant": [3],
    }

    scheduler.wake(3)
    assert scheduler.schedule_state() == {
        "active": None, "ready": [1, 2, 3], "dormant": [],
    }
