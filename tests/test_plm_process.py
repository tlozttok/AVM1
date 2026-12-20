"""进程型 PLM：与进程内实现的一致性、故障隔离、回收与 Core 接线。

计划 plan-plm-process-boundary-2026-12-14。全部离线，不调真实 API。
"""

import os
import signal
import threading
import time

import pytest

from avm.core import Core
from avm.exceptions import PLMProcessError
from avm.execution.plm import PLMExecutor, PLMService
from avm.execution.services import Services
from avm.image import load_image
from avm.plm import PLM_REGISTRY, PLMRegistry, create_plm
from avm.plm.process import PLMProcess
from avm.types import MetaDict
from persist_helpers import run_core, write_image

SYSTEM = {"role": "system", "content": ""}


def _user(text):
    return {"role": "user", "content": text}


def _assistant_tool(call_id, name, arguments):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }],
    }


def _tool(call_id, content):
    return {"role": "tool", "content": content, "tool_call_id": call_id}


def _shape(response):
    """比较用投影：内容 + 每个工具调用的名字、参数、编号。"""
    return {
        "content": response.get("content"),
        "tool_calls": [
            {
                "id": call.get("id"),
                "name": (call.get("function") or {}).get("name"),
                "arguments": (call.get("function") or {}).get("arguments"),
            }
            for call in response.get("tool_calls") or []
        ],
    }


def test_python_plm_suspension_matches_in_process():
    program = ('x = yield from memory_read("$MEM.src")\n'
               'yield from memory_write("$MEM.dst", x)\n')
    messages = [SYSTEM, _user(program)]
    local = create_plm("plm.python")
    expected = local.handle_messages(messages, {})

    with PLMProcess("plm.python", timeout=10) as remote:
        actual = remote.handle_messages(messages, {})

    assert _shape(actual) == _shape(expected)
    assert actual["tool_calls"][0]["function"]["name"] == "memory_read"


def test_python_plm_continuation_matches_in_process():
    program = ('x = yield from memory_read("$MEM.src")\n'
               'yield from memory_write("$MEM.dst", x)\n')
    messages = [SYSTEM, _user(program)]
    local = create_plm("plm.python")
    first = local.handle_messages(messages, {})
    call = first["tool_calls"][0]
    history = messages + [
        _assistant_tool(call["id"], "memory_read", call["function"]["arguments"]),
        _tool(call["id"], "hello"),
    ]
    expected = local.handle_messages(history, {})

    with PLMProcess("plm.python", timeout=10) as remote:
        remote_first = remote.handle_messages(messages, {})
        remote_call = remote_first["tool_calls"][0]
        remote_history = messages + [
            _assistant_tool(remote_call["id"], "memory_read", remote_call["function"]["arguments"]),
            _tool(remote_call["id"], "hello"),
        ]
        actual = remote.handle_messages(remote_history, {})

    assert _shape(actual) == _shape(expected)
    assert actual["tool_calls"][0]["function"]["name"] == "memory_write"


def test_restore_replays_setup_and_marks_history_processed():
    messages = [{"role": "system", "content": "base = 10\n"}, _user("print(base + 1)")]
    follow = _user("print(base + 2)")

    local = create_plm("plm.python")
    local.restore_state(messages, {})
    expected = local.handle_messages(messages + [follow], {})

    with PLMProcess("plm.python", timeout=10) as remote:
        remote.restore_state(messages, {})
        actual = remote.handle_messages(messages + [follow], {})

    assert expected["content"] == "12\n"
    assert actual["content"] == expected["content"]


def test_close_is_idempotent_and_reaps():
    remote = PLMProcess("plm.simple", timeout=5)
    assert remote.handle_messages([SYSTEM, _user("1 + 2")], {})["content"] == "3"
    pid = remote.pid
    assert pid is not None
    remote.close()
    remote.close()
    assert not remote.alive
    assert remote.pid is None
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_worker_timeout_is_reported_and_reaped():
    remote = PLMProcess("plm.python", timeout=0.3)
    try:
        with pytest.raises(PLMProcessError, match="未响应"):
            remote.handle_messages([SYSTEM, _user("while True:\n    pass")], {})
        assert not remote.alive
        with pytest.raises(PLMProcessError):
            remote.handle_messages([SYSTEM, _user("1")], {})
    finally:
        remote.close()


def test_dead_worker_raises_instead_of_crashing():
    remote = PLMProcess("plm.simple", timeout=5)
    try:
        assert remote.handle_messages([SYSTEM, _user("1 + 1")], {})["content"] == "2"
        remote._proc.kill()
        remote._proc.wait(timeout=5)
        with pytest.raises(PLMProcessError, match="已退出"):
            remote.handle_messages([SYSTEM, _user("1 + 1")], {})
    finally:
        remote.close()


def test_service_selects_process_for_external_models():
    local = PLMService().create_executor("plm.python")
    assert not isinstance(local.plm, PLMProcess)
    local.close()

    external = PLMService(external_models={"plm.python"}, process_timeout=5)
    executor = external.create_executor("plm.python")
    assert isinstance(executor.plm, PLMProcess)
    executor.close()

    with pytest.raises(ValueError, match="宿主独占"):
        PLMService(external_models={"plm.operator"}).create_executor("plm.operator")
    with pytest.raises(ValueError, match="不是内建"):
        PLMService(external_models={"plm.demo"}).create_executor(
            "plm.demo", extra={"plm.demo": object},
        )


class _SilentLLM:
    last_call = None

    def interfaces(self):
        return {}


class _BrokenExecutor:
    def __init__(self):
        self.last_call = None
        self.closed = False

    def exec(self, conversation, para):
        raise PLMProcessError("worker 挂了")

    def warm_restore(self, messages, params=None):
        return None

    def close(self):
        self.closed = True


class _BrokenPLMService:
    def __init__(self):
        self.executor = _BrokenExecutor()

    def available(self, extra=None):
        return ["plm.python"]

    def is_host_only(self, model):
        return False

    def has_builtin(self, model):
        return True

    def create_executor(self, model, extra=None, **kwargs):
        return self.executor

    def catalog_entries(self, extra=None):
        return []


def test_core_pauses_on_executor_failure():
    service = _BrokenPLMService()
    core = Core(services=Services(llm=_SilentLLM(), plm=service))
    conv = core.start("sys", "hi")
    conv.is_python = True
    core.mem["para"] = MetaDict(data={"model": "plm.python"}, ctrl={"type": "para"})
    conv.para_ref = "$MEM.para"
    core.set_active(conv.uid)

    core.advance_conversation()

    assert core.paused is True
    assert core.pause_category == "executor_failed"
    assert "worker 挂了" in core.pause_reason
    assert conv.uid not in core._executors
    assert conv.uid in core._warmup_needed
    assert service.executor.closed is True


def test_drop_executor_closes_process():
    core = Core()
    proxy = PLMProcess("plm.simple", timeout=5)
    try:
        assert proxy.handle_messages([SYSTEM, _user("1")], {})["content"] == "1"
        core._executors[9] = PLMExecutor(proxy)
        core.drop_executor(9)
        assert not proxy.alive
        assert 9 not in core._executors
    finally:
        proxy.close()


COUNTER_MEM = {
    "counter_program": {
        "kind": "dict",
        "ctrl": {"type": "python"},
        "value": {
            "content": {"kind": "str", "value": (
                "def pack():\n"
                "    n = int((yield from memory_read('$MEM.counter'))) + 1\n"
                "    yield from memory_write('$MEM.counter', str(n))\n"
                "    print(n)\n"
            )},
            "para_ref": {"kind": "str", "value": "$MEM.counter_params"},
        },
    },
    "counter_params": {
        "kind": "dict",
        "ctrl": {"type": "para"},
        "value": {
            "provider": {"kind": "str", "value": "default"},
            "model": {"kind": "str", "value": "plm.python"},
        },
    },
    "counter": {"kind": "str", "value": "0"},
    "model_params": {
        "kind": "dict",
        "ctrl": {"type": "para"},
        "value": {
            "provider": {"kind": "str", "value": "default"},
            "model": {"kind": "str", "value": "test-model"},
        },
    },
    "programs": {"kind": "dict", "value": {"main": {
        "kind": "dict",
        "ctrl": {"type": "settingup"},
        "value": {"content": {"kind": "str", "value": "sys"}},
    }}},
}


def test_python_conversation_runs_in_worker(tmp_path):
    image = write_image(
        tmp_path,
        mem=COUNTER_MEM,
        init={"name": "counter", "system_ref": "$MEM.counter_program",
              "user": "yield from pack()"},
    )
    plm = PLMService(external_models={"plm.python"}, process_timeout=10)
    core = load_image(Core(services=Services(plm=plm)), image)

    run_core(core)

    assert core.mem["counter"] == "1"
    conv = next(iter(core._live_by_uid.values()))
    assert conv.is_python
    executor = core._executors.get(conv.uid)
    assert isinstance(executor, PLMExecutor)
    assert isinstance(executor.plm, PLMProcess)
    assert executor.plm.alive
    core.clear_executors()
    assert not executor.plm.alive


def _kill_worker(executor):
    executor.plm._ensure_started()
    executor.plm._proc.kill()
    executor.plm._proc.wait(timeout=5)


def _python_core(model="plm.simple", timeout=5):
    plm = PLMService(external_models={model}, process_timeout=timeout)
    core = Core(services=Services(llm=_SilentLLM(), plm=plm))
    conv = core.start("", "1+1")
    conv.is_python = True
    core.mem["para"] = MetaDict(data={"model": model}, ctrl={"type": "para"})
    conv.para_ref = "$MEM.para"
    core.set_active(conv.uid)
    return core, conv


def test_initial_input_survives_failed_first_round():
    core, conv = _python_core()
    executor = core._get_executor(conv, core._get_para(conv))
    _kill_worker(executor)

    core.advance_conversation()
    assert core.paused is True
    assert core.pause_category == "executor_failed"
    assert conv.uid not in core._executors

    core.clear_api_pause()
    core.advance_conversation()
    assert conv.messages[-1].role == "assistant"
    assert conv.messages[-1].content == "2"


def test_repeated_failed_starts_still_retry_initial_input():
    core, conv = _python_core()
    for _ in range(2):
        executor = core._get_executor(conv, core._get_para(conv))
        _kill_worker(executor)
        core.advance_conversation()
        assert core.paused is True
        core.set_active(conv.uid)
        core.clear_api_pause()

    core.set_active(conv.uid)
    core.advance_conversation()
    assert conv.messages[-1].role == "assistant"
    assert conv.messages[-1].content == "2"


def test_completed_input_not_replayed_after_later_failure():
    core, conv = _python_core()
    core.advance_conversation()
    assert conv.messages[-1].content == "2"

    conv.user_batch.add_user_content("2+2")
    core.set_active(conv.uid)
    _kill_worker(core._executors[conv.uid])
    core.advance_conversation()
    assert core.paused is True

    core.set_active(conv.uid)
    core.clear_api_pause()
    core.advance_conversation()
    assert conv.messages[-1].content == "4"
    assert sum(1 for m in conv.messages if m.role == "user" and m.content == "1+1") == 1


def test_lost_tool_continuation_is_reported_and_skipped(tmp_path):
    image = write_image(
        tmp_path,
        mem=COUNTER_MEM,
        init={"name": "counter", "system_ref": "$MEM.counter_program",
              "user": "yield from pack()"},
    )
    plm = PLMService(external_models={"plm.python"}, process_timeout=10)
    core = load_image(Core(services=Services(plm=plm)), image)
    core._pick_next_active()
    conv = next(iter(core._live_by_uid.values()))

    core.advance_conversation()
    assert conv.user_batch.tool_responses
    before = len(conv.messages)

    _kill_worker(core._executors[conv.uid])
    core.set_active(conv.uid)
    core.advance_conversation()
    assert core.paused is True
    assert core.pause_category == "executor_failed"
    core.clear_api_pause()

    core.set_active(conv.uid)
    core.advance_conversation()

    assert conv.last_api_error["category"] == "executor_interrupted"
    assert len(conv.messages) == before
    assert conv.user_batch.tool_responses
    assert conv.uid not in core._executors
    assert conv.uid not in core.ready_ids()


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP 仅 POSIX")
def test_send_timeout_covers_blocked_write():
    remote = PLMProcess("plm.simple", timeout=0.2)
    try:
        assert remote.handle_messages([SYSTEM, _user("1 + 1")], {})["content"] == "2"
        pid = remote.pid
        os.kill(pid, signal.SIGSTOP)
        try:
            started = time.monotonic()
            with pytest.raises(PLMProcessError):
                remote.handle_messages([SYSTEM, _user("2" + " " * 400000)], {})
            assert time.monotonic() - started < 2.0
        finally:
            try:
                os.kill(pid, signal.SIGCONT)
            except ProcessLookupError:
                pass
        assert not remote.alive
    finally:
        remote.close()


class _CountingPLM:
    def __init__(self, fail_second=False):
        self.calls = 0
        self.fail_second = fail_second
        self.last_call = None

    def handle_messages(self, raw_messages, params):
        return {"content": "", "tool_calls": []}

    def close(self):
        self.calls += 1
        if self.fail_second and self.calls > 1:
            raise RuntimeError("double close")


def test_executor_close_is_idempotent():
    inner = _CountingPLM(fail_second=True)
    executor = PLMExecutor(inner)
    executor.close()
    executor.close()
    assert inner.calls == 1


def test_external_rejects_overridden_or_added_mappings():
    override = PLMRegistry(mapping={
        **PLM_REGISTRY, "plm.simple": PLM_REGISTRY["plm.python"],
    })
    with pytest.raises(ValueError, match="子进程会执行不同的程序"):
        PLMService(registry=override, external_models={"plm.simple"}).create_executor("plm.simple")

    added = PLMRegistry(mapping={**PLM_REGISTRY, "plm.demo": PLM_REGISTRY["plm.function"]})
    with pytest.raises(ValueError, match="不是内建"):
        PLMService(registry=added, external_models={"plm.demo"}).create_executor("plm.demo")

    PLM_REGISTRY["plm.demo2"] = PLM_REGISTRY["plm.function"]
    try:
        with pytest.raises(ValueError, match="不是内建"):
            PLMService(external_models={"plm.demo2"}).create_executor("plm.demo2")
    finally:
        del PLM_REGISTRY["plm.demo2"]


@pytest.mark.parametrize("frame", [
    [],
    None,
    {"id": 1, "ok": False, "error": "oops"},
    {"id": 1, "ok": "yes"},
    {"id": True, "ok": True, "result": None},
])
def test_malformed_worker_frames_raise_process_error(frame):
    remote = PLMProcess("plm.simple", timeout=5)
    remote._responses.put(frame)
    with pytest.raises(PLMProcessError):
        remote._wait(1, 0.1, 0.1)
    remote.close()


def test_legacy_plm_module_reexports():
    import avm.execution.plm as old
    import avm.plm as new

    for name in ("HOST_ONLY_PLMS", "PLM_REGISTRY", "PLMServer", "create_plm"):
        assert getattr(old, name) is getattr(new, name)
    namespace = {}
    exec("from avm.execution.plm import *", namespace)
    assert namespace["PLMService"] is old.PLMService


def test_close_failure_does_not_block_other_executor_cleanup(capsys):
    class _Bad:
        last_call = None

        def close(self):
            raise RuntimeError("boom")

    class _Good:
        last_call = None

        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    core = Core()
    bad, good = _Bad(), _Good()
    core._executors[1] = bad
    core._executors[2] = good
    core._warmup_needed.update({1, 2})
    core.clear_executors()

    assert good.closed is True
    assert core._executors == {}
    assert core._warmup_needed == set()
    assert "关闭执行器失败" in capsys.readouterr().err


def test_command_plm_round_trip_matches_in_process():
    program = (
        "def handle(cmd):\n"
        "    if cmd == 'read':\n"
        "        value = yield from memory_read('$MEM.x')\n"
        "        return 'got:' + value\n"
        "    return 'unknown'\n"
    )
    messages = [{"role": "system", "content": program}, _user("read")]
    local = create_plm("plm.command")
    expected = local.handle_messages(messages, {})
    with PLMProcess("plm.command", timeout=10) as remote:
        first = remote.handle_messages(messages, {})
    assert _shape(first) == _shape(expected)

    call = first["tool_calls"][0]
    history = messages + [
        _assistant_tool(call["id"], "memory_read", call["function"]["arguments"]),
        _tool(call["id"], "77"),
    ]
    expected_final = local.handle_messages(history, {})
    with PLMProcess("plm.command", timeout=10) as remote:
        remote.handle_messages(messages, {})
        actual_final = remote.handle_messages(history, {})
    assert expected_final["content"] == "got:77"
    assert actual_final["content"] == "got:77"


@pytest.mark.skipif(os.name != "posix", reason="SIGSTOP 仅 POSIX")
def test_close_does_not_wait_for_in_flight_request():
    remote = PLMProcess("plm.simple", timeout=5)
    assert remote.handle_messages([SYSTEM, _user("1 + 2")], {})["content"] == "3"
    pid = remote.pid
    os.kill(pid, signal.SIGSTOP)

    entered = threading.Event()
    original_wait = remote._wait

    def wait_marked(*args, **kwargs):
        entered.set()
        return original_wait(*args, **kwargs)

    remote._wait = wait_marked
    errors = []

    def request():
        try:
            remote.handle_messages([SYSTEM, _user("2 + 2")], {})
        except PLMProcessError as exc:
            errors.append(exc)

    thread = threading.Thread(target=request)
    thread.start()
    try:
        assert entered.wait(2)
        started = time.monotonic()
        remote.close()
        elapsed = time.monotonic() - started
        thread.join(timeout=3)
        assert elapsed < 3.0
        assert not thread.is_alive()
        assert errors
    finally:
        try:
            os.kill(pid, signal.SIGCONT)
        except OSError:
            pass
