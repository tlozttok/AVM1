"""OS 层空闲与关机验收（按作者 2026-11-11 的口径重写）。

覆盖：
1. base 冷启动创建 init / guest-resume / guest-shutdown 与 maintainer；空闲时执行权交给
   宿主面板对话（面板阻塞保持活跃），Core 不轮询、不读任何 OS 空闲节点；面板可
   通过 HTTP `/api/action` + `/api/resume` 交互；
2. 优雅关机：`console.request_shutdown()` 挂 `shutdown` 中断唤醒 supervisor，
   它写 clean/off，宿主在安全点退出并写快照；resume 后 boot 读到 last_exit；
3. resume 后可以再次关机：boot 复位 `power.state`，新的 off 才有边沿；
4. 顽固对话：关机预算用尽会产生 shutdown 中断，supervisor 只发等待记录、不自动
   断电，进程保持运行；收尾后空闲中断再唤醒 supervisor，正常关机；
5. 脏关闭（日志比快照长）resume 时 boot 报告 last_exit=forced。

全程离线：base 程序都是 plm.python；LLM 执行器换成会报错的 NoLMU。
"""

import json
import os
import threading
import time
import urllib.error
import urllib.request

from avm.persistence.boot import boot, write_snapshot
from avm.console import Console, serve
from avm.core import Core
from avm.image import load_image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_IMAGE = os.path.join(REPO, "images", "base", "base.json")


class NoLMU:
    """OS 程序不应调用 LLM；被调用即失败。"""

    def exec(self, conv, para):
        raise AssertionError("OS 测试不应调用 LLM")


# ----------------------------------------------------------------------
# 夹具
# ----------------------------------------------------------------------

COMMON_HELPER = '''def _find_path(name):
    listing = yield from memory_read("$MEM.conversations")
    for line in str(listing).splitlines():
        m = re.search(r"path=(\\S+)\\s+name=(\\S*)", line)
        if m is not None and m.group(2) == name:
            return m.group(1)
    return None

'''

APP_A = COMMON_HELPER + '''def app_a():
    peer = yield from _find_path("app_b")
    if peer is not None:
        yield from send_instruction(peer, "yield from app_b()")
'''

APP_B = COMMON_HELPER + '''def app_b():
    peer = yield from _find_path("app_a")
    if peer is not None:
        yield from send_instruction(peer, "yield from app_a()")
'''


def _py_program(source, name):
    return {
        "kind": "dict",
        "ctrl": {"type": "python"},
        "value": {
            "content": {"kind": "str", "value": source},
            "para_ref": {"kind": "str", "value": "$MEM.sys.para.python"},
            "name": {"kind": "str", "value": name},
        },
    }


def _add_stubborn_apps(image):
    """加两个互相投递的 Python 应用（永不收尾，用来压关机预算）。"""
    programs = image["mem"]["sys"]["value"]["programs"]["value"]
    programs["app_a"] = _py_program(APP_A, "app_a")
    programs["app_b"] = _py_program(APP_B, "app_b")


def prepared_image(tmp_path, *, mutate=None):
    with open(BASE_IMAGE, encoding="utf-8") as f:
        image = json.load(f)
    base_dir = os.path.dirname(BASE_IMAGE)
    for dev in image.get("devices") or []:
        file_path = dev.get("file")
        if isinstance(file_path, str) and not os.path.isabs(file_path):
            dev["file"] = os.path.normpath(os.path.join(base_dir, file_path))
    if mutate is not None:
        mutate(image)
    path = tmp_path / "base.json"
    path.write_text(json.dumps(image, ensure_ascii=False), encoding="utf-8")
    return str(path)


def load_core(image_path):
    core = load_image(Core(), image_path)
    core.lmu = NoLMU()
    core.attach_journal(core.journal_path)
    return core


def start_run(core):
    errors = []

    def target():
        try:
            core.run()
        except BaseException as e:  # noqa: BLE001 - 把内核异常带回主线程
            errors.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, errors


def wait_for(predicate, timeout=15, message="条件没有满足"):
    # 单调钟：墙钟会被系统校时前后跳，用它算 deadline 会提前放弃等待。
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(message)


def stop_run(core, thread, console=None, timeout=10):
    """请求停止；面板正阻塞时先结束它这一轮，让 Core 回到安全点。"""
    if console is not None and thread.is_alive():
        console.channel.submit_action({"end": True})
    core.request_stop()
    thread.join(timeout)
    assert not thread.is_alive(), "run() 没有在停止请求后返回"


def wait_panel_active(core, console, timeout=15):
    wait_for(
        lambda: core.active_conversation_id() == console.panel.uid,
        timeout=timeout,
        message="空闲时执行权没有交给面板对话（面板应阻塞保持活跃）",
    )


def find_conversation(core, name):
    for uid, conv in core._live_by_uid.items():
        if conv.name == name:
            return conv
    return None


def outbox(core):
    return list(core.mem.devices["outputs"]._data)


def create_app(console, core, name):
    console.submit_action(
        "create_cmd",
        {"system_ref": "$MEM.sys.programs." + name, "para_ref": "$MEM.sys.para.python",
         "member_name": name},
    )
    wait_for(lambda: find_conversation(core, name) is not None,
             message="服务对话 " + name + " 没有创建")
    return find_conversation(core, name)


def start_stubborn_apps(core, console):
    """创建两个互相投递的应用并让它们跑起来；返回 (路径 a, 路径 b)。"""
    conv_a = create_app(console, core, "app_a")
    conv_b = create_app(console, core, "app_b")
    paths = (conv_a.path, conv_b.path)
    uids = (conv_a.uid, conv_b.uid)
    console.submit_action(
        "send_instruction", {"target": conv_a.path, "content": "yield from app_a()"}
    )
    console.resume()
    wait_for(
        lambda: uids[0] in core.ready_ids() or uids[1] in core.ready_ids()
        or core.active_conversation_id() in uids,
        message="顽固应用没有开始互相投递",
    )
    return paths


def _request(base, method, path, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        base + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


# ----------------------------------------------------------------------
# 1. 冷启动：guest 程序、空闲 = 面板阻塞
# ----------------------------------------------------------------------

def test_cold_boot_creates_os_programs_and_panel_idles(tmp_path):
    core = load_core(prepared_image(tmp_path))
    console = Console(core, mount_io_devices=True)
    thread, errors = start_run(core)
    try:
        wait_panel_active(core, console)
        assert thread.is_alive(), "面板阻塞保持活跃，宿主不应 panic 或退出"
        assert not errors
        assert core.guest_roles["resume"]["uid"] == core.interrupts.vectors["resume"]
        assert core.guest_roles["shutdown"]["uid"] == core.interrupts.vectors["shutdown"]
        assert "boot" not in core.guest_roles
        assert "idle" not in core.guest_roles
        assert core.interrupts.vectors["idle"] == console.panel.uid
        assert len(core._live_by_uid) == 5
        for name in ("clock_a", "clock_b", "shell"):
            assert find_conversation(core, name) is None, name + " 不应被自动创建"
        assert find_conversation(core, "maintainer") is not None
        assert core.unwrap("$MEM.sys.manual", for_llm=False)
        assert any("init:" in item for item in outbox(core))
    finally:
        stop_run(core, thread, console)
    assert errors == []


def test_panel_interaction_over_http_while_idle(tmp_path):
    """空闲时面板可经 HTTP 执行动作并 resume；之后面板再次阻塞，系统不 panic。"""
    core = load_core(prepared_image(tmp_path))
    console = Console(core, mount_io_devices=True)
    server = serve(console, port=0)
    base = f"http://127.0.0.1:{server.server_port}"
    thread, errors = start_run(core)
    try:
        wait_panel_active(core, console)
        code, body = _request(base, "POST", "/api/action", {
            "tool": "memory_write",
            "arguments": {"ref": "$MEM.sys.manual", "content": "面板动作"},
        })
        assert code == 200 and body["known_tool"] is True
        wait_for(lambda: core.unwrap("$MEM.sys.manual", for_llm=False) == "面板动作",
                 message="面板动作没有执行")

        code, body = _request(base, "POST", "/api/resume", {})
        assert code == 200 and body["submitted"] is True
        wait_for(lambda: console.channel.status()["pending_actions"] == 0,
                 message="面板没有消费 resume 动作")
        wait_panel_active(core, console)
        assert thread.is_alive() and not errors
    finally:
        stop_run(core, thread, console)
        server.shutdown()
    assert errors == []


# ----------------------------------------------------------------------
# 2. 优雅关机 + 正常 resume
# ----------------------------------------------------------------------

def test_graceful_shutdown_writes_clean_and_off_then_resume_reports(tmp_path):
    image_path = prepared_image(tmp_path)
    core = load_core(image_path)
    console = Console(core, mount_io_devices=True)
    thread, errors = start_run(core)
    try:
        wait_panel_active(core, console)
        response = console.request_shutdown()
        assert response["status"] == "stopping"
        assert response["interrupt"] == "shutdown"
        assert response["warning"] is None
        wait_for(lambda: not thread.is_alive(), message="优雅关机后宿主没有退出")
        assert errors == []
    finally:
        if thread.is_alive():
            stop_run(core, thread, console)

    assert core.unwrap("$MEM.sys.power.state", for_llm=False) == "off"
    assert any("shutdown:" in item for item in outbox(core))
    assert write_snapshot(core), "正常退出应写重启快照"

    # boot 角色不预置：resume 只恢复世界，恢复报告仍由宿主给出 last_exit。
    resumed = boot(image_path, mode="resume", refresh_models=False)
    resumed.lmu = NoLMU()
    console2 = Console(resumed, mount_io_devices=True)
    resumed_thread, resumed_errors = start_run(resumed)
    try:
        assert resumed.recovery["last_exit"] == "normal"
        assert resumed.unwrap("$MEM.sys.power.state", for_llm=False) == "off"
        assert not resumed_errors
        wait_panel_active(resumed, console2)
    finally:
        stop_run(resumed, resumed_thread, console2)
    assert resumed_errors == []


# ----------------------------------------------------------------------
# 2b. resume 后可以再次关机：boot 复位 power.state 才有新的 off 边沿
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# 3. 顽固对话：超时通知不断电，进程保持运行
# ----------------------------------------------------------------------

def test_stubborn_conversation_is_not_powered_off_after_budget_interrupts(tmp_path):
    image_path = prepared_image(tmp_path, mutate=_add_stubborn_apps)
    core = load_core(image_path)
    console = Console(core, mount_io_devices=True)
    thread, errors = start_run(core)
    try:
        wait_panel_active(core, console)
        start_stubborn_apps(core, console)
        console.request_shutdown()
        # 应用一直在跑、永不空闲：第二次等待记录只能来自关机预算用尽后的
        # shutdown 中断（处理程序自己的指令不扣预算）。
        wait_for(
            lambda: sum(1 for item in outbox(core) if "shutdown: 等待" in item) >= 2,
            message="关机预算用尽后没有再次唤醒 supervisor",
        )
        assert thread.is_alive(), "顽固对话未收尾时进程必须保持运行"
        assert core.unwrap("$MEM.sys.power.state", for_llm=False) != "off"
        assert console.lifecycle_state.state == "stopping"
        assert not errors
    finally:
        stop_run(core, thread, console)
    assert errors == []


# ----------------------------------------------------------------------
# 4. 顽固对话收尾后：下一次超时唤醒 supervisor，正常关机
# ----------------------------------------------------------------------

def test_budget_then_apps_close_leads_to_clean_shutdown(tmp_path):
    image_path = prepared_image(tmp_path, mutate=_add_stubborn_apps)
    core = load_core(image_path)
    console = Console(core, mount_io_devices=True)
    thread, errors = start_run(core)
    try:
        wait_panel_active(core, console)
        path_a, path_b = start_stubborn_apps(core, console)
        console.request_shutdown()
        wait_for(
            lambda: any("shutdown: 等待" in item for item in outbox(core)),
            message="supervisor 没有写等待记录",
        )
        assert thread.is_alive() and core.unwrap("$MEM.sys.power.state",
                                                  for_llm=False) != "off"

        # 应用收尾（内核级关闭）：系统进入空闲，空闲中断唤醒 supervisor 写 off。
        console.submit_action("close_conversation", {"target": path_a})
        console.submit_action("close_conversation", {"target": path_b})
        console.resume()
        wait_for(lambda: not thread.is_alive(), message="全部收尾后没有正常关机")
        assert errors == []
    finally:
        if thread.is_alive():
            stop_run(core, thread, console)

    assert core.unwrap("$MEM.sys.power.state", for_llm=False) == "off"


# ----------------------------------------------------------------------
# 5. 脏关闭：resume 时 boot 读到 last_exit=forced
# ----------------------------------------------------------------------

def test_resume_after_dirty_shutdown_reports_forced(tmp_path):
    image_path = prepared_image(tmp_path)
    core = load_core(image_path)
    console = Console(core, mount_io_devices=True)
    thread, errors = start_run(core)
    try:
        wait_panel_active(core, console)
        assert write_snapshot(core), "先拍一个基准快照"
        # 快照之后继续写日志（面板写一条输出），然后不写快照直接停
        console.submit_action(
            "memory_write",
            arguments={"ref": "$MEM.sys.manual", "content": "脏关闭前的动作"},
        )
        wait_for(lambda: core.unwrap("$MEM.sys.manual", for_llm=False) == "脏关闭前的动作",
                 message="面板动作没有被执行，日志没有继续增长")
        stop_run(core, thread, console)
        assert errors == []
    finally:
        if thread.is_alive():
            stop_run(core, thread, console)

    journal_last = core.journal.last_seq()
    assert journal_last > core._last_snapshot_seq, "日志没有长于快照，无法模拟脏关闭"

    resumed = boot(image_path, mode="resume", refresh_models=False)
    resumed.lmu = NoLMU()
    console2 = Console(resumed, mount_io_devices=True)
    resumed_thread, resumed_errors = start_run(resumed)
    try:
        assert resumed.recovery["last_exit"] == "forced"
        assert not resumed_errors
    finally:
        stop_run(resumed, resumed_thread, console2)
