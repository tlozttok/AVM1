"""宿主镜像离线集成，真实 Core 与 PLM，不连接用户服务或模型。"""

import json
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import pytest

from avm.console import Console
from avm.core import Core
from avm.exceptions import VMMemoryError
from avm.image import load_image, restore_guest_roles
from avm.instructions import CreateInstruction, ListenEventInstruction, SendInstruction
from avm.persistence.snapshot import restore, snapshot
from images.host.build_image import CLOCK_MODEL, build


IMAGE = Path(__file__).resolve().parents[1] / "images/host/host.json"


class NoLMU:
    def exec(self, *_):
        pytest.fail("host image should not infer")


def advance(core, until, limit=80):
    for _ in range(limit):
        if until():
            return
        assert core.active_conversation_id() is not None, core.unwrap("$MEM.conversations")
        core.advance_conversation()
        core.check_invariants()
    pytest.fail(core.unwrap("$MEM.conversations"))


@pytest.fixture
def running(tmp_path, monkeypatch):
    monkeypatch.delenv("AVM_HOST_INFO_CONFIG", raising=False)
    doc = json.loads(IMAGE.read_text(encoding="utf-8"))
    assert doc == build()
    for entry in doc["devices"] + doc["plms"]:
        entry["file"] = str((IMAGE.parent / entry["file"]).resolve())
    path = tmp_path / "host.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    core = load_image(Core(), str(path))
    core.lmu = NoLMU()
    core._pick_next_active()
    advance(core, lambda: active(core) == "clock_a")
    return core


def active(core):
    uid = core.active_conversation_id()
    return core.get_conversation(uid).path if uid else None


def member(core, name):
    return core.get_conversation_by_path(name)


def read(core, path):
    return core.unwrap("$MEM.devices.host." + path, space=member(core, "maintainer").space())


def record_clock_sleeps(core, monkeypatch):
    calls = []
    monkeypatch.setattr(core.plms[CLOCK_MODEL], "_sleep", staticmethod(calls.append))
    return calls


def test_clock_waits_only_before_delivery(running, monkeypatch):
    c = running
    calls = record_clock_sleeps(c, monkeypatch)
    assert c.unwrap("$MEM.sys.para.host_wait.model") == "plm.command"
    # 在投递事件发生时就必须已等待。回执轮次不产生新的等待。
    deliveries = []

    def observe(event):
        if event["event_type"] == "send_instruction" and event["phase"] == "result":
            deliveries.append((event["source"]["path"], len(calls)))

    c.events.add_observer(observe)
    for expected in (1, 1, 2, 2):
        c.advance_conversation()
        assert calls == [0.125] * expected
    assert deliveries == [("clock_a", 1), ("clock_b", 2)]


def test_clock_without_delivery_does_not_wait(running, monkeypatch):
    calls = record_clock_sleeps(running, monkeypatch)
    plm = running.plms[CLOCK_MODEL]()
    response = plm.handle_messages([
        {"role": "system", "content": "def handle(cmd):\n    return 'ignored'"},
        {"role": "user", "content": "other"},
    ], {})
    assert response["content"] == "ignored"
    assert calls == []


def test_devices_under_one_directory_and_no_config(running):
    c = running
    assert {"devices.clock", "devices.host"} <= c.mem.devices.keys()
    assert not {"clock", "host"} & c.mem.devices.keys()
    utc = c.unwrap("$MEM.devices.clock.utc")
    assert re.fullmatch(r".*T\d\d:\d\d:\d\d\.\d{3}Z", utc)
    datetime.fromisoformat(utc)
    for ref in ("$MEM.devices.clock", "$MEM.devices.clock.utc", "$MEM.devices.host"):
        with pytest.raises(VMMemoryError):
            c.mem.set(ref, "write")
    with pytest.raises(VMMemoryError):
        c.unwrap("$MEM.devices.host.describe")
    token = read(c, "describe")
    assert token.startswith("result.")
    end = time.monotonic() + 2
    while read(c, token) == "pending" and time.monotonic() < end:
        time.sleep(.005)
    assert json.loads(read(c, token + ".error")) == {"stage": "device", "code": "unconfigured"}


def test_clock_turns_pause_and_shutdown(running, monkeypatch):
    c = running
    calls = record_clock_sleeps(c, monkeypatch)
    console = Console(c, mount_io_devices=True)
    for name in ("clock_a", "clock_b"):
        clock = member(c, name)
        assert clock.caps.mode == "user" and clock.caps.tools == {"send_instruction"}
        assert "MEM" not in clock.caps.roots
    paths = []
    for _ in range(8):
        paths.append(active(c))
        c.advance_conversation()
    assert paths == ["clock_a", "clock_a", "clock_b", "clock_b"] * 2
    assert calls == [0.125] * 4
    a = member(c, "clock_a")
    assert a.user_batch.user_contents == ["back"]
    stranger = member(c, "maintainer")
    SendInstruction("wrong", stranger.uid, {"target": "clock_a", "content": "back"}).execute(c, stranger)
    assert a.user_batch.user_contents == ["back"]
    console.request_pause()
    c.interrupts.dispatch()
    assert c.active_conversation_id() == console.panel.uid
    assert c.ready_ids()[0] == a.uid
    assert calls == [0.125] * 4
    console.resume()
    c.advance_conversation()
    assert active(c) == "clock_a" and a.user_batch.user_contents == ["back"]
    assert calls == [0.125] * 4
    c.advance_conversation()
    assert member(c, "clock_b").user_batch.user_contents == ["out"]
    assert calls == [0.125] * 5
    console.request_shutdown()
    c.interrupts.dispatch()
    advance(c, lambda: c.read_power_state() == "off")
    assert not member(c, "clock_a") and not member(c, "clock_b")
    assert calls == [0.125] * 5


def test_run_loop_pauses_at_safe_point_then_shuts_down(running):
    c = running
    console = Console(c, mount_io_devices=True)
    ticks = []

    def observe(event):
        if (event["event_type"] == "send_instruction" and event["phase"] == "result"
                and event["source"]["path"] == "clock_b"):
            ticks.append(event["target"]["path"])
            if len(ticks) in (1, 3):
                console.request_pause()
        if len(ticks) > 4:
            c.request_stop()

    def await_panel(count):
        end = time.monotonic() + 5
        while time.monotonic() < end:
            if len(ticks) == count and c.active_conversation_id() == console.panel.uid:
                return
            time.sleep(.005)
        pytest.fail(f"panel did not pause after {count} ticks: {ticks}")

    c.events.add_observer(observe)
    worker = threading.Thread(target=c.run, daemon=True)
    worker.start()
    try:
        await_panel(1)
        console.resume()
        await_panel(3)
        console.request_shutdown()
        worker.join(5)
        assert not worker.is_alive()
        assert c.read_power_state() == "off"
        assert ticks == ["clock_a"] * 3
    finally:
        if worker.is_alive():
            c.request_stop()
            console.resume()
            worker.join(2)


@pytest.mark.parametrize("offset", [0, 1, 2, 3, "shutdown"])
def test_resume_keeps_a_single_clock(running, offset, tmp_path, monkeypatch):
    c = running
    record_clock_sleeps(c, monkeypatch)
    if offset == "shutdown":
        console = Console(c, mount_io_devices=True)
        console.request_shutdown()
        c.interrupts.dispatch()
        advance(c, lambda: c.read_power_state() == "off")
    else:
        for _ in range(offset):
            c.advance_conversation()
    old_handle = read(c, "describe")
    doc = snapshot(c)
    resumed = load_image(Core(), str(tmp_path / "host.json"), restore=True)
    resumed.lmu = NoLMU()
    restore(resumed, doc)
    restore_guest_roles(resumed)
    resumed.recovery = {"mode": "resume"}
    resumed._wake_resume()
    resumed.interrupts.dispatch()
    resumed_calls = record_clock_sleeps(resumed, monkeypatch)
    advance(resumed, lambda: active(resumed) in ("clock_a", "clock_b"))
    with pytest.raises(VMMemoryError, match="unknown_result"):
        read(resumed, old_handle)
    for _ in range(15):
        assert active(resumed) in ("clock_a", "clock_b")
        assert sum(len(member(resumed, n).user_batch.user_contents)
                   for n in ("clock_a", "clock_b")) == 1
        resumed.advance_conversation()
    assert resumed.read_power_state() == "on"
    assert len(resumed_calls) >= 6
    assert set(resumed_calls) == {0.125}


def register(c, handle, target="maintainer"):
    caller = member(c, "maintainer")
    CreateInstruction("cc", caller.uid, {
        "system_ref": "$MEM.sys.programs.host_wait", "para_ref": "$MEM.sys.para.host_wait",
        "member_name": "wait_1",
    }).execute(c, caller)
    assert member(c, "wait_1")
    ListenEventInstruction("le", caller.uid, {
        "action": "apply", "changes": [{
            "op": "add", "parent": "send_instruction.result", "name": "wait_1",
            "role": "observe", "handler_ref": "$MEM.sys.handlers.on_tick", "notify_to": "wait_1",
            "params": {"id": "job1", "handle": handle, "target": target},
        }],
    }).execute(c, caller)
    assert caller.user_batch.tool_responses[-1].content == "事件树已更新"
    caller.user_batch.tool_responses.clear()


@pytest.mark.parametrize("terminal", ["ready", "failed", "unknown_result", "missing_recipient"])
def test_waiter_polls_only_on_return_and_detaches(running, monkeypatch, terminal):
    c = running
    caller = member(c, "maintainer")
    handle = "result.sample"
    calls = []

    def status(path, context):
        assert path == ["result", "sample", "status"]
        calls.append(context.caller_uid)
        if len(calls) == 1:
            return "pending"
        if terminal == "unknown_result":
            raise VMMemoryError("unknown_result")
        return "ready" if terminal == "missing_recipient" else terminal

    monkeypatch.setattr(c.mem.devices["devices.host"], "resolve_path_with_context", status)
    register(c, handle, "absent" if terminal == "missing_recipient" else "maintainer")
    watcher = member(c, "wait_1")
    c.advance_conversation()
    assert c.is_dormant(watcher.uid)
    advance(c, lambda: len(calls) == 1)
    assert c.is_dormant(caller.uid)
    if terminal == "missing_recipient":
        advance(c, lambda: len(calls) == 2 and c.is_dormant(watcher.uid))
        assert "未送达" in watcher.messages[-1].content
    else:
        advance(c, lambda: not member(c, "wait_1"))
        assert len(caller.user_batch.user_contents) == 1
        assert json.loads(caller.user_batch.user_contents[0]) == {
            "id": "job1", "handle": handle, "status": terminal,
        }
    assert calls == [watcher.uid, watcher.uid]
    assert not any(node.get("name") == "wait_1" for node in c.events.tree.nodes)


def test_loopback_tls_catalog_read_pause_and_revocation(running, tmp_path, monkeypatch):
    """临时回环服务使用受控样本，既不读取实际进程表，也不向外发送请求。"""
    from host_info_service import server

    openssl = shutil.which("openssl")
    if not openssl:
        pytest.skip("temporary TLS certificate requires openssl")
    cert, key = tmp_path / "ca.pem", tmp_path / "key.pem"
    cfg = tmp_path / "openssl.cnf"
    cfg.write_text("[req]\ndistinguished_name=dn\n[dn]\n", encoding="ascii")
    subprocess.run([openssl, "req", "-config", str(cfg), "-x509", "-newkey", "rsa:2048",
                    "-nodes", "-days", "1", "-subj", "/CN=localhost", "-addext",
                    "subjectAltName=IP:127.0.0.1", "-out", str(cert), "-keyout", str(key)],
                   capture_output=True, check=True)
    policy = tmp_path / "policy.json"
    token = "TEST_client_credential_" + "a" * 24
    policy.write_text(json.dumps({token: ["process.count.v1"]}), encoding="utf-8")
    entered, release = threading.Event(), threading.Event()

    def sample(name):
        assert name == "process.count"
        entered.set()
        assert release.wait(2)
        return {"count": 137}

    monkeypatch.setattr(server.collectors, "collect", sample)
    c = running
    console = Console(c, mount_io_devices=True)

    def completed(handle, status="ready"):
        end = time.monotonic() + 5
        while read(c, handle) == "pending" and time.monotonic() < end:
            time.sleep(.005)
        assert read(c, handle) == status
        return json.loads(read(c, handle + (".data" if status == "ready" else ".error")))

    with server.HostInfoServer(0, cert, key, policy) as local:
        config = tmp_path / "client.json"
        config.write_text(json.dumps({"image": str(tmp_path / "host.json"), "devices": {"devices.host": {
            "port": local.server_address[1], "ca_file": str(cert), "token": token,
            "allow": ["process.count.v1", "system.info.v1"],
        }}}), encoding="utf-8")
        monkeypatch.setenv("AVM_HOST_INFO_CONFIG", str(config))
        thread = threading.Thread(target=local.serve_forever, args=(.01,), daemon=True)
        thread.start()
        try:
            directory = completed(read(c, "describe"))
            assert [item["command"] for item in directory["collectors"]] == ["read.process.count.v1"]
            handle = read(c, "read.process.count.v1")
            assert entered.wait(2)
            assert read(c, handle) == "pending"
            register(c, handle)
            console.request_pause()
            c.interrupts.dispatch()
            release.set()
            result = completed(handle)
            assert result["value"] == {"count": 137}
            assert c.active_conversation_id() == console.panel.uid
            assert c.is_dormant(member(c, "maintainer").uid)
            console.resume()
            c.advance_conversation()
            advance(c, lambda: not member(c, "wait_1"))
            notice = json.loads(member(c, "maintainer").user_batch.user_contents[0])
            assert notice == {"id": "job1", "status": "ready", "handle": handle}
            policy.write_text("{}", encoding="utf-8")
            assert completed(read(c, "describe"), "failed")["code"] == "auth_failed"
            assert completed(handle) == result
            checkpoint = json.dumps(snapshot(c))
            assert token not in checkpoint and str(cert) not in checkpoint
        finally:
            release.set()
            local.shutdown()
            thread.join(2)
