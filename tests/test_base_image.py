"""base 母板镜像的冒烟测试（MockLMU / 无 LLM 调用）。

验收（空闲与关机按作者 2026-11-11 的口径重写）：
1. 冷启动：boot 角色已删除；空闲时执行权交给宿主面板对话
   （cid -1，阻塞等操作员），不是 Core 自己等待，也不读任何
   `$MEM.sys.idle.state` 之类节点；
2. init 在无对话启动时拉起 maintainer；
3. 面板写入：面板对话的普通写入进日志、可重放，快照 + 日志尾部恢复后仍在；
4. 设备装载入口：经 device_loader 装入临时设备，日志重放后设备仍在；
5. 无阻塞：base 的程序里都没有 `$MEM.inputs.next` 阻塞读；
6. 约定清理：base 不再有 inbox / idle.state / power.request 节点；
7. 分区与设备集合：mem 只有 sys / device_loader / AVMRepo / pkgrepo / inputs /
   outputs / manual；para 在 sys.para；
8. 示例 settingup：$MEM.sys.programs.assistant 的提示词按作者原文，para 可改模型；
9. 说明手册：manual.md 逐字进 sys.manual（作者前言）；$MEM.manual 是技术手册设备。
"""

import hashlib
import json
import os
import threading
import time

import pytest

from avm.console import Console, OperatorChannel
from avm.core import Core, PANEL_UID
from avm.instructions import CloseInstruction, CreateInstruction, MemoryReadInstruction
from avm.exceptions import MemoryTypeError
from avm.image import load_image
from avm.persistence.snapshot import snapshot

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_IMAGE = os.path.join(REPO, "images", "base", "base.json")
PY_PARA = {
    "kind": "dict", "ctrl": {"type": "para"},
    "value": {"provider": {"kind": "str", "value": "default"}, "model": {"kind": "str", "value": "plm.python"}},
}


class NoLMU:
    """base 的 Python 程序不应调用 LLM；被调用即失败。"""

    def exec(self, conv, para):
        raise AssertionError("base 冒烟不应调用 LLM")


def prepared_image(tmp_path, *, mutate=None):
    """复制 base 镜像到 tmp，把设备文件改成绝对路径；可再改 mem。"""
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


def load_core(image_path, journal=False):
    if journal and os.path.abspath(image_path) == os.path.abspath(BASE_IMAGE):
        raise AssertionError(
            "测试不能给真实 base 镜像挂 journal：会写进 images/base/out/；"
            "用 prepared_image(tmp_path) 复制一份"
        )
    core = load_image(Core(), image_path)
    core.lmu = NoLMU()
    if journal:
        core.attach_journal(core.journal_path)
    return core


def start_run(core):
    """在后台线程跑 Core.run（空闲时会停在面板对话的阻塞推理里）。"""
    errors = []

    def target():
        try:
            core.run()
        except BaseException as e:  # noqa: BLE001 - 测试要把内核异常带回主线程
            errors.append(e)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, errors


def wait_for(predicate, timeout=10, message="条件没有满足"):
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


def boot_cold(core):
    """手动推进冷启动：init → boot，不进入 Core.run 的调度循环。

    每个 `advance_conversation` 只执行程序里的一次工具调用，boot 程序有很多次
    （读状态、建服务、写报告、写 outbox），所以要一直推进到没有活跃对话为止。
    """
    if core.active_conversation_id() is None:
        core._pick_next_active()
    for _ in range(500):
        if core.active_conversation_id() is None:
            break
        core.advance_conversation()
    assert core.active_conversation_id() is None, "冷启动程序没有在合理回合内结束"


def _panel_actions(core, channel, panel, actions):
    """让保留对话把一批动作跑完（批里要带 end，否则它会阻塞等下一个动作）。"""
    channel.submit_actions(actions)
    if panel.uid in core.dormant_ids():
        core.remove_dormant(panel.uid)
    core.set_active(panel.uid)
    for _ in range(20):
        if core.active_conversation_id() != panel.uid:
            return
        core.advance_conversation()
    raise AssertionError("保留对话没有让出执行权")


def _panel_write(core, channel, panel, content):
    _panel_actions(core, channel, panel, [
        {"tool": "memory_write",
         "arguments": {"ref": "$MEM.sys.manual", "content": content}},
        {"end": True},
    ])


def test_cold_boot_and_idle_is_panel_blocking():
    core = load_core(BASE_IMAGE)
    console = Console(core, mount_io_devices=True)
    thread, errors = start_run(core)
    try:
        wait_for(lambda: core.active_conversation_id() == console.panel.uid,
                 message="空闲时执行权没有交给面板对话")
        assert thread.is_alive(), "面板对话阻塞保持活跃，宿主应保持运行"
        assert not errors

        by_name = {c.name: c for c in core._live_by_uid.values()}
        assert set(core._live_by_uid) == {PANEL_UID} | {c.uid for c in by_name.values() if c.name != "panel"}
        assert {"init", "guest-resume", "guest-shutdown", "maintainer"} <= set(by_name)
        assert core.guest_roles == {
            "resume": {"uid": by_name["guest-resume"].uid,
                       "entry": "yield from resume()", "kind": "python"},
            "shutdown": {"uid": by_name["guest-shutdown"].uid,
                         "entry": "yield from shutdown()", "kind": "python"},
        }
        assert "idle" not in core.guest_roles
        assert core.interrupts.vectors["idle"] == console.panel.uid
        assert core.interrupts.vectors["shutdown"] == by_name["guest-shutdown"].uid
        assert by_name["init"].uid in core.dormant_ids()
        # init 冷启动安装了 memory_read 最终处理器（AVMRepo 只放行 maintainer）。
        slot = core.events.finalizers.slots.get(("request", "memory_read", None))
        assert slot and slot["handler_ref"] == "$MEM.sys.handlers.avmrepo_policy"
        # 手册是镜像预置的普通 str 节点。
        with open(os.path.join(os.path.dirname(BASE_IMAGE), "manual.md"),
                  encoding="utf-8") as f:
            manual = f.read()
        assert core.unwrap("$MEM.sys.manual", for_llm=False) == manual
    finally:
        stop_run(core, thread, console)
    assert errors == []


def test_path_close_and_uid_retirement(tmp_path):
    """close 用规范路径；关闭后旧 uid 不回收，新对话获得新 uid。"""
    core = load_core(prepared_image(tmp_path), journal=True)
    boot_cold(core)
    init = next(c for c in core._live_by_uid.values() if c.name == "init")
    init_uid, init_path = init.uid, init.path
    maint = next(c for c in core._live_by_uid.values() if c.name == "maintainer")
    assert maint.uid and core.get_conversation_by_uid(maint.uid) is maint

    CloseInstruction("cl", init.uid, {"target": maint.path}).execute(core, init)
    assert core.get_conversation(maint.uid) is None
    assert core.is_finished(maint.uid)
    assert core.get_conversation_by_uid(maint.uid) is None
    response = init.user_batch.tool_responses[-1].content
    assert "已关闭" in response and maint.path in response and "cid" not in response

    # 历史设备以日志为权威：路径入口可用，且不暴露内部 uid。
    recent = core.unwrap("$MEM.history.recent", for_llm=False)
    assert json.loads(recent) == [] and init_uid not in recent

    CreateInstruction("cc", init.uid, {
        "system_ref": "$MEM.sys.programs.builder",
        "para_ref": "$MEM.sys.para.builder",
        "member_name": "builder",
    }).execute(core, init)
    new = core.get_conversation_by_path("builder")
    assert new is not None and new.name == "builder"
    assert new.uid != maint.uid and new.uid != init_uid


def test_avmrepo_only_maintainer_can_read():
    """init 安装的最终处理器：AVMRepo 只对路径 maintainer 的对话开放。"""
    core = load_core(BASE_IMAGE)
    boot_cold(core)
    init = next(c for c in core._live_by_uid.values() if c.name == "init")
    maint = next(c for c in core._live_by_uid.values() if c.name == "maintainer")
    MemoryReadInstruction("r-maint", maint.uid, {"ref": "$MEM.AVMRepo"}).execute(core, maint)
    assert "AVMRepo" in str(maint.user_batch.tool_responses[-1])
    MemoryReadInstruction("r-init", init.uid, {"ref": "$MEM.AVMRepo"}).execute(core, init)
    assert "只允许 maintainer" in str(init.user_batch.tool_responses[-1])
    # 显示名相同但路径不同的对话不能借名字绕过：策略认路径 maintainer。
    clone = core.start("sys", "clone")
    clone.name = "maintainer"
    MemoryReadInstruction("r-clone", clone.uid, {"ref": "$MEM.AVMRepo"}).execute(core, clone)
    assert "只允许 maintainer" in str(clone.user_batch.tool_responses[-1])
    assert maint.path == "maintainer"


def test_panel_write_is_journaled_and_replayable(tmp_path):
    image = prepared_image(tmp_path)
    core = load_core(image, journal=True)
    boot_cold(core)

    channel = OperatorChannel()
    panel = core.bind_console_conversation(channel, para_ref="$MEM.sys.para.python")
    _panel_write(core, channel, panel, "panel-写入")

    restored = load_core(image, journal=True)
    assert restored.replay_journal() >= 1
    assert restored.unwrap("$MEM.sys.manual", for_llm=False) == "panel-写入"


def test_panel_write_survives_snapshot_and_journal_tail(tmp_path):
    """面板写入可重放：快照 + 日志尾部恢复后内容一致，保留对话仍隐藏。"""
    image = prepared_image(tmp_path)
    core = load_core(image, journal=True)
    boot_cold(core)

    channel = OperatorChannel()
    panel = core.bind_console_conversation(channel, para_ref="$MEM.sys.para.python")
    _panel_write(core, channel, panel, "first")

    snap_path = tmp_path / "snap.json"
    snap_path.write_text(
        json.dumps(snapshot(core), ensure_ascii=False), encoding="utf-8")
    _panel_write(core, channel, panel, "second")

    restored = load_core(image, journal=True)
    restored.restore_from(str(snap_path))
    assert restored.replay_journal() >= 1

    assert restored.unwrap("$MEM.sys.manual", for_llm=False) == "second"
    conv = restored.get_conversation(PANEL_UID)
    assert conv is not None
    assert conv.attrs.get("host") == "console" and conv.attrs.get("hidden") == "1"
    assert restored.is_hidden_uid(PANEL_UID)
    assert f"path={panel.path}" not in restored.unwrap("$MEM.conversations")


def test_device_loader_mounts_device_and_replay_keeps_it(tmp_path):
    device_source = tmp_path / "echo_dev.py"
    device_source.write_text(
        "from avm.memory_device import MemoryDevice\n"
        "class EchoDevice(MemoryDevice):\n"
        "    def __init__(self, value=''):\n"
        "        self._value = str(value)\n"
        "    def pretend_as_type(self):\n"
        "        return 'str'\n"
        "    def to_llm_string(self):\n"
        "        return self._value\n"
        "    def set_value(self, value):\n"
        "        self._value = str(value)\n",
        encoding="utf-8",
    )
    image = prepared_image(tmp_path)
    core = load_core(image, journal=True)
    boot_cold(core)

    request = json.dumps({
        "file": str(device_source),
        "class": "EchoDevice",
        "args": {"value": "初始"},
    })
    channel = OperatorChannel()
    panel = core.bind_console_conversation(channel, para_ref="$MEM.sys.para.python")
    _panel_actions(core, channel, panel, [
        {"tool": "memory_write",
         "arguments": {"ref": "$MEM.device_loader.request.echo", "content": request}},
        {"end": True},
    ])
    assert "echo" not in core.mem._devices, "申请阶段不应挂载"

    loader = core.mem.mounted_devices()["device_loader"]
    approve = [a for a in loader.debug_actions()
               if a.get("name") == "批准装载 echo"][0]
    approve["run"]({})
    assert "echo" not in core.mem._devices, "批准阶段不应挂载"

    _panel_actions(core, channel, panel, [
        {"tool": "memory_write",
         "arguments": {"ref": "$MEM.device_loader.resume.echo", "content": ""}},
        {"end": True},
    ])
    assert "echo" in core.mem._devices
    with open(device_source, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert core.device_specs["echo"]["sha256"] == digest
    assert core.device_specs["echo"]["approved_sha256"] == digest
    assert core.device_specs["echo"]["approved_via"] == "panel-device-action"

    restored = load_image(Core(), image)
    restored.attach_journal(restored.journal_path)
    restored.replay_journal()
    assert "echo" in restored.mem._devices
    assert "echo" in restored.device_specs


def test_base_manual_is_preloaded():
    """手册逐字进 sys.manual；boot 角色不存在，init 不复制。"""
    with open(BASE_IMAGE, encoding="utf-8") as f:
        image = json.load(f)
    with open(os.path.join(os.path.dirname(BASE_IMAGE), "manual.md"),
              encoding="utf-8") as f:
        manual = f.read()
    sys_mem = image["mem"]["sys"]["value"]
    assert sys_mem["manual"] == {"kind": "str", "value": manual}
    assert "boot" not in sys_mem
    assert "manual" not in sys_mem["handbook"]["value"] or "sys.manual" in sys_mem["handbook"]["value"]


def test_base_programs_have_no_blocking_input_read():
    with open(BASE_IMAGE, encoding="utf-8") as f:
        image = json.load(f)
    programs = image["mem"]["sys"]["value"]["programs"]["value"]
    assert set(programs) == {"init", "resume", "supervisor", "builder", "assistant", "maintainer"}
    for name, node in programs.items():
        content = node["value"]["content"]["value"]
        assert "$MEM.inputs.next" not in content, f"程序 {name} 含阻塞读"


def test_base_assistant_settingup_example():
    """示例 settingup：提示词按作者原文，模型档位可改，节点可被 create_cmd 使用。"""
    with open(BASE_IMAGE, encoding="utf-8") as f:
        image = json.load(f)
    programs = image["mem"]["sys"]["value"]["programs"]["value"]
    node = programs["assistant"]
    assert node["ctrl"] == {"type": "settingup"}
    assert node["value"]["name"] == {"kind": "str", "value": "assistant"}
    # 提示词由作者重写，base 只留空节点占位。
    assert node["value"]["content"] == {"kind": "str", "value": ""}
    para = image["mem"]["sys"]["value"]["para"]["value"]["assistant"]
    assert para["ctrl"] == {"type": "para"}
    assert isinstance(para["value"]["model"]["value"], str)
    assert para["value"]["model"]["value"]

    maint = programs["maintainer"]
    assert maint["ctrl"] == {"type": "settingup"}
    assert maint["value"]["name"] == {"kind": "str", "value": "maintainer"}
    assert "底层原理" in maint["value"]["content"]["value"]
    assert "$MEM.AVMRepo" in maint["value"]["content"]["value"]
    maint_para = image["mem"]["sys"]["value"]["para"]["value"]["maintainer"]
    assert maint_para["ctrl"] == {"type": "para"}


def test_base_image_drops_old_os_conventions():
    with open(BASE_IMAGE, encoding="utf-8") as f:
        image = json.load(f)
    sys_mem = image["mem"]["sys"]["value"]
    assert "inbox" not in sys_mem, "输入路径已冻结：base 不预置 inbox"
    assert "idle" not in sys_mem, "空闲由宿主面板承担：base 不预置 idle 约定节点"
    assert "request" not in sys_mem["power"]["value"], "关机走中断：不再有 power.request"
    assert "state" in sys_mem["power"]["value"]
    assert image["meta"]["guest_programs"] == {
        "resume": "$MEM.sys.programs.resume",
        "shutdown": "$MEM.sys.programs.supervisor",
    }


def test_base_image_mem_partitions_and_device_loader():
    with open(BASE_IMAGE, encoding="utf-8") as f:
        image = json.load(f)
    # 包机制归 OS：base 的 mem 只有这些分区，不再有包与安装记录的空分区；
    # pkgrepo 是 OS 的包接入设备（只读，装载/安装归 OS）。
    assert set(image["mem"]) == {
        "sys", "device_loader",
        "AVMRepo", "pkgrepo", "inputs", "outputs", "manual",
    }
    assert image["mem"]["device_loader"] == {"kind": "device"}
    assert image["mem"]["pkgrepo"] == {"kind": "device"}
    devices = {dev["path"]: dev for dev in image["devices"]}
    assert set(devices) == {
        "device_loader", "AVMRepo", "pkgrepo", "inputs", "outputs", "manual"}
    entry = devices["device_loader"]
    assert entry["file"] == "../devices/device_loader.py"
    assert entry["class"] == "DeviceLoader"
    assert entry["args"] == {}
    pkg_entry = devices["pkgrepo"]
    assert pkg_entry["file"] == "../devices/pkg_repo.py"
    assert pkg_entry["class"] == "PackageRepoDevice"
    assert pkg_entry["args"] == {}
    manual_entry = devices["manual"]
    assert manual_entry["file"] == "../devices/manual.py"
    assert manual_entry["class"] == "ManualDevice"
    assert manual_entry["args"] == {}


def test_base_manual_device_serves_index_chapters_and_search():
    """$MEM.manual 是技术手册设备：索引、整章、搜索；只读。"""
    core = load_core(BASE_IMAGE)
    index = core.unwrap("$MEM.manual", for_llm=True)
    assert "AVM 手册" in index
    assert "memory" in index and "events" in index

    chapter = core.unwrap("$MEM.manual.start", for_llm=True)
    assert chapter.startswith("# 从这里开始")
    assert "memory_make" in chapter

    found = core.unwrap('$MEM.manual.find."memory_make"', for_llm=True)
    assert "处" in found and "memory" in found

    with pytest.raises(MemoryTypeError):
        core.mem.set("$MEM.manual", "x")
