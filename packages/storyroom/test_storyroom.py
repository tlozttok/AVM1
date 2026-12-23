"""Offline AVM Core + native PackageRepoDevice and PLM.command integration."""
import json
from pathlib import Path

from avm.core import Core
from avm.image import _parse_node
from avm.instructions import (CreateInstruction, MemoryReadInstruction, MemoryWriteInstruction, SendInstruction)
from avm.types import MetaDict
from images.devices.pkg_repo import PackageRepoDevice

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]


class NeverLLM:
    def exec(self, *args, **kwargs):
        raise AssertionError("Unexpected real model execution")


class Harness:
    def __init__(self):
        repo = PackageRepoDevice(root=str(ROOT))
        repo.set_value("packages/storyroom")
        self.manifest = json.loads(repo.resolve_path(["manifest"]))
        installed = _parse_node(json.loads(repo.resolve_path(["data"])), ["home","installed","storyroom"], [])
        self.core = core = Core()
        core.lmu = NeverLLM()
        self.app = installed
        core.mem["home"] = MetaDict(data={"installed": MetaDict(data={"storyroom": installed})})
        core.mem["params"] = MetaDict(data={"model":"plm.command"},ctrl={"type":"para"})
        self.root = root = core.start("unused offline operator", "unused", "$MEM.params")
        core.restore_schedule(root.uid, [], [])
        CreateInstruction("create",root.uid,{
            "system_ref":"$MEM.home.installed.storyroom.program", "para_ref":"$MEM.params",
            "member_name":"storyroom_test",
        }).execute(core,root)
        reply = root.user_batch.tool_responses[-1].content
        assert reply.startswith("Success created: "), reply
        self.child = core.get_conversation_by_path(reply.split(": ",1)[1])
        root.user_batch.tool_responses.clear()
        MemoryWriteInstruction("grant",root.uid,{"ref":"$MEM.control","content":json.dumps({
            "action":"set_conversation_roots", "path":self.child.path,
            "roots":{"app":"$MEM.home.installed.storyroom"},
        })}).execute(core,root)
        assert root.user_batch.tool_responses[-1].content == "Success set: $MEM.control"
        assert self.child.caps.mode == "user"
        assert set(self.child.caps.tools) == {"memory_read","memory_write"}
        root.user_batch.tool_responses.clear()

    def cmd(self, op, **kwargs):
        core, root, child = self.core, self.root, self.child
        content = json.dumps({"op":op,**kwargs},ensure_ascii=False)
        core.restore_schedule(root.uid, [], [child.uid])
        SendInstruction("send",root.uid,{"target":child.path,"content":content}).execute(core,root)
        assert child.uid in core.ready_ids()
        root.user_batch.tool_responses.clear()
        # Actual Core scheduler and PLM executor: operator remains outside model calls.
        core.restore_schedule(child.uid, [], [root.uid])
        for _ in range(10):
            if core.active_conversation_id() != child.uid:
                break
            core.advance_conversation()
        else:
            raise AssertionError("command did not become dormant")
        assert child.uid in core.dormant_ids()
        content = child.messages[-1].content
        return json.loads(content)

    def state(self):
        return json.loads(str(self.app["state"]))


def test_native_package_and_source():
    h = Harness()
    assert h.manifest["avm_entry"] == "program"
    assert h.manifest["avm_runtime"] == "command"
    assert str(h.app["program"]["content"]) == (PKG/"program.py").read_text(encoding="utf-8")
    assert h.cmd("help")["ok"] is True
    read = MemoryReadInstruction("deny", h.child.uid, {"ref":"$MEM.home.installed.storyroom.state"})
    read.execute(h.core,h.child)
    assert h.child.user_batch.tool_responses[-1].content.startswith(("Error:","Illegal:"))
    h.child.user_batch.tool_responses.clear()


def test_scene_facts_and_persistence():
    h = Harness()
    traveler = h.cmd("packet",actor="traveler")
    assert traveler["turn"] == 0 and traveler["known_facts"] == {}
    assert "灰环星港 D-17" not in json.dumps(traveler,ensure_ascii=False)
    assert h.cmd("packet",actor="ship_ai")["known_facts"]["last_dock"].startswith("上次")
    assert not h.cmd("act",actor="traveler",action="release")["ok"]
    assert not h.cmd("act",actor="ship_ai",action="release")["ok"]
    assert not h.cmd("tell",actor="traveler",to="ship_ai",fact="last_dock")["ok"]
    assert not h.cmd("say",actor="traveler",to="companion",text="hello")["ok"]
    assert h.state()["turn"] == 0
    assert h.cmd("act",actor="traveler",action="inspect_console",expected_turn=0)["ok"]
    assert not h.cmd("act",actor="traveler",action="verify_safe",expected_turn=0)["ok"]
    assert h.cmd("act",actor="traveler",action="verify_safe",expected_turn=1)["ok"]
    assert h.cmd("act",actor="traveler",action="restore_air",expected_turn=2)["ok"]
    assert h.cmd("tell",actor="ship_ai",to="traveler",fact="last_dock",expected_turn=3)["ok"]
    assert "last_dock" in h.cmd("look",actor="traveler")["known_facts"]
    assert "last_dock" not in h.cmd("look",actor="companion")["known_facts"]
    assert h.cmd("act",actor="ship_ai",action="release",expected_turn=4)["ok"]
    assert h.cmd("act",actor="ship_ai",action="navigate",expected_turn=5)["ok"]
    assert h.cmd("look",actor="traveler")["room"] == "dock"
    assert h.cmd("look",actor="companion")["room"] == "dock"
    events = h.cmd("history",actor="companion")["events"]
    assert [e["turn"] for e in events] == [5,6]
    assert h.state()["turn"] == 6
    assert not h.cmd("new")["ok"]
    assert h.state()["turn"] == 6


def test_new_custom_validation_and_bounded_history():
    h = Harness()
    w = json.loads(str(h.app["template"]))
    old = h.state()
    w["actions"]["release"]["move"]["companion"]="missing"
    assert not h.cmd("new",confirm=True,world=w)["ok"]
    assert h.state() == old
    w = json.loads(str(h.app["template"]))
    w["title"]="测试场景"
    assert h.cmd("new",confirm=True,world=w)["world"] == "测试场景"
    assert h.cmd("say",actor="traveler",to="ship_ai",text="未验证陈述")["ok"]
    assert h.cmd("look",actor="ship_ai")["known_facts"] == {k:w["facts"][k] for k in w["actors"]["ship_ai"]["knows"]}
    assert h.cmd("history",actor="companion")["events"] == []
    assert h.cmd("new",confirm=True)["world"] == "静默星港：失踪航线"
    assert h.state()["turn"] == 0


def test_bounded_history_with_real_turns():
    h = Harness()
    for i in range(82):
        r = h.cmd("say",actor="traveler",to="ship_ai",text="line "+str(i),expected_turn=i)
        assert r["ok"] and r["turn"] == i+1
    events = h.cmd("history",actor="traveler")["events"]
    assert len(events) == 80
    assert events[0]["turn"] == 3 and events[-1]["turn"] == 82
    assert h.cmd("history",actor="companion")["events"] == []
    assert len(h.state()["history"]) == 80
