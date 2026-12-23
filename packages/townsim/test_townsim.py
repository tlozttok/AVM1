"""Offline: actual AVM Core, user capability and plm.command (no LLM)."""
import json
from pathlib import Path

from avm.core import Core, CreateInstruction, MemoryWriteInstruction, SendInstruction
from avm.image import _parse_node
from avm.types import MetaDict
from images.devices.pkg_repo import PackageRepoDevice

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


class NoLLM:
    def exec(self, *args, **kwargs):
        raise AssertionError("No real LLM in townsim tests")


def _call(core, conv, cls, args):
    conv.user_batch.tool_responses.clear()
    cls("test", conv.uid, args).execute(core, conv)
    return conv.user_batch.tool_responses[-1].content


def create(core, owner, name):
    response = _call(core, owner, CreateInstruction, {
        "system_ref": "$MEM.home.installed.townsim.program",
        "para_ref": "$MEM.para", "member_name": name
    })
    assert response.startswith("Success created:"), response
    conv = core.get_conversation_by_path(response.split(": ", 1)[1])
    reply = _call(core, owner, MemoryWriteInstruction, {
        "ref": "$MEM.control", "content": json.dumps({
            "action": "set_conversation_roots", "path": conv.path,
            "roots": {"app": "$MEM.home.installed.townsim"}
        })
    })
    assert reply.startswith("Success"), reply
    assert conv.caps.mode == "user"
    assert set(conv.caps.tools) == {"memory_read", "memory_write"}
    assert "MEM" not in conv.caps.roots
    return conv


def fresh():
    repo = PackageRepoDevice(root=str(ROOT))
    repo.set_value("packages/townsim")
    manifest = json.loads(repo.resolve_path(["manifest"]))
    assert manifest["name"] == "townsim"
    node_text = repo.resolve_path(["data"])
    node = json.loads(node_text)
    assert node["value"]["program"]["value"]["content"]["value"] == (HERE / "program.py").read_text(encoding="utf-8")
    core = Core()
    core.lmu = NoLLM()
    core.mem["home"] = MetaDict(data={"installed": MetaDict(data={"townsim": _parse_node(node, ["home", "installed", "townsim"], [])})})
    core.mem["para"] = MetaDict(data={"model": "plm.command"}, ctrl={"type":"para"})
    root = core.start("test", "", para_ref="$MEM.para")
    core.set_active(root.uid)
    return core, root, create(core, root, "town")


def send(core, conv, cmd):
    conv.append_user_message(cmd)
    if conv.uid in core.dormant_ids():
        core.remove_dormant(conv.uid)
    for _ in range(20):
        if conv.uid in core.dormant_ids():
            return json.loads(conv.messages[-1].content)
        core.set_active(conv.uid)
        core.advance_conversation()
    raise AssertionError("townsim did not become dormant")


def test_simulation_with_actual_plm():
    core, root, town = fresh()
    first = send(core, town, "status")
    assert first["ok"] and first["day"] == 0 and first["totals"]["coin"] == 76
    assert send(core, town, "plan lin work")["ok"]
    assert send(core, town, "plan qiao work")["ok"]
    assert send(core, town, "plan wen buy food 2")["ok"]
    next_ = send(core, town, "advance 1")
    assert next_["ok"] and next_["day"] == 1 and next_["plans"] == {}
    assert next_["citizens"]["lin"]["food"] == 7
    assert next_["citizens"]["qiao"]["wood"] == 5
    assert next_["citizens"]["wen"]["food"] == 4
    assert next_["market"]["food"] == 10
    assert next_["totals"]["coin"] == 76
    assert send(core, town, "plan qiao build")["ok"]
    two = send(core, town, "advance 1")
    assert two["citizens"]["qiao"]["shelter"] and two["citizens"]["qiao"]["wood"] == 1
    assert send(core, town, "log 2")["days"][0]["day"] == 1
    five = send(core, town, "advance 5")
    assert five["day"] == 7
    assert five["days"][2]["weather"] == ["drought"]
    assert five["days"][4]["weather"] == ["storm"]
    assert five["totals"]["coin"] == 76
    assert all(p[k] >= 0 for p in five["citizens"].values() for k in ["food", "wood", "coin", "hunger"])
    assert send(core, town, "status")["day"] == 7


def test_wrong_input_and_failures_do_not_corrupt_state():
    core, root, town = fresh()
    first = send(core, town, "status")
    for cmd in ["advance 0", "advance 1000000000000", "plan root work", "plan lin buy wood -2", "plan lin move nowhere", "reset"]:
        assert not send(core, town, cmd)["ok"], cmd
        assert send(core, town, "status") == first
    assert send(core, town, "plan lin buy wood 10")["ok"]
    result = send(core, town, "advance 1")
    failed = result["days"][0]["events"][0]
    assert failed["resident"] == "lin" and not failed["success"]
    assert result["citizens"]["lin"]["wood"] == 0
    assert result["citizens"]["lin"]["coin"] == 8
    assert result["totals"]["coin"] == 76
    assert send(core, town, "reset CONFIRM")["ok"]
    assert send(core, town, "status") == first


def test_recreation_and_reproducibility():
    c1, r1, t1 = fresh()
    c2, r2, t2 = fresh()
    commands = ["plan lin rest", "advance 9", "plan qiao sell wood 1", "advance 6"]
    for cmd in commands:
        assert send(c1, t1, cmd) == send(c2, t2, cmd)
    state = send(c1, t1, "status")
    # New process instance reads same persisted app memory.
    tnew = create(c1, r1, "town_reopen")
    assert send(c1, tnew, "status") == state
    assert send(c1, tnew, "advance 1")["day"] == state["day"] + 1
