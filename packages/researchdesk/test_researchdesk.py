"""Offline package smoke test against actual native AVM Core + CommandPLM."""
import json
from pathlib import Path

import pytest

from avm.core import Core
from avm.image import _parse_node
from avm.instructions import CreateInstruction, MemoryReadInstruction, MemoryWriteInstruction, SendInstruction
from avm.types import MetaDict
from images.devices.pkg_repo import PackageRepoDevice

HERE = Path(__file__).resolve().parent
BASE = "$MEM.home.installed.researchdesk"


class NoLMU:
    def exec(self, *args, **kwargs):
        raise AssertionError("No real LLM calls allowed in this test")


def _invoke(core, actor, instruction, args):
    actor.user_batch.tool_responses.clear()
    instruction("test-call", actor.uid, args).execute(core, actor)
    return actor.user_batch.tool_responses[-1].content


def _create(core, parent, name):
    out = _invoke(core, parent, CreateInstruction, {
        "system_ref":BASE + ".program", "para_ref":"$MEM.params","member_name":name
    })
    assert out.startswith("Success created: "), out
    child = core.get_conversation_by_path(out.split(": ", 1)[1])
    assert child.caps.mode == "user"
    assert child.caps.tools == frozenset({"memory_read","memory_write"})
    assert "MEM" not in child.caps.roots
    assert "app" not in child.caps.roots
    response = _invoke(core,parent,MemoryWriteInstruction, {
        "ref":"$MEM.control","content":json.dumps({
            "action":"set_conversation_roots","path":child.path,
            "roots":{"app":BASE}
        })
    })
    assert response.startswith("Success"), response
    assert child.caps.roots["app"] == ("home","installed","researchdesk")
    return child


@pytest.fixture
def vm():
    repo = PackageRepoDevice(root=str(HERE.parents[1]))
    repo.set_value("packages/researchdesk")
    manifest = json.loads(repo.resolve_path(["manifest"]))
    assert manifest["avm_entry"] == "program" and manifest["name"] == HERE.name
    assert manifest["avm_runtime"] == "command"
    data = json.loads(repo.resolve_path(["data"]))
    assert data["value"]["program"]["value"]["content"]["value"] == (HERE/"program.py").read_text(encoding="utf-8")
    core = Core()
    core.lmu = NoLMU()
    marker = {}
    node = _parse_node(data, ["home","installed","researchdesk"], marker)
    assert not marker
    core.mem["home"] = MetaDict(data={"installed":MetaDict(data={"researchdesk":node})})
    core.mem["params"] = MetaDict(data={"model":"plm.command"},ctrl={"type":"para"})
    parent = core.start("no LLM", "never execute", "$MEM.params")
    core.restore_schedule(core.active_conversation_id(), [], core.dormant_ids())
    core.set_active(parent.uid)
    child = _create(core,parent,"researchdesk")
    return core,parent,child


def send(vm, spec):
    core,parent,child = vm
    cursor = len(child.messages)
    content = spec if isinstance(spec,str) else json.dumps(spec,ensure_ascii=False)
    core.set_active(parent.uid)
    result = _invoke(core,parent,SendInstruction,{"target":child.path,"content":content})
    assert not result.startswith(("Error:","Illegal:")), result
    for _ in range(25):
        if child.uid in core.dormant_ids():
            break
        core.set_active(child.uid)
        core.advance_conversation()
    else:
        raise AssertionError("program did not become dormant")
    raw = next(m.content for m in reversed(child.messages[cursor:]) if m.role == "assistant" and m.content)
    return json.loads(raw)


def state(vm):
    return json.loads(vm[0].mem["home"]["installed"]["researchdesk"]["state"])


def test_actual_research_workflow(vm):
    assert send(vm,"help")["name"] == "researchdesk"
    p = send(vm, {"action":"project_add","title":"Event wakeup","question":"Does event wakeup reduce calls?"})
    assert p["ok"] and p["record"]["id"] == "P1"
    e = send(vm, {"action":"evidence_add","project":"P1","source_type":"observation",
        "locator":"experiment/log/2026-12-23","summary":"Baseline: 12 calls",
        "limitations":"Single run"})
    assert e["record"]["id"] == "E2" and e["record"]["provenance"] == "operator_supplied_unverified"
    h = send(vm, {"action":"hypothesis_add","project":"P1","claim":"Wakeup reduces calls",
        "test":"Compare calls in equal workload","falsifier":"No reduction","basis":["E2"]})
    assert h["record"]["id"] == "H3"
    x = send(vm, {"action":"experiment_plan","project":"P1","hypothesis":"H3",
        "title":"Replay same workload","method":"Run identical workload",
        "comparison":"polling baseline vs event notification","metric":"model calls",
        "expected":"below 12"})
    assert x["record"]["id"] == "X4" and x["record"]["status"] == "planned"
    s1 = send(vm, {"action":"summary","project":"P1"})
    assert s1["summary"]["pending_experiments"][0]["id"] == "X4"
    r = send(vm, {"action":"experiment_result","project":"P1","experiment":"X4",
        "outcome":"observed","observation":"5 calls","deviation":"None reported","evidence":["E2"]})
    assert r["record"]["expected"] == "below 12"
    assert r["record"]["status"] == "recorded"
    review = send(vm, {"action":"review_add","project":"P1","hypothesis":"H3",
        "verdict":"supports","experiments":["X4"],"support":["E2"],"reasoning":"5 less than 12",
        "alternative":"Queue timing differs","next_check":"Repeat 10 times","reviewer":"A"})
    assert review["record"]["id"] == "R5"
    c = send(vm, {"action":"conclusion_add","project":"P1","reviews":["R5"],
        "statement":"Preliminary reduction","uncertainty":"One unreplicated run","next_step":"Replication"})
    assert c["record"]["id"] == "C6" and c["record"]["status"] == "provisional"
    s2 = send(vm, {"action":"summary","project":"P1"})["summary"]
    assert s2["pending_experiments"] == [] and s2["hypotheses"][0]["latest_verdict"] == "supports"
    assert s2["revision"] == 7
    found = send(vm, {"action":"search","query":"replay","project":"P1"})
    assert found["total"] == 1 and found["records"][0]["id"] == "X4"
    assert len(send(vm, {"action":"export","project":"P1"})["records"]) == 6
    core,parent,child = vm
    newer = _create(core,parent,"researchdesk2")
    assert send((core,parent,newer), {"action":"get","id":"C6"})["record"]["statement"] == "Preliminary reduction"


def test_validation_and_root_boundary(vm):
    assert send(vm, {"action":"project_add","title":"P one","question":"Q"})["ok"]
    assert send(vm, {"action":"project_add","title":"P two","question":"Q"})["ok"]
    ev = send(vm, {"action":"evidence_add","project":"P1","source_type":"note",
         "locator":"manual","summary":"observation","limitations":"unverified"})
    assert ev["record"]["id"] == "E3"
    before = state(vm)
    for spec in [
        {"action":"hypothesis_add","project":"P2","claim":"H","test":"T","falsifier":"F","basis":["E3"]},
        {"action":"project_add","title":"Late","question":"Q","expected_revision":0},
        {"action":"conclusion_add","project":"P1","reviews":[],"statement":"C","uncertainty":"U","next_step":"N"},
        {"action":"experiment_result","project":"P1","experiment":"E3","outcome":"observed","observation":"O","deviation":"D"},
        {"action":"list","limit":True},
        "not valid json",
    ]:
        assert not send(vm,spec)["ok"], spec
        assert state(vm) == before
    core,parent,child = vm
    forbidden = _invoke(core,child,MemoryReadInstruction,{"ref":"$MEM.home.installed.researchdesk.state"})
    assert forbidden.startswith(("Error:","Illegal:")), forbidden
    assert state(vm) == before
