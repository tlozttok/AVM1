"""从 AVM 包仓库读 data，建受限对话，跑真实 Core/CommandPLM/内存工具；禁用 LLM。"""
import json
from pathlib import Path
import pytest
from avm.core import Core, _build_conversation
from avm.memory_codec import deserialize_node
from avm.types import MetaDict
from images.devices.pkg_repo import PackageRepoDevice

HERE=Path(__file__).resolve().parent
class NoModel:
    def exec(self,*args,**kwargs):
        raise AssertionError("no model calls allowed")

@pytest.fixture
def board():
    repo=PackageRepoDevice(root=str(HERE.parent))
    repo.set_value("discussionboard")
    manifest=json.loads(repo.resolve_path(["manifest"]))
    assert manifest["avm_entry"]=="program" and manifest["avm_runtime"]=="command"
    data=json.loads(repo.resolve_path(["data"]))
    assert data["value"]["program"]["value"]["content"]["value"]==(HERE/"program.py").read_text(encoding="utf-8")
    c=Core()
    c.lmu=NoModel()
    c.mem["board"]=deserialize_node(data)
    c.mem["par"]=MetaDict(data={"model":"plm.command"},ctrl={"type":"para"})
    parent=c.start("parent","idle","$MEM.par")
    child=_build_conversation(c,"$MEM.board.program","$MEM.par",parent=parent,is_sub=False,space=parent.caps.space())
    assert child.caps.mode=="user" and set(child.caps.tools)=={"memory_read","memory_write"}
    c.set_conversation_roots(child.uid,{"app":["board"]})
    def send(action,**kw):
        child.append_user_message("help" if action=="__plain_help__" else json.dumps(dict(action=action,**kw),ensure_ascii=False))
        if child.uid in c.dormant_ids(): c.remove_dormant(child.uid)
        for i in range(10):
            c.set_active(child.uid)
            c.advance_conversation()
            if child.uid in c.dormant_ids():break
        else: raise AssertionError("did not return to dormant")
        return json.loads(child.messages[-1].content)
    return send

def test_lifecycle(board):
    b=board
    assert b("__plain_help__")==b("help")
    assert b("help")["ok"]
    assert b("post",author="lin",kind="question",title="供水",body="谁负责值班？")["result"]["id"]=="P1"
    assert b("reply",post="P1",author="mo",body="我值周三")["result"]["id"]=="R1"
    assert b("post",kind="solution",author="wei",title="排班",body="周一至周日轮换",ref="P1")["ok"]
    assert not b("reply",post="P1",author="mo",body="二级回复",parent="R1")["ok"]
    assert b("reply",post="P2",author="wei",body="周六我值班")["ok"]
    assert b("hide",id="R2",author="host",reason="待核实")["ok"]
    assert b("show",id="P2")["result"]["replies"]["total"]==0
    assert b("restore",id="R2",author="host",reason="已核实")["ok"]
    assert b("merge",source="P2",target="P1",author="host",reason="同一议题")["ok"]
    show=b("show",id="P2")["result"]
    assert show["canonical"]=="P1" and show["replies"]["total"]==2 and show["merged_sources"][0]["id"]=="P2"
    assert not b("merge",source="P1",target="P2",author="host",reason="cycle")["ok"]
    assert b("status",id="P1",author="host",value="resolved",reason="排班落定")["ok"]
    listing=b("browse",query="供水",status="resolved")["result"]
    assert listing["total"]==1 and listing["items"][0]["comments"]==2
    assert b("audit",limit=2)["result"]["items"][0]["action"]=="status"
    assert not b("status",id="P1",author="host",value="open",reason="stale",if_rev=1)["ok"]

def test_dialogue_and_no_mutation_on_invalid(board):
    b=board
    assert not b("post",kind="dialogue",title="对谈",body="开始",author="lin",members=["lin","lin"])["ok"]
    x=b("post",kind="dialogue",title="对谈",body="开始",author="lin",members=["lin","mo"])
    assert x["rev"]==1
    assert not b("reply",post="P1",body="hello",author="outsider")["ok"]
    assert b("reply",post="P1",body="开始",author="mo")["ok"]
    assert not b("hide",id="R1",author="host",reason="")["ok"]
    assert b("show",id="P1")["result"]["replies"]["total"]==1
    assert b("audit")["rev"]==2
