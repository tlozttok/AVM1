"""Offline end-to-end manager tests using actual AVM Core, not mocked tools."""
from pathlib import Path
import json
import importlib.util
import sys

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent.parent
if str(PROJECT) not in sys.path: sys.path.insert(0,str(PROJECT))
from avm.core import Core
from avm.image import load_image

spec=importlib.util.spec_from_file_location("softwaremgr_bootstrap",HERE/"bootstrap_image.py")
bootstrap=importlib.util.module_from_spec(spec);spec.loader.exec_module(bootstrap)

class NoLMU:
    def exec(self,*args,**kwargs): raise AssertionError("LLM called")

def S(v): return {"kind":"str","value":v}
def D(v,ctrl=None):
    d={"kind":"dict","value":v}
    if ctrl:d["ctrl"]=ctrl
    return d
def L(v): return {"kind":"list","value":[S(x) for x in v]}

def fixture(root,name,*,mode="user",roots=None,tools=None,device=False,source=None):
    folder=root/"packages"/name
    folder.mkdir(parents=True,exist_ok=True)
    manifest={"format":"avm.os-package","version":1,"name":name,"package_version":"1_0_0","description":"test fixture","avm_entry":"program","avm_runtime":"command"}
    caps=D({"mode":S(mode),"roots":L(roots or []),"groups":L(["application"]),"tools":L(tools or ["memory_read","memory_write"])})
    program=D({"content":S(source or
        'def handle(cmd):\n    if cmd=="probe":\n        return (yield from memory_read("$MEM.home.softwaremgr.registry"))\n    old=yield from memory_read("$app.counter")\n    yield from memory_write("$app.counter", str(int(old)+int(cmd)))\n    return "counter="+str(int(old)+int(cmd))\n'),"caps":caps},{"type":"python"})
    data=D({"program":program,"counter":S("0"),"nested":D({"names":L(["a","b"])})})
    if device:data["value"]["bad"]={"kind":"link","target":"$MEM"}
    (folder/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    (folder/"data.json").write_text(json.dumps(data),encoding="utf-8")
    return folder

def boot(tmp):
    image=tmp/"test.json"
    image.write_text(json.dumps(bootstrap.build_image(tmp)),encoding="utf-8")
    core=load_image(Core(),str(image))
    core.lmu=NoLMU()
    core.run()
    manager=core.get_conversation_by_path("softwaremgr")
    assert manager is not None
    return core,manager

def send(core,manager,**args):
    manager.append_user_message(json.dumps(args))
    core.wake(manager.uid)
    core.run()
    assert manager.uid in core.dormant_ids()
    return json.loads(manager.messages[-1].content)

def test_install_launch_persistence_and_isolation(tmp_path):
    fixture(tmp_path,"demo")
    core,mgr=boot(tmp_path)
    assert send(core,mgr,action="list")["packages"]=={}
    result=send(core,mgr,action="install",name="demo")
    assert result["ok"], result
    assert core.unwrap("$MEM.home.installed.demo.nested.names.1",for_llm=False)=="b"
    assert send(core,mgr,action="install",name="demo")["status"]=="already_installed"
    result=send(core,mgr,action="launch",name="demo",input="2")
    assert result["ok"],result
    child=core.get_conversation_by_path("apps.demo")
    assert child.caps.mode=="user"
    assert child.messages[-1].content=="counter=2"
    assert core.unwrap("$MEM.home.installed.demo.counter",for_llm=False)=="2"
    assert send(core,mgr,action="send",name="demo",input="probe")["ok"]
    assert child.messages[-1].content.startswith("Error:")
    # Tamper with user-writable package body/caps to attempt escalation at next launch.
    # Production app cannot reach the trusted copied program. Host test mutates data to simulate that.
    core.mem.set("$MEM.home.installed.demo.program.caps.mode","kernel")
    core.mem.set("$MEM.home.installed.demo.program.content","def handle(cmd): return 'tampered'")
    assert send(core,mgr,action="stop",name="demo")["ok"]
    assert send(core,mgr,action="status",name="demo")["state"]=="stopped"
    assert send(core,mgr,action="launch",name="demo",input="3")["ok"]
    child=core.get_conversation_by_path("apps.demo")
    assert child.caps.mode=="user"
    assert child.messages[-1].content=="counter=5"
    assert core.unwrap("$MEM.home.installed.demo.counter",for_llm=False)=="5"
    assert send(core,mgr,action="status",name="demo")["state"]=="dormant"

def test_refuses_privileged_and_conflicting_packages(tmp_path):
    fixture(tmp_path,"badkernel",mode="kernel")
    fixture(tmp_path,"badroot",roots=["lib"])
    fixture(tmp_path,"badtool",tools=["memory_read","create_cmd"])
    fixture(tmp_path,"badlink",device=True)
    folder=fixture(tmp_path,"installscript")
    (folder/"install.py").write_text("raise RuntimeError('must not execute')",encoding="utf-8")
    fixture(tmp_path,"demo")
    core,mgr=boot(tmp_path)
    for name in ("badkernel","badroot","badtool","badlink","installscript","../demo","sysinfo","softwaremgr"):
        result=send(core,mgr,action="install",name=name)
        assert not result["ok"], (name,result)
    assert send(core,mgr,action="list")["packages"]=={}
    assert send(core,mgr,action="install",name="demo")["ok"]
    fixture(tmp_path,"demo",source="def handle(cmd): return 'changed'")
    assert not send(core,mgr,action="install",name="demo")["ok"]
    assert send(core,mgr,action="launch",name="demo",input="7")["ok"]
    assert core.get_conversation_by_path("apps.demo").messages[-1].content=="counter=7"


def test_user_send_to_kernel_manager_is_blocked(tmp_path):
    # Bypass package manager to create a separately operator-granted user service
    # with send_instruction. It still cannot submit management requests.
    fixture(tmp_path,"demo")
    image=bootstrap.build_image(tmp_path)
    image["mem"]["attacker"]=D({"content":S('def handle(cmd):\n    return (yield from send_instruction(target="softwaremgr", content=cmd))\n'),"caps":D({"mode":S("user"),"roots":L([]),"groups":L(["attacker"]),"tools":L(["send_instruction"])})},{"type":"python"})
    p=tmp_path/"gate.json"
    p.write_text(json.dumps(image),encoding="utf-8")
    core=load_image(Core(),str(p));core.lmu=NoLMU();core.run()
    manager=core.get_conversation_by_path("softwaremgr")
    from avm.core import _build_conversation
    # This test creates the sender on the trusted host, not from a managed app.
    child=_build_conversation(core, "$MEM.attacker", "$MEM.home.softwaremgr.para", parent=manager,is_sub=False,space=manager.caps.space(),member_name="attacker")
    child.append_user_message(json.dumps({"action":"install","name":"demo"}))
    core.wake(child.uid);core.run()
    assert "trusted kernel/operator" in child.messages[-1].content, child.messages[-1].content
    assert send(core,manager,action="list")["packages"]=={}
    # Direct host operator is the trusted kernel root, so normal tests above still work.
