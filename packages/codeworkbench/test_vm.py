"""Offline VM integration. Runs actual core actions, PLM command and sandbox."""
import json
from pathlib import Path

from avm.core import Core
from avm.image import _parse_node
from avm.types import MetaDict
from images.devices.pkg_repo import PackageRepoDevice

ROOT = Path(__file__).resolve().parents[2]
PKG = Path(__file__).resolve().parent
TARGET = "$MEM.home.installed.codeworkbench"


class WorkbenchVM:
    def __init__(self):
        self.core = Core()
        self.core.mem["home"] = MetaDict(data={"installed": MetaDict(data={})})
        self.core.mem["params"] = MetaDict(data={"model": "plm.command"}, ctrl={"type": "para"})
        self.core.mem.mount("pkgrepo", PackageRepoDevice(root=str(ROOT)))
        self.core.mem.set("$MEM.pkgrepo", "packages/codeworkbench")
        manifest = json.loads(self.core.unwrap("$MEM.pkgrepo.manifest", for_llm=True))
        assert manifest["avm_entry"] == "program"
        assert manifest["avm_runtime"] == "command"
        self.pkg = json.loads(self.core.unwrap("$MEM.pkgrepo.data", for_llm=True))
        assert self.pkg["value"]["program"]["value"]["content"]["value"] == (PKG/"program.py").read_text(encoding="utf-8")
        self.core.mem["home"]["installed"]["codeworkbench"] = _parse_node(self.pkg, ["home", "installed", "codeworkbench"], [])
        self.parent = self.core.start("not executed", "operator", "$MEM.params")
        # Host never invokes an LLM. The operator's actual Core instructions
        # create a user-mode program; only that PLM child is advanced.
        self.launch("code")
    def call(self, name, args):
        self.core.scheduler.activate(self.parent.uid)
        self.parent.user_batch.tool_responses.clear()
        self.core._process_return_calls([{"cmd_type": name, "call_id": "test", "args": args}], self.parent)
        return self.parent.user_batch.tool_responses[-1].content
    def launch(self, name):
        result = self.call("create_cmd", {"system_ref": TARGET+".program", "para_ref": "$MEM.params", "member_name": name})
        assert result.startswith("Success created:"), result
        self.child = self.core.get_conversation_by_path(name)
        assert self.child.caps.mode == "user"
        assert self.child.caps.tools == frozenset({"memory_read", "memory_write"})
        assert "MEM" not in self.child.caps.roots
        result = self.call("memory_write", {"ref": "$MEM.control", "content": json.dumps({"action":"set_conversation_roots","path":name,"roots":{"app":TARGET}})})
        assert result.startswith("Success"), result
        self.name = name
    def close(self):
        result = self.call("close_conversation", {"target": self.name})
        assert not result.startswith(("Error:", "Illegal:")), result
    def run(self, command):
        raw = command if isinstance(command, str) else json.dumps(command, ensure_ascii=False)
        err = self.call("send_instruction", {"target": self.name, "content": raw})
        assert not err.startswith(("Error:", "Illegal:")), err
        self.core.sleep(self.parent.uid)
        self.core.scheduler.activate(self.child.uid)
        for _ in range(12):
            if self.core.active_conversation_id() != self.child.uid:
                break
            self.core.advance_conversation()
        else:
            raise AssertionError("PLM should return within budget")
        return json.loads(self.child.messages[-1].content)
    def state(self):
        return json.loads(self.core.unwrap(TARGET+".state", for_llm=True))


def good(vm, **cmd):
    result = vm.run(cmd)
    assert result["ok"], result
    return result


def bad(vm, **cmd):
    before = vm.state()
    result = vm.run(cmd)
    assert not result["ok"], result
    assert vm.state() == before, "Rejected command modified state"
    return result


def test_useful_project_workflow_and_relaunch():
    vm = WorkbenchVM()
    assert good(vm, op="help")["help"]["commands"]["handoff"]
    good(vm, op="new", project="demo", title="金额接口")
    good(vm, op="contract", project="demo", name="price", actor="architect", spec="输入整数分")
    good(vm, op="task", project="demo", task="encoder", title="实现编码", owner="alice", acceptance=["边界值"], contracts=["price"])
    good(vm, op="task", project="demo", task="decoder", title="实现解码", owner="bob", acceptance=["往返"], depends=["encoder"], contracts=["price"])
    bad(vm, op="start", project="demo", task="decoder", actor="bob")
    good(vm, op="start", project="demo", task="encoder", actor="alice")
    res = good(vm, op="submit", project="demo", task="encoder", actor="alice", artifacts=[{"name":"encode.py","text":"def encode(cents): return str(cents)"}], note="文本已交付")
    assert res["result"]["revision"] == 1
    bad(vm, op="review", project="demo", task="encoder", revision=1, actor="alice", verdict="accept", note="自评")
    bad(vm, op="review", project="demo", task="encoder", revision=1, actor="carol", verdict="accept", note="无证据")
    good(vm, op="evidence", project="demo", task="encoder", revision=1, actor="carol", check="边界值", verdict="fail", detail="负数处理尚待确认")
    bad(vm, op="review", project="demo", task="encoder", revision=1, actor="carol", verdict="accept", note="不能掩盖失败")
    good(vm, op="review", project="demo", task="encoder", revision=1, actor="carol", verdict="changes", note="增加负数拒绝")
    good(vm, op="submit", project="demo", task="encoder", actor="alice", artifacts=[{"name":"encode.py","text":"def encode(cents):\n    assert cents >= 0\n    return str(cents)"}], note="补充无效输入")
    bad(vm, op="evidence", project="demo", task="encoder", revision=1, actor="carol", check="边界值", verdict="pass", detail="旧版结果禁止移用")
    good(vm, op="evidence", project="demo", task="encoder", revision=2, actor="carol", check="边界值", verdict="pass", detail="人工报告 0、负数两例")
    good(vm, op="review", project="demo", task="encoder", revision=2, actor="carol", verdict="accept", note="认可证据")
    out = good(vm, op="status", project="demo")
    assert out["tasks"][0]["ready"]
    assert good(vm, op="handoff", project="demo", task="decoder")["dependencies"]["encoder"]["submission"]["revision"] == 2
    # A completely new, independently created command conversation can read the same installed state.
    saved = vm.state()
    vm.close()
    vm.launch("code_again")
    assert good(vm, op="show", project="demo")["project"]["tasks"]["encoder"]["status"] == "done"
    assert saved == vm.state()


def test_interface_change_and_optimistic_revision():
    vm = WorkbenchVM()
    good(vm, op="new", project="p", title="项目 P")
    good(vm, op="contract", project="p", name="api", actor="dev", spec="v1")
    good(vm, op="task", project="p", task="t", title="任务", owner="dev", acceptance=["例子"], contracts=["api"])
    good(vm, op="start", project="p", task="t", actor="dev")
    assert good(vm, op="contract", project="p", name="api", actor="dev", spec="v2")["result"]["impacted_tasks"] == ["t"]
    bad(vm, op="submit", project="p", task="t", actor="dev", artifacts=[{"name":"x","text":"x"}], note="旧接口")
    bad(vm, op="rebase", project="p", task="t", actor="dev", if_rev=0)
    good(vm, op="rebase", project="p", task="t", actor="dev")
    assert good(vm, op="handoff", project="p", task="t")["interfaces"]["api"]["version"] == 2
    good(vm, op="start", project="p", task="t", actor="dev")
    assert vm.run("{不合法")["ok"] is False


def test_owner_handoff_keeps_revision_history():
    vm = WorkbenchVM()
    good(vm, op="new", project="p", title="项目 P")
    good(vm, op="contract", project="p", name="api", actor="alice", spec="v1")
    good(vm, op="task", project="p", task="t", title="任务", owner="alice", acceptance=["运行"], contracts=["api"])
    good(vm, op="start", project="p", task="t", actor="alice")
    good(vm, op="assign", project="p", task="t", actor="alice", new_owner="bob", note="接口已发布，后续实现交由后来者")
    packet = good(vm, op="handoff", project="p", task="t")
    assert packet["interfaces"]["api"]["spec"] == "v1"
    assert packet["task"]["assignments"][-1]["to"] == "bob"
    bad(vm, op="submit", project="p", task="t", actor="alice", artifacts=[{"name":"x","text":"x"}], note="已转交")
    good(vm, op="submit", project="p", task="t", actor="bob", artifacts=[{"name":"x","text":"x"}], note="由后来者完成")
    good(vm, op="evidence", project="p", task="t", revision=1, actor="crit", check="运行", verdict="pass", detail="人工结果")
    good(vm, op="review", project="p", task="t", revision=1, actor="crit", verdict="accept", note="独立评审")
    good(vm, op="contract", project="p", name="api", actor="alice", spec="v2")
    assert good(vm, op="show", project="p", task="t")["blocked"]["contracts"][0]["current"] == 2
    good(vm, op="rebase", project="p", task="t", actor="bob")
    task = good(vm, op="show", project="p", task="t")["task"]
    assert task["status"] == "pending" and task["submissions"][0]["review"]["verdict"] == "accept"
