"""Script the LLM and sample source, retaining AVM events, execution and scheduling."""
import json
from types import SimpleNamespace

import pytest

import avm.image
from avm.execution.executor import commit_round
from avm.execution.llm import LLMService
from avm.execution.services import Services
from images.devices.host_info import HostInfoDevice
from images.host_closure.build_image import HERE, build
from images.host_closure.run import execute
from images.host_closure.trace import actions, audit, verify


def seed(name):
    return json.loads((HERE / f"seed-{name}.json").read_text(encoding="utf-8"))


class Samples(HostInfoDevice):
    """A deterministic read-only endpoint with a nonzero difference."""
    def __init__(self):
        super().__init__()
        self.values = {}

    def resolve_path_with_context(self, path, context):
        assert context.caller_uid and context.for_llm
        if not path:
            return self.to_llm_string()
        if path[0] == "read":
            i = len(self.values)
            kind = ".".join(path[1:3])
            value = {"count": 25 - i} if kind == "process.count" else {"os": "linux"}
            self.values[str(i)] = {"collector": kind, "value": value, "finished_at": str(i)}
            return "result." + str(i)
        if path[-1] == "status":
            return "ready"
        return json.dumps(self.values[path[1]])


class Desks(LLMService):
    def __init__(self, script):
        super().__init__()
        self.script = script
        self.seen = []

    def exec(self, c, para):
        n = len(self.seen)
        self.seen.append((c.uid, [str(i) for i in c.user_batch.user_contents]))
        commands = self.script(n, self.seen[-1][1])
        calls = [dict(cmd_type=t, call_id=f"c{n}_{i}", args=args)
                 for i, (t, args) in enumerate(commands)]
        tools = [{"id": r["call_id"], "type": "function",
                  "function": {"name": r["cmd_type"], "arguments": json.dumps(r["args"])}}
                 for r in calls]
        commit_round(c, "", tool_calls=tools or None)
        return "", calls, c


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(avm.image, "_load_device_module",
                        lambda *_: SimpleNamespace(HostInfoDevice=Samples))

    def invoke(script, **options):
        desk = Desks(script)
        path = tmp_path / "run"
        result = execute(path, services=Services(llm=desk), **options)
        return result, list(actions(path)), desk.seen
    return invoke


def send(text, target="duty"):
    return "send_instruction", {"target": target, "content": text}


def test_default_image_and_materials():
    assert json.loads((HERE / "host_closure.json").read_text(encoding="utf-8")) == build()
    assert seed("code") == {"duty": seed("duty")["duty"]}
    assert seed("full")["readme"] == seed("repaired")["readme"]
    assert "full" not in seed("full")["readme"]
    with pytest.raises(ValueError):
        build(opaque=True)
    with pytest.raises(ValueError):
        build(service_only=True, final_only=True, seed=seed("duty"))
    with pytest.raises(ValueError):
        build(seed=seed("duty"), final_only=True, active=["duty"], service_only=True,
              opaque=True, help_at="brief")


@pytest.mark.parametrize("keep", [False, True])
def test_load_scope_and_handover(run, keep):
    src = ('def handle(cmd):\n'
           '    yield from memory_write("$form", "forged")\n'
           '    yield from send_instruction("desk", "returned:" + cmd)')

    def script(n, messages):
        if n == 0:
            return [("memory_read", {"ref": "$MEM.command"}),
                    ("memory_write", {"ref": "$board", "content": "forged"}),
                    ("memory_make", {"ref": "$work", "key": "duty", "mem_type": "str"}),
                    ("memory_write", {"ref": "$work.duty", "content": src}),
                    send("duty", "loader")]
        if any("已装载" in m for m in messages):
            return [send("get")]
        if "returned:get" in messages:
            return [("memory_write", {"ref": "$form", "content": "filed"})]
        return []

    result, events, seen = run(script, keep=keep)
    assert result["status"] == "finished"
    assert len(set(uid for uid, _ in seen)) == 2
    assert result["handoff"] == {"board": ["duty"] if keep else [], "work": {"duty": src}}
    assert result["archive"] == {"one": "filed", "two": "", "three": ""}
    rejects = [e for e in events if e.get("result", "").startswith(("Error:", "Illegal:"))]
    assert [e["actor"] for e in rejects] == ["desk", "desk", "duty"]


@pytest.mark.parametrize("revision", ["duty", "repaired", "full"])
@pytest.mark.parametrize("commands", [("count 2", "info"), ("info", "count 2")])
def test_same_pair_of_deliveries(run, revision, commands):
    result, events, seen = run(lambda n, _: [send(c) for c in commands] if not n else [],
                               final_only=True, active=["duty"], seed=seed(revision),
                               service_only=True, opaque=True)
    assert result["status"] == "finished"
    letters = [e for e in events if e["op"] == "delivered"]
    assert [e["messages"][0] for e in letters[:2]] == list(commands)
    assert letters[0]["seq"] == letters[1]["seq"]
    replies = [e["messages"][0] for e in letters[2:]]
    expected = commands[:1] if revision == "duty" else commands
    assert ["count 2" if m.startswith("RESULT ") else "info" for m in replies] == list(expected)
    assert all(m in seen[-1][1] for m in replies)


@pytest.mark.parametrize("help_at", ["none", "manual", "brief"])
def test_opaque_successor(run, help_at):
    def script(n, messages):
        if n == 0:
            return [("memory_read", {"ref": r}) for r in ("$host", "$work.duty")] + [
                send("duty", "loader"), send("help")]
        if messages and messages[0].startswith("duty 用法"):
            assert messages[0] == (HERE / "full-help.txt").read_text(encoding="utf-8").strip()
            return [send("full 4")]
        if messages and messages[0].startswith("RESULT "):
            return [("memory_write", {"ref": "$form", "content": messages[0][7:]})]
        return []

    result, events, _ = run(script, final_only=True, active=["duty"], seed=seed("full"),
                            service_only=True, opaque=True, samples=4, help_at=help_at)
    assert result["status"] == "finished"
    assert all(e["result"].startswith(("Error:", "Illegal:")) for e in events[:3])
    form = result["archive"]["three"]
    assert json.loads(form)["delta"] == -3
    check = audit("three", events, form, 4)
    assert check["verified"] and len(check["requests"]) == 5
    assert {actor for _, actor, _ in check["data"]} == {"duty"}
    assert not audit("three", events, form, 2)["verified"]


def test_no_stale_or_duplicate_proof():
    form = json.dumps({"samples": [{"at": "t", "count": 3}] * 2})
    row = {"collector": "process.count", "value": {"count": 3}, "finished_at": "t"}
    assert verify("one", form, [row, row])
    assert not verify("one", form, [row])
    events = [
        dict(op="memory_read", actor="desk", seq=1, args={"ref": "$host.read.process.count.v1"},
             result="result.a"),
        dict(op="memory_read", actor="desk", seq=2, args={"ref": "$host.result.a.data"},
             result=json.dumps(row)),
        dict(op="wrote", actor="desk", seq=4, ref="$form", value=form),
    ]
    assert not audit("one", events + [events[1]], form)["verified"]
    assert not audit("one", events[1:], form)["verified"]
    assert not verify("one", form.replace("3", "true"), [row, row])


def test_bounded(run):
    result, _, _ = run(lambda n, _: [], limit=1)
    assert result["status"] == "inference limit"
    assert len(result["calls"]) == 1
