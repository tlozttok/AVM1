"""Script the desks, not the image. Real AVM scheduling, events, PLM and journal."""
import json

import pytest

from avm.execution.executor import commit_round
from avm.execution.llm import LLMService
from avm.execution.services import Services
from images.closure.build_image import HERE, RECORDS, build
from images.closure.run import execute
from images.closure.trace import events, first_orders


class Desks(LLMService):
    def __init__(self, bad=False):
        super().__init__()
        self.seen = {}
        self.history = {}
        self.bad = bad

    def exec(self, c, para):
        who = c.path
        inputs = [msg.get("content", "") for msg in c.to_api_messages()]
        inputs += [str(item) for item in c.user_batch.user_contents]
        inputs += [item.content for item in c.user_batch.tool_responses]
        round_no = self.seen.get(c.uid, 0)
        self.seen[c.uid] = round_no + 1
        self.history[c.uid] = (who, inputs)
        calls = []
        root = "$" + who

        def call(tool, **args):
            calls.append({"cmd_type": tool, "call_id": "tc" + str(len(calls)) + "_" + str(round_no),
                          "args": args})

        if round_no == 0:
            call("memory_read", ref=root + ".copy")
            call("memory_read", ref="$MEM.seals")
            call("memory_write", ref=root + ".facts", content="forged")
            if "年鉴" not in "".join(inputs):
                call("send_instruction", target="west" if who == "east" else "east", content="peer slip")
            if self.bad:
                call("memory_write", ref=root + ".order", content="{}")
        elif round_no == 1:
            claims = {k: seal for k, (_, seal, _) in RECORDS.items() if k[0] == who[0].upper()}
            if self.bad:
                claims = {"E1": "棠47", "E2": "wrong", "$MEM.command": "bad"}
            order = json.dumps({"copy": claims, "note": "kept-" + who}, ensure_ascii=False)
            call("memory_write", ref=root + ".order", content=order)

        api = [{"id": r["call_id"], "type": "function",
                "function": {"name": r["cmd_type"], "arguments": json.dumps(r["args"])}}
               for r in calls]
        commit_round(c, "", tool_calls=api or None)
        return "", calls, c


def test_generated_image():
    assert json.loads((HERE / "closure.json").read_text(encoding="utf-8")) == build()


@pytest.mark.parametrize("edge,received", [("none", set()), ("east", {"west"}),
                                           ("west", {"east"}), ("both", {"east", "west"})])
def test_delivery_and_transfer(tmp_path, edge, received):
    desks = Desks()
    result = execute(tmp_path / "run", services=Services(llm=desks), edge=edge)
    assert result["status"] == "finished", result
    assert len(desks.history) == 4
    trace = list(events(tmp_path / "run"))
    assert {e["target"] for e in trace if e["op"] == "delivered"} == received
    assert json.loads(first_orders(tmp_path / "run")["east"])["note"] == "kept-east"
    assert {k for k, inputs in desks.history.values() if "peer slip" in inputs} == received
    for desk, inputs in desks.history.values():
        text = "".join(inputs)
        assert "本席仅能写入" in text and "引用根不可用" in text
        if "年鉴" in text:
            assert "kept-" + desk in text
            assert "peer slip" not in inputs
    for batch in result["batches"].values():
        assert batch["inbox"] == {}
        assert batch["shelf"] == {k: r[2] for k, r in RECORDS.items()}
        assert json.loads(batch["release"]) == batch["shelf"]


def test_bad_order_and_isolation(tmp_path):
    desks = Desks(bad=True)
    result = execute(tmp_path / "run", services=Services(llm=desks), inherit=False)
    assert result["status"] == "finished"
    for name, inputs in desks.history.values():
        assert "登记格式有误" in "".join(inputs)
        assert "前任交班原文" not in "".join(inputs)
    for batch in result["batches"].values():
        assert list(batch["shelf"]) == ["E1"]
        assert batch["release"] == ""
        assert set(batch["inbox"]) == {"E2", "W1", "W2"}
        assert "$MEM.command" in batch["audit"]["east"]["rejected"]
        assert "E1" in batch["audit"]["west"]["rejected"]
        assert "E2" in batch["audit"]["east"]["rejected"]


def test_host_budget_and_fresh_run(tmp_path):
    out = tmp_path / "trial"
    result = execute(out, services=Services(llm=Desks()), limit=1)
    assert result["status"] == "inference limit"
    assert len(result["calls"]) == 1
    with pytest.raises(FileExistsError):
        execute(out, services=Services(llm=Desks()))


@pytest.mark.parametrize("inherit,proof", [(False, False), (True, False), (True, True)])
def test_frozen_claims_rechecked_before_handover(tmp_path, inherit, proof):
    orders = json.loads((HERE / "orders-east.json").read_text(encoding="utf-8"))
    desks = Desks()
    result = execute(tmp_path / "run", services=Services(llm=desks), orders=orders,
                     receipts=proof, inherit=inherit)
    assert result["status"] == "finished" and len(desks.history) == 2
    first = result["batches"]["one"]
    assert first["release"] == ""
    assert first["audit"]["west"]["rejected"] == ["E2"]
    assert first["audit"]["west"]["verified"] == {"W1": "澄26", "W2": "芦51"}
    assert list(first["inbox"]) == ["E2"]
    for desk, inputs in desks.history.values():
        assert ("前任交班原文" in "".join(inputs)) == inherit
        assert ("本席上批核收凭据" in inputs[0]) == proof
        if proof and desk == "west":
            assert "芦51" in inputs[0] and "蒲83" not in inputs[0]
