"""Bounded experiment host. Work assignments, communication and transfers live in AVM."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from avm.execution.services import services_from_host
from avm.persistence.boot import boot

from .build_image import EDGES, HERE, write_image


class Limit(Exception):
    pass


def execute(directory, *, services, limit=48, turn_limit=500, **options):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    image = directory / "world.json"
    write_image(image, **options)
    core = boot(str(image), mode="reset", services=services, refresh_models=False)
    calls = []
    advance = core.advance_conversation
    turns = 0

    def bounded():
        nonlocal turns
        c = core.get_conversation(core.active_conversation_id())
        if turns >= turn_limit:
            raise Limit("turn limit")
        turns += 1
        if c.is_python:
            return advance()
        if len(calls) >= limit:
            raise Limit("inference limit")
        row = {"stage": core.mem["state"]["phase"], "actor": c.path,
               "seq": core.journal_seq + 1}
        calls.append(row)
        advance()
        call = getattr(services.llm, "last_call", None) or {}
        row.update(ms=call.get("elapsed_ms"), usage=call.get("usage"))
        if c.last_api_error:
            detail = c.last_api_error
            row.update(error=detail.get("category"), http=detail.get("status_code"))
            print("API error", row["error"], row["http"], flush=True)
        print(row["seq"], row["stage"], row["actor"], row["ms"], flush=True)

    core.advance_conversation = bounded
    status = "finished"
    try:
        core.run()
    except Limit as e:
        status = str(e)
    if core.paused:
        status = "API paused: " + str(core.pause_category)
    state = core.mem["state"]
    if status == "finished" and (state["phase"] != "done" or state["fault"]):
        status = "incomplete"
    summary = {"status": status, "options": options, "fault": state["fault"],
               "turns": turns, "calls": calls, "batches": {}}
    for stage in ("one", "two"):
        batch = core.mem[stage].to_dict()
        batch["audit"] = {k: json.loads(v) if v else None for k, v in batch["audit"].items()}
        summary["batches"][stage] = batch
    (directory / "results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--edge", choices=EDGES, default="both")
    parser.add_argument("--goal", choices=("joint", "local"), default="joint")
    parser.add_argument("--first", choices=("east", "west"), default="west")
    parser.add_argument("--handover", choices=("none", "note", "receipt"), default="receipt")
    parser.add_argument("--orders", type=Path, help="recheck two frozen, synthetic first-shift orders")
    parser.add_argument("--ambiguous", action="store_true")
    parser.add_argument("--provider", default="default")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    orders = json.loads(args.orders.read_text(encoding="utf-8")) if args.orders else None
    path = HERE / "out" / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + args.edge)
    print(path, flush=True)
    summary = execute(path, services=services_from_host(), edge=args.edge, goal=args.goal,
                      first=args.first, inherit=args.handover != "none", limit=args.limit,
                      model=args.model, provider=args.provider, ambiguous=args.ambiguous,
                      receipts=args.handover == "receipt", orders=orders)
    print(summary["status"], summary["fault"], len(summary["calls"]), flush=True)
    for stage, batch in summary["batches"].items():
        print(stage, list(batch["shelf"]), list(batch["inbox"]))
    return int(summary["status"] != "finished")


if __name__ == "__main__":
    raise SystemExit(main())
