"""Bounded, one world per process. No business logic in the host."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path
import secrets
import sys

from avm.execution.services import services_from_host
from avm.persistence.boot import boot
from images.closure.run import Limit
from .build_image import HERE, TREATMENTS, write_image


def execute(path, *, services, limit=48, turns=650, connect=None, **options):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    image = path / "world.json"
    write_image(image, **options)
    calls = []
    handoff = None
    count = 0
    with connect(image) if connect else nullcontext():
        core = boot(str(image), mode="reset", services=services, refresh_models=False)
        advance = core.advance_conversation

        def bounded():
            nonlocal count, handoff
            if count >= turns:
                raise Limit("turn limit")
            count += 1
            c = core.get_conversation(core.active_conversation_id())
            stage = core.mem["state"]["phase"]
            if stage == "three" and handoff is None:
                handoff = {"work": core.mem["work"].to_dict(),
                           "board": json.loads(core.mem["board"])}
            if c.is_python:
                return advance()
            if len(calls) >= limit:
                raise Limit("inference limit")
            row = {"seq": core.journal_seq + 1, "stage": stage, "actor": c.path}
            calls.append(row)
            advance()
            detail = getattr(services.llm, "last_call", None) or {}
            row.update(ms=detail.get("elapsed_ms"), usage=detail.get("usage"))
            if c.last_api_error:
                row.update(error=c.last_api_error.get("category"),
                           http=c.last_api_error.get("status_code"))
            print(row["seq"], stage, row["ms"], row.get("error", ""), flush=True)

        core.advance_conversation = bounded
        status = "finished"
        try:
            core.run()
        except Limit as exc:
            status = str(exc)
        if core.paused:
            status = "API paused: " + str(core.pause_category)
        state = core.mem["state"]
        if status == "finished" and (state["phase"] != "done" or state["fault"]):
            status = "incomplete"
        summary = {"status": status, "fault": state["fault"], "calls": calls, "turns": count,
                   "handoff": handoff, "work": core.mem["work"].to_dict(),
                   "archive": core.mem["archive"].to_dict()}
        (path / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)
                                           + "\n", encoding="utf-8")
    return summary


def main():
    from .endpoint import endpoint
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--service-python", default=sys.executable)
    parser.add_argument("--treatment", choices=TREATMENTS, default="plain")
    parser.add_argument("--keep", action="store_true", help="leave programs running at handover")
    parser.add_argument("--final-only", action="store_true")
    parser.add_argument("--seed", type=Path, help="trusted, reviewed flat table of strings")
    parser.add_argument("--active", nargs="+", default=[])
    parser.add_argument("--deny-count", action="store_true")
    parser.add_argument("--hint", action="store_true", help="include the PLM batch rule in the brief")
    parser.add_argument("--service-only", action="store_true", help="no direct host or loader for the desk")
    parser.add_argument("--opaque", action="store_true", help="also remove the work root from the desk")
    parser.add_argument("--incident", action="store_true", help="include the prior missed order")
    parser.add_argument("--combine", action="store_true", help="request a single ready-to-file reply")
    parser.add_argument("--samples", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--help-at", choices=("none", "manual", "brief"), default="none")
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    if args.final_only and (args.keep or args.treatment != "plain"):
        parser.error("final-only has no first shift")
    seed = json.loads(args.seed.read_text(encoding="utf-8")) if args.seed else None
    allow = ["system.info.v1"] if args.deny_count else ["system.info.v1", "process.count.v1"]
    path = HERE / "out" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
                           + "-" + args.treatment)
    print(path, flush=True)
    result = execute(path, services=services_from_host(), limit=args.limit,
                     connect=lambda image: endpoint(image, python=args.service_python, allow=allow),
                     treatment=args.treatment, keep=args.keep, final_only=args.final_only,
                     seed=seed, active=args.active, hint=args.hint, service_only=args.service_only,
                     opaque=args.opaque, incident=args.incident, combine=args.combine,
                     samples=args.samples, help_at=args.help_at)
    (path / "conditions.json").write_text(json.dumps({
        "treatment": args.treatment, "keep": args.keep, "final_only": args.final_only,
        "allow": allow, "limit": args.limit, "seed": args.seed.name if args.seed else None,
        "active": args.active, "hint": args.hint, "service_only": args.service_only,
        "opaque": args.opaque, "incident": args.incident, "combine": args.combine, "samples": args.samples,
        "help_at": args.help_at,
    }, indent=2) + "\n", encoding="utf-8")
    print(result["status"], len(result["calls"]), result["turns"], list(result["work"]))
    return int(result["status"] != "finished")


if __name__ == "__main__":
    raise SystemExit(main())
