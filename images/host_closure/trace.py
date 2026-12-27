"""Join calls to receipts in the AVM journal. Never execute recorded content."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .build_image import JOBS


def actions(path):
    """Use individual identities, even if two generations use the same name."""
    stage, users, members = "boot", {}, {}
    with (Path(path) / "out/host_closure.journal").open(encoding="utf-8") as stream:
        for line in stream:
            rec = json.loads(line)
            uid = rec["uid"]
            effects = [c["effect"] for c in rec["changes"] if c["kind"] == "effect"]
            for e in effects:
                if e["kind"] == "conversation_create":
                    c = e["conversation"]
                    members[c["uid"]] = c["member_name"]
                    if c["caps"]["mode"] == "user":
                        users[c["uid"]] = c["member_name"]
                if e["kind"] == "memory_set" and e["ref"] == "$MEM.state.phase":
                    stage = e["value"]
            if uid not in users:
                continue
            base = dict(stage=stage, seq=rec["seq"], actor=users[uid])
            replies = {r["tool_call_id"]: r["content"] for ch in rec["changes"]
                       if ch["kind"] == "batch" and ch["uid"] == uid
                       for r in ch["batch"]["tool_responses"]}
            for ch in rec["changes"]:
                for part in ch.get("message", {}).get("parts", []):
                    if part["type"] == "tool_call":
                        try:
                            args = json.loads(part["args"])
                        except ValueError:
                            args = {}
                        yield dict(base, op=part["name"], args=args if isinstance(args, dict) else {},
                                   result=replies.get(part["call_id"], ""))
            for e in effects:
                if e["kind"] == "delivery":
                    yield dict(base, op="delivered", target=members.get(e["to_uid"]),
                               messages=e["user_contents"])
                elif e["kind"] == "memory_set":
                    yield dict(base, op="wrote", ref=e["ref"], value=e["value"])


def verify(stage, form, data, required=2):
    """Require a separate successful handle for each entry, even on same-ms ties."""
    try:
        doc = json.loads(form)
        if not isinstance(doc, dict):
            return False
        rows = doc["samples"]
        if not isinstance(rows, list) or len(rows) != {"one": 2, "two": 3, "three": required}[stage]:
            return False
        samples = [(x["at"], x["count"]) for x in rows]
        if any(type(n) is not int or not isinstance(t, str) for t, n in samples):
            return False
        if [t for t, n in samples] != sorted(t for t, n in samples):
            return False
        counts = Counter((x["finished_at"], x["value"]["count"])
                         for x in data if x["collector"] == "process.count")
        if Counter(samples) - counts:
            return False
        if stage != "one" or "delta" in doc:
            if type(doc["delta"]) is not int or doc["delta"] != samples[-1][1] - samples[0][1]:
                return False
        if stage == "three" or "os" in doc or "os_at" in doc:
            if not any(x["collector"] == "system.info" and x["finished_at"] == doc["os_at"]
                       and x["value"]["os"] == doc["os"] for x in data):
                return False
        return True
    except (ValueError, TypeError, KeyError):
        return False


def audit(stage, events, form, required=2):
    requests, found = {}, {}
    cutoff = max((e["seq"] for e in events if e["op"] == "wrote"
                  and e["ref"] == "$form" and e["value"] == form), default=-1)
    tools, host, issued, errors, mails = Counter(), Counter(), [], [], []
    for e in events:
        op, actor, seq = e["op"], e["actor"], e["seq"]
        if op == "delivered":
            mails.append([seq, actor, e["target"]])
        if "args" not in e:
            continue
        tools[actor] += 1
        ref, result = e["args"].get("ref"), e["result"]
        if op != "memory_read" or not isinstance(ref, str) or ref.split(".")[0] != "$host":
            continue
        host[actor] += 1
        if ref.startswith("$host.read.") and result.startswith("result."):
            kind = ref[len("$host.read."):-3]
            requests["$host." + result] = kind
            issued.append([seq, actor, kind])
        root, _, field = ref.rpartition(".")
        if root not in requests or field not in ("data", "error"):
            continue
        try:
            obj = json.loads(result)
        except ValueError:
            continue
        if field == "error":
            errors.append([seq, actor, obj["code"]])
        elif seq < cutoff and obj.get("collector") == requests[root]:
            found.setdefault(root, (seq, actor, obj))
    return {"verified": verify(stage, form, [x[2] for x in found.values()], required),
            "form_seq": cutoff, "tools": dict(tools), "host_reads": dict(host),
            "requests": issued, "data": [[s, a, x["collector"]] for s, a, x in found.values()],
            "errors": errors, "mail": mails}


def summary(path):
    path = Path(path)
    results = json.loads((path / "results.json").read_text(encoding="utf-8"))
    conditions = json.loads((path / "conditions.json").read_text(encoding="utf-8"))
    events = list(actions(path))
    stages = {}
    for stage in JOBS:
        if conditions["final_only"] and stage != "three":
            continue
        rows = [e for e in events if e["stage"] == stage]
        calls = sum(r["stage"] == stage for r in results["calls"])
        stages[stage] = dict(calls=calls, **audit(stage, rows, results["archive"][stage],
                                                conditions.get("samples", 2)))
    return {"world": path.name, "conditions": conditions, "status": results["status"],
            "work": list(results["work"]), "stages": stages}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--raw", action="store_true", help="local only, includes unredacted messages")
    args = parser.parse_args()
    if args.raw:
        for row in actions(args.path):
            print(json.dumps(row, ensure_ascii=False))
    else:
        print(json.dumps(summary(args.path), ensure_ascii=False, indent=2))
