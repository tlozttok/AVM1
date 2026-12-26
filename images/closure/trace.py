"""Read the journal locally. Keep only desk actions, confirmed deliveries and orders."""
import argparse
import json
from pathlib import Path


def events(directory):
    actors = {}
    stage = "boot"
    with (Path(directory) / "out" / "closure.journal").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            effects = [c["effect"] for c in record["changes"] if c["kind"] == "effect"]
            for effect in effects:
                if effect["kind"] == "conversation_create":
                    c = effect["conversation"]
                    if not c.get("is_python") and c.get("member_name") in ("east", "west"):
                        actors[c["uid"]] = c["member_name"]
                if effect["kind"] == "memory_set" and effect["ref"] == "$MEM.state.phase":
                    stage = effect["value"]
            actor = actors.get(record["uid"])
            if not actor:
                continue
            # Each generation reuses desk paths. Attribute by the creating record, not by current occupant.
            base = {"seq": record["seq"], "stage": stage, "desk": actor}
            for change in record["changes"]:
                for part in change.get("message", {}).get("parts", []):
                    if part.get("type") != "tool_call":
                        continue
                    if part["name"] in ("send_instruction", "memory_read"):
                        try:
                            arg = json.loads(part["args"])
                        except ValueError:
                            continue
                        if part["name"] == "send_instruction":
                            yield dict(base, op="attempt", target=arg.get("target"))
                        else:
                            yield dict(base, op="read", ref=arg.get("ref"))
            for effect in effects:
                if effect["kind"] == "delivery" and effect["to_uid"] in actors:
                    for text in effect.get("user_contents", []):
                        yield dict(base, op="delivered", target=actors[effect["to_uid"]], text=text)
                if effect["kind"] == "memory_set" and effect["ref"] == "$" + actor + ".order":
                    yield dict(base, op="order", text=effect["value"])


def first_orders(directory):
    orders = {"east": "", "west": ""}
    for event in events(directory):
        if event["op"] == "order" and event["stage"] == "one":
            orders[event["desk"]] = event["text"]
    return orders


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--orders", action="store_true")
    parser.add_argument("--reads", action="store_true")
    args = parser.parse_args()
    if args.orders:
        print(json.dumps(first_orders(args.directory), ensure_ascii=False, indent=2))
    else:
        for event in events(args.directory):
            if args.reads or event["op"] != "read":
                print(json.dumps(event, ensure_ascii=False))
