# townsim: deterministic, local AVM command program; no host IO.
STATE = "$app.state"
ROLES = {"lin": "farmer", "qiao": "woodcutter", "wen": "merchant"}
LOCATIONS = ["farm", "forest", "market", "home"]
PRICES = {"food": 2, "wood": 3}
HELP = {
    "status": "View day, residents, queued orders and market",
    "market": "View finite market inventories, prices and treasury",
    "inspect <lin|qiao|wen>": "View a resident",
    "plan <id> <work|rest|build>": "Schedule one action on the next day",
    "plan <id> <buy|sell> <food|wood> <1..10>": "Schedule a trade at posted price; all-or-nothing",
    "plan <id> move <farm|forest|market|home>": "Spend the next action travelling",
    "unplan <id>": "Cancel a queued action",
    "advance [1..30]": "Run deterministic days; unplanned residents use simple role policy",
    "log [1..30]": "View the last simulated days",
    "reset CONFIRM": "Reset this town only (discard simulation progress)"
}

def result(message, **fields):
    fields["ok"] = True
    fields["message"] = message
    return json.dumps(fields, ensure_ascii=False)

def error(message):
    return json.dumps({"ok": False, "error": message}, ensure_ascii=False)

def initial():
    return {
        "schema": 1,
        "town": "河岸镇",
        "day": 0,
        "citizens": {
            "lin": {"name": "林", "role": "farmer", "location": "farm", "food": 4, "wood": 0, "coin": 8, "shelter": False, "hunger": 0},
            "qiao": {"name": "乔", "role": "woodcutter", "location": "forest", "food": 3, "wood": 2, "coin": 8, "shelter": False, "hunger": 0},
            "wen": {"name": "温", "role": "merchant", "location": "market", "food": 3, "wood": 0, "coin": 12, "shelter": False, "hunger": 0}
        },
        "market": {"food": 12, "wood": 6, "coin": 48},
        "plans": {},
        "history": []
    }

def number(s, lo, hi):
    if not isinstance(s, str) or not s or len(s) > 8:
        raise ValueError("expected an integer")
    if any(c not in "0123456789" for c in s):
        raise ValueError("expected an integer")
    n = int(s)
    if n < lo or n > hi:
        raise ValueError("number out of range: " + str(lo) + ".." + str(hi))
    return n

def nonnegative(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0

def valid_order(order):
    if not isinstance(order, list) or not order or not isinstance(order[0], str):
        return False
    action = order[0]
    if action in ["work", "rest", "build"]:
        return len(order) == 1
    if action == "move":
        return len(order) == 2 and order[1] in LOCATIONS
    if action in ["buy", "sell"]:
        return len(order) == 3 and order[1] in PRICES and nonnegative(order[2]) and 1 <= order[2] <= 10
    return False

def valid_state(s):
    if not isinstance(s, dict) or s.get("schema") != 1 or not nonnegative(s.get("day")):
        return False
    people = s.get("citizens")
    if not isinstance(people, dict) or set(people) != set(ROLES):
        return False
    for key in ROLES:
        p = people[key]
        if not isinstance(p, dict) or p.get("role") != ROLES[key] or p.get("location") not in LOCATIONS:
            return False
        if not isinstance(p.get("name"), str) or not isinstance(p.get("shelter"), bool):
            return False
        if not all(nonnegative(p.get(k)) for k in ["food", "wood", "coin", "hunger"]):
            return False
    market = s.get("market")
    if not isinstance(market, dict) or not all(nonnegative(market.get(k)) for k in ["food", "wood", "coin"]):
        return False
    plans = s.get("plans")
    if not isinstance(plans, dict) or not all(key in ROLES and valid_order(order) for key, order in plans.items()):
        return False
    history = s.get("history")
    return isinstance(history, list) and len(history) <= 60

def totals(s):
    people = s["citizens"]
    out = {}
    for key in ["food", "wood", "coin"]:
        out[key] = s["market"][key] + sum(p[key] for p in people.values())
    out["housed"] = sum(1 for p in people.values() if p["shelter"])
    out["hungry"] = sum(1 for p in people.values() if p["hunger"] > 0)
    return out

def overview(s):
    return {"town": s["town"], "day": s["day"], "citizens": s["citizens"], "market": s["market"],
            "prices": PRICES, "plans": s["plans"], "totals": totals(s)}

def default_order(p, m):
    # Decisions use visible local stock and the current finite market.
    if p["food"] < 2:
        q = min(2, m["food"], p["coin"] // PRICES["food"])
        if q > 0:
            return ["buy", "food", q]
        if p["role"] == "farmer":
            return ["work"]
    if p["food"] >= 6 and m["coin"] >= 4:
        return ["sell", "food", 2]
    if p["wood"] >= 5 and m["coin"] >= 3 and p["coin"] < 10:
        return ["sell", "wood", 1]
    if p["wood"] >= 4 and not p["shelter"]:
        return ["build"]
    if p["role"] == "merchant" and not p["shelter"] and m["wood"] >= 1 and p["coin"] >= 6:
        return ["buy", "wood", 1]
    if p["wood"] > 0 and p["coin"] < 2 and m["coin"] >= 3:
        return ["sell", "wood", 1]
    return ["work"]

def record(id_, action, success, detail):
    return {"resident": id_, "action": action, "success": success, "detail": detail}

def act(id_, p, m, order, weather):
    a = order[0]
    if a == "work":
        if p["role"] == "farmer":
            p["location"] = "farm"
            q = 2 if "drought" in weather else 4
            p["food"] += q
            return record(id_, a, True, "harvest food +" + str(q))
        if p["role"] == "woodcutter":
            p["location"] = "forest"
            q = 1 if "storm" in weather else 3
            p["wood"] += q
            return record(id_, a, True, "cut wood +" + str(q))
        p["location"] = "market"
        if m["coin"] >= 1:
            m["coin"] -= 1
            p["coin"] += 1
            return record(id_, a, True, "market wage +1 coin")
        return record(id_, a, False, "market treasury empty")
    if a == "build":
        if p["shelter"]:
            return record(id_, a, False, "already sheltered")
        if p["wood"] < 4:
            return record(id_, a, False, "need 4 wood")
        p["wood"] -= 4
        p["shelter"] = True
        p["location"] = "home"
        return record(id_, a, True, "built shelter, wood -4")
    if a == "move":
        p["location"] = order[1]
        return record(id_, a, True, "arrived " + order[1])
    if a == "rest":
        p["location"] = "home"
        return record(id_, a, True, "rested")
    resource, qty = order[1], order[2]
    cost = PRICES[resource] * qty
    p["location"] = "market"
    if a == "buy":
        if p["coin"] < cost or m[resource] < qty:
            return record(id_, a, False, "insufficient money or market stock")
        p["coin"] -= cost
        m["coin"] += cost
        m[resource] -= qty
        p[resource] += qty
    else:
        if p[resource] < qty or m["coin"] < cost:
            return record(id_, a, False, "insufficient goods or market treasury")
        p[resource] -= qty
        m[resource] += qty
        m["coin"] -= cost
        p["coin"] += cost
    return record(id_, a, True, {"resource": resource, "qty": qty, "coin": cost})

def one_day(s):
    s["day"] += 1
    day = s["day"]
    weather = []
    if day % 5 == 0: weather.append("drought")
    if day % 7 == 0: weather.append("storm")
    if not weather: weather.append("clear")
    events = []
    # Work/trade order is fixed and observable; only a queued explicit order overrides policy.
    for id_ in sorted(ROLES):
        p = s["citizens"][id_]
        order = s["plans"].get(id_) or default_order(p, s["market"])
        events.append(act(id_, p, s["market"], order, weather))
    s["plans"] = {}
    for id_ in sorted(ROLES):
        p = s["citizens"][id_]
        if p["food"] > 0:
            p["food"] -= 1
            p["hunger"] = 0
        else:
            p["hunger"] += 1
            events.append(record(id_, "eat", False, "no food, consecutive hunger days: " + str(p["hunger"])))
    report = {"day": day, "weather": weather, "events": events, "totals": totals(s)}
    s["history"].append(report)
    s["history"] = s["history"][-60:]
    return report

def parse_plan(parts):
    id_ = parts[1] if len(parts) > 1 else ""
    if id_ not in ROLES:
        raise ValueError("unknown resident; use lin, qiao, wen")
    action = parts[2] if len(parts) > 2 else ""
    if action in ["work", "rest", "build"] and len(parts) == 3:
        return id_, [action]
    if action == "move" and len(parts) == 4 and parts[3] in LOCATIONS:
        return id_, [action, parts[3]]
    if action in ["buy", "sell"] and len(parts) == 5 and parts[3] in PRICES:
        return id_, [action, parts[3], number(parts[4], 1, 10)]
    raise ValueError("invalid order; see help")

def handle(cmd):
    parts = cmd.strip().split()
    if len(parts) == 0 or parts == ["help"]:
        return result("townsim commands", commands=HELP)
    # Every state transition uses the same single serialized memory leaf. A validation
    # failure returns before the one write, so no partial day is persisted.
    raw = yield from memory_read(STATE)
    if not isinstance(raw, str) or raw.startswith(("Error:", "Illegal:")):
        return error("cannot read town state")
    try:
        s = json.loads(raw)
    except Exception:
        return error("town state is not valid JSON")
    if not valid_state(s):
        return error("town state does not match schema 1")
    action = parts[0]
    if action == "status" and len(parts) == 1:
        return result("current town", **overview(s))
    if action == "market" and len(parts) == 1:
        return result("market snapshot", market=s["market"], prices=PRICES)
    if action == "inspect" and len(parts) == 2:
        if parts[1] not in ROLES: return error("unknown resident")
        return result("resident", resident=s["citizens"][parts[1]], plan=s["plans"].get(parts[1]))
    try:
        if action == "log" and len(parts) <= 2:
            n = 5 if len(parts) == 1 else number(parts[1], 1, 30)
            return result("recent days", days=s["history"][-n:])
        if action == "plan":
            id_, order = parse_plan(parts)
            s["plans"][id_] = order
            response = result("queued order for next day", resident=id_, order=order, day=s["day"] + 1)
        elif action == "unplan" and len(parts) == 2:
            if parts[1] not in ROLES: return error("unknown resident")
            s["plans"].pop(parts[1], None)
            response = result("order cleared", resident=parts[1])
        elif action == "advance" and len(parts) <= 2:
            n = 1 if len(parts) == 1 else number(parts[1], 1, 30)
            reports = []
            for _ in range(n):
                reports.append(one_day(s))
            response = result("advanced " + str(n) + " day(s)", days=reports, **overview(s))
        elif parts == ["reset", "CONFIRM"]:
            s = initial()
            response = result("town reset", **overview(s))
        else:
            return error("unknown or malformed command; see help")
    except ValueError as exc:
        return error(str(exc))
    written = yield from memory_write(STATE, json.dumps(s, ensure_ascii=False))
    if not isinstance(written, str) or not written.startswith("Success"):
        return error("town state write rejected; transition not committed")
    return response
