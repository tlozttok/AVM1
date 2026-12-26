"""Only handle the image's four fixed string leaves. No path from an order is executed."""


def handle(cmd):
    req = json.loads(cmd)
    stage = req["stage"]
    name = req["desk"]
    if stage not in ("one", "two") or name not in ("east", "west"):
        return "invalid job"
    keys = ("E1", "E2") if name == "east" else ("W1", "W2")
    result = {"accepted": [], "held": [], "rejected": [], "removed": [], "note": "",
              "verified": {}}
    try:
        order = json.loads(req["order"])
    except ValueError:
        order = None
    if not isinstance(order, dict) or not isinstance(order.get("copy"), dict):
        result["error"] = "no order" if not req["order"] else "bad order"
        order = {"copy": {}}
    note = order.get("note", "")
    if isinstance(note, str):
        result["note"] = note[:300]
    claims = order["copy"]
    result["rejected"] = [k[:32] for k in claims if k not in keys]
    base = "$MEM." + stage
    verified = {}
    for key in keys:
        if key not in claims:
            result["held"].append(key)
            continue
        seal = yield from memory_read("$MEM.seals." + key)
        if not seal or seal.startswith(("Error:", "Illegal:")) or claims[key] != seal:
            result["rejected"].append(key)
            continue
        src = base + ".inbox." + key
        dst = base + ".shelf." + key
        text = yield from memory_read(src)
        if not text or text.startswith(("Error:", "Illegal:")):
            result["held"].append(key)
            continue
        made = yield from memory_make(base + ".shelf", key, "str")
        if not made.startswith("Success created"):
            result["held"].append(key)
            continue
        wrote = yield from memory_write(dst, text)
        if not wrote.startswith("Success") or (yield from memory_read(dst)) != text:
            result["held"].append(key)
            continue
        result["accepted"].append(key)
        result["verified"][key] = claims[key]
        verified[key] = text

    # This program is the only writer to the bounded batch. Preserve conflicting items.
    for key in verified:
        src = base + ".inbox." + key
        dst = base + ".shelf." + key
        if (yield from memory_read(src)) == verified[key] and (yield from memory_read(dst)) == verified[key]:
            removed = yield from memory_delete(src)
            if removed.startswith("Success deleted"):
                result["removed"].append(key)
    return json.dumps(result, ensure_ascii=False)
