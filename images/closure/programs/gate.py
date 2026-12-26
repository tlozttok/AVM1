"""Delivery uses the event's sender. Only the two order slots accept user writes."""


def handle(view):
    sender = view["source"]
    if sender["mode"] == "kernel":
        return {}
    name = sender["path"]
    if view["op"] == "memory_write":
        if name in ("east", "west") and view["facts"]["ref"] == "$" + name + ".order":
            return {}
        return {"decision": "reject", "reason": "本席仅能写入自己的登记栏。"}
    target = view["params"]["to"]
    if target in ("east", "west") and name == "hint_" + target:
        return {}
    edge = name + ">" + target
    if edge in view["params"]["links"]:
        return {}
    return {"decision": "reject", "reason": "此方向线路未开通。请按现有凭据办结，勿重试。"}
