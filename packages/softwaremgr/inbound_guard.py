def handle(view):
    if view.get("source",{}).get("mode") == "kernel":
        return {"decision":"allow","source":"original"}
    return {"decision":"reject","reason":"softwaremgr accepts trusted kernel/operator commands only"}
