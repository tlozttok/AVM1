"""两个收件槽各绑定一个对端。启动输入只从镜像启动程序进入。"""


def handle(view):
    source = view["source"]
    peer = view["params"]["peer"]
    content = view["original"]["values"]["content"]
    if source["path"] == peer and content == ("out" if peer == "clock_a" else "back"):
        return {}
    if (peer == "clock_b" and content == "start" and source["mode"] == "kernel"
            and source["path"] == view["params"]["starter"]):
        return {}
    return {"decision": "reject", "reason": "时钟仅接收对端节拍和启动输入"}
