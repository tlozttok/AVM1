"""观察成功回程。只通知检查程序，不在事件处理器中读设备。"""


def handle(view):
    if view["source"]["path"] == "clock_b" and view["target"]["path"] == "clock_a":
        return {"notify": ["check"]}
    return {}
