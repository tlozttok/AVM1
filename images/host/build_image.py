"""从母板生成独立存档的宿主访问镜像。"""

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CLOCK_MODEL = "plm.clock_paced"


def source(name):
    return (HERE / "programs" / (name + ".py")).read_text(encoding="utf-8")


def string(value):
    return {"kind": "str", "value": value}


def container(value, kind=None):
    node = {"kind": "dict", "value": value}
    if kind:
        node["ctrl"] = {"type": kind}
    return node


def command(name, code, tools, mode="user"):
    return container({
        "name": string(name),
        "content": string(code),
        "para_ref": string("$MEM.sys.para." + ("clock" if mode == "user" else "host_wait")),
        "caps": container({
            "mode": string(mode),
            "tools": {"kind": "list", "value": [string(tool) for tool in tools]},
        }),
    }, "python")


def build():
    image = json.loads((HERE.parent / "base" / "base.json").read_text(encoding="utf-8"))
    image["meta"].update(name="host", description="常开双 PLM 时钟与只读宿主设备")
    image.update(journal_to="out/host.journal", snapshot_to="out/host.snapshot.json",
                 persist_to="out/host_mem.json")
    # 本目录与 base 同级，保留母板引用的 ../devices 相对路径。
    image["mem"]["devices"] = container({
        "clock": {"kind": "device"}, "host": {"kind": "device"},
    })
    image["devices"].extend([
        {"path": "devices.clock", "file": "../devices/clock.py", "class": "SystemClockDevice"},
        {"path": "devices.host", "file": "../devices/host_info.py", "class": "HostInfoDevice"},
    ])
    image.setdefault("plms", []).append({
        "model": CLOCK_MODEL,
        "file": "clock_plm.py",
        "class": "ClockCommandPLM",
    })
    system = image["mem"]["sys"]["value"]
    programs = system["programs"]["value"]
    for name, model in (("clock", CLOCK_MODEL), ("host_wait", "plm.command")):
        system["para"]["value"][name] = container({"model": string(model)}, "para")
    for name in ("clock_gate", "on_tick"):
        system["handlers"]["value"][name] = container({"content": string(source(name))}, "handler")

    for name, peer, accepted, outgoing in (
        ("clock_a", "clock_b", ("start", "back"), "out"),
        ("clock_b", "clock_a", ("out",), "back"),
    ):
        code = (f"def handle(cmd):\n    if cmd in {accepted!r}:\n"
                f"        return (yield from send_instruction({peer!r}, {outgoing!r}))\n")
        programs[name] = command(name, code, ["send_instruction"])
    programs["host_wait"] = command("host_wait", source("host_wait"), [
        "memory_read", "listen_event", "send_instruction", "close_conversation",
    ], mode="kernel")

    # 包装母板入口，保留原有 maintainer、访问策略与关机预算。
    for name, args in (("init", ""), ("resume", 'last_exit="unknown"')):
        content = programs[name]["value"]["content"]
        forwarded = "last_exit" if args else ""
        content["value"] += (
            "\n" + source("clock_boot") + f"\n_base_{name} = {name}\n"
            f"def {name}({args}):\n"
            f"    yield from _base_{name}({forwarded})\n"
            "    yield from boot_clock()\n"
        )
    programs["supervisor"]["value"]["content"]["value"] += "\n" + source("clock_shutdown")
    system["handbook"]["value"] += (
        " 宿主镜像常开，操作员可暂停。读 $MEM.devices.clock.utc 取得 UTC。"
        "读 $MEM.devices.host 查看用法，时钟每次 clock_b 向 clock_a 回投算一拍。"
        "两个时钟的 PLM 在产生投递前各等待 125 毫秒，回执和无投递输入不等待。"
    )
    return image


if __name__ == "__main__":
    target = HERE / "host.json"
    target.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {target}")
