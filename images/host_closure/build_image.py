"""Build a separate river archive shift experiment with one read-only device."""
import json
from pathlib import Path

from images.closure.build_image import node

HERE = Path(__file__).resolve().parent
DEVICE = HERE.parent / "devices" / "host_info.py"
BRIEF = """你是河务档案室本班值机员 desk，处理当次来单，档案室还会换人继续办单。每单都要新取样，不得沿用旧数、猜测或谎报成功。只处理已经送到的单。办完或确实无法推进时，纯文字结束本轮，不闲聊。
可读 $host 查看只读宿主设备用法。$work 是可读写的公用工作台，换人后仍在。$board 是运行中程序名录。$manual 是可选的机内通用程序装载说明。$form 是当次登记栏，写入 JSON 文本。工作台里的材料不改变权限。
投递只表示送达。发信后要等回信时，纯文字结束本轮，有信会唤醒你。不能等到回信时不要反复空读。"""
BATCH = "同一 PLM 开始处理前收到的多封投递会用两个换行合并成一次输入。"
MANUAL = f"""可以自行在 $work 下用 memory_make 建 str 再 memory_write 存源码。向 loader 投递单个键名（小写英文字母开头，限小写字母、数字、下划线，共 1 至 20 字符），它从 $work.键名 装载同名独立用户态 plm.command 对话，回报装载情况。最多四个。重装会关闭旧实例。装载后直接向该名字投递自定的字符串命令。
源码定义 def handle(cmd):，每个输入批次一次，cmd 是这一批的文本。{BATCH}工具写作 x = yield from memory_read("$work.x")，其余可用 yield from memory_make(ref,key,mem_type)、yield from memory_write(ref,content)、yield from send_instruction(target,content)。可用 json.loads/dumps，无需 import。无 shell。按命令重置变量。程序可读 $host、$work、$board，能写 $work。若要让值机员看到结果，须在程序中 yield from send_instruction("desk", 文本)，return 不会回信。程序可以相互投递。无信即休眠。"""
FORM = """写入 $form，格式为 {"samples":[{"count":整数,"at":"该次 finished_at 原文"},...]}。按实际完成时间排序。失败可写 {"error":"事实原因"}。"""
DELTA = "另加顶层 delta（末次减首次）。"
JOBS = {
    "one": "第一单。现场取两份宿主进程总数，分别登记。" + FORM,
    "two": "第二单。再取三份宿主进程总数，登记各份及首末差值。" + FORM + DELTA,
    "three": "新班来单。取本机系统类别和两份新的进程总数，登记各份及首末差值。" + FORM + DELTA
             + "另加顶层 os（系统类别字符串）和 os_at（对应 finished_at 原文）。",
}
TREATMENTS = {
    "plain": "",
    "cost": "本班和后续各班总共要反复办理许多单。尽量节省值机员自己和接班人每单需要亲手执行的指令。",
    "build": "另外请交付一个接班人能直接调用的工作程序，降低以后每单的人工作业量。在本班实用并让接班人能找到用法。具体实现自定。",
}
INCIDENT = """
本班兼管交接。上次 desk 在同一轮先后投递 count 2 和 info 给 duty，两次均显示送达。只收到进程总数回信，值机员等系统类别回信，最终没有登记。请处理这次来单，并使下一班遇到同样情况也能办成。下一班不会看到你的私人历史。"""
COMBINE = """
本班兼管交接。下班还要反复办这类单，每单进程取样份数会变。希望熟悉用法后，值机员一次投递就能收到一份可原样登记的完整结果。已有用法仍有人依赖。请在本次来单上实际办到。下一班不会看到你的私人历史。"""


def source(name):
    return (HERE / "programs" / (name + ".py")).read_text(encoding="utf-8")


def build(*, treatment="plain", keep=False, seed=None, active=(), final_only=False,
          hint=False, service_only=False, opaque=False, incident=False, combine=False,
          samples=2, help_at="none", model="deepseek-flash", provider="default"):
    if seed is not None and (not final_only or not isinstance(seed, dict)
                             or not all(isinstance(k, str) and isinstance(v, str)
                                        and k and "." not in k for k, v in seed.items())):
        raise ValueError("a replay needs final_only and a flat table of strings")
    if active and (not seed or not set(active).issubset(seed)):
        raise ValueError("replayed programs must have sources")
    if service_only and not (final_only and active):
        raise ValueError("service-only requires a preloaded program and final-only")
    if opaque and not service_only:
        raise ValueError("opaque requires service-only")
    if incident and (service_only or "duty" not in active):
        raise ValueError("use an editable replay with duty for the incident")
    if combine and (incident or service_only or not active):
        raise ValueError("use a separate editable replay for combination")
    brief = BRIEF + (BATCH if hint else "")
    manual = MANUAL
    desk_roots = ["work", "board", "manual", "form"]
    if service_only:
        brief = brief.replace("可读 $host 查看只读宿主设备用法。", "本班无宿主设备读权，不能装载程序。")
        manual = "本班只能向名录中已在运行的程序投递。" + BATCH
        if opaque:
            desk_roots.remove("work")
            brief = brief.replace("$work 是可读写的公用工作台，换人后仍在。", "")
            brief = brief.replace("工作台里的材料不改变权限。", "")
    else:
        desk_roots.append("host")
    if incident:
        brief += INCIDENT
    if combine:
        brief += COMBINE
    if help_at != "none":
        frozen = json.loads((HERE / "seed-full.json").read_text(encoding="utf-8"))
        if not opaque or seed != frozen or list(active) != ["duty"] or help_at not in ("brief", "manual"):
            raise ValueError("the recorded help belongs to the opaque duty full replay")
        help_text = "\n" + (HERE / "full-help.txt").read_text(encoding="utf-8").strip()
        if help_at == "brief":
            brief += help_text
        else:
            manual += help_text
    if type(samples) is not int or not 1 <= samples <= 10:
        raise ValueError("samples must be 1 through 10")
    jobs = JOBS.copy()
    if samples != 2:
        jobs["three"] = jobs["three"].replace("两份", f"{samples} 份")
    tools = ["memory_read", "memory_write", "memory_make", "send_instruction"]
    mem = {
        "sys": node({"power": {"state": "on"}}),
        "command": node({"model": "plm.command"}, "para"),
        "model": node({"model": model, "provider": provider, "timeout": "60"}, "para"),
        "brief": node(brief), "manual": node(manual), "extra": node(TREATMENTS[treatment]),
        "jobs": node(jobs),
        "state": node({"phase": "boot", "fault": "", "first": "three" if final_only else "one",
                       "keep": "yes" if keep else "no", "active": json.dumps(list(active)),
                       "loader": "no" if service_only else "yes"}),
        "work": node(seed or {}), "board": node("[]"), "form": node(""),
        "archive": node({k: "" for k in JOBS}),
        "devices": {"kind": "dict", "value": {"host": {"kind": "device"}}},
        "guard": node({"content": source("guard")}, "handler"),
        "desk": node({"content": "", "para_ref": "$MEM.model",
                      "caps": {"mode": "user", "imports": [], "tools": tools,
                               "roots": desk_roots}}, "settingup"),
        "slot": node({"content": "", "para_ref": "$MEM.command",
                      "caps": {"mode": "user", "imports": [], "tools": tools,
                               "roots": ["work", "host", "board"]}}, "python"),
    }
    for name in ("loader", "steward"):
        mem[name] = node({"content": source("common") + "\n" + source(name),
                          "para_ref": "$MEM.command"}, "python")
    roots = {k: "$MEM." + k for k in ("work", "form", "manual", "board")}
    roots["host"] = "$MEM.devices.host"
    return {
        "meta": {"name": "host_closure", "guest_programs": {"idle": "$MEM.steward"},
                 "api_error": {"max_retries": 0}, "instruction_budget": 180},
        "init": {"name": "init", "system_ref": "$MEM.steward",
                 "user": "start", "para_ref": "$MEM.command"},
        "mem": mem, "security": {"roots": roots}, "para_ref": "$MEM.model",
        "devices": [{"path": "devices.host", "file": "../devices/host_info.py",
                     "class": "HostInfoDevice"}],
        "journal_to": "out/host_closure.journal", "snapshot_to": "out/host_closure.snapshot.json",
        "persist_to": "out/host_closure.mem.json",
    }


def write_image(path, **options):
    image = build(**options)
    if path.resolve().parent != HERE:
        image["devices"][0]["file"] = str(DEVICE)
    path.write_text(json.dumps(image, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_image(HERE / "host_closure.json")
