"""Kernel-only boilerplate. Never evaluate or interpolate a guest's source here."""


def check(msg, prefix="Success"):
    if not msg.startswith(prefix):
        raise ValueError(msg[:200])


def write(ref, value):
    check((yield from memory_write("$MEM." + ref, value)))


def send(target, value):
    msg = yield from send_instruction(target, value)
    if msg.startswith(("Error:", "Illegal:")):
        raise ValueError(msg[:200])


def close(name):
    check((yield from close_conversation(name)), "对话 " + name + " 已关闭")


def load(name):
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    if (not name or len(name) > 20 or name[0] not in alphabet
            or any(c not in alphabet + "0123456789_" for c in name)
            or name in ("init", "desk", "loader", "idle", "panel", "resume", "shutdown")):
        raise ValueError("程序名不合规或保留")
    names = json.loads((yield from memory_read("$MEM.board")))
    src = yield from memory_read("$MEM.work." + name)
    if not src or src.startswith(("Error:", "Illegal:")) or len(src) > 12000:
        raise ValueError("找不到源码或源码超过 12000 字符")
    if name in names:
        yield from close(name)
        names.remove(name)
        yield from write("board", json.dumps(names))
    if len(names) >= 4:
        raise ValueError("名录已满")
    yield from write("slot.content", src)
    check((yield from create_cmd(system_ref="$MEM.slot", para_ref="$MEM.command",
                                 member_name=name)), "Success created: " + name)
    names.append(name)
    yield from write("board", json.dumps(names))
