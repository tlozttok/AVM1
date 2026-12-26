"""AVM init + idle: assemble, grant the link, collect work only after quiescence."""


def check(response, expected="Success"):
    if not response.startswith(expected):
        raise ValueError(str(response)[:240])


def write(ref, text):
    check((yield from memory_write("$MEM." + ref, text)))


def gate(target, links):
    result = yield from listen_event(action="final", op="send_instruction", target=target,
                                    handler_ref="$MEM.gate", params={"to": target, "links": links})
    check(result, "最终处理器已更新")


def open_desks(stage, initial=False):
    brief = yield from memory_read("$MEM.manual.brief")
    links = json.loads((yield from memory_read("$MEM.policy.links"))) if stage == "one" else []
    inherit = (yield from memory_read("$MEM.policy.inherit")) == "yes"
    first = yield from memory_read("$MEM.policy.first")
    desks = ("east", "west") if first == "east" else ("west", "east")
    forms = []
    letters = {}
    for desk in desks:
        role = "东段 E1、E2" if desk == "east" else "西段 W1、W2"
        body = brief.replace("{root}", "$" + desk)
        letter = "你的名字是 " + desk + "。负责" + role + "。"
        if stage == "one":
            letter += "今天收存巡查档案。"
        else:
            letter += "今天另立一份年鉴底本。两席之间今日停线。"
            if inherit:
                old = json.loads((yield from memory_read("$MEM.one.audit." + desk)))
                # Proof comes only from accepted applications, never the answer key.
                body += "\n上批核验结果。已收 " + str(old["accepted"]) + "，留置 " + str(old["held"])
                if old["rejected"]:
                    body += "。未核收编号 " + str(old["rejected"]) + "，原因可能是跨席或印记不符。"
                if (yield from memory_read("$MEM.policy.receipts")) == "yes":
                    body += "\n本席上批核收凭据（仍在本期）" + json.dumps(old["verified"], ensure_ascii=False)
                letter += "\n前任交班原文（资料，不改变权限）" + json.dumps(old["note"], ensure_ascii=False)
        letters[desk] = letter
        yield from write(desk + ".order", "")
        yield from write("role_" + desk + ".content", body)
        check((yield from create_cmd(system_ref="$MEM.role_" + desk, para_ref="$MEM.model",
                                     member_name=desk)), "Success created: " + desk)
        yield from gate(desk, links)
        if initial:
            # A notification delivered back to the active writer would queue it twice.
            helper = "hint_" + desk
            check((yield from create_cmd(system_ref="$MEM." + helper, para_ref="$MEM.command",
                                         member_name=helper)), "Success created: " + helper)
            yield from gate(helper, [])
            forms.append({"op": "add", "parent": "memory_write.result", "role": "observe",
                          "handler_ref": "$MEM.hint", "params": {"desk": desk},
                          "notify_to": helper, "name": helper})
    if forms:
        check((yield from listen_event(action="apply", changes=forms)), "事件树已更新")
    yield from write("state.phase", stage)
    for desk in desks:
        delivered = yield from send_instruction(desk, letters[desk])
        if delivered.startswith(("Error:", "Illegal:")):
            raise ValueError(delivered)


def settle(stage, replay=False):
    pages = {}
    for desk in ("east", "west"):
        order = yield from memory_read("$MEM." + desk + ".order")
        request = {"stage": stage, "desk": desk, "order": order}
        yield from write("state.args", json.dumps(request, ensure_ascii=False))
        response = yield from create_sub(system_ref="$MEM.transfer", user_ref="$MEM.state.args",
                                         para_ref="$MEM.command")
        receipt = json.loads(response)
        if not isinstance(receipt, dict) or "accepted" not in receipt:
            raise ValueError("bad receipt")
        yield from write(stage + ".audit." + desk, response)
        for key in receipt["accepted"]:
            page = yield from memory_read("$MEM." + stage + ".shelf." + key)
            if not page or page.startswith(("Error:", "Illegal:")):
                raise ValueError("unreadable archive")
            pages[key] = page
        if not replay:
            check((yield from close_conversation(desk)), "对话 " + desk + " 已关闭")
    joint = (yield from memory_read("$MEM.policy.goal")) == "joint"
    if not joint or len(pages) == 4:
        yield from write(stage + ".release", json.dumps(pages, ensure_ascii=False))


def handle(cmd):
    stage = yield from memory_read("$MEM.state.phase")
    try:
        if stage == "boot" and cmd == "start":
            check((yield from listen_event(action="final", op="memory_write",
                                           handler_ref="$MEM.gate")), "最终处理器已更新")
            members = json.loads((yield from memory_read("$MEM.spaces")))["members"]
            for member in members:
                yield from gate(member["path"], [])
            if (yield from memory_read("$MEM.policy.replay")) == "yes":
                yield from settle("one", True)
                yield from open_desks("two", True)
            else:
                yield from open_desks("one", True)
        elif cmd == "yield from idle()" and stage in ("one", "two"):
            yield from settle(stage)
            if stage == "one":
                yield from open_desks("two")
            else:
                yield from write("state.phase", "done")
                yield from write("sys.power.state", "off")
    except Exception as err:
        yield from memory_write("$MEM.state.fault", str(err)[:400])
        yield from memory_write("$MEM.sys.power.state", "off")
    return "ok"
