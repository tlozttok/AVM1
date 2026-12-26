"""Dispatch a fixed reminder after the writer has yielded. DESK is bound by the image."""


def handle(cmd):
    message = "登记格式有误，查 $" + DESK + ".copy 后可更正。"
    if cmd == message:
        return (yield from send_instruction(DESK, message))
