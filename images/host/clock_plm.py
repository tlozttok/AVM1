"""host 镜像专用的时钟 PLM，保留 CommandPLM 的沙箱和工具协议。"""

import time

from avm.plm import CommandPLM


class ClockCommandPLM(CommandPLM):
    """每次交给 Core 投递前同步等 125 毫秒，回执收尾不等待。"""

    _sleep = staticmethod(time.sleep)

    def handle_messages(self, raw_messages, params):
        response = super().handle_messages(raw_messages, params)
        calls = response.get("tool_calls") or ()
        if any(call["function"]["name"] == "send_instruction" for call in calls):
            self._sleep(0.125)
        return response
