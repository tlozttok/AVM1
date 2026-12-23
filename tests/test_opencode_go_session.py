"""OpenCode Go 会话 header；全程假客户端，无网络。"""
from types import SimpleNamespace

from avm.execution.llm_chat import LMU
from avm.types import Conversation, MetaDict, SystemMessage

GO = "https://opencode.ai/inference/go/openai/v1"


class Completions:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            return iter([])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content="ok", tool_calls=None))])


def attach_fake(lmu):
    fake = Completions()
    lmu._client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return fake.calls


def conv(uid=None):
    return Conversation(uid=uid, messages=[SystemMessage("test")])


def para():
    return MetaDict(data={"model": "test-model", "temperature": "0.1"},
                    ctrl={"type": "para"})


def test_go_stable_per_conversation_in_both_paths():
    lmu = LMU(base_url=GO + "/")
    calls = attach_fake(lmu)
    a, b = conv("u1-1"), conv("u1-2")
    lmu.exec(a, para())
    list(lmu.stream(b, para()))
    list(lmu.stream(a, para()))
    list(lmu.stream(conv("u1-1"), para()))
    headers = [x["extra_headers"] for x in calls]
    assert headers[0] == headers[2] == headers[3]
    assert headers[0]["x-opencode-session"] != headers[1]["x-opencode-session"]
    assert headers[0]["User-Agent"] == "AVM1"
    assert headers[0]["x-opencode-session"].startswith("ses_")
    assert calls[0]["temperature"] == 0.1
    assert LMU(base_url=GO)._request_params(a, para())["extra_headers"] != headers[0]
    # A new SDK client does not reset routing within the same adapter.
    calls = attach_fake(lmu)
    list(lmu.stream(a, para()))
    assert calls[0]["extra_headers"] == headers[0]


def test_go_unregistered_conversations_have_stable_distinct_ids():
    lmu = LMU(base_url=GO)
    a, b = conv(), conv()
    headers = lambda c: lmu._request_params(c, para())["extra_headers"]
    assert headers(a) == headers(a)
    assert headers(a)["x-opencode-session"] != headers(b)["x-opencode-session"]


def test_other_chat_endpoints_unchanged():
    for endpoint in (None, "https://api.deepseek.com", GO.replace("opencode.ai", "example.org")):
        lmu = LMU(base_url=endpoint)
        calls = attach_fake(lmu)
        a = conv("u1-1")
        lmu.exec(a, para())
        list(lmu.stream(a, para()))
        assert all("extra_headers" not in c for c in calls)
