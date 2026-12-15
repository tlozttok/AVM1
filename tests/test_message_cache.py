"""Conversation API 消息投影缓存：命中、失效与批次拼接隔离。"""

from avm.execution.executor import assemble_messages, commit_round
from avm.types import (
    AssistantMessage, Conversation, SystemMessage, ToolMessage, UserMessage,
)


def _conversation():
    return Conversation(messages=[
        SystemMessage(content="sys"),
        UserMessage(content="hello"),
        AssistantMessage(content="world"),
    ])


def test_cache_returns_equal_but_independent_outer_dicts():
    conv = _conversation()
    first = conv.to_api_messages()
    second = conv.to_api_messages()
    assert first == second
    assert first[0] is not second[0]
    second[0]["content"] = "changed"
    assert conv.to_api_messages()[0]["content"] == "sys"


def test_append_message_invalidates_cache():
    conv = _conversation()
    assert len(conv.to_api_messages()) == 3
    conv.append_message(ToolMessage(content="result", tool_call_id="c1"))
    assert len(conv.to_api_messages()) == 4
    assert conv.to_api_messages()[-1]["content"] == "result"


def test_direct_message_append_is_detected_by_length():
    conv = _conversation()
    assert len(conv.to_api_messages()) == 3
    conv.messages.append(UserMessage(content="late"))
    assert len(conv.to_api_messages()) == 4


def test_assemble_messages_does_not_write_batch_into_cache():
    conv = _conversation()
    before = conv.to_api_messages()
    conv.user_batch.add_tool_response("tool result", "c1")
    assembled = assemble_messages(conv)
    assert len(assembled) == len(before) + 1
    assert len(conv.to_api_messages()) == len(before)
    assert assembled[-1]["role"] == "tool"


def test_commit_round_streaming_assistant_uses_append_message():
    conv = _conversation()
    before = len(conv.to_api_messages())
    commit_round(conv, assistant=AssistantMessage(content="streamed"))
    after = conv.to_api_messages()
    assert len(after) == before + 1
    assert after[-1]["content"] == "streamed"


def test_projection_copies_nested_tool_arguments():
    conv = Conversation(messages=[
        SystemMessage(content="sys"),
        UserMessage(content="hi"),
        AssistantMessage(content="", tool_calls=[{
            "id": "c1",
            "type": "function",
            "function": {"name": "memory_read", "arguments": '{"ref": "$MEM.x"}'},
        }]),
    ])
    first = conv.to_api_messages()
    call = first[-1]["tool_calls"][0]
    call["id"] = "changed"
    call["function"]["arguments"] = "tampered"

    again = conv.to_api_messages()[-1]["tool_calls"][0]
    assert again["id"] == "c1"
    assert again["function"]["arguments"] == '{"ref": "$MEM.x"}'
