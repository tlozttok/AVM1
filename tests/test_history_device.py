"""$MEM.history 索引：增量更新、关闭/删除、日志替换与重建一致性。"""

import json
from types import SimpleNamespace

from avm.info_devices import HistoryDevice
from avm.persistence.journal import Journal


def _create(uid, cid, *, name=None, messages=None):
    return {
        "v": 5, "generation": 1, "cid": cid, "uid": uid,
        "changes": [
            {"kind": "effect", "effect": {
                "kind": "conversation_create",
                "conversation": {
                    "uid": uid, "cid": cid, "name": name,
                    "messages": list(messages or []),
                },
            }},
        ],
    }


def _message(uid, cid, role, content):
    return {
        "v": 5, "generation": 1, "cid": cid, "uid": uid,
        "changes": [{"kind": "message", "message": {
            "role": role, "content": content,
        }}],
    }


def _close(uid, cid):
    return {
        "v": 5, "generation": 1, "cid": cid, "uid": uid,
        "changes": [{"kind": "effect", "effect": {
            "kind": "conversation_close", "cid": cid, "uid": uid,
        }}],
    }


def _device(tmp_path, records):
    journal = Journal(str(tmp_path / "j.jsonl"))
    for record in records:
        journal.append(record)
    return HistoryDevice(SimpleNamespace(journal=journal)), journal


def test_incremental_index_reads_only_new_records(tmp_path, monkeypatch):
    device, journal = _device(tmp_path, [
        _create("u1-0", 0, name="a"),
        _message("u1-0", 0, "assistant", "one"),
    ])
    calls = []
    original = Journal.iter_records

    def counting(self, after_seq=0):
        count = 0
        for record in original(self, after_seq):
            count += 1
            yield record
        calls.append((after_seq, count))

    monkeypatch.setattr(Journal, "iter_records", counting)
    assert device.resolve_path(["recent"]) == "[]"
    journal.append(_message("u1-0", 0, "assistant", "two"))
    assert device.resolve_path(["recent"]) == "[]"
    assert calls == [(0, 2), (2, 1)]


def test_incremental_result_matches_rebuild(tmp_path):
    device, journal = _device(tmp_path, [
        _create("u1-0", 0, name="a"),
        _create("u1-1", 1, name="b"),
        _message("u1-0", 0, "assistant", "a1"),
        _message("u1-1", 1, "assistant", "b1"),
        _close("u1-1", 1),
    ])
    incremental = {
        "recent": device.resolve_path(["recent"]),
        "a": device.resolve_path(["by_uid", "u1-0"]),
        "b": device.resolve_path(["by_uid", "u1-1"]),
        "a_messages": device.resolve_path(["by_uid", "u1-0", "messages"]),
        "b_messages": device.resolve_path(["by_uid", "u1-1", "messages"]),
    }
    device._cache = None
    device._cache_seq = None
    rebuilt = {
        "recent": device.resolve_path(["recent"]),
        "a": device.resolve_path(["by_uid", "u1-0"]),
        "b": device.resolve_path(["by_uid", "u1-1"]),
        "a_messages": device.resolve_path(["by_uid", "u1-0", "messages"]),
        "b_messages": device.resolve_path(["by_uid", "u1-1", "messages"]),
    }
    assert incremental == rebuilt
    assert json.loads(rebuilt["recent"]) == ["u1-1"]
    assert json.loads(rebuilt["a"])["message_count"] == 1
    assert json.loads(rebuilt["b"])["message_count"] == 1
    assert json.loads(rebuilt["a_messages"])[0]["content"] == "a1"


def test_journal_replacement_and_truncate_rebuild(tmp_path):
    device, journal = _device(tmp_path, [
        _create("u1-0", 0, name="a"),
        _close("u1-0", 0),
    ])
    assert json.loads(device.resolve_path(["recent"])) == ["u1-0"]

    # 换成新的 Journal 对象：即使 last_seq 相同也要重建。
    device._core.journal = Journal(journal.path)
    assert json.loads(device.resolve_path(["recent"])) == ["u1-0"]

    device._core.journal.truncate(1)
    assert json.loads(device.resolve_path(["recent"])) == []


def test_closed_order_tracks_latest_close_or_delete(tmp_path):
    device, journal = _device(tmp_path, [
        _create("u1-0", 0),
        _create("u1-1", 1),
        _close("u1-0", 0),
        _close("u1-1", 1),
        {"v": 5, "generation": 1, "cid": 1, "uid": "u1-1", "changes": [
            {"kind": "effect", "effect": {
                "kind": "conversation_delete", "cid": 1, "uid": "u1-1",
            }},
        ]},
    ])
    assert json.loads(device.resolve_path(["recent"])) == ["u1-1", "u1-0"]


def test_truncate_refill_to_same_length_rebuilds(tmp_path):
    device, journal = _device(tmp_path, [
        _create("u1-0", 0, name="a"),
        _message("u1-0", 0, "assistant", "stale"),
    ])
    first = json.loads(device.resolve_path(["by_uid", "u1-0", "messages"]))
    assert [m["content"] for m in first] == ["stale"]

    journal.truncate(1)
    journal.append(_message("u1-0", 0, "assistant", "replacement"))

    messages = json.loads(device.resolve_path(["by_uid", "u1-0", "messages"]))
    assert [m["content"] for m in messages] == ["replacement"]


def test_truncate_refill_beyond_original_length_rebuilds(tmp_path):
    device, journal = _device(tmp_path, [
        _create("u1-0", 0, name="a"),
        _message("u1-0", 0, "assistant", "stale"),
    ])
    device.resolve_path(["by_uid", "u1-0", "messages"])

    journal.truncate(1)
    journal.append(_message("u1-0", 0, "assistant", "replacement"))
    journal.append(_message("u1-0", 0, "assistant", "third"))

    messages = json.loads(device.resolve_path(["by_uid", "u1-0", "messages"]))
    assert [m["content"] for m in messages] == ["replacement", "third"]
