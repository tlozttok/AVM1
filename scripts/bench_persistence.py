#!/usr/bin/env python3
"""持久化路径的离线基准：日志提交、历史查询、消息组装、快照体积。

只使用脚本化执行器，不调用真实模型。所有样本在临时目录运行，输出 JSON，
便于比较改动前后。示例：

    python scripts/bench_persistence.py journal --turns 1000 --payload-bytes 200
    python scripts/bench_persistence.py journal --turns 1000 --sync batch --sync-turns 10
    python scripts/bench_persistence.py history --turns 1000 --payload-bytes 200
    python scripts/bench_persistence.py assemble --messages 6001
    python scripts/bench_persistence.py snapshot --turns 3000
"""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from persist_helpers import load_core, out_path, run_turns, write_image  # noqa: E402
from avm.execution.executor import assemble_messages  # noqa: E402
from avm.info_devices import HistoryDevice  # noqa: E402
from avm.persistence.journal import Journal  # noqa: E402
from avm.persistence.snapshot import snapshot, write_atomic  # noqa: E402


def _responses(turns: int, payload_bytes: int):
    body = "x" * max(0, payload_bytes)
    return [
        ("", [{
            "call_id": f"c{index}",
            "cmd_type": "memory_write",
            "args": {"ref": "$MEM.dst", "content": f"value-{index}-{body}"},
        }])
        for index in range(turns)
    ]


def _new_core(tmp: Path, turns: int, payload_bytes: int, *, journal: bool):
    image = write_image(tmp, journal=journal, snapshot=False)
    core = load_core(image, _responses(turns, payload_bytes))
    if journal:
        core.attach_journal(core.journal_path)
    return core, image


def bench_journal(args) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        core, image = _new_core(
            Path(tmpdir), args.turns, args.payload_bytes, journal=True,
        )
        core.journal_sync = args.sync
        core.journal_sync_turns = args.sync_turns
        core.detach_journal()
        core.attach_journal(core.journal_path)
        real_fsync = os.fsync
        fsync_calls = 0

        def counting_fsync(fd):
            nonlocal fsync_calls
            fsync_calls += 1
            return real_fsync(fd)

        os.fsync = counting_fsync
        try:
            started = time.perf_counter()
            run_turns(core, args.turns)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        finally:
            os.fsync = real_fsync
        path = out_path(image, "run.journal")
        return {
            "turns": args.turns,
            "payload_bytes": args.payload_bytes,
            "sync": args.sync,
            "sync_turns": args.sync_turns,
            "elapsed_ms": round(elapsed_ms, 1),
            "ms_per_turn": round(elapsed_ms / max(1, args.turns), 3),
            "journal_bytes": os.path.getsize(path),
            "last_seq": core.journal.last_seq(),
            "durable_seq": core.journal.durable_seq(),
            "fsync_calls": fsync_calls,
        }


def bench_history(args) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        core, _ = _new_core(
            Path(tmpdir), args.turns, args.payload_bytes, journal=True,
        )
        # 历史查询本身不测试提交成本；用批同步缩短准备阶段。
        core.journal_sync = "batch"
        core.journal_sync_turns = 10
        core.detach_journal()
        core.attach_journal(core.journal_path)
        core._pick_next_active()
        device = HistoryDevice(core)
        records_read = 0
        original = Journal.iter_records

        def counting(self, after_seq=0):
            nonlocal records_read
            for record in original(self, after_seq):
                records_read += 1
                yield record

        Journal.iter_records = counting
        run_ms = 0.0
        query_ms = 0.0
        try:
            for _ in range(args.turns):
                started = time.perf_counter()
                core.advance_conversation()
                run_ms += (time.perf_counter() - started) * 1000.0
                started = time.perf_counter()
                device.resolve_path(["recent"])
                query_ms += (time.perf_counter() - started) * 1000.0
        finally:
            Journal.iter_records = original
        return {
            "turns": args.turns,
            "payload_bytes": args.payload_bytes,
            "run_ms": round(run_ms, 1),
            "query_ms": round(query_ms, 1),
            "records_read": records_read,
            "journal_bytes": os.path.getsize(core.journal.path),
        }


def bench_assemble(args) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        turns = max(1, args.messages // 2)
        core, _ = _new_core(
            Path(tmpdir), turns, args.payload_bytes, journal=False,
        )
        run_turns(core, turns)
        conversation = core._conv_by_cid[0]
        samples = []
        for _ in range(20):
            started = time.perf_counter()
            assemble_messages(conversation)
            samples.append((time.perf_counter() - started) * 1000.0)
        return {
            "messages": len(conversation.messages),
            "payload_bytes": args.payload_bytes,
            "median_ms": round(statistics.median(samples), 3),
            "min_ms": round(min(samples), 3),
            "max_ms": round(max(samples), 3),
        }


def bench_snapshot(args) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        core, _ = _new_core(
            Path(tmpdir), args.turns, args.payload_bytes, journal=False,
        )
        run_turns(core, args.turns)
        doc = snapshot(core)
        indent_text = json.dumps(doc, ensure_ascii=False, indent=2)
        compact_text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
        target = str(Path(tmpdir) / "bench.snapshot.json")
        started = time.perf_counter()
        write_atomic(target, doc)
        write_ms = (time.perf_counter() - started) * 1000.0
        return {
            "turns": args.turns,
            "messages": sum(len(item.get("messages") or [])
                            for item in doc.get("conversations") or []),
            "payload_bytes": args.payload_bytes,
            "indent_bytes": len(indent_text.encode("utf-8")),
            "compact_bytes": len(compact_text.encode("utf-8")),
            "write_ms": round(write_ms, 1),
            "file_bytes": os.path.getsize(target),
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("journal", "history", "assemble", "snapshot"))
    parser.add_argument("--turns", type=int, default=1000)
    parser.add_argument("--payload-bytes", type=int, default=200)
    parser.add_argument("--messages", type=int, default=6001)
    parser.add_argument("--sync", choices=("each", "batch"), default="each")
    parser.add_argument("--sync-turns", type=int, default=10)
    args = parser.parse_args(argv)
    if args.sync_turns < 1:
        parser.error("--sync-turns 必须是正整数")
    handlers = {
        "journal": bench_journal,
        "history": bench_history,
        "assemble": bench_assemble,
        "snapshot": bench_snapshot,
    }
    result = handlers[args.command](args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
