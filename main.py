#!/usr/bin/env python3
"""AVM 调试入口：加载系统镜像并运行。

用法:
    python main.py <image.json>             # 加载镜像并运行
    python main.py <image.json> --frames    # 运行结束后打印监测帧摘要（stderr）
    python main.py <image.json> --transcript api.txt  # API 调用全文落盘
    python main.py <image.json> --checkpoint-in cp.json  # 启动时加载单对话检查点（跳过 init，调试用）
    python main.py <image.json> --restore snap.json      # 从重启快照恢复（随后按 journal_to 重放日志尾部）
    python main.py <image.json> --mode resume|reboot|reset|auto  # 启动模式（缺省 auto）
    python main.py <image.json> --core-dump out.json     # 内核崩溃时写 core dump

文件内配置调试（VSCode 里固定运行 python main.py，参数改 debug.json 即可）:
    python main.py                          # 从 debug.json 读取 image/frames/transcript/checkpoint_in/restore
    python main.py --debug-config other.json
"""
import argparse
import json
import os
import sys

from avm.persistence.boot import (
    add_core_dump_args, add_mode_arg, add_restore_arg, boot, dump_on_death,
    write_snapshot,
)
from avm.exceptions import VMMemoryError, RunnerStop
from avm.image import ImageError
from avm.monitor import Monitor
from avm.execution.llm_config import LLMConfigError, add_llm_config_arg
from avm.execution.services import services_from_host


def _load_config(path: str) -> dict:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"调试配置文件不存在: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"调试配置必须是对象: {path}")
    return cfg


def _print_frames(core) -> None:
    frames = core.monitor.frames()
    if not frames:
        print("[AVM] 无监测帧", file=sys.stderr)
        return
    print(f"[AVM] 监测帧：基线 + {len(frames) - 1} 轮推进", file=sys.stderr)
    for f in frames:
        line = (
            f"  seq={f.seq} active={f.sched['active_uid']} "
            f"ready={f.sched['ready_uids']} dormant={f.sched['dormant_uids']}"
        )
        tools = [t.get("cmd_type") for t in (f.lmu.get("tool_calls") or [])]
        if tools:
            line += f" tools={tools}"
        events = f.lmu.get("events") or []
        if events:
            line += f" events={len(events)}"
        result = f.lmu.get("result")
        if result:
            line += f" result={result[:80]!r}"
        error = f.lmu.get("error")
        if error:
            line += f" ERROR={error}"
        print(line, file=sys.stderr)


def _wait_for_api_resume(core) -> str:
    """终端宿主遇到 API 暂停：等一次回车再继续；非 tty/EOF 按退出处理。

    返回 "resume"（清暂停后继续 run）、"eof"（写回内存后退出）或
    "interrupt"（Ctrl+C，按中断退出、不写快照）。
    """
    print(
        f"[AVM] API 暂停（{core.pause_category}）：{core.pause_reason}",
        file=sys.stderr,
    )
    stdin = sys.stdin
    is_tty = bool(getattr(stdin, "isatty", lambda: False)())
    if stdin is None or not is_tty:
        print("[AVM] 输入不是终端，按退出处理（写回内存）", file=sys.stderr)
        return "eof"
    try:
        input("[AVM] 按回车恢复执行（Ctrl+C 退出）：")
    except EOFError:
        print("\n[AVM] EOF，按退出处理（写回内存）", file=sys.stderr)
        return "eof"
    except KeyboardInterrupt:
        print("\n[AVM] 收到中断，写回后退出", file=sys.stderr)
        return "interrupt"
    return "resume"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AVM 调试入口")
    parser.add_argument("image", nargs="?", help="系统镜像 JSON 文件路径（缺省时从 --debug-config 读取）")
    parser.add_argument("--frames", action="store_true", help="运行结束后打印监测帧摘要（stderr）")
    parser.add_argument("--transcript", metavar="PATH", help="API 调用全文写入该文件（监测器）")
    parser.add_argument("--checkpoint-in", metavar="PATH",
                        help="调试用：启动时加载单对话检查点（跳过 init，恢复为就绪对话）")
    parser.add_argument("--debug-config", metavar="PATH", default="debug.json",
                        help="无 image 参数时的配置文件（默认 debug.json）")
    add_core_dump_args(parser)
    add_restore_arg(parser)
    add_mode_arg(parser)
    add_llm_config_arg(parser)
    return parser


def _as_path(path, base_dir: str):
    """相对路径按配置文件所在目录展开；绝对路径与空值原样返回。"""
    if path and not os.path.isabs(path):
        return os.path.join(base_dir, path)
    return path


def _resolve_options(args) -> dict:
    """命令行与 debug.json 合并成一组生效配置；命令行优先，配置不成立时返回 None。

    只有没给 image 时才读 debug.json：那时所有路径都相对配置文件所在目录解析，
    而不是相对当前工作目录——否则从别的目录起 main.py 就找不到镜像。
    """
    frames = args.frames
    transcript = args.transcript
    checkpoint_in = args.checkpoint_in
    restore = args.restore
    mode = None if args.mode == "auto" else args.mode
    image = args.image
    config_dir = os.getcwd()
    if image is None:
        cfg_path = args.debug_config
        try:
            cfg = _load_config(cfg_path)
        except (OSError, ValueError) as e:
            print(f"[AVM] 调试配置错误: {e}", file=sys.stderr)
            return None
        image = cfg.get("image")
        if not isinstance(image, str) or not image:
            print(f"[AVM] {cfg_path} 中缺少 image 字段，且未提供命令行参数", file=sys.stderr)
            return None
        config_dir = os.path.dirname(os.path.abspath(cfg_path))
        image = image if os.path.isabs(image) else os.path.join(config_dir, image)
        frames = frames or bool(cfg.get("frames"))
        transcript = transcript or cfg.get("transcript")
        checkpoint_in = checkpoint_in or cfg.get("checkpoint_in")
        restore = restore or cfg.get("restore")
        # debug.json 里的 mode 与命令行同义；缺省 auto。
        mode = mode or cfg.get("mode") or "auto"
    return {
        "image": image,
        "frames": frames,
        "transcript": _as_path(transcript, config_dir),
        "checkpoint_in": _as_path(checkpoint_in, config_dir),
        "restore": _as_path(restore, config_dir),
        "mode": mode or "auto",
        "core_dump": args.core_dump,
        "no_core_dump": args.no_core_dump,
        "llm_config": getattr(args, "llm_config", None),
    }


def _boot(opts: dict):
    """加载镜像并返回内核；镜像有问题时打印原因返回 None（由 main 转成退出码 1）。"""
    try:
        services = services_from_host(opts.get("llm_config"))
    except LLMConfigError as e:
        print(f"[AVM] LLM 配置错误: {e}", file=sys.stderr)
        return None
    try:
        return boot(opts["image"], mode=opts["mode"],
                    checkpoint_in=opts["checkpoint_in"], restore=opts["restore"],
                    services=services)
    except (ImageError, VMMemoryError, OSError, ValueError) as e:
        print(f"[AVM] 镜像错误: {e}", file=sys.stderr)
        return None


def _run_until_stop(core) -> tuple:
    """跑到内核停下：API 暂停就等宿主恢复。返回 (退出码, 是否允许写快照)。

    只有"正常跑完"和"宿主按回车恢复后跑完"算安全点；中断退出不写快照，
    否则恢复出来的状态会和调用方的预期不一致。
    """
    status = 0
    snapshot_ok = True
    try:
        while True:
            core.run()
            if not core.paused:
                break
            action = _wait_for_api_resume(core)
            if action != "resume":
                if action == "interrupt":
                    status = 130
                    snapshot_ok = False
                break
            core.clear_api_pause()
    except RunnerStop as e:
        print(f"[AVM] {e}", file=sys.stderr)
    except KeyboardInterrupt:
        print("[AVM] 收到中断，写回后退出", file=sys.stderr)
        status = 130
        snapshot_ok = False
    return status, snapshot_ok


def _finish(core, snapshot_ok: bool, opts: dict) -> None:
    """收尾三件事：安全点写重启快照 → 内存写回 → 帧摘要。互不阻断，前一步失败不影响后一步。"""
    if snapshot_ok:
        write_snapshot(core)
    persist_to = getattr(core, "persist_to", None)
    if persist_to:
        try:
            os.makedirs(os.path.dirname(persist_to) or ".", exist_ok=True)
            core.mem.save(persist_to)
            print(f"[AVM] 内存已写回 {persist_to}", file=sys.stderr)
        except OSError as e:
            print(f"[AVM] 写回失败: {e}", file=sys.stderr)
    if opts["frames"]:
        _print_frames(core)


def main(argv=None) -> int:
    args = _build_parser().parse_args(argv)
    opts = _resolve_options(args)
    if opts is None:
        return 1

    core = _boot(opts)
    if core is None:
        return 1
    if opts["transcript"]:
        core.monitor = Monitor(max_frames=2000, transcript_path=opts["transcript"])
    if opts["no_core_dump"]:
        core.core_dump_enabled = False

    status = 0
    snapshot_ok = True  # 只有安全点退出才写重启快照
    try:
        status, snapshot_ok = _run_until_stop(core)
    except BaseException as e:
        # 内核死亡（不变量被破坏或未捕获缺陷）：先落现场快照，再保留原始 traceback 往上抛
        dump_on_death(core, e, opts["core_dump"])
        snapshot_ok = False
        raise
    finally:
        _finish(core, snapshot_ok, opts)
    return status


if __name__ == "__main__":
    sys.exit(main())
