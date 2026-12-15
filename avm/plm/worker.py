"""PLM 进程 worker：在 stdin/stdout 上处理 JSON lines 请求。

计划 plan-plm-process-boundary-2026-12-14。宿主通过 `avm.plm.process.PLMProcess`
启动本模块，一行一条请求、一行一条响应。协议写到原始 stdout；fd 1 随后重定向到
stderr，因此程序里的 `print` 不会破坏帧。

只接受内建 PLM 名。镜像声明的类在子进程里没有可导入的模块名，宿主独占实现需要
注入通道，两者都拒绝。
"""

import json
import os
import sys

_MAX_ERROR_CHARS = 2000


def _open_protocol_stream():
    """把原始 stdout 留给协议，进程级 stdout 改到 stderr。"""
    fd = os.dup(1)
    os.dup2(2, 1)
    stream = os.fdopen(fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr
    return stream


def _error_payload(exc: BaseException) -> dict:
    return {"type": type(exc).__name__, "message": str(exc)[:_MAX_ERROR_CHARS]}


def _respond(out, rid, ok, result=None, error=None) -> None:
    """写一条响应；结果无法序列化时改回错误响应。"""
    message = {"id": rid, "ok": ok}
    if ok:
        message["result"] = result
    else:
        message["error"] = error or {"type": "Error", "message": ""}
    try:
        line = json.dumps(message, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        line = json.dumps(
            {"id": rid, "ok": False, "error": _error_payload(exc)}, ensure_ascii=False,
        )
    out.write(line + "\n")
    out.flush()


def _load_plm(model):
    from .registry import default_registry

    registry = default_registry()
    if not isinstance(model, str) or not registry.has_builtin(model):
        raise ValueError(f"worker 只接受内建 PLM，得到 {model!r}")
    if registry.is_host_only(model):
        raise ValueError(f"{model} 需要宿主通道，不能在子进程中运行")
    return registry.create(model)


def main() -> int:
    out = _open_protocol_stream()
    plm = None
    for raw in sys.stdin.buffer:
        try:
            line = raw.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            _respond(out, None, False, error=_error_payload(exc))
            continue
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError as exc:
            _respond(out, None, False, error=_error_payload(exc))
            continue
        rid = request.get("id")
        op = request.get("op")
        try:
            if op == "init":
                plm = _load_plm(request.get("model"))
                result = {"pid": os.getpid()}
            elif op == "handle":
                if plm is None:
                    raise RuntimeError("worker 尚未 init")
                result = plm.handle_messages(
                    request.get("messages") or [], request.get("params") or {},
                )
            elif op == "restore":
                if plm is None:
                    raise RuntimeError("worker 尚未 init")
                restore = getattr(plm, "restore_state", None)
                if callable(restore):
                    restore(request.get("messages") or [], request.get("params") or {})
                result = None
            elif op == "close":
                _respond(out, rid, True, result=None)
                break
            else:
                raise ValueError(f"未知 op: {op!r}")
        except Exception as exc:
            _respond(out, rid, False, error=_error_payload(exc))
        else:
            _respond(out, rid, True, result=result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
