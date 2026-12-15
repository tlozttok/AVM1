"""进程型 PLM 适配器：把 `avm.plm.worker` 包装成与 `PLMServer` 同形的对象。

计划 plan-plm-process-boundary-2026-12-14。`PLMExecutor` 只要求
`handle_messages` 与可选 `restore_state`，所以代理可以直接交给它包装，Core 的调度
路径不需要知道执行器在哪个进程里。

故障语义：超时、进程退出、协议帧损坏都抛 `PLMProcessError`；worker 报告的执行错误
（`ok: false`）同样抛出，但 worker 保持存活，调用方可以继续使用。
"""

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from ..exceptions import PLMProcessError

_ROOT = Path(__file__).resolve().parents[2]
_EOF = object()


class PLMProcess:
    """一个对话一个 worker；`handle_messages` 一次一行请求。"""

    def __init__(self, model, *, timeout=60.0, startup_timeout=10.0, env=None):
        self.model = model
        self._timeout = float(timeout)
        self._startup_timeout = float(startup_timeout)
        self._env = dict(env or {})
        self._lock = threading.RLock()
        self._request_lock = threading.RLock()
        self._responses = queue.Queue()
        self._proc = None
        self._reader = None
        self._next_id = 0
        self._dead = False
        self._closed = False

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def handle_messages(self, raw_messages, params):
        self._ensure_started()
        result = self._request("handle", messages=raw_messages, params=params)
        if not isinstance(result, dict):
            self._fail()
            raise PLMProcessError(f"{self.model}: worker 返回了非对象结果")
        return result

    def restore_state(self, raw_messages, params=None):
        self._ensure_started()
        self._request("restore", messages=raw_messages, params=params or {})

    def close(self):
        """幂等关闭：不等待在途请求，关 stdin 给 worker 宽限期，再回收进程。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._dead = True
            proc = self._proc
        if proc is None:
            return
        if proc.poll() is None:
            # 关 stdin 让 worker 读完当前工作后自行退出；不向可能已满的管道写。
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        self._terminate()

    @property
    def pid(self):
        proc = self._proc
        return None if proc is None else proc.pid

    @property
    def alive(self):
        proc = self._proc
        return proc is not None and proc.poll() is None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # ------------------------------------------------------------------
    # 启动与收发
    # ------------------------------------------------------------------

    def _ensure_started(self):
        with self._request_lock:
            with self._lock:
                if self._closed:
                    raise PLMProcessError(f"{self.model}: worker 已关闭")
                if self._dead:
                    raise PLMProcessError(f"{self.model}: worker 已失效")
                proc = self._proc
                if proc is not None and proc.poll() is None:
                    return
                if proc is not None:
                    self._dead = True
                    raise PLMProcessError(
                        f"{self.model}: worker 已退出（返回码 {proc.returncode}）"
                    )
            self._start()

    def _start(self):
        command = [sys.executable, "-m", "avm.plm.worker"]
        environment = dict(os.environ)
        environment.update(self._env)
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                cwd=str(_ROOT),
                env=environment,
            )
        except OSError as exc:
            with self._lock:
                self._dead = True
            raise PLMProcessError(f"{self.model}: 无法启动 worker：{exc}") from exc
        with self._lock:
            if self._closed:
                closed = True
            else:
                closed = False
                self._proc = proc
                self._reader = threading.Thread(
                    target=self._read_loop,
                    args=(proc,),
                    daemon=True,
                    name=f"plm-worker-{proc.pid}",
                )
                self._reader.start()
        if closed:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError):
                pass
            raise PLMProcessError(f"{self.model}: worker 已关闭")
        self._request("init", model=self.model, timeout=self._startup_timeout)

    def _read_loop(self, proc):
        try:
            for raw in proc.stdout:
                try:
                    message = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    text = raw[:200].decode("utf-8", "replace")
                    self._responses.put({"_protocol_error": text})
                    continue
                self._responses.put(message)
        except (OSError, ValueError):
            pass
        finally:
            self._responses.put(_EOF)

    def _request(self, op, *, timeout=None, **payload):
        with self._request_lock:
            with self._lock:
                if self._closed:
                    raise PLMProcessError(f"{self.model}: worker 已关闭")
                if self._dead:
                    raise PLMProcessError(f"{self.model}: worker 已失效")
                proc = self._proc
                if proc is None or proc.poll() is not None:
                    self._dead = True
                    raise PLMProcessError(f"{self.model}: worker 未运行")
                self._next_id += 1
                request_id = self._next_id
            limit = self._timeout if timeout is None else float(timeout)
            deadline = time.monotonic() + limit
            line = json.dumps({"id": request_id, "op": op, **payload}, ensure_ascii=False)
            self._send(proc, (line + "\n").encode("utf-8"), deadline, limit)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._fail()
                raise PLMProcessError(
                    f"{self.model}: worker 超过 {limit:g}s 未响应，已终止"
                )
            return self._wait(request_id, remaining, limit)

    def _send(self, proc, data, deadline, limit):
        failure = []

        def sender():
            try:
                proc.stdin.write(data)
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                failure.append(exc)

        thread = threading.Thread(target=sender, daemon=True, name="plm-worker-send")
        thread.start()
        thread.join(max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            self._fail()
            raise PLMProcessError(
                f"{self.model}: 写入 worker 超过 {limit:g}s，已终止"
            )
        if failure:
            self._fail()
            raise PLMProcessError(
                f"{self.model}: 写入 worker 失败：{failure[0]}"
            ) from failure[0]

    def _wait(self, request_id, timeout, limit):
        try:
            message = self._responses.get(timeout=timeout)
        except queue.Empty:
            self._fail()
            raise PLMProcessError(
                f"{self.model}: worker 超过 {limit:g}s 未响应，已终止"
            )
        if message is _EOF:
            self._fail()
            raise PLMProcessError(f"{self.model}: worker 提前退出")
        if not isinstance(message, dict):
            self._fail()
            raise PLMProcessError(
                f"{self.model}: worker 响应不是 JSON 对象：{type(message).__name__}"
            )
        if "_protocol_error" in message:
            self._fail()
            raise PLMProcessError(
                f"{self.model}: worker 输出不是 JSON：{message['_protocol_error']!r}"
            )
        if type(message.get("id")) is not int or message.get("id") != request_id:
            self._fail()
            raise PLMProcessError(
                f"{self.model}: worker 响应编号不匹配（期望 {request_id}）"
            )
        ok = message.get("ok")
        if not isinstance(ok, bool):
            self._fail()
            raise PLMProcessError(f"{self.model}: worker 响应缺少布尔 ok")
        if not ok:
            error = message.get("error")
            if not isinstance(error, dict):
                self._fail()
                raise PLMProcessError(f"{self.model}: worker 错误对象不是对象")
            raise PLMProcessError(
                f"{error.get('type', 'Error')}: {error.get('message', '')}"
            )
        return message.get("result")

    # ------------------------------------------------------------------
    # 回收
    # ------------------------------------------------------------------

    def _fail(self):
        with self._lock:
            self._dead = True
        self._terminate()

    def _terminate(self):
        with self._lock:
            proc, self._proc = self._proc, None
            reader, self._reader = self._reader, None
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError):
                pass
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=1)
