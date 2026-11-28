"""A single Antigravity ACP session, with concurrent prompts for steering."""
import concurrent.futures
import json
import os
import subprocess
import threading
import time


class AcpError(ValueError):
    pass


_LIVE_TEXT_LIMIT = 12000
_ACTIVITY_LIMIT = 12
_ACTIVITY_TEXT_LIMIT = 240
_ACTIVITY_STATUS = {"pending", "in_progress", "completed", "failed", "cancelled"}


class AcpTurn:
    def __init__(self, executable, cwd, full):
        args = [executable, "acp"]
        if full:
            args.append("--dangerously-skip-permissions")
        startup = None
        flags = 0
        if os.name == "nt":
            startup = subprocess.STARTUPINFO()
            startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
            flags = subprocess.CREATE_NEW_CONSOLE
        self.process = subprocess.Popen(
            args, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
            startupinfo=startup, creationflags=flags,
        )
        self.lock = threading.RLock()
        self.pending = {}
        self.next_id = 0
        self.session = None
        self.prompts = []
        self.chunks = []
        self.thought = ""
        self.tools = {}
        self.plan = []
        self.accepting = False
        self.steer_inflight = False
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        with self.lock:
            self.accepting = False
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        self.process.stdin.close()
        self.reader.join(timeout=2)
        self.process.stdout.close()

    def _write(self, value):
        with self.lock:
            try:
                self.process.stdin.write(json.dumps({"jsonrpc": "2.0", **value}, ensure_ascii=False) + "\n")
                self.process.stdin.flush()
            except OSError as exc:
                raise AcpError("Antigravity ACP 已断开") from exc

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(value, dict):
                    continue
                method = value.get("method")
                if method and "id" in value:
                    # Default permissions do not silently approve unattended actions.
                    if method == "session/request_permission":
                        self._write({"id": value["id"], "result": {"outcome": {"outcome": "cancelled"}}})
                    else:
                        self._write({"id": value["id"], "error": {"code": -32601, "message": "Unsupported client method"}})
                elif method == "session/update":
                    self._update(value.get("params"))
                elif "id" in value:
                    with self.lock:
                        future = self.pending.pop(value["id"], None)
                        if future is not None:
                            if value.get("error"):
                                future.set_exception(AcpError("Antigravity 拒绝了 ACP 请求"))
                            else:
                                future.set_result(value.get("result") or {})
        except (AcpError, OSError):
            pass
        finally:
            with self.lock:
                self.accepting = False
                for future in self.pending.values():
                    future.set_exception(AcpError("Antigravity ACP 已断开，本轮结果未确认"))
                self.pending.clear()

    def _update(self, params):
        if not isinstance(params, dict):
            return
        update = params.get("update")
        if not isinstance(update, dict):
            return
        kind = update.get("sessionUpdate")
        with self.lock:
            if not self.session or params.get("sessionId") != self.session or not self.accepting:
                return
            if kind in ("agent_message_chunk", "agent_thought_chunk"):
                content = update.get("content")
                if not isinstance(content, dict) or content.get("type") != "text":
                    return
                value = content.get("text")
                if not isinstance(value, str) or not value:
                    return
                if kind == "agent_message_chunk":
                    self.chunks.append(value)
                else:
                    self.thought = (self.thought + value[-_LIVE_TEXT_LIMIT:])[-_LIVE_TEXT_LIMIT:]
            elif kind in ("tool_call", "tool_call_update"):
                key = update.get("toolCallId")
                if not isinstance(key, str) or not key or len(key) > 256:
                    return
                item = self.tools.pop(key, {"title": "Tool", "status": "pending"})
                title, status = update.get("title"), update.get("status")
                if isinstance(title, str) and title:
                    item["title"] = title[:_ACTIVITY_TEXT_LIMIT]
                if isinstance(status, str) and status in _ACTIVITY_STATUS:
                    item["status"] = status
                self.tools[key] = item
                if len(self.tools) > _ACTIVITY_LIMIT:
                    del self.tools[next(iter(self.tools))]
            elif kind == "plan" and isinstance(update.get("entries"), list):
                plan = []
                for entry in update["entries"][:_ACTIVITY_LIMIT]:
                    if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                        status = entry.get("status")
                        plan.append({"title": entry["content"][:_ACTIVITY_TEXT_LIMIT],
                                     "status": status if isinstance(status, str) and status in _ACTIVITY_STATUS else "pending"})
                self.plan = plan

    def progress(self):
        with self.lock:
            pieces = []
            remaining = _LIVE_TEXT_LIMIT
            for chunk in reversed(self.chunks):
                pieces.append(chunk[-remaining:])
                remaining -= min(remaining, len(chunk))
                if not remaining:
                    break
            return {"reply": "".join(reversed(pieces)), "thought": self.thought,
                    "tools": [dict(item) for item in self.tools.values()], "plan": list(self.plan)}

    def request(self, method, params):
        with self.lock:
            if self.process.poll() is not None:
                raise AcpError("Antigravity ACP 已退出")
            self.next_id += 1
            ident = self.next_id
            future = concurrent.futures.Future()
            self.pending[ident] = future
            try:
                self._write({"id": ident, "method": method, "params": params})
            except AcpError:
                self.pending.pop(ident, None)
                raise
            return future

    def configure(self, cwd, native, model, mode, effort):
        self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {}}).result(15)
        params = {"cwd": str(cwd), "mcpServers": []}
        if native:
            params["sessionId"] = native
        method = "session/resume" if native else "session/new"
        result = self.request(method, params).result(30)
        self.session = native or result.get("sessionId")
        if not self.session:
            raise AcpError("ACP 未返回会话编号")
        if model:
            self.request("session/set_model", {"sessionId": self.session, "modelId": model}).result(15)
        if effort:
            self.request("session/set_config_option", {
                "sessionId": self.session, "configId": "thought_level", "value": effort,
            }).result(15)
        if mode != "default":
            self.request("session/set_mode", {"sessionId": self.session, "modeId": mode}).result(15)
        return self.session

    def start(self, prompt):
        with self.lock:
            self.prompts.append(self._prompt(prompt))
            self.accepting = True

    def _prompt(self, text):
        return self.request("session/prompt", {
            "sessionId": self.session, "prompt": [{"type": "text", "text": text}],
        })

    def steer(self, text):
        with self.lock:
            if not self.can_steer():
                raise AcpError("当前轮已结束或上一条补充仍在处理")
            self.prompts.append(self._prompt(text))

    def can_steer(self):
        with self.lock:
            return self.accepting and bool(self.prompts) and not self.prompts[-1].done()

    def finish(self, timeout=21600):
        deadline = time.monotonic() + timeout
        index = 0
        while True:
            with self.lock:
                future = self.prompts[index]
            result = future.result(max(0, deadline - time.monotonic()))
            with self.lock:
                index += 1
                if index == len(self.prompts):
                    self.accepting = False
                    return "".join(self.chunks), result.get("stopReason")
