#!/usr/bin/env python3
from __future__ import annotations

import atexit
import argparse
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_ROOT = REPO_ROOT.parent

DEFAULT_MODEL = str(WORKSPACE_ROOT / "models/NexVeridian-Qwen3.5-27B-4bit")
DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 18090
DEFAULT_BACKEND_HOST = "127.0.0.1"
DEFAULT_BACKEND_PORT = 18080
DEFAULT_PREFILL_STEP_SIZE = 512
DEFAULT_PROMPT_CACHE_SIZE = 4
DEFAULT_PROMPT_CACHE_BYTES = 2_000_000_000
DEFAULT_STATE_FILE = str(Path.home() / ".local" / "state" / "big" / "local_mlx_chat.json")
DEFAULT_BACKEND_LOG = str(WORKSPACE_ROOT / "research/results/local_mlx_chat/backend.log")


HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Local MLX Chat</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f5f0e8;
      --panel: #fffaf2;
      --border: #d9cdbb;
      --text: #1e1b16;
      --muted: #6b6257;
      --accent: #0f766e;
      --accent-strong: #115e59;
      --user: #e7f4ff;
      --assistant: #fff4d8;
      --system: #eef7ec;
      --shadow: rgba(30, 27, 22, 0.08);
      font-family: "Iowan Old Style", "Palatino Linotype", serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background:
        radial-gradient(circle at top left, rgba(15, 118, 110, 0.08), transparent 35%),
        radial-gradient(circle at bottom right, rgba(180, 83, 9, 0.08), transparent 30%),
        var(--bg);
      color: var(--text);
      min-height: 100vh;
    }
    .shell {
      max-width: 1000px;
      margin: 0 auto;
      padding: 24px;
    }
    .header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 20px;
    }
    .title {
      margin: 0;
      font-size: 2rem;
      line-height: 1.1;
    }
    .subtitle {
      margin: 8px 0 0;
      color: var(--muted);
      max-width: 48rem;
    }
    .status {
      min-width: 250px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
      box-shadow: 0 10px 30px var(--shadow);
    }
    .status strong { display: block; margin-bottom: 8px; }
    .status-row {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      color: var(--muted);
      font-size: 0.95rem;
      margin-top: 4px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 18px;
      box-shadow: 0 14px 36px var(--shadow);
      overflow: hidden;
    }
    .toolbar {
      padding: 16px;
      border-bottom: 1px solid var(--border);
      display: grid;
      grid-template-columns: 1fr auto auto auto;
      gap: 12px;
      align-items: center;
    }
    .toolbar label {
      display: flex;
      flex-direction: column;
      gap: 6px;
      font-size: 0.9rem;
      color: var(--muted);
    }
    input, textarea, button, select {
      font: inherit;
    }
    input, textarea {
      width: 100%;
      border: 1px solid var(--border);
      background: white;
      border-radius: 12px;
      padding: 10px 12px;
      color: var(--text);
    }
    button {
      border: 0;
      border-radius: 999px;
      background: var(--accent);
      color: white;
      padding: 10px 18px;
      cursor: pointer;
      transition: background 120ms ease, transform 120ms ease;
    }
    button:hover { background: var(--accent-strong); transform: translateY(-1px); }
    button.secondary {
      background: transparent;
      color: var(--accent-strong);
      border: 1px solid var(--border);
    }
    .messages {
      display: flex;
      flex-direction: column;
      gap: 14px;
      padding: 18px;
      min-height: 55vh;
      max-height: 62vh;
      overflow-y: auto;
    }
    .msg {
      border-radius: 16px;
      padding: 14px 16px;
      border: 1px solid var(--border);
      white-space: pre-wrap;
      line-height: 1.45;
    }
    .msg .meta {
      display: flex;
      justify-content: space-between;
      gap: 12px;
      color: var(--muted);
      font-size: 0.82rem;
      margin-bottom: 8px;
    }
    .msg.user { background: var(--user); }
    .msg.assistant { background: var(--assistant); }
    .msg.system { background: var(--system); }
    .composer {
      border-top: 1px solid var(--border);
      padding: 16px;
      display: grid;
      gap: 12px;
    }
    .footer-note {
      margin-top: 12px;
      color: var(--muted);
      font-size: 0.88rem;
    }
    .error {
      color: #9f1239;
      font-weight: 600;
    }
    @media (max-width: 720px) {
      .header { flex-direction: column; }
      .toolbar { grid-template-columns: 1fr; }
      .status { width: 100%; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="header">
      <div>
        <h1 class="title">Local MLX Chat</h1>
        <p class="subtitle">
          Browser chat UI over a local OpenAI-compatible endpoint.
          The same server also proxies <code>/v1/*</code> so OpenAI SDKs can use it directly.
        </p>
      </div>
      <div class="status">
        <strong>Server Status</strong>
        <div class="status-row"><span>Backend</span><span id="backendStatus">checking…</span></div>
        <div class="status-row"><span>Model</span><span id="modelName">loading…</span></div>
        <div class="status-row"><span>OpenAI Base URL</span><span>/v1</span></div>
      </div>
    </div>

    <div class="panel">
      <div class="toolbar">
        <label>
          System Prompt
          <input id="systemPrompt" value="You are concise, direct, and technically sharp." />
        </label>
        <label>
          Temperature
          <input id="temperature" type="number" step="0.1" min="0" max="2" value="0.0" />
        </label>
        <label>
          Max Tokens
          <input id="maxTokens" type="number" min="1" max="4096" value="512" />
        </label>
        <div style="display:flex; gap:8px; align-self:end;">
          <button class="secondary" id="resetBtn" type="button">Reset</button>
          <button class="secondary" id="healthBtn" type="button">Refresh</button>
        </div>
      </div>

      <div class="messages" id="messages"></div>

      <div class="composer">
        <textarea id="userInput" rows="5" placeholder="Ask the model anything."></textarea>
        <div style="display:flex; justify-content:space-between; align-items:center; gap:12px;">
          <div id="lastStats" class="footer-note">No request yet.</div>
          <button id="sendBtn" type="button">Send</button>
        </div>
        <div class="footer-note">
          SDK clients can use <code>base_url=http://127.0.0.1:UI_PORT/v1</code> and any dummy API key.
        </div>
      </div>
    </div>
  </div>

  <script>
    const state = {
      messages: [],
      model: null,
      pending: false,
    };

    const messagesEl = document.getElementById("messages");
    const inputEl = document.getElementById("userInput");
    const systemPromptEl = document.getElementById("systemPrompt");
    const temperatureEl = document.getElementById("temperature");
    const maxTokensEl = document.getElementById("maxTokens");
    const sendBtn = document.getElementById("sendBtn");
    const resetBtn = document.getElementById("resetBtn");
    const healthBtn = document.getElementById("healthBtn");
    const backendStatusEl = document.getElementById("backendStatus");
    const modelNameEl = document.getElementById("modelName");
    const lastStatsEl = document.getElementById("lastStats");

    function renderMessages() {
      messagesEl.innerHTML = "";
      if (state.messages.length === 0) {
        const empty = document.createElement("div");
        empty.className = "footer-note";
        empty.textContent = "Conversation is empty.";
        messagesEl.appendChild(empty);
        return;
      }
      for (const item of state.messages) {
        const wrap = document.createElement("div");
        wrap.className = `msg ${item.role}`;
        const meta = document.createElement("div");
        meta.className = "meta";
        const left = document.createElement("span");
        left.textContent = item.role;
        const right = document.createElement("span");
        right.textContent = item.meta || "";
        meta.appendChild(left);
        meta.appendChild(right);
        wrap.appendChild(meta);
        const body = document.createElement("div");
        body.textContent = item.content || "";
        wrap.appendChild(body);
        messagesEl.appendChild(wrap);
      }
      messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    function setPending(pending) {
      state.pending = pending;
      sendBtn.disabled = pending;
      sendBtn.textContent = pending ? "Sending…" : "Send";
    }

    async function refreshHealth() {
      const res = await fetch("/api/status");
      const data = await res.json();
      backendStatusEl.textContent = data.backend_ready ? "ready" : "starting";
      backendStatusEl.className = data.backend_ready ? "" : "error";
      modelNameEl.textContent = data.model || "unknown";
      state.model = data.model;
    }

    function buildChatMessages() {
      const messages = [];
      const systemPrompt = systemPromptEl.value.trim();
      if (systemPrompt) {
        messages.push({ role: "system", content: systemPrompt });
      }
      for (const item of state.messages) {
        messages.push({ role: item.role, content: item.content });
      }
      return messages;
    }

    function updateAssistantMessage(index, patch) {
      state.messages[index] = { ...state.messages[index], ...patch };
      renderMessages();
    }

    function parseSseBlocks(buffer) {
      const blocks = [];
      let splitIndex = buffer.indexOf("\\n\\n");
      while (splitIndex !== -1) {
        blocks.push(buffer.slice(0, splitIndex));
        buffer = buffer.slice(splitIndex + 2);
        splitIndex = buffer.indexOf("\\n\\n");
      }
      return { blocks, buffer };
    }

    async function sendMessage() {
      const userContent = inputEl.value.trim();
      if (!userContent || state.pending) return;
      state.messages.push({ role: "user", content: userContent, meta: "" });
      renderMessages();
      inputEl.value = "";
      setPending(true);
      const started = performance.now();
      let usage = null;
      const assistantIndex = state.messages.length;
      state.messages.push({
        role: "assistant",
        content: "",
        meta: "Streaming…",
      });
      renderMessages();
      try {
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json", "Authorization": "Bearer not-needed" },
          body: JSON.stringify({
            model: state.model,
            messages: buildChatMessages(),
            temperature: Number(temperatureEl.value || 0),
            max_tokens: Number(maxTokensEl.value || 512),
            stream: true,
            stream_options: { include_usage: true },
          }),
        });
        if (!res.ok) {
          const data = await res.json();
          throw new Error(data.error?.message || JSON.stringify(data));
        }
        if (!res.body) {
          throw new Error("Streaming response body was not available.");
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let assistantContent = "";
        let finished = false;

        while (!finished) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parsed = parseSseBlocks(buffer);
          buffer = parsed.buffer;
          for (const block of parsed.blocks) {
            const dataLines = block
              .split("\\n")
              .map((line) => line.trim())
              .filter((line) => line.startsWith("data:"))
              .map((line) => line.slice(5).trim());
            if (dataLines.length === 0) continue;
            const payload = dataLines.join("\\n");
            if (payload === "[DONE]") {
              finished = true;
              break;
            }
            const chunk = JSON.parse(payload);
            if (chunk.error) {
              throw new Error(chunk.error.message || JSON.stringify(chunk.error));
            }
            if (chunk.usage) {
              usage = chunk.usage;
            }
            const choice = chunk.choices?.[0];
            const delta = choice?.delta || {};
            if (typeof delta.content === "string") {
              assistantContent += delta.content;
            } else if (Array.isArray(delta.content)) {
              for (const item of delta.content) {
                if (item?.type === "text" && typeof item.text === "string") {
                  assistantContent += item.text;
                }
              }
            }
            const elapsedMs = performance.now() - started;
            updateAssistantMessage(assistantIndex, {
              content: assistantContent,
              meta: `${elapsedMs.toFixed(0)} ms · streaming`,
            });
            lastStatsEl.textContent = `Streaming: ${elapsedMs.toFixed(0)} ms`;
          }
        }
        const elapsedMs = performance.now() - started;
        const finalMeta = usage
          ? `${elapsedMs.toFixed(0)} ms · prompt ${usage.prompt_tokens ?? "?"} · completion ${usage.completion_tokens ?? "?"}`
          : `${elapsedMs.toFixed(0)} ms · streamed`;
        updateAssistantMessage(assistantIndex, {
          content: assistantContent,
          meta: finalMeta,
        });
        lastStatsEl.textContent = usage
          ? `Last response: ${elapsedMs.toFixed(0)} ms · prompt ${usage.prompt_tokens ?? "?"} · completion ${usage.completion_tokens ?? "?"}`
          : `Last response: ${elapsedMs.toFixed(0)} ms · streamed`;
      } catch (err) {
        updateAssistantMessage(assistantIndex, {
          content: String(err),
          meta: "request failed",
        });
        lastStatsEl.innerHTML = `<span class="error">Request failed.</span>`;
      } finally {
        setPending(false);
      }
    }

    sendBtn.addEventListener("click", sendMessage);
    resetBtn.addEventListener("click", () => {
      state.messages = [];
      renderMessages();
      lastStatsEl.textContent = "Conversation reset.";
    });
    healthBtn.addEventListener("click", refreshHealth);
    inputEl.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        sendMessage();
      }
    });

    refreshHealth().catch((err) => {
      backendStatusEl.textContent = "error";
      backendStatusEl.className = "error";
      modelNameEl.textContent = String(err);
    });
    renderMessages();
  </script>
</body>
</html>
""".replace("UI_PORT", str(DEFAULT_UI_PORT))


class BackendManager:
    def __init__(
        self,
        *,
        python_executable: str,
        model: str,
        backend_host: str,
        backend_port: int,
        prefill_step_size: int,
        prompt_cache_size: int,
        prompt_cache_bytes: int,
        chat_template_args: dict[str, Any],
        no_launch_backend: bool,
        log_path: Path,
    ) -> None:
        self.python_executable = python_executable
        self.model = model
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.prefill_step_size = prefill_step_size
        self.prompt_cache_size = prompt_cache_size
        self.prompt_cache_bytes = prompt_cache_bytes
        self.chat_template_args = chat_template_args
        self.no_launch_backend = no_launch_backend
        self.log_path = log_path
        self.process: Optional[subprocess.Popen[str]] = None
        self._log_handle = None

    @property
    def backend_base_url(self) -> str:
        return f"http://{self.backend_host}:{self.backend_port}"

    async def backend_ready(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                response = await client.get(f"{self.backend_base_url}/v1/models")
            return response.status_code == 200
        except Exception:
            return False

    def _command(self) -> list[str]:
        return [
            self.python_executable,
            "-m",
            "mlx_lm",
            "server",
            "--model",
            self.model,
            "--host",
            self.backend_host,
            "--port",
            str(self.backend_port),
            "--prefill-step-size",
            str(self.prefill_step_size),
            "--prompt-cache-size",
            str(self.prompt_cache_size),
            "--prompt-cache-bytes",
            str(self.prompt_cache_bytes),
            "--chat-template-args",
            json.dumps(self.chat_template_args),
        ]

    async def start(self) -> None:
        if await self.backend_ready():
            return
        if self.no_launch_backend:
            raise RuntimeError(
                f"Backend is not reachable at {self.backend_base_url} and --no-launch-backend was set."
            )
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("a", encoding="utf-8")
        self.process = subprocess.Popen(
            self._command(),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        await self.wait_until_ready()

    async def wait_until_ready(self, timeout_seconds: float = 300.0) -> None:
        started = time.monotonic()
        while time.monotonic() - started < timeout_seconds:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"mlx_lm.server exited early with code {self.process.returncode}. See {self.log_path}."
                )
            if await self.backend_ready():
                return
            await asyncio.sleep(1.0)
        raise TimeoutError(
            f"Timed out waiting for mlx_lm.server at {self.backend_base_url}. See {self.log_path}."
        )

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None
            return
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except Exception:
            self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except Exception:
                self.process.kill()
        finally:
            if self._log_handle is not None:
                self._log_handle.close()
                self._log_handle = None


def is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def wait_for_pid_exit(pid: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if not pid_is_alive(pid):
            return True
        time.sleep(0.1)
    return not pid_is_alive(pid)


def terminate_pid(pid: int, *, timeout_seconds: float = 10.0) -> None:
    if pid <= 0 or pid == os.getpid() or not pid_is_alive(pid):
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    if wait_for_pid_exit(pid, timeout_seconds):
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        return
    wait_for_pid_exit(pid, 2.0)


def pid_command(pid: int) -> str:
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return ""
    return result.stdout.strip()


def listening_pids(port: int) -> list[int]:
    try:
        result = subprocess.run(
            ["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return []
    pids: list[int] = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pids.append(int(line))
        except ValueError:
            continue
    return pids


def terminate_matching_listener(port: int, predicate) -> bool:
    killed = False
    for pid in listening_pids(port):
        command = pid_command(pid)
        if predicate(command):
            terminate_pid(pid)
            killed = True
    return killed


def read_state_file(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None


def write_state_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def clear_state_file(path: Path, *, expected_ui_pid: int | None = None) -> None:
    state = read_state_file(path)
    if state is None:
        return
    if expected_ui_pid is not None and state.get("ui_pid") != expected_ui_pid:
        return
    try:
        path.unlink()
    except FileNotFoundError:
        return


def stop_existing_runtime(path: Path, *, ui_port: int | None = None, backend_port: int | None = None, model: str | None = None) -> bool:
    stopped = False
    state = read_state_file(path)
    if state is None:
        pass
    else:
        backend_pid = state.get("backend_pid")
        ui_pid = state.get("ui_pid")
        if isinstance(backend_pid, int):
            terminate_pid(backend_pid)
            stopped = True
        if isinstance(ui_pid, int):
            terminate_pid(ui_pid)
            stopped = True
        clear_state_file(path)
    if ui_port is not None:
        stopped = terminate_matching_listener(
            ui_port,
            lambda command: "serve_local_mlx_chat.py" in command,
        ) or stopped
    if backend_port is not None:
        stopped = terminate_matching_listener(
            backend_port,
            lambda command: "mlx_lm" in command and "server" in command and (model is None or model in command),
        ) or stopped
    return stopped


async def stream_upstream_response(response: httpx.Response, client: httpx.AsyncClient):
    try:
        async for chunk in response.aiter_raw():
            yield chunk
    finally:
        await response.aclose()
        await client.aclose()


def build_app(args: argparse.Namespace) -> FastAPI:
    state_path = Path(args.state_file)
    manager = BackendManager(
        python_executable=sys.executable,
        model=args.model,
        backend_host=args.backend_host,
        backend_port=args.backend_port,
        prefill_step_size=args.prefill_step_size,
        prompt_cache_size=args.prompt_cache_size,
        prompt_cache_bytes=args.prompt_cache_bytes,
        chat_template_args={"enable_thinking": False},
        no_launch_backend=args.no_launch_backend,
        log_path=Path(args.backend_log),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await manager.start()
        app.state.backend_manager = manager
        write_state_file(
            state_path,
            {
                "ui_host": args.ui_host,
                "ui_pid": os.getpid(),
                "ui_port": args.ui_port,
                "backend_host": args.backend_host,
                "backend_pid": manager.process.pid if manager.process is not None else None,
                "backend_port": args.backend_port,
                "model": args.model,
                "started_at": time.time(),
            },
        )
        atexit.register(lambda: (manager.stop(), clear_state_file(state_path, expected_ui_pid=os.getpid())))
        yield
        manager.stop()
        clear_state_file(state_path, expected_ui_pid=os.getpid())

    app = FastAPI(title="Local MLX Chat", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return HTML.replace(f"http://127.0.0.1:{DEFAULT_UI_PORT}/v1", f"http://{args.ui_host}:{args.ui_port}/v1")

    @app.get("/api/status")
    async def status() -> dict[str, Any]:
        return {
            "backend_ready": await manager.backend_ready(),
            "backend_base_url": manager.backend_base_url,
            "model": args.model,
            "backend_log": str(Path(args.backend_log)),
        }

    @app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def proxy_openai(path: str, request: Request) -> Response:
        body = await request.body()
        headers = dict(request.headers)
        headers.pop("host", None)
        target_url = f"{manager.backend_base_url}/v1/{path}"
        client = httpx.AsyncClient(timeout=httpx.Timeout(600.0))
        upstream_request = client.build_request(
            request.method,
            target_url,
            params=request.query_params,
            content=body,
            headers=headers,
        )
        response = await client.send(upstream_request, stream=True)
        passthrough_headers = {
            key: value
            for key, value in response.headers.items()
            if key.lower() in {"content-type", "cache-control"}
        }
        media_type = response.headers.get("content-type")
        if media_type and "text/event-stream" in media_type.lower():
            return StreamingResponse(
                stream_upstream_response(response, client),
                status_code=response.status_code,
                headers=passthrough_headers,
                media_type=media_type,
            )
        content = await response.aread()
        await response.aclose()
        await client.aclose()
        return Response(
            content=content,
            status_code=response.status_code,
            headers=passthrough_headers,
            media_type=media_type,
        )

    @app.get("/api/models")
    async def api_models() -> JSONResponse:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{manager.backend_base_url}/v1/models")
        return JSONResponse(status_code=response.status_code, content=response.json())

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a tiny browser chat UI plus an OpenAI-compatible proxy over local mlx_lm.server."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ui-host", default=DEFAULT_UI_HOST)
    parser.add_argument("--ui-port", type=int, default=DEFAULT_UI_PORT)
    parser.add_argument("--backend-host", default=DEFAULT_BACKEND_HOST)
    parser.add_argument("--backend-port", type=int, default=DEFAULT_BACKEND_PORT)
    parser.add_argument("--prefill-step-size", type=int, default=DEFAULT_PREFILL_STEP_SIZE)
    parser.add_argument("--prompt-cache-size", type=int, default=DEFAULT_PROMPT_CACHE_SIZE)
    parser.add_argument("--prompt-cache-bytes", type=int, default=DEFAULT_PROMPT_CACHE_BYTES)
    parser.add_argument("--backend-log", default=DEFAULT_BACKEND_LOG)
    parser.add_argument("--state-file", default=DEFAULT_STATE_FILE)
    parser.add_argument("--no-launch-backend", action="store_true")
    parser.add_argument("--stop-existing", action="store_true")
    parser.add_argument("--stop", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state_path = Path(args.state_file)
    if args.stop:
        stopped = stop_existing_runtime(
            state_path,
            ui_port=args.ui_port,
            backend_port=args.backend_port,
            model=args.model,
        )
        if stopped:
            print(f"Stopped local MLX chat runtime from {state_path}.")
        else:
            print(f"No tracked local MLX chat runtime found at {state_path}.")
        return
    if args.stop_existing:
        stop_existing_runtime(
            state_path,
            ui_port=args.ui_port,
            backend_port=args.backend_port,
            model=args.model,
        )
    if not is_port_available(args.ui_host, args.ui_port):
        raise SystemExit(
            f"UI port {args.ui_host}:{args.ui_port} is already in use. "
            f"Run with --stop-existing or choose another --ui-port."
        )
    app = build_app(args)
    uvicorn.run(app, host=args.ui_host, port=args.ui_port, log_level="info")


if __name__ == "__main__":
    main()
