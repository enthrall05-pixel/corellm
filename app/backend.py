import subprocess
import time
from pathlib import Path

import psutil
import requests

from .config import (
    BACKEND_HOST,
    BACKEND_PORT,
    BACKEND_URL,
    LLAMA_CPP_DIR,
    POSSIBLE_SERVER_NAMES,
    POSSIBLE_HEALTH_PATHS,
    POSSIBLE_COMPLETION_PATHS,
    MODEL_PATH,
    MODEL_CONTEXT,
    MODEL_THREADS,
    MODEL_GPU_LAYERS,
    MODEL_REPEAT_PENALTY,
    MODEL_REPEAT_LAST_N,
)


class BackendManager:
    def __init__(self):
        self.process = None
        self.binary_path = None
        self.health_path = None
        self.completion_path = None

    def detect_binary(self):
        search_dirs = [
            LLAMA_CPP_DIR,
            LLAMA_CPP_DIR / "build" / "bin",
            LLAMA_CPP_DIR / "build",
        ]
        for directory in search_dirs:
            for name in POSSIBLE_SERVER_NAMES:
                candidate = directory / name
                if candidate.exists():
                    return candidate
        return None

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        if self.is_running():
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        self.health_path = None
        self.completion_path = None
        return {"status": "stopped"}

    def status(self):
        return {
            "running": self.is_running(),
            "pid": self.process.pid if self.is_running() else None,
            "backend_url": BACKEND_URL,
            "binary_path": str(self.binary_path) if self.binary_path else None,
            "health_path": self.health_path,
            "completion_path": self.completion_path,
        }

    def kill_listening_port(self):
        for conn in psutil.net_connections(kind="inet"):
            if conn.laddr and conn.laddr.port == BACKEND_PORT and conn.pid:
                try:
                    psutil.Process(conn.pid).kill()
                except Exception:
                    pass

    def _probe_ready(self, timeout=60):
        deadline = time.time() + timeout
        while time.time() < deadline:
            for path in POSSIBLE_HEALTH_PATHS:
                try:
                    r = requests.get(f"{BACKEND_URL}{path}", timeout=2)
                    if r.ok:
                        self.health_path = path
                        return True
                except Exception:
                    pass
            time.sleep(0.5)
        return False

    def _probe_completion_path(self):
        # Prefer /v1/chat/completions (native template handling)
        try:
            r = requests.post(
                f"{BACKEND_URL}/v1/chat/completions",
                json={
                    "model": "corellm",
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "stream": False,
                },
                timeout=8,
            )
            if r.status_code < 500:
                return "/v1/chat/completions"
        except Exception:
            pass
        for path in POSSIBLE_COMPLETION_PATHS:
            try:
                r = requests.post(
                    f"{BACKEND_URL}{path}",
                    json={"prompt": "ping", "n_predict": 1, "stream": False},
                    timeout=8,
                )
                if r.status_code < 500:
                    return path
            except Exception:
                pass
        return "/completion"

    def start(self):
        self.binary_path = self.detect_binary()
        if not self.binary_path:
            raise FileNotFoundError(
                f"No llama.cpp server binary found in {LLAMA_CPP_DIR}. "
                "Expected one of: " + ", ".join(POSSIBLE_SERVER_NAMES)
            )

        model_path = Path(MODEL_PATH).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        if self.is_running():
            return {"status": "already_running", "backend_url": BACKEND_URL}

        self.kill_listening_port()

        cmd = [
            str(self.binary_path),
            "-m", str(model_path),
            "-c", str(MODEL_CONTEXT),
            "-t", str(MODEL_THREADS),
            "--host", BACKEND_HOST,
            "--port", str(BACKEND_PORT),
        ]
        if int(MODEL_GPU_LAYERS) > 0:
            cmd.extend(["-ngl", str(MODEL_GPU_LAYERS)])
        cmd.extend(["--repeat-penalty", str(MODEL_REPEAT_PENALTY)])
        cmd.extend(["--repeat-last-n", str(MODEL_REPEAT_LAST_N)])

        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if not self._probe_ready(timeout=60):
            stderr_text = ""
            if self.process and self.process.stderr:
                try:
                    stderr_text = self.process.stderr.read()
                except Exception:
                    stderr_text = ""
            raise RuntimeError(
                "Backend failed to become ready. "
                + (stderr_text[:1000] if stderr_text else "Check llama.cpp build and flags.")
            )

        self.completion_path = self._probe_completion_path()

        return {
            "status": "started",
            "backend_url": BACKEND_URL,
            "binary_path": str(self.binary_path),
            "health_path": self.health_path,
            "completion_path": self.completion_path,
        }

    def ensure_running(self):
        if self.is_running():
            return {"status": "ready"}
        return self.start()

    def _payload(self, messages, max_tokens, temperature, top_p):
        return {
            "model": "corellm",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            # Stop on the model's known fake-conversation separator pattern
            "stop": ["\n-----", "\n------", "\n\n\n---"],
        }

    def generate(self, messages, max_tokens, temperature, top_p):
        """Non-streaming generate. Returns response text."""
        if not self.is_running():
            raise RuntimeError("Backend is not running.")
        payload = self._payload(messages, max_tokens, temperature, top_p)
        payload["stream"] = False
        r = requests.post(f"{BACKEND_URL}/v1/chat/completions", json=payload, timeout=300)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    def generate_stream(self, messages, max_tokens, temperature, top_p):
        """Streaming generate. Yields raw SSE lines from llama-server."""
        if not self.is_running():
            raise RuntimeError("Backend is not running.")
        payload = self._payload(messages, max_tokens, temperature, top_p)
        payload["stream"] = True
        with requests.post(f"{BACKEND_URL}/v1/chat/completions", json=payload, stream=True, timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines(decode_unicode=True):
                if line:
                    yield line
