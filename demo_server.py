"""Zero-dependency local HTTP demo server for radeon-forge.

Keeps a persistent radeon-forge.exe chat subprocess warm so model weights stay
resident in RX 9070 XT VRAM and multi-turn KV cache persists across messages.
Supports multiple local checkpoints (Qwen3-4B, Qwen2.5-3B, SmolLM2-1.7B).
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import threading
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parent
EXE = ROOT / "build" / "radeon-forge.exe"
DEFAULT_LORA = ROOT / "data" / "watch-log-24l.rflora"

STATS_RE = re.compile(
    r"\[(\d+)\s+prefill\s+@\s+([\d.]+)\s+tok/s\s+\|\s+(\d+)\s+decode\s+@\s+([\d.]+)\s+tok/s\s+\|\s+kv=(\d+)\]"
)


def discover_models():
    candidates = [
        ("qwen3-4b", "Qwen3-4B-Instruct", ROOT / "models" / "qwen3-4b", False),
        ("qwen2.5-3b", "Qwen2.5-3B-Instruct", ROOT / "models" / "qwen2.5-3b", False),
        ("smollm2", "SmolLM2-1.7B-Instruct", ROOT / "models" / "smollm2", True),
        ("smollm2", "SmolLM2-1.7B-Instruct", ROOT.parent / "radeon-lm" / "models" / "smollm2", True),
    ]
    found = []
    seen = set()
    for mid, label, path, supports_watch_lora in candidates:
        if mid in seen:
            continue
        if (path / "config.json").exists() and (
            (path / "model.safetensors").exists() or (path / "model.safetensors.index.json").exists()
        ):
            seen.add(mid)
            found.append({
                "id": mid,
                "label": label,
                "path": str(path),
                "has_lora": supports_watch_lora and DEFAULT_LORA.exists(),
            })
    return found


def resolve_model(model_id):
    models = discover_models()
    if not models:
        raise RuntimeError("No local model checkpoints found.")
    for m in models:
        if m["id"] == model_id:
            return m
    return models[0]


def mem_path_for(model_id):
    if model_id == "smollm2":
        return ROOT / "data" / "ship_memory.rfmem"
    return ROOT / "data" / f"ship_memory_{model_id}.rfmem"


class PersistentChatSession:
    def __init__(self):
        self.lock = threading.Lock()
        self.proc = None
        self.config = None

    def _close_locked(self):
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.write("/quit\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
            self.config = None

    def _read_until_prompt_locked(self):
        out_lines = []
        buf = []
        while True:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            buf.append(ch)
            if ch == "\n":
                line = "".join(buf)
                buf.clear()
                if line.startswith("You> "):
                    line = line[5:]
                out_lines.append(line)
            else:
                cur = "".join(buf)
                if cur == "You> ":
                    break
        return "".join(out_lines).strip()

    def _start_locked(self, cfg):
        self._close_locked()
        model = resolve_model(cfg["model"])
        cmd = [
            str(EXE), "chat",
            "--model", model["path"],
            "--backend", cfg["backend"],
            "--quant", cfg["quant"],
            "--tokens", str(cfg["tokens"]),
            "--temp", str(cfg["temp"]),
            "--context", "2048",
        ]
        if cfg["use_lora"] and model["has_lora"]:
            cmd += ["--lora", str(DEFAULT_LORA)]
        mpath = mem_path_for(model["id"])
        if cfg["use_mem"] and mpath.exists():
            cmd += ["--memory", str(mpath)]

        self.proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self.config = cfg
        banner = self.proc.stderr.readline().strip()
        self._read_until_prompt_locked()
        return banner

    def send(self, prompt, cfg):
        with self.lock:
            banner = ""
            if self.proc is None or self.proc.poll() is not None or self.config != cfg:
                banner = self._start_locked(cfg)
            self.proc.stdin.write(prompt.replace("\n", " ") + "\n")
            self.proc.stdin.flush()
            reply = self._read_until_prompt_locked()

            stats = {}
            mem_info = ""
            while True:
                line = self.proc.stderr.readline()
                if not line:
                    break
                s = line.strip()
                if s.startswith("[mem:"):
                    mem_info = s
                m = STATS_RE.search(s)
                if m:
                    stats = {
                        "prefill_tokens": int(m.group(1)),
                        "prefill_tps": float(m.group(2)),
                        "decode_tokens": int(m.group(3)),
                        "decode_tps": float(m.group(4)),
                        "kv_pos": int(m.group(5)),
                    }
                    break
            return {"reply": reply, "stats": stats, "mem_info": mem_info, "banner": banner}

    def reset(self):
        with self.lock:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.stdin.write("/reset\n")
                self.proc.stdin.flush()
                self.proc.stderr.readline()
                self._read_until_prompt_locked()
            return {"ok": True}

    def stop(self):
        with self.lock:
            self._close_locked()


SESSION = PersistentChatSession()
CLI_LOCK = threading.Lock()


def run_cli(args, timeout=180):
    with CLI_LOCK:
        proc = subprocess.run(
            [str(EXE)] + args,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path == "/":
            self.respond(200, "text/html; charset=utf-8", (ROOT / "demo.html").read_bytes())
        elif path == "/api/status":
            models = discover_models()
            info = {
                "exe_exists": EXE.exists(),
                "models": models,
                "session_active": SESSION.proc is not None and SESSION.proc.poll() is None,
                "session_config": SESSION.config,
            }
            self.respond_json(200, info)
        elif path == "/api/mem/list":
            model_id = qs.get("model", ["smollm2"])[0]
            model = resolve_model(model_id)
            mpath = mem_path_for(model["id"])
            if not mpath.exists():
                self.respond_json(200, {"entries": [], "raw": f"No memory bank entries yet for {model['label']}."})
                return
            res = run_cli(["mem", "list", "--model", model["path"], "--bank", str(mpath)])
            entries = []
            for line in res["stdout"].splitlines():
                m = re.match(r"^\s*#(\d+)\s+\[([^\]]+)\]\s+(.*)$", line)
                if m:
                    entries.append({"id": int(m.group(1)), "tag": m.group(2), "text": m.group(3)})
            self.respond_json(200, {"entries": entries, "raw": res["stdout"]})
        else:
            self.respond(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self):
        path = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
        try:
            if path == "/api/chat":
                prompt = str(body.get("prompt", "")).strip()
                if not prompt:
                    self.respond_json(400, {"error": "Empty prompt"})
                    return
                model = resolve_model(body.get("model", ""))
                cfg = {
                    "model": model["id"],
                    "backend": body.get("backend", "hybrid"),
                    "quant": body.get("quant", "q4"),
                    "tokens": int(body.get("tokens", 128)),
                    "temp": float(body.get("temp", 0.0)),
                    "use_lora": bool(body.get("use_lora", False)) and model["has_lora"],
                    "use_mem": bool(body.get("use_mem", False)),
                }
                self.respond_json(200, SESSION.send(prompt, cfg))
            elif path == "/api/chat/reset":
                self.respond_json(200, SESSION.reset())
            elif path == "/api/mem/add":
                model = resolve_model(body.get("model", ""))
                mpath = mem_path_for(model["id"])
                text = str(body.get("text", "")).strip()
                tag = str(body.get("tag", "note")).strip() or "note"
                if not text:
                    self.respond_json(400, {"error": "Empty text"})
                    return
                SESSION.stop()
                res = run_cli(["mem", "add", "--model", model["path"], "--bank", str(mpath), "--tag", tag, text])
                self.respond_json(200, res)
            elif path == "/api/mem/query":
                model = resolve_model(body.get("model", ""))
                mpath = mem_path_for(model["id"])
                q = str(body.get("query", "")).strip()
                top = int(body.get("top", 4))
                if not q:
                    self.respond_json(400, {"error": "Empty query"})
                    return
                if not mpath.exists():
                    self.respond_json(200, {"stdout": f"Memory bank for {model['label']} is empty. Add an entry first.", "stderr": ""})
                    return
                res = run_cli(["mem", "query", "--model", model["path"], "--bank", str(mpath), "--top", str(top), q])
                self.respond_json(200, res)
            elif path == "/api/verify":
                model = resolve_model(body.get("model", ""))
                SESSION.stop()
                res = run_cli(["verify", "--model", model["path"]], timeout=180)
                self.respond_json(200, res)
            elif path == "/api/bench":
                model = resolve_model(body.get("model", ""))
                SESSION.stop()
                res = run_cli(["bench", "--model", model["path"], "--steps", "48", "--repeats", "3"], timeout=240)
                self.respond_json(200, res)
            else:
                self.respond_json(404, {"error": "Not found"})
        except Exception as exc:
            self.respond_json(500, {"error": str(exc)})

    def respond_json(self, status, payload):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.respond(status, "application/json; charset=utf-8", data)

    def respond(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8875)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"Radeon Forge Demo at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
