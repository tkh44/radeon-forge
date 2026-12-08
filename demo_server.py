"""Zero-dependency local HTTP demo server for radeon-forge.

Keeps a persistent radeon-forge.exe chat subprocess warm so model weights stay
resident in RX 9070 XT VRAM and multi-turn KV cache persists across messages.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
EXE = ROOT / "build" / "radeon-forge.exe"
DEFAULT_LORA = ROOT / "data" / "watch-log-24l.rflora"
DEFAULT_MEM = ROOT / "data" / "ship_memory.rfmem"

STATS_RE = re.compile(
    r"\[(\d+)\s+prefill\s+@\s+([\d.]+)\s+tok/s\s+\|\s+(\d+)\s+decode\s+@\s+([\d.]+)\s+tok/s\s+\|\s+kv=(\d+)\]"
)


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
        cmd = [
            str(EXE), "chat",
            "--backend", cfg["backend"],
            "--quant", cfg["quant"],
            "--tokens", str(cfg["tokens"]),
            "--temp", str(cfg["temp"]),
            "--context", "2048",
        ]
        if cfg["use_lora"] and DEFAULT_LORA.exists():
            cmd += ["--lora", str(DEFAULT_LORA)]
        if cfg["use_mem"] and DEFAULT_MEM.exists():
            cmd += ["--memory", str(DEFAULT_MEM)]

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

            # Drain stderr lines for this turn (mem hit line + stats line)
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


SESSION = PersistentChatSession()
CLI_LOCK = threading.Lock()


def run_cli(args, timeout=120):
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
        path = urlsplit(self.path).path
        if path == "/":
            self.respond(200, "text/html; charset=utf-8", (ROOT / "demo.html").read_bytes())
        elif path == "/api/status":
            info = {
                "exe_exists": EXE.exists(),
                "has_lora": DEFAULT_LORA.exists(),
                "has_mem": DEFAULT_MEM.exists(),
                "session_active": SESSION.proc is not None and SESSION.proc.poll() is None,
                "session_config": SESSION.config,
            }
            self.respond_json(200, info)
        elif path == "/api/mem/list":
            if not DEFAULT_MEM.exists():
                self.respond_json(200, {"entries": [], "raw": "Memory bank not created yet."})
                return
            res = run_cli(["mem", "list", "--bank", str(DEFAULT_MEM)])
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
                cfg = {
                    "backend": body.get("backend", "hybrid"),
                    "quant": body.get("quant", "q4"),
                    "tokens": int(body.get("tokens", 128)),
                    "temp": float(body.get("temp", 0.0)),
                    "use_lora": bool(body.get("use_lora", False)),
                    "use_mem": bool(body.get("use_mem", False)),
                }
                self.respond_json(200, SESSION.send(prompt, cfg))
            elif path == "/api/chat/reset":
                self.respond_json(200, SESSION.reset())
            elif path == "/api/mem/add":
                text = str(body.get("text", "")).strip()
                tag = str(body.get("tag", "note")).strip() or "note"
                if not text:
                    self.respond_json(400, {"error": "Empty text"})
                    return
                res = run_cli(["mem", "add", "--bank", str(DEFAULT_MEM), "--tag", tag, text])
                self.respond_json(200, res)
            elif path == "/api/mem/query":
                q = str(body.get("query", "")).strip()
                top = int(body.get("top", 4))
                if not q:
                    self.respond_json(400, {"error": "Empty query"})
                    return
                res = run_cli(["mem", "query", "--bank", str(DEFAULT_MEM), "--top", str(top), q])
                self.respond_json(200, res)
            elif path == "/api/verify":
                res = run_cli(["verify"], timeout=120)
                self.respond_json(200, res)
            elif path == "/api/bench":
                res = run_cli(["bench", "--steps", "48", "--repeats", "3"], timeout=180)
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
