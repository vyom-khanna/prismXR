"""PRISM demo portal: run the real pipeline on a video and watch how it decides, step by step.

    python demo/portal/portal.py                      # the two built-in samples (kitchen + surfing)
    python demo/portal/portal.py my_video.mp4 ...     # any videos
Options: --port 8765  --weights DIR  --cache DIR  --no-browser

Run it with the pipeline's Python environment (torch, open_clip ...). The server itself is standard library
only; each analysis runs trace.py (the real v10 pipeline + recorded evidence) in a subprocess and streams its
progress to the browser.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.abspath(os.path.join(HERE, "..", "..", "TIET_Opus5.5high"))
TRACES = os.path.join(HERE, "traces")
SAMPLES = [r"C:\prism_data\epic\EPIC-KITCHENS\P01\videos\P01_12.MP4",
           r"C:\prism_data\fpvsum\Surfing_7bzMGVKaiCQ.mp4"]
WEIGHT_CANDIDATES = [os.path.join(PKG, "weights"), r"C:\prism_judge2\prismXR\TIET_Opus5.5high\weights",
                     r"C:\prism_git\prismXR\TIET_Opus5.5high\weights"]

VIDEOS: list[dict] = []
ENV: dict = {}
LOCK = threading.Lock()
THUMBS: dict = {}


def find_weights(arg):
    def ok(d):
        return d and os.path.isfile(os.path.join(d, "clip", "open_clip_fp16.bin")) and \
            os.path.isfile(os.path.join(d, "SlowFast_model.pyth"))
    for d in [arg, os.environ.get("PRISM_WEIGHTS")] + WEIGHT_CANDIDATES:
        if ok(d):
            return os.path.abspath(d)
    print("[portal] weights not joined yet -> running prism.join_weights (first run only)", flush=True)
    subprocess.run([sys.executable, "-m", "prism.join_weights"], check=True,
                   env=dict(os.environ, PYTHONPATH=os.path.join(PKG, "code")))
    return os.path.join(PKG, "weights")


def ffprobe_dur(p):
    try:
        return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                              "-of", "csv=p=0", p]).decode().strip())
    except Exception:
        return 0.0


def trace_path(v):
    return os.path.join(TRACES, v["id"] + ".json")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # browsers drop media connections all the time
        if not isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            super().handle_error(request, client_address)


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send_bytes(self, body: bytes, ctype: str, code: int = 200):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, code=200):
        self.send_bytes(json.dumps(obj).encode(), "application/json", code)

    def video(self, k):
        path = VIDEOS[k]["path"]
        size = os.path.getsize(path)
        rng = self.headers.get("Range")
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m:
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else min(size - 1, start + 8 * 1024 * 1024 - 1)
            elif m.group(2):
                start = max(0, size - int(m.group(2)))
        end = min(end, size - 1)
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if m:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass

    def thumb(self, k):
        if k not in THUMBS:
            v = VIDEOS[k]
            p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{v['duration'] * 0.35:.2f}", "-i", v["path"],
                                "-frames:v", "1", "-vf", "scale=640:-2", "-f", "image2pipe", "-vcodec", "mjpeg",
                                "-q:v", "4", "-"], capture_output=True)
            THUMBS[k] = p.stdout
        self.send_bytes(THUMBS[k], "image/jpeg")

    def run_sse(self, k):
        v = VIDEOS[k]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()
        if not LOCK.acquire(blocking=False):
            send({"kind": "error", "msg": "another analysis is running"})
            return
        try:
            p = None
            os.makedirs(TRACES, exist_ok=True)
            tmp = trace_path(v) + ".part"
            env = dict(os.environ, **ENV, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
            p = subprocess.Popen([sys.executable, os.path.join(HERE, "trace.py"), v["path"], tmp],
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                                 encoding="utf-8", errors="replace")
            send({"kind": "stage", "id": "boot", "msg": "Starting the v10 pipeline (models load one at a time)", "t": 0})
            for line in p.stdout:
                line = line.rstrip()
                if line.startswith("@@"):
                    try:
                        obj = json.loads(line[2:])
                    except json.JSONDecodeError:
                        continue
                    if obj.get("kind") == "done":
                        p.wait()
                        os.replace(tmp, trace_path(v))
                    send(obj)
                    print(f"[portal] {v['id']}: {obj.get('msg') or obj.get('kind')}", flush=True)
            p.wait()
            if p.returncode != 0:
                send({"kind": "error", "msg": f"pipeline exited with code {p.returncode}"})
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            print(f"[portal] browser left during the analysis of {v['id']}; stopping it", flush=True)
            if p is not None and p.poll() is None:
                p.kill()
        finally:
            LOCK.release()

    def do_GET(self):
        u = urlparse(self.path)
        parts = [unquote(x) for x in u.path.strip("/").split("/") if x]
        try:
            if not parts:
                with open(os.path.join(HERE, "index.html"), "rb") as f:
                    return self.send_bytes(f.read(), "text/html; charset=utf-8")
            if parts == ["api", "samples"]:
                return self.send_json([{"k": i, "id": v["id"], "name": os.path.basename(v["path"]),
                                        "duration": v["duration"], "has_trace": os.path.exists(trace_path(v))}
                                       for i, v in enumerate(VIDEOS)])
            if len(parts) == 3 and parts[0] == "api":
                k = int(parts[2])
                if parts[1] == "run":
                    return self.run_sse(k)
                if parts[1] == "trace":
                    with open(trace_path(VIDEOS[k]), "rb") as f:
                        return self.send_bytes(f.read(), "application/json")
                if parts[1] == "thumb":
                    return self.thumb(k)
            if len(parts) == 2 and parts[0] == "video":
                return self.video(int(parts[1]))
            self.send_bytes(b"not found", "text/plain", 404)
        except FileNotFoundError:
            self.send_bytes(b"not found", "text/plain", 404)
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="*")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--weights")
    ap.add_argument("--cache", help="feature cache dir (PRISM_CACHE); makes repeat runs of a video fast")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    vids = a.videos or [p for p in SAMPLES if os.path.exists(p)]
    if not vids:
        sys.exit("no videos given and the built-in samples were not found; pass a video path")
    for p in vids:
        p = os.path.abspath(p)
        if not os.path.exists(p):
            sys.exit(f"not found: {p}")
        VIDEOS.append({"path": p, "id": os.path.splitext(os.path.basename(p))[0], "duration": ffprobe_dur(p)})
    ENV["PRISM_WEIGHTS"] = find_weights(a.weights)
    cache = a.cache or os.environ.get("PRISM_CACHE") or (r"C:\prism_data\cache" if os.path.isdir(r"C:\prism_data\cache")
                                                         else os.path.join(HERE, "cache"))
    ENV["PRISM_CACHE"] = cache
    srv = Server(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"[portal] weights {ENV['PRISM_WEIGHTS']}\n[portal] cache   {cache}")
    for v in VIDEOS:
        print(f"[portal] video   {v['id']}  ({v['duration']:.1f} s)")
    print(f"[portal] open {url}   (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
