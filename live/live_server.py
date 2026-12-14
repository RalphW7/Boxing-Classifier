"""Live punch display.

    python live_server.py              # then open http://localhost:8000 on this laptop
    In Sensor Logger (phone): Settings > Data Streaming > HTTP Push, URL = http://<this laptop's IP>:8000/data
    (the server prints the exact URL when it starts)

Test without the watch:  python replay.py some_recording.zip   (in a second terminal)
"""
import json
import os
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from live_core import THRESHOLD, LiveDetector

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = int(os.environ.get("PORT", 8000))

detector = LiveDetector()
listeners = []                 # one queue per open browser tab
listeners_lock = threading.Lock()
stats = dict(batches=0, names_seen={}, last_batch=None, punches=0)


def lower_keys(d):
    return {str(k).lower(): v for k, v in d.items()}


def parse_sample(entry):
    """Pull (t, rr, ua, g) out of one Sensor Logger stream entry, if it is watch wrist motion."""
    name = str(entry.get("name", "")).lower()
    stats["names_seen"][name] = stats["names_seen"].get(name, 0) + 1
    if "wrist" not in name:
        return None
    v = lower_keys(entry.get("values", {}))
    try:
        rr = [float(v["rotationratex"]), float(v["rotationratey"]), float(v["rotationratez"])]
        ua = [float(v["accelerationx"]), float(v["accelerationy"]), float(v["accelerationz"])]
        g = [float(v["gravityx"]), float(v["gravityy"]), float(v["gravityz"])]
    except KeyError:
        if not stats.get("warned_keys"):
            print(f"[warn] wrist entry with unexpected keys: {sorted(v)[:20]}")
            stats["warned_keys"] = True
        return None
    t = float(entry.get("time", 0)) / 1e9  # Sensor Logger sends nanoseconds
    return t, rr, ua, g


def broadcast(event):
    msg = f"data: {json.dumps(event)}\n\n"
    with listeners_lock:
        for q in list(listeners):
            q.put(msg)


def detection_loop():
    while True:
        for p in detector.poll():
            stats["punches"] += 1
            p["n"] = stats["punches"]
            p["latency_s"] = round(time.time() - p["t"], 2) if p["t"] > 1e9 else None
            print(f"#{p['n']:3d}  {p['label'].upper():9s} {p['confidence']:.0%}  strength {p['strength']:.1f}")
            broadcast(p)
        time.sleep(0.05)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path.rstrip("/") not in ("/data", ""):
            return self._send(404, b"not found", "text/plain")
        n = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, b"bad json", "text/plain")
        entries = data.get("payload", data if isinstance(data, list) else [])
        got = 0
        for e in entries:
            s = parse_sample(e)
            if s:
                detector.add(*s)
                got += 1
        stats["batches"] += 1
        stats["last_batch"] = time.time()
        if stats["batches"] == 1:
            print(f"[info] first batch received: {len(entries)} entries, {got} wrist samples. "
                  f"Sensor names: {sorted(stats['names_seen'])}")
            if not got:
                print("[warn] no wrist motion in the stream. Turn on Wrist Motion (watch) in Sensor Logger.")
        self._send(200, b"ok", "text/plain")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as fh:
                return self._send(200, fh.read(), "text/html; charset=utf-8")
        if self.path == "/status":
            s = dict(stats, samples=detector.samples, threshold=detector.threshold,
                     seconds_since_data=None if not stats["last_batch"] else round(time.time() - stats["last_batch"], 1))
            return self._send(200, json.dumps(s).encode(), "application/json")
        if self.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            q = queue.Queue()
            with listeners_lock:
                listeners.append(q)
            try:
                while True:
                    try:
                        msg = q.get(timeout=10)
                    except queue.Empty:
                        msg = ": keepalive\n\n"
                    self.wfile.write(msg.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with listeners_lock:
                    listeners.remove(q)
            return
        self._send(404, b"not found", "text/plain")


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    threading.Thread(target=detection_loop, daemon=True).start()
    ip = local_ip()
    print(f"\nPunch display:      http://localhost:{PORT}")
    print(f"Sensor Logger URL:  http://{ip}:{PORT}/data   (phone and laptop on the same Wi-Fi)")
    print(f"Threshold: {THRESHOLD} (set PUNCH_THRESHOLD=... to change)\nWaiting for data...\n")
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
