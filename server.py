#!/usr/bin/env python3
"""Local control panel for etd.py. Run: .venv/bin/python server.py  ->  http://localhost:8765"""
import json, threading, time, traceback
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path

import etd

ROOT = Path(__file__).parent
PORT = 8765
GATE_VALID_S = 600                     # a passed placement check unlocks probe runs for 10 minutes
LOCK = threading.Lock()
STATE = dict(busy=False, kind=None, label="", phase="idle", start=None, cues=[], duration=None,
             live=[], stable_s=0.0, result=None, error=None, gate=None, stop=False,
             config=dict(mic="AB13X", out="External Headphones"),
             limits=dict(mean_db=etd.GATE_MEAN_DB, min_db=etd.GATE_MIN_DB, hold_s=etd.GATE_HOLD_S,
                         timeout_s=etd.GATE_TIMEOUT_S, valid_s=GATE_VALID_S, tones=etd.TONES))


def push(r, stable=None):
    with LOCK:
        STATE["live"].append([round(r["t"], 3), round(r["tone"], 1), round(r["ctrl"], 1), round(r["low"], 1),
                              [round(g, 1) for g in r["gaps"]]])
        STATE["live"] = STATE["live"][-400:]
        if stable is not None:
            STATE["stable_s"] = round(stable, 2)


def job(kind, label, fn, after=None):
    def run():
        try:
            res = fn()
            with LOCK:
                STATE.update(result=dict(kind=kind, data=res), phase="done")
                if after:
                    after(res)
        except Exception as e:
            traceback.print_exc()
            with LOCK:
                STATE.update(error=f"{type(e).__name__}: {e}", phase="error")
        finally:
            with LOCK:
                STATE["busy"] = False
    with LOCK:
        if STATE["busy"]:
            return False, "busy"
        STATE.update(busy=True, kind=kind, label=label, phase="running", start=None, cues=[], stop=False,
                     duration=None, live=[], stable_s=0.0, result=None, error=None)
    threading.Thread(target=run, daemon=True).start()
    return True, ""


def gate_ok():
    g = STATE["gate"]
    return bool(g and g["passed"] and time.time() - g["at"] < GATE_VALID_S)


def start(kind, body):
    cfg = STATE["config"]
    meter = etd.LevelMeter(push)
    if kind == "identify":
        return job(kind, "Finding which output is the earbud", lambda: etd.identify(cfg["mic"], on_block=meter))
    if kind == "placement":
        amp = float(body.get("amp", etd.DEFAULT_AMP))
        def fn():
            with LOCK:
                STATE.update(start=time.time(), duration=etd.GATE_TIMEOUT_S)
            return etd.placement(cfg["mic"], cfg["out"], amp, on_reading=push, stop=lambda: STATE["stop"])
        return job(kind, "Placement check", fn, after=lambda res: STATE.update(gate=res))
    if kind == "run":
        ear, probe = body["ear"], bool(body.get("probe", True))
        if probe and not gate_ok() and not body.get("force"):
            return False, "placement check not passed in the last 10 minutes"
        amp = float(body.get("amp", etd.DEFAULT_AMP)); sw = int(body.get("swallows", 6))
        dur = 8 + sw * 10
        gate = STATE["gate"] if probe and gate_ok() else None
        def on_start(st, cues):
            with LOCK:
                STATE.update(start=st, cues=cues, duration=dur)
        return job(kind, f"{'Left' if ear == 'L' else 'Right'} ear, probe {'on' if probe else 'off (control)'}"
                         f"{' (gate skipped)' if probe and not gate else ''}",
                   lambda: etd.record_run(ear, not probe, amp, sw, note=body.get("note", ""),
                                          mic=cfg["mic"], out=cfg["out"], on_start=on_start,
                                          on_block=meter, placement_result=gate))
    return False, f"unknown job {kind}"


def runs():
    out = []
    for p in sorted((ROOT / "data").glob("*.summary.json"), reverse=True):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:
            pass
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self.send(200, (ROOT / "ui" / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            with LOCK:
                s = dict(STATE, now=time.time(), gate_ok=gate_ok())
            return self.send(200, s)
        if self.path == "/api/runs":
            return self.send(200, runs())
        if self.path.startswith("/data/") and self.path.endswith(".png"):
            p = ROOT / "data" / Path(self.path).name
            if p.exists():
                return self.send(200, p.read_bytes(), "image/png")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if self.path.startswith("/api/start/"):
            ok, why = start(self.path.rsplit("/", 1)[1], body)
            return self.send(200 if ok else 409, {"ok": ok, "error": why})
        if self.path == "/api/stop":
            with LOCK:
                STATE["stop"] = True
            return self.send(200, {"ok": True})
        if self.path == "/api/config":
            with LOCK:
                STATE["config"].update({k: v for k, v in body.items() if k in ("mic", "out")})
            return self.send(200, STATE["config"])
        self.send(404, {"error": "not found"})


if __name__ == "__main__":
    print(f"ETD panel on http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
