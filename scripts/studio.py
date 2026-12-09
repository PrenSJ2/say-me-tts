#!/usr/bin/env python3
"""Recording studio GUI: a local web app for building the dataset.

    python scripts/studio.py              # opens http://localhost:8765
    python scripts/studio.py --port 9000 --no-browser

What it does, same as record.py but with a window:
  - mic picker + mic check with level verdict
  - teleprompter for each take (arrow keys / space move the highlight)
  - record / stop, then keep, redo or listen back before anything is saved
  - progress towards the 30-60 min target
  - runs prepare_dataset.py and validate_dataset.py and shows their output

Audio is captured by scripts/mac_recorder.swift (Apple's AVCaptureSession), then converted
to 48 kHz mono 24-bit WAV. Not ffmpeg's avfoundation input: on the iPhone Continuity mic it
glitched every ~0.6 s, and the clicks trained into the voice. The browser only draws a live
level meter. New takes land in data/_pending/ and are only moved
into data/raw/ when you press Keep, so a redo never destroys a good take.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from record import SR, analyse, assess, ffmpeg_bin, load_prompts  # noqa: E402

SCRIPT = ROOT / "data" / "script.md"
RAW = ROOT / "data" / "raw"
PENDING = ROOT / "data" / "_pending"   # outside data/raw: prepare_dataset rglobs that dir
MICCHECK = PENDING / "miccheck.wav"
HTML = ROOT / "scripts" / "studio.html"
PER_TAKE = 25
PREFIX = ""          # file prefix for takes, e.g. "set2_" -> data/raw/set2_take_00.wav
SECONDS_PER_PROMPT = 5.5

lock = threading.Lock()
rec = {"proc": None, "target": None, "started": None}   # current ffmpeg capture
job = {"proc": None, "name": None, "log": [], "code": None}  # pipeline subprocess


# ---------------------------------------------------------------- helpers

def list_devices():
    out = subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True, text=True,
    ).stderr
    devices, in_audio = [], False
    for line in out.splitlines():
        if "AVFoundation audio devices" in line:
            in_audio = True
            continue
        if in_audio:
            m = re.search(r"\[(\d+)\]\s+(.+)$", line)
            if m:
                devices.append({"index": m.group(1), "name": m.group(2).strip()})
    return devices


def summarise(path: Path):
    a = analyse(path) if path.exists() else None
    if a is None:
        return None
    ok, msgs = assess(a)
    return {
        "dur": a["dur"], "peak_db": a["peak_db"], "floor_db": a["floor_db"],
        "snr": a["peak_db"] - a["floor_db"], "pinned": a["pinned"],
        "ok": ok, "messages": [{"severity": s, "text": t} for s, t in msgs],
    }


_cache = {}


def cached_summary(path: Path):
    """analyse() reads the whole file; cache by mtime so /api/state stays fast."""
    if not path.exists():
        return None
    key = (str(path), path.stat().st_mtime_ns)
    if key not in _cache:
        _cache[key] = summarise(path)
    return _cache[key]


def take_path(i):
    return RAW / f"{PREFIX}take_{i:02d}.wav"


def pending_path(i):
    return PENDING / f"{PREFIX}take_{i:02d}.wav"


def target_path(target):
    return MICCHECK if target == "check" else pending_path(int(target))


def state():
    prompts = load_prompts(SCRIPT)
    batches = [prompts[i:i + PER_TAKE] for i in range(0, len(prompts), PER_TAKE)]
    takes, total = [], 0.0
    for i, batch in enumerate(batches):
        kept = cached_summary(take_path(i))
        if kept and kept["dur"] > 5:
            total += kept["dur"]
        else:
            kept = None
        pend = pending_path(i)
        takes.append({
            "index": i,
            "first_prompt": i * PER_TAKE + 1,
            "prompts": batch,
            "kept": kept,
            "pending": cached_summary(pend) if pend.exists() and rec["target"] != str(i) else None,
        })
    with lock:
        recording = None
        if rec["proc"] is not None:
            recording = {"target": rec["target"], "elapsed": time.time() - rec["started"]}
        running = {"name": job["name"], "code": job["code"],
                   "running": job["proc"] is not None and job["code"] is None}
    return {"takes": takes, "total_sec": total, "recording": recording, "job": running,
            "sample_rate": SR, "script": SCRIPT.name,
            "target_min": max(1, round(len(prompts) * SECONDS_PER_PROMPT / 60))}


# ---------------------------------------------------------------- recording

def resolve_device(name):
    """ffmpeg addresses mics by list position, and positions shift whenever a device
    (e.g. an iPhone Continuity mic) appears or disappears. Resolve by name every time."""
    for d in list_devices():
        if d["name"] == name:
            return d["index"]
    raise ValueError(f"'{name}' isn't available right now. Reconnect it rather than switching "
                     "mics — a dataset recorded on two mics trains an average of two voices.")


RECORDER_SRC = ROOT / "scripts" / "mac_recorder.swift"
RECORDER_BIN = ROOT / ".cache" / "mac_recorder"


def recorder_bin():
    """Compile the Swift recorder on first use, and again whenever the source changes."""
    if not RECORDER_BIN.exists() or RECORDER_BIN.stat().st_mtime < RECORDER_SRC.stat().st_mtime:
        RECORDER_BIN.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["swiftc", "-O", str(RECORDER_SRC), "-o", str(RECORDER_BIN)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise ValueError("Couldn't build the recorder (needs Xcode command line tools: "
                             f"xcode-select --install): {r.stderr.strip()[-400:]}")
    return str(RECORDER_BIN)


def start_recording(target, device_name):
    if not device_name:
        raise ValueError("Pick a microphone first (top right).")
    resolve_device(device_name)  # friendly error if it's disconnected
    with lock:
        if rec["proc"] is not None:
            raise ValueError("already recording")
        dest = target_path(target)
        dest.parent.mkdir(parents=True, exist_ok=True)
        capture = dest.with_suffix(".capture.wav")
        capture.unlink(missing_ok=True)
        proc = subprocess.Popen([recorder_bin(), device_name, str(capture)],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        first = proc.stdout.readline().decode(errors="replace").strip()
        if first != "recording":
            proc.wait(timeout=5)
            err = proc.stderr.read().decode(errors="replace").strip()
            raise ValueError(f"The recorder failed to start: {err or 'unknown error'}"
                             " — macOS may need microphone permission for your terminal app.")
        rec.update(proc=proc, target=str(target), started=time.time())


def stop_recording():
    with lock:
        proc, target = rec["proc"], rec["target"]
        if proc is None:
            raise ValueError("not recording")
        try:
            proc.communicate(b"q\n", timeout=10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
        rec.update(proc=None, target=None, started=None)
    dest = target_path(target)
    capture = dest.with_suffix(".capture.wav")
    # The mic's native format (float, maybe not 48 kHz) -> what the pipeline expects.
    # File-to-file conversion is safe; it was live capture that glitched.
    r = subprocess.run([ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-i", str(capture),
                        "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s24le", "-y", str(dest)],
                       capture_output=True, text=True)
    capture.unlink(missing_ok=True)
    if r.returncode != 0:
        raise ValueError(f"Couldn't convert the recording: {r.stderr.strip()}")
    return target, summarise(dest)


def keep(i):
    src = pending_path(i)
    if not src.exists():
        raise ValueError("no pending take to keep")
    RAW.mkdir(parents=True, exist_ok=True)
    os.replace(src, take_path(i))


def discard(i):
    pending_path(i).unlink(missing_ok=True)


# ---------------------------------------------------------------- pipeline jobs

STEPS = {
    "prepare": ["scripts/prepare_dataset.py", "--raw", "data/raw", "--out", "data"],
    "validate": ["scripts/validate_dataset.py", "--manifest", "data/train.jsonl"],
}


def pipeline_python():
    """The pipeline needs faster-whisper, which lives in the project venv, not
    necessarily in whatever Python launched the studio."""
    venv = ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def run_job(name):
    if name == "prepare" and not any(RAW.glob("*.wav")):
        raise ValueError("No kept takes in data/raw yet — record some first.")
    if name == "validate" and not (ROOT / "data" / "train.jsonl").exists():
        raise ValueError("data/train.jsonl doesn't exist yet — run Prepare dataset first.")
    with lock:
        if job["proc"] is not None and job["code"] is None:
            raise ValueError(f"{job['name']} is still running")
        proc = subprocess.Popen(
            [pipeline_python(), "-u", *STEPS[name]], cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        job.update(proc=proc, name=name, log=[f"$ python {' '.join(STEPS[name])}"], code=None)

    def pump():
        for line in proc.stdout:
            with lock:
                job["log"].append(line.rstrip("\n"))
                del job["log"][:-3000]
        code = proc.wait()
        with lock:
            job["code"] = code
            job["log"].append(f"[exited with code {code}]")

    threading.Thread(target=pump, daemon=True).start()


# ---------------------------------------------------------------- http

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                return self.send(200, HTML.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self.send(200, state())
            if path == "/api/devices":
                return self.send(200, list_devices())
            if path == "/api/log":
                with lock:
                    return self.send(200, {"log": job["log"], "name": job["name"],
                                           "code": job["code"]})
            m = re.fullmatch(r"/audio/(kept|pending)/(\d+)|/audio/check", path)
            if m:
                if path == "/audio/check":
                    f = MICCHECK
                else:
                    f = (take_path if m.group(1) == "kept" else pending_path)(int(m.group(2)))
                if not f.exists():
                    return self.send(404, {"error": "no such take"})
                return self.send(200, f.read_bytes(), "audio/wav")
            self.send(404, {"error": "not found"})
        except Exception as e:  # surface errors in the UI instead of a dead socket
            self.send(500, {"error": str(e)})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/api/record":
                start_recording(body["target"], str(body["device"]))  # device = mic name
                return self.send(200, {"ok": True})
            if self.path == "/api/stop":
                target, summary = stop_recording()
                return self.send(200, {"target": target, "summary": summary})
            if self.path == "/api/keep":
                keep(int(body["take"]))
                return self.send(200, {"ok": True})
            if self.path == "/api/discard":
                discard(int(body["take"]))
                return self.send(200, {"ok": True})
            if self.path == "/api/run":
                if body.get("step") not in STEPS:
                    raise ValueError("unknown step")
                run_job(body["step"])
                return self.send(200, {"ok": True})
            self.send(404, {"error": "not found"})
        except (ValueError, KeyError) as e:
            self.send(400, {"error": str(e)})
        except Exception as e:
            self.send(500, {"error": str(e)})


def main():
    global SCRIPT, PREFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--script", type=Path, default=SCRIPT,
                    help="recording script to read from (e.g. data/script2.md)")
    ap.add_argument("--prefix", default=None,
                    help="filename prefix for this script's takes; defaults to '<script stem>_' "
                         "for anything but data/script.md, so sets never overwrite each other")
    args = ap.parse_args()

    SCRIPT = args.script.resolve()
    if args.prefix is not None:
        PREFIX = args.prefix
    elif SCRIPT != (ROOT / "data" / "script.md").resolve():
        PREFIX = f"{SCRIPT.stem}_"
    if PREFIX:
        print(f"Script {SCRIPT.name}: takes saved as data/raw/{PREFIX}take_NN.wav")

    ffmpeg_bin()
    load_prompts(SCRIPT)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"say-me-tts studio running at {url}   (Ctrl-C to quit)")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if rec["proc"] is not None:
            print("\nStopping the in-progress recording (left in data/_pending/).")
            stop_recording()


if __name__ == "__main__":
    main()
