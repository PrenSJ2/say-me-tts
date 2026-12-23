#!/usr/bin/env python3
"""Speak any text in your own voice.

    say-me "Any text you like."                 # writes say-me-<time>.wav here and plays it
    say-me -o hello.wav "Any text you like."
    say-me --no-play -f notes.txt -o notes.wav  # read text from a file
    echo "piped text" | say-me
    say-me --timestamps -f script.txt -o vo.wav # also writes vo.json and vo.srt

Two engines:
  zonos  (default) ZONOS3-Mini cloning from ~60 s of your recordings, pre-encoded in
         <voice>/zonos_ref.codes.npy, with settings in <voice>/zonos.json.
         Runs as a local server that say-me starts and stops; about a second per sentence.
  voxcpm a VoxCPM2 + LoRA voice you fine-tuned (needs `./install.sh --voxcpm`).

The voice is a directory: $SAY_VOICE, or voices/me in this repo. A repo that wraps this one
sets SAY_VOICE (and SAY_NAME, the command name used in messages and file names).

SAY_SERVE names another ZONOS3 server to start, as a command that takes --port: on Linux, the
CPU server, e.g. SAY_SERVE="zonos3-server /models/gguf/backbone-ptq.gguf". Without it, the MLX
server this repo installs (Apple Silicon).

Long text is split into sentence groups and generated one at a time, then joined with
short pauses; a blank line (new paragraph) always starts a new group.

--timestamps transcribes the finished file with Whisper and lines its word times up with
the text you gave, so every word of the script gets a start and end, even where Whisper
heard something slightly different. Times are seconds into the output file.
"""

import argparse
import atexit
import difflib
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VOICE = Path(os.environ.get("SAY_VOICE") or ROOT / "voices" / "me")
NAME = os.environ.get("SAY_NAME", "say-me")

MAX_CHUNK_CHARS = 180
# Pacing. The model copies the slow, pause-heavy reading in the reference clips (~1 s gaps
# between sentences), so every silence inside a chunk is cut down to MAX_PAUSE_S, and chunks
# are joined with fixed gaps: PAUSE_S within a paragraph, PARA_PAUSE_S between paragraphs.
MAX_PAUSE_S = 0.3
PAUSE_S = 0.3
PARA_PAUSE_S = 0.6
EDGE_S = 0.04  # silence kept at each end of a generated chunk before joining

# --- VoxCPM2 defaults. The finishing chain was tuned by ear on one voice; override it per
# voice with a "finish" ffmpeg filter string in lora_config.json (or zonos.json). ---
PACE_PREFIX = "(A relaxed, unhurried pace, speaking calmly and naturally)"
CFG = 2.0
TIMESTEPS = 25
# Tone-match EQ (removes the bumps the generated voice has vs the real recordings: hard edge
# at ~1.25 kHz, fizz at ~12 kHz), gentle compression so single syllables don't jump out,
# then -20 LUFS with -3 dB true-peak headroom. Raw output peaked at 0.99 and sounded strained.
VOXCPM_FINISH = ("equalizer=f=1250:t=q:w=1.0:g=-2.5,"
                 "equalizer=f=6000:t=q:w=1.5:g=-1,"
                 "equalizer=f=12000:t=q:w=1.2:g=-3.5,"
                 "acompressor=threshold=-20dB:ratio=2.5:attack=5:release=80:knee=4,"
                 "loudnorm=I=-20:TP=-3:LRA=7")
# ZONOS3 keeps the reference's swings in level (a sentence can come out 8-10 dB quieter than
# the next). Gentle compression, then slow levelling (dynaudnorm, ~2 s window, max 6x gain),
# then -20 LUFS with -3 dB true-peak headroom.
ZONOS_FINISH = ("acompressor=threshold=-24dB:ratio=3:attack=15:release=250:makeup=4,"
                "dynaudnorm=f=250:g=9:p=0.9:m=6,"
                "loudnorm=I=-20:TP=-3:LRA=5")

ZONOS_DIR = ROOT / "ZONOS3"
ZONOS_MODELS = ROOT / "models" / "zonos3" / "gguf"
ZONOS_PORT = int(os.environ.get("SAY_PORT", "19190"))
ZONOS_URL = f"http://127.0.0.1:{ZONOS_PORT}"
ZONOS_LOG = Path(os.environ.get("SAY_LOG") or ROOT / ".cache" / "zonos3-server.log")
SERVE = shlex.split(os.environ.get("SAY_SERVE", ""))

WHISPER_MODEL = "small.en"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- text

def split_text(text):
    """Paragraphs -> sentences. Returns [(paragraph_index, sentence)]."""
    out = []
    for p, para in enumerate(x for x in re.split(r"\n\s*\n", text.strip()) if x.strip()):
        para = " ".join(para.split())
        out += [(p, s) for s in re.split(r"(?<=[.!?…])\s+", para) if s]
    return out


def chunks(sentences):
    """Group sentences into chunks of at most ~MAX_CHUNK_CHARS. A new paragraph always
    starts a new chunk. Returns [(paragraph_index, text)]."""
    out, cur, cur_p = [], "", None
    for p, sent in sentences:
        if cur and (p != cur_p or len(cur) + 1 + len(sent) > MAX_CHUNK_CHARS):
            out.append((cur_p, cur))
            cur = ""
        cur = f"{cur} {sent}".strip()
        cur_p = p
    if cur:
        out.append((cur_p, cur))
    return out


# --------------------------------------------------------------------------- audio

def trim(audio, sr, keep=EDGE_S, floor_db=-40.0):
    """Cut leading/trailing silence (frames more than floor_db below the loudest), keeping
    `keep` seconds, so the pause between chunks is exactly PAUSE_S."""
    hop = int(sr * 0.01)
    n = len(audio) // hop
    if n < 3:
        return audio
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(rms > rms.max() * 10 ** (floor_db / 20))[0]
    if not len(loud):
        return audio
    a = max(0, loud[0] * hop - int(keep * sr))
    b = min(len(audio), (loud[-1] + 1) * hop + int(keep * sr))
    return audio[a:b]


def _frame_rms(audio, sr, hop_s=0.01):
    hop = int(sr * hop_s)
    n = len(audio) // hop
    return hop, np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)


def tighten(audio, sr, max_s=MAX_PAUSE_S, floor_db=-40.0, fade_s=0.01):
    """Shorten every silence longer than max_s to max_s (keeping its two edges, with short
    fades), so the speech itself is untouched but the long gaps go."""
    hop, rms = _frame_rms(audio, sr)
    quiet = rms < rms.max() * 10 ** (floor_db / 20)
    keep, f = int(max_s * sr), int(fade_s * sr)
    out, pos, i, n = [], 0, 0, len(rms)
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j < n and quiet[j]:
            j += 1
        s, e = i * hop, j * hop
        if i > 0 and j < n and e - s > keep:
            head = audio[pos:s + keep // 2].copy()
            tail = audio[e - keep // 2:e].copy()
            head[-f:] *= np.linspace(1, 0, f, dtype=audio.dtype)
            tail[:f] *= np.linspace(0, 1, f, dtype=audio.dtype)
            out += [head, tail]
            pos = e
        i = j
    out.append(audio[pos:])
    return np.concatenate(out)


def speech_level(audio, sr):
    """Typical level of the speech (80th percentile of loud 10 ms frames)."""
    _, rms = _frame_rms(audio, sr)
    loud = rms[rms > rms.max() * 0.1]
    return float(np.percentile(loud, 80)) if len(loud) else 0.0


def match_levels(pieces, sr):
    """Scale each chunk to the median chunk level, so one chunk isn't louder than the next."""
    levels = [speech_level(a, sr) for a in pieces]
    target = float(np.median([x for x in levels if x > 0] or [1.0]))
    return [a * min(4.0, target / x) if x > 0 else a for a, x in zip(pieces, levels)]


# --------------------------------------------------------------------------- engines

class VoxCPMEngine:
    def __init__(self):
        if not (ROOT / "models" / "VoxCPM2" / "model.safetensors").exists():
            sys.exit("The VoxCPM voice isn't installed. Run ./install.sh --voxcpm")
        log("Loading voice...")
        from voxcpm.core import VoxCPM
        from voxcpm.model.voxcpm import LoRAConfig

        info = json.loads((VOICE / "lora_config.json").read_text(encoding="utf-8"))
        base = Path(info["base_model"])
        self.model = VoxCPM.from_pretrained(
            hf_model_id=str(base if base.is_absolute() else ROOT / base),
            load_denoiser=False, optimize=False,
            lora_config=LoRAConfig(**info["lora_config"]), lora_weights_path=str(VOICE),
        )
        self.sr = self.model.tts_model.sample_rate
        self.finish = info.get("finish", VOXCPM_FINISH)

    def generate(self, text, seed):
        audio = self.model.generate(text=PACE_PREFIX + text, cfg_value=CFG, inference_timesteps=TIMESTEPS,
                                    denoise=False, seed=seed)
        return np.asarray(audio, dtype=np.float32)


class ZonosEngine:
    """Talks to a local ZONOS3 MLX server, starting one if none is running."""

    def __init__(self, keep_server=False):
        if not (VOICE / "zonos.json").exists():
            sys.exit(f"No voice at {VOICE}. Make one (README: 'Make your voice') or set SAY_VOICE.")
        self.cfg = json.loads((VOICE / "zonos.json").read_text(encoding="utf-8"))
        self.codes = np.load(VOICE / self.cfg["reference_codes"]).tolist()
        self.sr = 44100
        self.finish = self.cfg.get("finish", ZONOS_FINISH)
        self.proc = None
        if not self._healthy():
            self._start()
            if not keep_server:
                atexit.register(self.stop)
            else:
                log(f"Leaving the voice server running (stop it with: {NAME} --stop-server)")

    @staticmethod
    def _healthy():
        try:
            with urllib.request.urlopen(f"{ZONOS_URL}/v2/health", timeout=1) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def _start(self):
        env = dict(os.environ)
        if SERVE:
            cmd = SERVE
        else:
            serve = ZONOS_DIR / "servers" / "mlx" / "scripts" / "serve.sh"
            if not serve.exists() or not (ZONOS_MODELS / "backbone-ptq.gguf").exists():
                sys.exit("The ZONOS3 voice isn't installed. Run ./install.sh")
            if self.cfg.get("controls") and not (ZONOS_MODELS / "steer.gguf").exists():
                sys.exit("The voice needs models/zonos3/gguf/steer.gguf (added 2026-11-14). Run ./install.sh")
            cmd = [str(serve)]
            env["MODELS_DIR"] = str(ZONOS_MODELS)
            env["PATH"] = f"{Path.home() / '.local' / 'bin'}:/opt/homebrew/bin:{env.get('PATH', '')}"  # uv
        log("Starting the voice server...")
        ZONOS_LOG.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen([*cmd, "--port", str(ZONOS_PORT)], env=env,
                                     stdout=open(ZONOS_LOG, "w"), stderr=subprocess.STDOUT,
                                     start_new_session=True)
        deadline = time.time() + 180
        while not self._healthy():
            if self.proc.poll() is not None or time.time() > deadline:
                tail = ZONOS_LOG.read_text(errors="replace").splitlines()[-15:]
                sys.exit("The voice server didn't start. Last lines of " f"{ZONOS_LOG}:\n" + "\n".join(tail))
            time.sleep(0.3)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
                self.proc.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass

    def generate(self, text, seed):
        import soundfile as sf

        body = {"text": text, "language": self.cfg["language"], "stream": False, "format": "wav",
                "speaker_reference_codes": self.codes,
                "speaker_cfg_scale": self.cfg["speaker_cfg_scale"],
                "condition_values": {"speaking_rate": self.cfg["speaking_rate"]}}
        if self.cfg.get("controls"):
            body["controls"] = self.cfg["controls"]
        if seed is not None:
            body["seed"] = seed
        req = urllib.request.Request(f"{ZONOS_URL}/v2/generate", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                audio, sr = sf.read(io.BytesIO(r.read()), dtype="float32")
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if "steering" in msg:
                msg += f"\nA server started before steer.gguf was installed is still running: {NAME} --stop-server"
            sys.exit(f"The voice server refused the request: {msg}")
        assert sr == self.sr, sr
        return audio


def stop_server():
    """Stop a server left running with --keep-server."""
    name = Path(SERVE[0]).name if SERVE else "zonos3_mlx"
    r = subprocess.run(["pkill", "-f", f"{name}.*--port {ZONOS_PORT}"])
    log("Stopped the voice server." if r.returncode == 0 else "No voice server was running.")


# --------------------------------------------------------------------------- timestamps

def _norm(word):
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("’", "'")).strip("'")


def _spread(words, times, idx, start, end):
    """Give words[idx] consecutive slices of [start, end], sized by word length."""
    weights = [max(1, len(words[i]["word"])) for i in idx]
    total, t = sum(weights), start
    for i, w in zip(idx, weights):
        step = (end - start) * w / total
        times[i] = (t, t + step)
        t += step


def silences(path, floor_db=-40.0, min_s=0.12, hop_s=0.01):
    """Pauses in the audio: runs of at least min_s more than floor_db below the loudest 10 ms."""
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    hop = int(sr * hop_s)
    n = len(audio) // hop
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    quiet = np.r_[False, rms < rms.max() * 10 ** (floor_db / 20), False]
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    return [(a * hop_s, b * hop_s) for a, b in zip(edges[::2], edges[1::2]) if (b - a) * hop_s >= min_s]


def _snap_to_silences(times, gaps):
    """Whisper's word ends drift across pauses and its starts can sit a little inside one.
    Pull each word edge out of any pause it overlaps; a word Whisper squashed to nothing
    starts where the pause before it ends."""
    out, prev_end = [], 0.0
    for s, e in times:
        for a, b in gaps:
            if a <= s < b:              # start inside a pause -> after it
                s = b
            if s < a < e:               # a pause after the start -> the word ends there
                e = a
            if a < e <= b:
                e = max(s, a)
        if e - s < 0.05:
            ends = [b for a, b in gaps if prev_end <= b <= s]
            if ends:
                s = ends[-1]
        e = max(e, s)
        out.append((s, e))
        prev_end = e
    return out


def timestamps(path, sentences):
    """Word and sentence times for `sentences` ([(paragraph, text)]) in the audio at `path`."""
    from faster_whisper import WhisperModel

    log("Timing words...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    segs, info = model.transcribe(str(path), language="en", word_timestamps=True, beam_size=5,
                                  condition_on_previous_text=False, vad_filter=False)
    heard = [w for s in segs for w in s.words if _norm(w.word)]
    duration = info.duration

    words = []  # the script's words, in order, each tagged with its sentence
    for si, (_, sent) in enumerate(sentences):
        words += [{"word": w, "sentence": si} for w in sent.split() if _norm(w)]
    times = [None] * len(words)
    sm = difflib.SequenceMatcher(None, [_norm(w["word"]) for w in words], [_norm(h.word) for h in heard],
                                 autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                times[i1 + k] = (heard[j1 + k].start, heard[j1 + k].end)
        elif tag == "replace":  # e.g. "11.8" heard as "eleven point eight"
            _spread(words, times, range(i1, i2), heard[j1].start, heard[j2 - 1].end)
    # Words Whisper didn't hear at all: share out the gap between their timed neighbours.
    i = 0
    while i < len(words):
        if times[i] is None:
            j = i
            while j < len(words) and times[j] is None:
                j += 1
            start = times[i - 1][1] if i else 0.0
            end = times[j][0] if j < len(words) else duration
            _spread(words, times, range(i, j), start, max(start, end))
            i = j
        else:
            i += 1
    times = _snap_to_silences(times, silences(path))
    last = 0.0  # keep times in order even if Whisper's alignment wobbles
    for w, (s, e) in zip(words, times):
        s = max(s, last)
        w["start"], w["end"] = round(s, 3), round(max(e, s), 3)
        last = w["start"]

    out = []
    for si, (p, sent) in enumerate(sentences):
        ws = [{"word": w["word"], "start": w["start"], "end": w["end"]} for w in words if w["sentence"] == si]
        out.append({"index": si, "paragraph": p, "text": sent,
                    "start": ws[0]["start"] if ws else None, "end": ws[-1]["end"] if ws else None,
                    "words": ws})
    matched = sum(b.size for b in sm.get_matching_blocks())
    return {"duration": round(duration, 3), "sentences": out,
            "words_matched": f"{matched}/{len(words)}"}


def srt(timing):
    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    cues = [s for s in timing["sentences"] if s["start"] is not None]
    return "\n".join(f"{n}\n{ts(s['start'])} --> {ts(s['end'])}\n{s['text']}\n" for n, s in enumerate(cues, 1))


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Speak text in your own voice.")
    ap.add_argument("text", nargs="*", help="text to speak (or use -f, or pipe it in)")
    ap.add_argument("-f", "--file", type=Path, help="read the text from this file")
    ap.add_argument("-o", "--out", type=Path, help=f"output .wav (default: {NAME}-<time>.wav)")
    ap.add_argument("--engine", choices=["zonos", "voxcpm"], default="zonos",
                    help="zonos (default): ZONOS3-Mini; voxcpm: the original fine-tuned voice")
    ap.add_argument("-t", "--timestamps", action="store_true",
                    help="also write <out>.json (sentence and word times) and <out>.srt")
    ap.add_argument("--json", action="store_true", help="print the timing JSON to stdout")
    ap.add_argument("--no-play", action="store_true", help="don't play it when done")
    ap.add_argument("--raw", action="store_true",
                    help="skip the finishing (pause tightening, levelling, EQ/compression)")
    ap.add_argument("--seed", type=int, default=None, help="fix for repeatable output")
    ap.add_argument("--keep-server", action="store_true",
                    help="leave the voice server running so the next call starts instantly")
    ap.add_argument("--stop-server", action="store_true", help="stop a server left running, then exit")
    args = ap.parse_args()

    if args.stop_server:
        return stop_server()
    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = " ".join(args.text)
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        ap.error("give some text, -f FILE, or pipe text in")
    sentences = split_text(text)
    parts = chunks(sentences)
    if not parts:
        ap.error("the text is empty")
    out = args.out or Path(f"{NAME}-{time.strftime('%Y%m%d-%H%M%S')}.wav")

    import soundfile as sf

    engine = ZonosEngine(args.keep_server) if args.engine == "zonos" else VoxCPMEngine()
    sr = engine.sr
    takes = []
    for n, (_, part) in enumerate(parts, 1):
        log(f"[{n}/{len(parts)}] {part}")
        seed = None if args.seed is None else args.seed + n - 1
        take = trim(engine.generate(part, seed), sr).astype(np.float32)
        takes.append(take if args.raw else tighten(take, sr))
    if not args.raw:
        takes = match_levels(takes, sr)
    pieces = []
    for n, take in enumerate(takes):
        if n:
            gap = PARA_PAUSE_S if parts[n][0] != parts[n - 1][0] else PAUSE_S
            pieces.append(np.zeros(int(gap * sr), dtype=np.float32))
        pieces.append(take)
    audio = np.concatenate(pieces)
    if isinstance(engine, ZonosEngine) and not args.keep_server:
        engine.stop()  # free its memory before Whisper loads

    out.parent.mkdir(parents=True, exist_ok=True)
    if args.raw:
        sf.write(str(out), audio, sr, subtype="PCM_24")
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, audio, sr, subtype="FLOAT")
            # Padded to 4 s with silence, then cut back: ffmpeg 5.1's loudnorm (Debian 12's) leaves a clip
            # under 3 s about 13 LU short of the target, so one short line came out -33 LUFS among -20s.
            # Silence sits under loudness gating, so the padding doesn't change what loudnorm measures.
            finish = f"apad=whole_dur=4,{engine.finish},atrim=end={len(audio) / sr}"  # end= in seconds: loudnorm resamples
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", tmp.name,
                            "-af", finish, "-ar", str(sr), "-c:a", "pcm_s24le", str(out)], check=True)
    log(f"Saved {out}  ({len(audio) / sr:.1f}s)")

    if args.timestamps or args.json:
        timing = {"audio": str(out), "engine": args.engine, **timestamps(out, sentences)}
        if args.timestamps:
            out.with_suffix(".json").write_text(json.dumps(timing, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
            out.with_suffix(".srt").write_text(srt(timing), encoding="utf-8")
            log(f"Saved {out.with_suffix('.json')} and {out.with_suffix('.srt')}")
        for s in timing["sentences"]:
            if s["start"] is not None:
                log(f"  {s['start']:7.2f} - {s['end']:7.2f}  {s['text']}")
        if args.json:
            print(json.dumps(timing, ensure_ascii=False))
    if not args.no_play and shutil.which("afplay"):  # macOS's player; elsewhere just save
        subprocess.run(["afplay", str(out)])


if __name__ == "__main__":
    main()
