#!/usr/bin/env python3
"""Turn raw recordings into a VoxCPM training manifest.

Transcribes with faster-whisper (word timestamps), cuts at sentence boundaries into
3-30s clips, trims trailing silence, and writes train/val JSONL manifests.

    python scripts/prepare_dataset.py --raw data/raw --out data

The manifest format VoxCPM expects is one JSON object per line:
    {"audio": "/abs/path/clip.wav", "text": "Exact transcript."}
"""

import argparse
from types import SimpleNamespace
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# VoxCPM docs: 3-30s is the practical sweet spot; <1s is unstable.
MIN_DUR = 3.0
MAX_DUR = 30.0
# Trailing silence >0.5s in training clips causes runaway generation at inference.
MAX_TRAIL_SILENCE = 0.4
SILENCE_DB = -40.0
TARGET_SR = 48000

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
SENT_END = re.compile(r"[.!?]$")
LEAD_IN = 0.12      # s of audio kept before the first word (never into the previous clip)
TAIL_SEARCH = 0.35  # s past whisper's last-word end to look for the true end of the sound.
                    # Whisper marks word ends early; cutting there clipped the final sound
                    # of ~80% of clips and taught the model abrupt, choppy endings.
PAUSE_SPLIT = 0.5   # s of silence between words that always ends a clip
SOFT_MAX = 12.0     # past this length, a shorter pause is enough to close
SOFT_PAUSE = 0.25
# Whisper copies the style of its prompt; a punctuated one keeps punctuation on.
PUNCT_PROMPT = "Hello. Right, so here's the thing: it's fine, isn't it? Yes. Let's go."


def db_to_amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


def trim_trailing_silence(audio: np.ndarray, sr: int, thresh_db: float = SILENCE_DB) -> np.ndarray:
    """Trim trailing silence down to a short, fixed tail.

    We keep ~100ms rather than trimming flush, because a hard cut on the final phoneme
    teaches the model to clip its own word endings.
    """
    thresh = db_to_amp(thresh_db) * np.abs(audio).max()
    loud = np.flatnonzero(np.abs(audio) > thresh)
    if loud.size == 0:
        return audio
    end = min(len(audio), loud[-1] + int(0.1 * sr))
    return audio[:end]


def trim_edge_ticks(audio: np.ndarray, sr: int) -> np.ndarray:
    """Cut off a key-press tick sitting just before the first word or after the last.

    Pressing Next in the studio lands in the pause between lines, and widening the cut
    into that pause (LEAD_IN / TAIL_SEARCH) can pull the tick into the clip. A tick is a
    short burst (<40 ms) separated from the speech by >=60 ms of quiet; we cut halfway
    into that quiet gap, so the speech itself is never touched.
    """
    hop = int(0.005 * sr)
    env = np.sqrt(np.convolve(audio ** 2, np.ones(hop) / hop, "same"))[::hop]
    loud = 20 * np.log10(env / (env.max() + 1e-12) + 1e-9) > -35
    runs, i = [], 0
    while i < len(loud):
        if loud[i]:
            j = i
            while j < len(loud) and loud[j]:
                j += 1
            runs.append((i * 0.005, j * 0.005))
            i = j
        else:
            i += 1
    if len(runs) < 2:
        return audio
    total = len(audio) / sr
    start, end = 0.0, total
    (s0, e0), (s1, _) = runs[0], runs[1]
    if e0 - s0 < 0.04 and s1 - e0 > 0.06 and s0 < 0.3:
        start = max(e0, s1 - 0.12, (e0 + s1) / 2)
    (_, ea), (sb, eb) = runs[-2], runs[-1]
    if eb - sb < 0.04 and sb - ea > 0.06 and sb > total - 0.5:
        end = min(ea + 0.1, (ea + sb) / 2)
    return audio[int(start * sr): int(end * sr)]


def group_words_into_clips(words):
    """Greedily pack whisper word-tokens into clips, preferring sentence boundaries.

    `words` is a list of objects with .start, .end, .word.
    Yields (start, end, text) tuples.

    Whisper sometimes drops punctuation for a whole file. Closing only on punctuation
    then packs words until the clip overflows MAX_DUR and gets rejected downstream,
    silently losing most of a take. So we also close on pauses (a read-out script has
    one between every line), and never let a clip grow past MAX_DUR.
    """
    clip = []
    for i, w in enumerate(words):
        if clip and w.end - clip[0].start > MAX_DUR:
            # adding this word would overflow: flush what we have
            if clip[-1].end - clip[0].start >= MIN_DUR:
                yield clip[0].start, clip[-1].end, "".join(x.word for x in clip).strip()
            clip = []
        clip.append(w)
        dur = clip[-1].end - clip[0].start
        text = "".join(x.word for x in clip).strip()

        if dur < MIN_DUR:
            continue
        gap = words[i + 1].start - w.end if i + 1 < len(words) else 1.0
        if (SENT_END.search(text)
                or gap >= PAUSE_SPLIT
                or (dur >= SOFT_MAX and gap >= SOFT_PAUSE)):
            yield clip[0].start, clip[-1].end, text
            clip = []

    if clip:
        dur = clip[-1].end - clip[0].start
        if dur >= MIN_DUR:
            yield clip[0].start, clip[-1].end, "".join(x.word for x in clip).strip()


def load_mono(path: Path):
    audio, sr = sf.read(str(path), always_2d=True)
    return audio.mean(axis=1), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True, help="dir of raw recordings")
    ap.add_argument("--out", type=Path, required=True, help="output root (writes clips/ + *.jsonl)")
    ap.add_argument("--model", default="large-v3", help="faster-whisper model size")
    ap.add_argument("--language", default="en")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--device", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper not installed. Run: pip install -r requirements.txt")

    raw_files = sorted(p for p in args.raw.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not raw_files:
        sys.exit(f"No audio found under {args.raw}")

    clips_dir = args.out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    compute_type = "float16"
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    if device == "cpu":
        compute_type = "int8"

    print(f"Loading whisper {args.model} on {device} ({compute_type})...")
    model = WhisperModel(args.model, device=device, compute_type=compute_type)

    entries = []
    clipped = []
    total_sec = 0.0

    for src in raw_files:
        print(f"\n{src.name}")
        cache = args.out / "whisper_cache" / f"{src.stem}.json"
        stat = src.stat()
        key = {"model": args.model, "size": stat.st_size, "mtime": int(stat.st_mtime)}
        cached = json.loads(cache.read_text()) if cache.exists() else None
        if cached and cached.get("key") == key:
            words = [SimpleNamespace(start=a, end=b, word=w) for a, b, w in cached["words"]]
            print("  (cached transcript)")
        else:
            words = None
        segments = [] if words is not None else model.transcribe(
            str(src),
            language=args.language,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            initial_prompt=PUNCT_PROMPT,
        )

        if words is None:
            segments = segments[0]
            words = [w for seg in segments for w in (seg.words or [])]
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"key": key, "words": [[w.start, w.end, w.word] for w in words]}))
        if not words:
            print("  no speech detected, skipping")
            continue

        audio, sr = load_mono(src)
        n_clips = 0

        clips = list(group_words_into_clips(words))
        total = len(audio) / sr
        for k, (start, end, text) in enumerate(clips):
            text = text.strip()
            if not text:
                continue

            # Widen the cut, but only into the gap: never past the midpoint to a neighbour.
            prev_end = clips[k - 1][1] if k else 0.0
            next_start = clips[k + 1][0] if k + 1 < len(clips) else total
            start = max(start - LEAD_IN, (prev_end + start) / 2, 0.0)
            end = min(end + TAIL_SEARCH, (end + next_start) / 2, total)

            chunk = audio[int(start * sr) : int(end * sr)]
            chunk = trim_trailing_silence(trim_edge_ticks(chunk, sr), sr)
            dur = len(chunk) / sr
            if not (MIN_DUR <= dur <= MAX_DUR):
                continue

            peak = np.abs(chunk).max()
            if peak < 1e-4:
                continue

            # Check for source clipping BEFORE normalizing — afterwards every clip peaks
            # at 0.95 and the damage is invisible to validate_dataset.py.
            n_pinned = int(np.count_nonzero(np.abs(chunk) >= 0.999))
            if n_pinned > int(0.001 * len(chunk)):
                clipped.append((src.name, n_clips, n_pinned / len(chunk) * 100))

            chunk = chunk / peak * 0.95  # peak-normalize, leave headroom

            name = f"{src.stem}_{n_clips:04d}.wav"
            dest = clips_dir / name
            sf.write(str(dest), chunk, sr, subtype="PCM_16")

            # Relative to the manifest's own directory: that's how HF `datasets` (used by the
            # VoxCPM trainer) resolves relative audio paths, and it keeps the manifest valid
            # on the Mac, the Windows PC and cloud boxes alike.
            rel = dest.resolve().relative_to(args.out.resolve()).as_posix()
            entries.append({"audio": rel, "text": text, "duration": round(dur, 3)})
            total_sec += dur
            n_clips += 1

        print(f"  {n_clips} clips")

    if not entries:
        sys.exit("No usable clips produced. Check recording levels and input format.")

    random.Random(args.seed).shuffle(entries)
    n_val = max(1, int(len(entries) * args.val_frac))
    val, train = entries[:n_val], entries[n_val:]

    for split, rows in (("train", train), ("val", val)):
        path = args.out / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mins = sum(r["duration"] for r in rows) / 60
        print(f"\n{path}  {len(rows)} clips  {mins:.1f} min")

    print(f"\nTotal: {total_sec / 60:.1f} min across {len(entries)} clips")
    if total_sec < 5 * 60:
        print("WARNING: under 5 min. Docs list 5-10 min as the floor for speaker adaptation.")

    if clipped:
        pct = len(clipped) / len(entries) * 100
        print(f"\nWARNING: {len(clipped)} clips ({pct:.0f}%) were clipped in the source recording.")
        print("Normalization hides this but the distortion is baked in. Worst offenders:")
        for name, idx, frac in sorted(clipped, key=lambda c: -c[2])[:5]:
            print(f"  {name} clip {idx:04d}: {frac:.1f}% of samples at full scale")
        if pct > 10:
            print("That's a lot — consider re-recording with input gain 6-10 dB lower.")
    print("\nNext: python scripts/validate_dataset.py --manifest", args.out / "train.jsonl")


if __name__ == "__main__":
    main()
