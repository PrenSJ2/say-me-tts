#!/usr/bin/env python3
"""Remove the buffer-boundary clicks that ffmpeg's avfoundation capture put into the takes.

    python scripts/repair_splices.py            # report only
    python scripts/repair_splices.py --apply    # fix data/raw in place, originals -> data/_raw_original/

The glitch: about 1.7 times a second, the waveform jumps abruptly at a 512-sample buffer
boundary (a buffer was dropped or mis-joined). Within one file they all sit on the same
512-sample phase, which is how we tell them apart from natural transients like plosives.
Each is a click; trained on, they make the voice sound sharp and choppy.

The fix at each glitch: work out how far the signal jumped beyond its own slope, and fade
that offset out over 2 ms, so the join is continuous. Dropped audio can't be recovered,
but each gap is ~10 ms and the click is what the ear (and the model) picks up.

Timing is unchanged, so cached Whisper transcripts stay valid; their cache keys are
updated to the repaired files.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

BLOCK = 512
FADE = 96  # samples (2 ms at 48 kHz)


def local_rms(d, sr):
    win = int(0.01 * sr)
    return np.sqrt(np.convolve(d ** 2, np.ones(win) / win, "same")) + 1e-9


def strong_steps(a, sr):
    """Big isolated jumps: sharp relative to the surrounding 10 ms, smooth on either side."""
    d = np.abs(np.diff(a))
    loc = local_rms(d, sr)
    idx = np.flatnonzero(d > 10 * loc)
    return np.array([i for i in idx if 3 <= i < len(d) - 3
                     and max(d[i - 3:i].max(), d[i + 1:i + 4].max()) < 0.25 * d[i]], dtype=int)


def repair(a, sr):
    steps = strong_steps(a, sr)
    if len(steps) < 5:
        return a, None, 0
    counts = np.bincount(steps % BLOCK, minlength=BLOCK)
    phase = int(counts.argmax())
    if counts[phase] < 0.8 * len(steps):  # not buffer-aligned: leave the file alone
        return a, None, 0

    a = a.copy()
    d = np.abs(np.diff(a))
    loc = local_rms(d, sr)
    w = 0.5 * (1 + np.cos(np.linspace(0, np.pi, FADE)))  # 1 -> 0
    fixed = 0
    for i in range(max(phase, 2), len(a) - FADE - 2, BLOCK):
        # discontinuity between a[i] and a[i+1], measured against the slopes either side
        expected = ((a[i] - a[i - 1]) + (a[i + 2] - a[i + 1])) / 2
        delta = (a[i + 1] - a[i]) - expected
        if abs(delta) > 3 * loc[i]:
            a[i + 1:i + 1 + FADE] -= delta * w
            fixed += 1
    return a, phase, fixed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--backup", type=Path, default=Path("data/_raw_original"))
    ap.add_argument("--cache", type=Path, default=Path("data/whisper_cache"))
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    for f in sorted(args.raw.glob("*.wav")):
        info = sf.info(str(f))
        a, sr = sf.read(str(f), always_2d=True)
        a = a.mean(axis=1)
        before = len(strong_steps(a, sr))
        fixed_audio, phase, n = repair(a, sr)
        after = len(strong_steps(fixed_audio, sr)) if phase is not None else before
        dur = len(a) / sr
        print(f"{f.name:26s} clicks {before:4d} ({before / dur:.1f}/s)  -> {after:3d}   "
              + (f"phase {phase}, {n} joins smoothed" if phase is not None else "no buffer pattern, untouched"))
        if not args.apply or phase is None:
            continue

        args.backup.mkdir(parents=True, exist_ok=True)
        if not (args.backup / f.name).exists():
            shutil.copy2(f, args.backup / f.name)
        sf.write(str(f), fixed_audio, sr, subtype=info.subtype)

        cache = args.cache / f"{f.stem}.json"
        if cache.exists():
            c = json.loads(cache.read_text())
            st = f.stat()
            c["key"].update(size=st.st_size, mtime=int(st.st_mtime))
            cache.write_text(json.dumps(c))

    if not args.apply:
        print("\nReport only. Re-run with --apply to fix (originals are backed up first).")


if __name__ == "__main__":
    main()
