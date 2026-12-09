#!/usr/bin/env python3
"""Quality-check a manifest before spending a training run on it.

    python scripts/validate_dataset.py --manifest data/train.jsonl

Every check here maps to a documented VoxCPM failure mode. Fix the errors; the warnings
are judgement calls.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

MIN_DUR, MAX_DUR = 3.0, 30.0
MAX_TRAIL_SILENCE = 0.5      # >0.5s trailing silence -> runaway generation
SILENCE_DB = -40.0
MIN_CPS, MAX_CPS = 5.0, 25.0  # chars/sec; outside this, text and audio likely disagree
CLIP_CEILING = 0.999


def trailing_silence(audio, sr):
    thresh = 10 ** (SILENCE_DB / 20) * np.abs(audio).max()
    loud = np.flatnonzero(np.abs(audio) > thresh)
    if loud.size == 0:
        return len(audio) / sr
    return (len(audio) - loud[-1]) / sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--fail-fast", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        sys.exit(f"{args.manifest} is empty")

    errors, warnings = [], []
    durations, rates = [], Counter()
    seen_text = Counter()

    for i, row in enumerate(rows):
        tag = f"line {i + 1}"

        if "audio" not in row or "text" not in row:
            errors.append(f"{tag}: missing required 'audio' or 'text' field")
            continue

        path = Path(row["audio"])
        if not path.is_absolute():  # relative to the manifest, as the trainer resolves it
            path = args.manifest.parent / path
        text = row["text"].strip()

        if not path.exists():
            errors.append(f"{tag}: audio not found: {path}")
            continue
        if not text:
            errors.append(f"{tag}: empty transcript")
            continue

        seen_text[text.lower()] += 1

        try:
            audio, sr = sf.read(str(path), always_2d=True)
        except Exception as e:
            errors.append(f"{tag}: unreadable audio ({e})")
            continue

        if audio.shape[1] > 1:
            warnings.append(f"{tag}: {audio.shape[1]} channels, expected mono")
        audio = audio.mean(axis=1)

        dur = len(audio) / sr
        durations.append(dur)
        rates[sr] += 1

        if dur < 1.0:
            errors.append(f"{tag}: {dur:.2f}s — under 1s is unstable in training")
        elif not (MIN_DUR <= dur <= MAX_DUR):
            warnings.append(f"{tag}: {dur:.2f}s outside the {MIN_DUR}-{MAX_DUR}s sweet spot")

        peak = np.abs(audio).max()
        if peak >= CLIP_CEILING:
            warnings.append(f"{tag}: peaks at {peak:.3f} — likely clipped, re-record hot takes")
        if peak < 0.05:
            warnings.append(f"{tag}: peak {peak:.3f} — very quiet")

        trail = trailing_silence(audio, sr)
        if trail > MAX_TRAIL_SILENCE:
            errors.append(f"{tag}: {trail:.2f}s trailing silence — causes runaway generation")

        cps = len(text) / dur
        if not (MIN_CPS <= cps <= MAX_CPS):
            warnings.append(
                f"{tag}: {cps:.1f} chars/sec — transcript and audio may not match: {text[:60]!r}"
            )

    for text, n in seen_text.items():
        if n > 1:
            warnings.append(f"duplicate transcript x{n}: {text[:60]!r}")

    print(f"\n{'=' * 60}")
    print(f"{args.manifest}: {len(rows)} entries")
    if durations:
        total = sum(durations)
        print(f"  {total / 60:.1f} min total, {np.mean(durations):.1f}s mean, "
              f"{min(durations):.1f}-{max(durations):.1f}s range")
        print(f"  sample rates: {dict(rates)}")

        if total < 5 * 60:
            warnings.append(f"only {total / 60:.1f} min — docs list 5-10 min as the floor")
        if len(rows) < 5:
            errors.append(f"only {len(rows)} clips — docs suggest 5-50 for speaker cloning")

    print(f"\n  {len(errors)} errors, {len(warnings)} warnings")

    if warnings:
        print("\nWARNINGS")
        for w in warnings[:30]:
            print(f"  ! {w}")
        if len(warnings) > 30:
            print(f"  ... and {len(warnings) - 30} more")

    if errors:
        print("\nERRORS")
        for e in errors[:30]:
            print(f"  x {e}")
        if len(errors) > 30:
            print(f"  ... and {len(errors) - 30} more")
        print("\nFix these before training.")
        sys.exit(1)

    print("\nOK — manifest is usable.")


if __name__ == "__main__":
    main()
