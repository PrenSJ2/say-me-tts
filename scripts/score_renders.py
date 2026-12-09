#!/usr/bin/env python3
"""Score a folder of checkpoint renders so you know where to listen first.

    python scripts/score_renders.py eval/long            # after eval_checkpoints.py --out eval/long

Per column (base model / each checkpoint):
  pitch   median F0 of the generated speech, against the median of your training clips.
          A LoRA that hasn't taken yet still talks in the base model's voice, often an
          octave away from yours.
  voiced  % of frames with detectable pitch. Near zero means noise, not speech.
  wer     word error rate of Whisper's transcript against the intended text. This is the
          overfitting alarm: an overtrained LoRA stops following the text.

This narrows the field; it does not replace listening. Pitch says nothing about timbre or
accent, and the checkpoint that wins on numbers is not always the one that sounds like you.
Rewrites compare.html with a scores row and writes scores.json.
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_checkpoints import write_html  # noqa: E402


def pitch_stats(path):
    y, _ = librosa.load(str(path), sr=16000)
    f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=16000)
    v = f0[voiced & ~np.isnan(f0)]
    return (float(np.median(v)) if v.size else float("nan")), float(voiced.mean() * 100)


def words(s):
    return re.sub(r"[^a-z0-9' ]+", " ", s.lower().replace("’", "'")).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r)) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="folder written by eval_checkpoints.py")
    ap.add_argument("--whisper", default="small.en", help="faster-whisper model for the WER check")
    args = ap.parse_args()

    meta = json.loads((args.out / "sentences.json").read_text(encoding="utf-8"))
    sentences, columns = meta["sentences"], meta["columns"]

    rows = [json.loads(l) for l in Path("data/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sample = random.Random(0).sample(rows, min(30, len(rows)))
    target = float(np.nanmedian([pitch_stats(Path("data") / r["audio"])[0] for r in sample]))

    from faster_whisper import WhisperModel
    asr = WhisperModel(args.whisper, device="cpu", compute_type="int8")

    scores = {"_target_pitch": target}
    print(f"your pitch ≈ {target:.0f} Hz\n")
    print(f"{'column':16s} {'pitch':>7s} {'voiced':>7s} {'word err':>9s}")
    for col in columns:
        pitches, voiced, errs = [], [], []
        for i, text in enumerate(sentences):
            wav = args.out / col / f"{i}.wav"
            if not wav.exists():
                continue
            p, v = pitch_stats(wav)
            pitches.append(p); voiced.append(v)
            segs, _ = asr.transcribe(str(wav), language="en", beam_size=5)
            errs.append(wer(text, " ".join(s.text for s in segs)))
        if not errs:
            continue
        scores[col] = {"pitch": float(np.nanmedian(pitches)), "voiced": float(np.mean(voiced)),
                       "wer": float(np.mean(errs))}
        m = scores[col]
        print(f"{col:16s} {m['pitch']:6.0f}  {m['voiced']:6.0f}% {m['wer']:8.0f}%")

    (args.out / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    title = "Checkpoint comparison" + (" — with reference clip" if meta.get("reference") else "")
    write_html(args.out, [Path(c) for c in columns], sentences, metrics=scores, title=title)
    print(f"\nOpen {args.out / 'compare.html'}")


if __name__ == "__main__":
    main()
