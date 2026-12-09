#!/usr/bin/env python3
"""Teleprompter-style recorder for building the dataset.

    python scripts/record.py --check              # mic check first, do this once
    python scripts/record.py                      # record takes
    python scripts/record.py --list-devices

Shows a batch of prompts, records one continuous WAV while you read them, reports levels,
and lets you redo. Resumes where you left off, so you can record across several sittings.

Long continuous takes are deliberate — prepare_dataset.py segments them automatically with
word-level timestamps, and does a better job with more context than one-file-per-line.
"""

import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
BAR = "=" * 72


def ffmpeg_bin():
    for name in ("ffmpeg", "/opt/homebrew/opt/ffmpeg@4/bin/ffmpeg"):
        p = shutil.which(name) or (name if Path(name).exists() else None)
        if p:
            return p
    sys.exit("ffmpeg not found. brew install ffmpeg")


def list_devices():
    out = subprocess.run(
        [ffmpeg_bin(), "-f", "avfoundation", "-list_devices", "true", "-i", ""],
        capture_output=True, text=True,
    ).stderr
    print(out[out.find("AVFoundation audio devices"):] if "AVFoundation audio" in out else out)


def analyse(path: Path):
    audio, sr = sf.read(str(path), always_2d=True)
    audio = audio.mean(axis=1)
    if audio.size == 0:
        return None
    peak = float(np.abs(audio).max())
    rms = float(np.sqrt((audio ** 2).mean()))
    dur = len(audio) / sr
    # noise floor: quietest 10% of 50ms frames
    f = int(0.05 * sr)
    frames = np.array([np.sqrt((audio[i * f:(i + 1) * f] ** 2).mean() + 1e-12)
                       for i in range(max(1, len(audio) // f))])
    floor = float(np.percentile(frames, 10))
    pinned = int(np.count_nonzero(np.abs(audio) >= 0.999))
    return dict(dur=dur, peak=peak, rms=rms, floor=floor, pinned=pinned,
                peak_db=20 * np.log10(peak + 1e-12), floor_db=20 * np.log10(floor + 1e-12))


def assess(a):
    """Level verdict for an analysed take. Returns (ok, [(severity, message), ...])
    where severity is 'error' or 'warn'. Shared by the CLI and the studio GUI."""
    ok = True
    msgs = []
    snr = a["peak_db"] - a["floor_db"]
    if a["pinned"] > 0:
        msgs.append(("error", f"CLIPPED — {a['pinned']} samples at full scale. Lower input gain and redo."))
        ok = False
    elif a["peak_db"] > -3:
        msgs.append(("warn", "very hot — peaks above -3 dBFS. Back off the gain a little."))
    elif a["peak_db"] < -24:
        msgs.append(("error", "quiet — move closer or raise gain. Risks a poor noise floor."))
        ok = False
    if snr < 30:
        msgs.append(("error", f"only {snr:.0f} dB above the noise floor. Quieter room, or closer mic."))
        ok = False
    return ok, msgs


def report(a, verbose=True):
    """Print level feedback. Returns True if the take looks usable."""
    snr = a["peak_db"] - a["floor_db"]
    if verbose:
        print(f"  duration    {a['dur'] / 60:.1f} min")
        print(f"  peak        {a['peak_db']:+.1f} dBFS   (target -6, never 0)")
        print(f"  noise floor {a['floor_db']:+.1f} dBFS")
        print(f"  dynamic rng {snr:.1f} dB")
    ok, msgs = assess(a)
    for sev, m in msgs:
        print(f"  {'✗' if sev == 'error' and 'CLIPPED' in m else '!'} {m}")
    if ok and verbose:
        print("  ✓ levels look good")
    return ok


def mic_check(device, seconds=12):
    print(BAR)
    print("MIC CHECK")
    print(BAR)
    print("\nRead this at your normal speaking volume, at the distance you'll record at:\n")
    print("  \"The birch canoe slid on the smooth planks. Four hours of steady")
    print("   work faced us. It's easy to tell the depth of a well.\"\n")
    input(f"Press Enter, then read for ~{seconds}s... ")
    tmp = Path("data/_miccheck.wav")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    print("\n  ● RECORDING...", flush=True)
    subprocess.run(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
         "-i", f":{device}", "-ar", str(SR), "-ac", "1", "-t", str(seconds), "-y", str(tmp)],
        check=True,
    )
    print("  ○ done\n")
    a = analyse(tmp)
    if a is None:
        sys.exit("Nothing recorded.")
    good = report(a)
    print()
    if good:
        print("Ready. Run:  python scripts/record.py")
    else:
        print("Fix the above and run --check again. This is worth getting right;")
        print("every clip inherits whatever you set here.")
    return good


def load_prompts(path: Path):
    if not path.exists():
        sys.exit(f"{path} not found. Run scripts/make_recording_script.py first.")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*(\d+)\.\s+(.*\S)\s*$", line)
        if m:
            out.append(m.group(2))
    if not out:
        sys.exit(f"No numbered prompts found in {path}")
    return out


def record_take(device, dest: Path, prompts, idx, total):
    print("\n" + BAR)
    print(f"TAKE {idx + 1} of {total}   ->  {dest.name}")
    print(BAR + "\n")
    for i, p in enumerate(prompts, 1):
        print(f"{i:3}. {p}")
    print("\n" + BAR)
    print("Enter = start recording.  Then read all of the above.")
    print("Fumble a line? Pause 2s and read the whole line again.")
    print("Enter again = stop.   's' = skip this take,  'q' = quit")
    choice = input("> ").strip().lower()
    if choice == "q":
        return "quit"
    if choice == "s":
        return "skip"

    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [ffmpeg_bin(), "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
         "-i", f":{device}", "-ar", str(SR), "-ac", "1", "-y", str(dest)],
        stdin=subprocess.PIPE,
    )
    t0 = time.time()
    print("\n  ● RECORDING — press Enter when you've finished the last line.")
    try:
        input()
    except KeyboardInterrupt:
        pass
    try:
        proc.communicate(b"q", timeout=10)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(timeout=5)
    print(f"  ○ stopped after {time.time() - t0:.0f}s\n")

    a = analyse(dest)
    if a is None or a["dur"] < 5:
        print("  ✗ nothing usable recorded.")
        return "redo"
    report(a)
    r = input("\nEnter = keep,  'r' = redo this take: ").strip().lower()
    return "redo" if r == "r" else "keep"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", type=Path, default=Path("data/script.md"))
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--device", default="2", help="avfoundation audio index (see --list-devices)")
    ap.add_argument("--per-take", type=int, default=25)
    ap.add_argument("--check", action="store_true", help="mic check only")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    if args.list_devices:
        return list_devices()
    if args.check:
        return mic_check(args.device)

    prompts = load_prompts(args.script)
    takes = [prompts[i:i + args.per_take] for i in range(0, len(prompts), args.per_take)]

    done = 0.0
    for i, batch in enumerate(takes):
        dest = args.out / f"take_{i:02d}.wav"
        if dest.exists():
            a = analyse(dest)
            if a and a["dur"] > 5:
                done += a["dur"]
                print(f"take_{i:02d}.wav  already recorded ({a['dur']/60:.1f} min) — skipping")
                continue
        while True:
            result = record_take(args.device, dest, batch, i, len(takes))
            if result == "redo":
                continue
            break
        if result == "quit":
            break
        if result == "keep":
            a = analyse(dest)
            done += a["dur"] if a else 0
            print(f"\n  total so far: {done / 60:.1f} min")

    print("\n" + BAR)
    print(f"Recorded {done / 60:.1f} min in {args.out}")
    if done < 30 * 60:
        print(f"Target is 30-60 min. Run again to continue where you left off.")
    else:
        print("That's enough. Next:")
        print("  python scripts/prepare_dataset.py --raw data/raw --out data")
        print("  python scripts/validate_dataset.py --manifest data/train.jsonl")


if __name__ == "__main__":
    main()
