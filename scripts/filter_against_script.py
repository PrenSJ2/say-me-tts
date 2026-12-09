#!/usr/bin/env python3
"""Drop clips whose transcript doesn't match anything in the recording script.

    python scripts/filter_against_script.py                # report only
    python scripts/filter_against_script.py --apply        # rewrite the manifests

Whisper occasionally hallucinates on numeric-heavy lines, looping a phrase several times
or inventing words ("The API returned a 503, roughly, for the first time." x5 over 4 s of
audio). validate_dataset.py only catches the extreme cases via chars/sec. Since we know
exactly what was read, every sentence in a clip should closely match some script line.
Clips that fail are removed from train/val manifests (originals kept as *.jsonl.bak).
"""

import argparse
import json
import re
import shutil
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import load_prompts  # noqa: E402


# The script writes numbers one way ("2:14:07", "three fifteen", "38 degrees Celsius") and
# Whisper another ("2 hours, 14 minutes and 7 seconds", "3.15", "38°C"). Both are fine, so
# numbers, number words and units are dropped before comparing.
NUMERIC = set("""zero one two three four five six seven eight nine ten eleven twelve thirteen
fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy
eighty ninety hundred thousand million billion point first second third fourth fifth sixth
seventh eighth ninth tenth twentieth thirtieth st nd rd th hours hour minutes minute seconds
second degrees degree celsius fahrenheit c f percent per cent and o oh the""".split())


def norm(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    words = [w for w in s.split()
             if not re.search(r"\d", w) and w not in NUMERIC
             and not all(part in NUMERIC for part in w.split("-"))]
    return " ".join(words)


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if norm(p)]


def best_match(sent, script_norm):
    """Best similarity of `sent` against any script line, or a substring of one
    (clips can start/end mid-line where the segmenter cut on a pause)."""
    n = norm(sent)
    best = 0.0
    for line in script_norm:
        if n in line:
            return 1.0
        best = max(best, SequenceMatcher(None, n, line).ratio())
        if len(n) < len(line):
            # compare against the closest same-length window of the line
            m = SequenceMatcher(None, line, n).find_longest_match(0, len(line), 0, len(n))
            start = max(0, m.a - m.b)
            best = max(best, SequenceMatcher(None, n, line[start:start + len(n)]).ratio())
    return best


def check(row, script_norm, threshold):
    sents = sentences(row["text"])
    reasons = []
    normed = [norm(s) for s in sents]
    cps = len(row["text"]) / max(row["duration"], 0.1)
    if len(normed) != len(set(normed)) and cps > 20:
        reasons.append(f"sentence repeated at {cps:.0f} chars/sec — whisper loop")
    if cps > 25 or cps < 5:
        reasons.append(f"{cps:.0f} chars/sec — transcript and audio don't match")
    for s in sents:
        score = best_match(s, script_norm)
        if score < threshold:
            reasons.append(f"not in script ({score:.2f}): {s!r}")
    if len(norm(row["text"])) < 8:
        reasons.append("fragment")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", type=Path, nargs="+",
                    default=[f for f in (Path("data/script.md"), Path("data/script2.md")) if f.exists()],
                    help="every recording script the clips could have come from")
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--threshold", type=float, default=0.75)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    script_norm = [norm(p) for f in args.script for p in load_prompts(f)]
    total_drop = 0.0
    for split in ("train", "val"):
        path = args.data / f"{split}.jsonl"
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        keep, drop = [], []
        for r in rows:
            reasons = check(r, script_norm, args.threshold)
            (drop if reasons else keep).append((r, reasons))
        print(f"{path}: keeping {len(keep)}, dropping {len(drop)}")
        for r, reasons in drop:
            total_drop += r["duration"]
            print(f"  ✗ {Path(r['audio']).name} ({r['duration']:.1f}s)")
            for why in reasons:
                print(f"      {why}")
        if args.apply and drop:
            shutil.copy(path, path.with_suffix(".jsonl.bak"))
            with open(path, "w", encoding="utf-8") as f:
                for r, _ in keep:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{total_drop / 60:.1f} min would be dropped" if not args.apply
          else f"\nDropped {total_drop / 60:.1f} min. Backups: data/*.jsonl.bak")


if __name__ == "__main__":
    main()
