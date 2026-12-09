#!/usr/bin/env python3
"""Generate a phonetically varied script to read aloud.

    python scripts/make_recording_script.py --minutes 35 --out data/script.md

Mixes four prompt types, because a model trained only on clean declarative prose will
sound flat on anything else:

  phonetic     Harvard sentences (public domain) — broad phoneme coverage
  numeric      dates, numbers, acronyms, units — where TTS usually falls apart
  natural      conversational register, contractions, hesitation
  expressive   questions, emphasis, emotional range
"""

import argparse
import random
from pathlib import Path

# IEEE "Harvard sentences" — public domain, phonetically balanced.
PHONETIC = [
    "The birch canoe slid on the smooth planks.",
    "Glue the sheet to the dark blue background.",
    "It's easy to tell the depth of a well.",
    "These days a chicken leg is a rare dish.",
    "Rice is often served in round bowls.",
    "The juice of lemons makes fine punch.",
    "The box was thrown beside the parked truck.",
    "The hogs were fed chopped corn and garbage.",
    "Four hours of steady work faced us.",
    "A large size in stockings is hard to sell.",
    "The boy was there when the sun rose.",
    "A rod is used to catch pink salmon.",
    "The source of the huge river is the clear spring.",
    "Kick the ball straight and follow through.",
    "Help the woman get back to her feet.",
    "A pot of tea helps to pass the evening.",
    "Smoky fires lack flame and heat.",
    "The soft cushion broke the man's fall.",
    "The salt breeze came across from the sea.",
    "The girl at the booth sold fifty bonds.",
    "The small pup gnawed a hole in the sock.",
    "The fish twisted and turned on the bent hook.",
    "Press the pants and sew a button on the vest.",
    "The swan dive was far short of perfect.",
    "The beauty of the view stunned the young boy.",
    "Two blue fish swam in the tank.",
    "Her purse was full of useless trash.",
    "The colt reared and threw the tall rider.",
    "It snowed, rained, and hailed the same morning.",
    "Read verse out loud for pleasure.",
    "Hoist the load to your left shoulder.",
    "Take the winding path to reach the lake.",
    "Note closely the size of the gas tank.",
    "Wipe the grease off his dirty face.",
    "Mend the coat before you go out.",
    "The wrist was badly strained and hung limp.",
    "The stray cat gave birth to kittens.",
    "The young girl gave no clear response.",
    "The meal was cooked before the bell rang.",
    "What joy there is in living.",
]

NUMERIC = [
    "The meeting moved to three fifteen on Thursday, March the twenty-second.",
    "Revenue grew from two point four million to eleven point eight million.",
    "Call me back on 0207 946 0958, extension four hundred and twelve.",
    "The API returned a 503 after roughly 1,200 milliseconds.",
    "It's about 45 kilometres, so maybe 40 minutes if the M4 is clear.",
    "Version 2.1.7 shipped on the 9th of June, 2026.",
    "We need 60 percent coverage minimum, ideally closer to 85.",
    "My flight is BA249, departing at 06:50 from Terminal 5.",
    "The invoice total came to £1,847.30 including VAT.",
    "Between 1994 and 2003 the population tripled.",
    "Press one for sales, two for support, or hold for an operator.",
    "The file is 1.4 gigabytes, so it'll take a few minutes over Wi-Fi.",
    "Temperatures hit 38 degrees Celsius, about 100 Fahrenheit.",
    "He finished third with a time of 2:14:07.",
    "Send it to sam at example dot com, all lowercase.",
]

NATURAL = [
    "Yeah, no, I think that's basically right — I'd just double-check the second part.",
    "Sorry, I didn't catch that. Could you say it again?",
    "Okay so, here's the thing. It works, but it's slower than I'd like.",
    "I mean, we could do it that way, but it feels a bit over-engineered.",
    "Give me two minutes and I'll have an answer for you.",
    "Honestly, I'd forgotten all about it until you mentioned it.",
    "That's a good question, and I don't think I know the answer.",
    "Let's park that for now and come back to it on Friday.",
    "It's not that it's broken, it's that nobody's looked at it in years.",
    "Right, so — where were we?",
    "Hang on, let me pull it up on my screen.",
    "To be fair, that was always going to happen eventually.",
    "I'll take a look this afternoon and let you know what I find.",
    "Cheers, that's really helpful. Appreciate it.",
    "Do you want the short version or the long version?",
    "Um, I think so? Let me just confirm before I commit to that.",
    "Well, that's one way to put it.",
    "Anyway, the point is it's fixed now.",
]

EXPRESSIVE = [
    "Wait — you're telling me it's been running like that the whole time?",
    "That is genuinely one of the best things I've seen all year.",
    "No. Absolutely not. We are not doing that again.",
    "Oh, that's clever. I hadn't thought of doing it that way.",
    "Why would anyone design it like this?",
    "Are you serious right now?",
    "I'm so glad that worked out. Really, congratulations.",
    "It's fine. It's completely fine. Everything is fine.",
    "Please, just... take your time. There's no rush at all.",
    "And that, right there, is exactly the problem.",
    "Could you possibly have picked a worse moment?",
    "Honestly? I'm impressed. I didn't think you'd pull it off.",
    "Stop. Go back. What was that last thing you said?",
    "This is the part where it gets interesting.",
]

SECTIONS = [
    ("Phonetic coverage", PHONETIC, 0.35),
    ("Numbers, dates & acronyms", NUMERIC, 0.20),
    ("Natural conversation", NATURAL, 0.25),
    ("Expressive range", EXPRESSIVE, 0.20),
]

SECONDS_PER_PROMPT = 5.5  # measured average for a read sentence plus breath

HEADER = """# Recording script

Target: **{minutes} minutes** of speech across **{n} prompts**.

## Before you start

- One consistent mic, one consistent distance (a fist's width), one consistent room. The
  model learns your recording chain as much as your voice — changing mics mid-dataset
  teaches it an average of two different voices.
- Quiet room. No fan, no traffic, no laptop on the desk you're recording on.
- Record **48 kHz, mono, 24-bit WAV** if your setup allows. Never record to MP3.
- Aim for peaks around -6 dBFS. If the meter touches red, you've lost that take.
- Read at your **normal speaking pace**, not a newsreader voice. You're building a voice
  that sounds like you, so use the one you actually have.

## How to record

Record in long continuous takes — read 20-30 prompts into a single WAV file, then start a
new one. Don't record one file per prompt; `prepare_dataset.py` cuts them up automatically
using speech recognition, and long files give it better context.

If you fumble a line, pause for two seconds, then just read the whole line again. The
segmenter will keep the clean take and the bad one becomes its own discardable clip.

Take a break every 10-15 minutes. Vocal fatigue is audible and it will end up in the model.

Drop the finished WAVs in `data/raw/` and run:

```
python scripts/prepare_dataset.py --raw data/raw --out data
python scripts/validate_dataset.py --manifest data/train.jsonl
```

---
"""


def load_prompt_file(path: Path):
    """Sections from a prompts file: '## Title' starts a section, '#' lines are comments."""
    sections, cur = [], None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or (line.startswith("#") and not line.startswith("## ")):
            continue
        if line.startswith("## "):
            cur = (line[3:].strip(), [])
            sections.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return sections


def write_unique(args):
    """Every prompt exactly once, shuffled within its section. No cycling: the built-in
    pools hold only 87 sentences, and cycling them to fill 35 minutes meant reading each
    one ~4 times, which gives the model far less variety than the minutes suggest."""
    rng = random.Random(args.seed)
    sections = load_prompt_file(args.prompts)
    n_total = sum(len(lines) for _, lines in sections)
    minutes = round(n_total * SECONDS_PER_PROMPT / 60)
    parts = [HEADER.format(minutes=minutes, n=n_total)]
    idx = 1
    for title, lines in sections:
        block = lines[:]
        rng.shuffle(block)
        parts.append(f"\n## {title}\n\n*{len(block)} prompts*\n")
        for line in block:
            parts.append(f"{idx}. {line}")
            idx += 1
        parts.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {args.out}: {n_total} unique prompts, roughly {minutes} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=35.0)
    ap.add_argument("--out", type=Path, default=Path("data/script.md"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompts", type=Path,
                    help="use this prompts file (e.g. scripts/prompts/set2.txt), each line once")
    args = ap.parse_args()
    if args.prompts:
        return write_unique(args)

    rng = random.Random(args.seed)
    n_total = int(args.minutes * 60 / SECONDS_PER_PROMPT)

    parts = [HEADER.format(minutes=args.minutes, n=n_total)]
    idx = 1

    for title, pool, share in SECTIONS:
        want = max(1, round(n_total * share))
        # Cycle the pool if we need more prompts than it holds, reshuffling each pass
        # so repeats aren't adjacent. NOTE: the pools total only 87 sentences, so a long
        # script repeats heavily. Prefer --prompts with a file of unique lines.
        picks = []
        while len(picks) < want:
            block = pool[:]
            rng.shuffle(block)
            picks.extend(block)
        picks = picks[:want]

        est = want * SECONDS_PER_PROMPT / 60
        parts.append(f"\n## {title}\n\n*{want} prompts, roughly {est:.0f} min*\n")
        for line in picks:
            parts.append(f"{idx}. {line}")
            idx += 1
        parts.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(parts), encoding="utf-8")

    print(f"Wrote {args.out}")
    print(f"{n_total} prompts, estimated {args.minutes:.0f} min of speech")


if __name__ == "__main__":
    main()
