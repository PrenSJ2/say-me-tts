# Recording your dataset

This is the step that determines your ceiling. Training hyperparameters can move the result
a little; recording quality moves it a lot. An afternoon spent here is worth more than any
amount of config tuning later.

Generate something to read:

```bash
python scripts/make_recording_script.py --minutes 35 --out data/script.md
```

That produces ~380 prompts across four categories — phonetic coverage, numbers and dates,
natural conversation, and expressive range. The last two matter more than people expect: a
model trained only on evenly-read declarative prose sounds like a model trained only on
evenly-read declarative prose.

## Setup

**Microphone.** Whatever you have is probably fine — a decent USB condenser, a headset, even
a phone in a quiet room beats a good mic in a bad one. What matters is that it's **the same
mic at the same distance for every single clip**. The model learns your recording chain as
part of your voice. Switch mics halfway and you've trained it on two different people.

**Room.** Soft furnishings, away from walls and corners. A closet full of clothes is a
genuinely excellent vocal booth. Kill anything that hums: fans, aircon, fridges, the laptop
you're recording onto if it spins up.

**Format.** 48 kHz, mono, 24-bit WAV. Never record straight to MP3 — lossy artifacts
survive into the trained voice.

**Levels.** Peaks around -6 dBFS. If you're touching red, the take is gone and no amount of
processing brings it back. `validate_dataset.py` flags clipped clips, but prevention is
free.

## Performing

Read at your **normal speaking pace**. The goal is a voice that sounds like you in a
conversation, not like you doing an audiobook. Resist the newsreader drift — everyone does
it and it's audible in the output.

Record in **long continuous takes**: 20-30 prompts into one WAV, then start a fresh file.
Don't make one file per line. `prepare_dataset.py` segments automatically using speech
recognition with word-level timestamps, and it does a better job with more context.

Fumbled a line? Pause two seconds, then read the whole line again from the start. The
segmenter cuts at sentence boundaries, so the bad take becomes its own clip that you can
delete, and the good one survives intact.

**Break every 10-15 minutes.** Vocal fatigue is real, it's audible, and it ends up baked
into the model. Better to record 35 minutes across three sittings than to grind through it
in one and teach the model what your tired voice sounds like.

## How much

| Amount | What you get |
|---|---|
| 5-10 min | The documented floor. Works, but thinner on unusual phrasing |
| **30-60 min** | **The target.** Strong, consistent adapter |
| 2 hr+ | Diminishing returns for a LoRA; consider full SFT instead |

More consistent audio beats more audio. 30 clean minutes from one session with one mic
outperforms two hours assembled from mixed sources.

## Then

```bash
python scripts/prepare_dataset.py --raw data/raw --out data
python scripts/validate_dataset.py --manifest data/train.jsonl
```

Fix every **error** before training. The warnings are judgement calls, but pay attention to
two in particular:

- **Trailing silence** — over 0.5 s in a training clip causes the model to run away past the
  end of sentences at inference time. The prep script trims this, so errors here usually
  mean a clip is mostly silence and should be dropped.
- **chars/sec out of range** — the transcript and the audio disagree, usually because
  Whisper mis-heard something. Bad transcripts degrade both cloning quality and text
  adherence, so it's worth opening those clips and checking.

Listen to a random handful of the cut clips before you train. Five minutes of spot-checking
catches problems that cost you a whole training run.
