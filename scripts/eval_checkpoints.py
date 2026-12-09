#!/usr/bin/env python3
"""Render the same sentences from every checkpoint so you can pick one by ear.

    python scripts/eval_checkpoints.py --ckpt-root checkpoints/lora-mac

Writes eval/<checkpoint>/<n>.wav plus eval/compare.html — a grid of every checkpoint
against every test sentence.

This exists because the VoxCPM docs are explicit that earlier checkpoints frequently beat
later ones, and that training loss does not track speaker similarity. Listening is the
only reliable selection method.
"""

import argparse
import html
import re
import json
import sys
from pathlib import Path

# Chosen to expose the things fine-tuned TTS gets wrong: prosody on long clauses,
# questions, numbers/acronyms, and words absent from any training set.
TEST_SENTENCES = [
    "Hey, just wanted to check in and see how that thing we talked about is going.",
    "The meeting is at four thirty on Tuesday the twenty-third.",
    "I'm not sure that's right — can you walk me through it again?",
    "We deployed the API update to production and the latency dropped by sixty percent.",
    "Honestly? That was the single best cup of coffee I have ever had in my life.",
    "Chrysanthemum, labyrinthine, and worcestershire are all difficult to pronounce.",
]


def natural_key(p: Path):
    """Sort step_0000500 before step_0002000, and put 'latest' last."""
    nums = re.findall(r"\d+", p.name)
    return (p.name == "latest", int(nums[-1]) if nums else 0, p.name)


def find_checkpoints(root: Path):
    """A LoRA checkpoint dir contains lora_weights.* and lora_config.json."""
    found = []
    for d in sorted(root.rglob("*"), key=natural_key):
        if not d.is_dir():
            continue
        has_weights = any((d / n).exists() for n in ("lora_weights.safetensors", "lora_weights.ckpt"))
        if has_weights and (d / "lora_config.json").exists():
            found.append(d)
    return found


def write_html(out: Path, ckpts, sentences, metrics=None, title="Checkpoint comparison"):
    """metrics: optional {column_name: {"pitch": .., "voiced": .., "wer": ..}} from score_renders.py"""
    rows = []
    for i, text in enumerate(sentences):
        cells = "".join(
            f'<td><audio controls preload="none" src="{html.escape(c.name)}/{i}.wav"></audio></td>'
            for c in ckpts
        )
        rows.append(f"<tr><td class=t>{html.escape(text)}</td>{cells}</tr>")

    heads = "".join(f"<th>{html.escape(c.name)}</th>" for c in ckpts)
    if metrics:
        def cell(c):
            m = metrics.get(c.name)
            if not m:
                return "<td></td>"
            return (f"<td class=m>pitch <b>{m['pitch']:.0f} Hz</b><br>voiced {m['voiced']:.0f}%"
                    f"<br>word errors <b>{m['wer']:.0f}%</b></td>")
        target = metrics.get("_target_pitch")
        label = f"Scores<br><small>your pitch ≈ {target:.0f} Hz</small>" if target else "Scores"
        rows.insert(0, f"<tr><td class=t>{label}</td>{''.join(cell(c) for c in ckpts)}</tr>")
    (out / "compare.html").write_text(
        f"""<!doctype html><meta charset=utf-8><title>checkpoint comparison</title>
<style>
body{{font:15px/1.5 system-ui;margin:2rem;background:#fafafa;color:#111}}
table{{border-collapse:collapse;width:100%}}
th,td{{padding:.6rem;border-bottom:1px solid #ddd;vertical-align:middle;text-align:left}}
th{{position:sticky;top:0;background:#fafafa;font-weight:600}}
td.t{{max-width:24rem;font-size:14px;color:#444}}
td.m{{font-size:13px;color:#333;background:#f0f0f0}}
audio{{width:15rem}}
</style>
<h1>{html.escape(title)}</h1>
<p>Pick by ear, not by loss. Listen for: does it sound like you, does it follow the text,
and does it run on past the end of the sentence?</p>
<table><tr><th>Sentence</th>{heads}</tr>{"".join(rows)}</table>
""",
        encoding="utf-8",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--voxcpm", type=Path, default=Path("VoxCPM"), help="path to cloned VoxCPM repo")
    ap.add_argument("--base-model", default="", help="override base model path in lora_config.json")
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--sentences", type=Path, help="optional file, one sentence per line")
    ap.add_argument("--seed", type=int, default=1234,
                    help="same seed for every render, so differences come from the checkpoint")
    ap.add_argument("--no-base", action="store_true", help="skip the no-LoRA reference column")
    ap.add_argument("--timesteps", type=int, default=10,
                    help="diffusion refinement passes per chunk; 25 measured cleaner than 10")
    ap.add_argument("--cfg", type=float, default=2.0, help="guidance strength")
    ap.add_argument("--only", default="", help="comma-separated step numbers to render, e.g. 64,96,128")
    ap.add_argument("--ref", default="",
                    help="reference clip of the target voice for cloning at inference: a wav path, "
                         "or 'auto' to pick one from data/train.jsonl")
    ap.add_argument("--ref-text", default="", help="transcript of --ref (filled in automatically for 'auto')")
    args = ap.parse_args()

    try:
        from voxcpm.core import VoxCPM
        from voxcpm.model.voxcpm import LoRAConfig
        import soundfile as sf
    except ImportError:
        sys.path.insert(0, str(args.voxcpm / "src"))
        from voxcpm.core import VoxCPM
        from voxcpm.model.voxcpm import LoRAConfig
        import soundfile as sf

    sentences = TEST_SENTENCES
    if args.sentences:
        sentences = [l.strip() for l in args.sentences.read_text(encoding="utf-8").splitlines() if l.strip()]

    ckpts = find_checkpoints(args.ckpt_root)
    if not ckpts:
        sys.exit(f"No LoRA checkpoints under {args.ckpt_root}")
    # 'latest' duplicates the final step_ dir; drop it to save renders
    if any(c.name.startswith("step_") for c in ckpts):
        ckpts = [c for c in ckpts if c.name != "latest"]
    if args.only:
        want = {int(x) for x in args.only.split(",") if x.strip()}
        ckpts = [c for c in ckpts if c.name.startswith("step_") and int(c.name[5:]) in want]
        if not ckpts:
            sys.exit(f"None of steps {sorted(want)} found under {args.ckpt_root}")

    ref_path, ref_text = None, None
    if args.ref == "auto":
        rows = [json.loads(l) for l in Path("data/train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        # a plain declarative 5-7 s clip: enough voice to clone, nothing unusual in it
        pick = sorted((r for r in rows if 5.0 <= r["duration"] <= 7.0 and "?" not in r["text"]),
                      key=lambda r: r["audio"])[3]
        ref_path, ref_text = str(Path("data") / pick["audio"]), pick["text"]
    elif args.ref:
        ref_path, ref_text = args.ref, (args.ref_text or None)
    if ref_path:
        print(f"Reference: {ref_path}  {ref_text!r}")

    # Load the 2B base model ONCE and hot-swap LoRA weights per checkpoint. (Shelling out
    # to upstream's test script per render reloaded the model every time, and it names its
    # output <stem>_with_lora.wav, which the comparison page never pointed at.)
    info = json.loads((ckpts[0] / "lora_config.json").read_text(encoding="utf-8"))
    base = args.base_model or info.get("base_model")
    print(f"Loading {base} ...", flush=True)
    model = VoxCPM.from_pretrained(
        hf_model_id=base, load_denoiser=False, optimize=False,
        lora_config=LoRAConfig(**info.get("lora_config", {})),
        lora_weights_path=str(ckpts[0]),
    )
    sr = model.tts_model.sample_rate

    columns = ([] if args.no_base else [("base", None)]) + [(c.name, c) for c in ckpts]
    print(f"{len(columns)} columns x {len(sentences)} sentences = {len(columns) * len(sentences)} renders\n")

    for name, ckpt in columns:
        dest = args.out / name
        dest.mkdir(parents=True, exist_ok=True)
        if ckpt is None:
            model.set_lora_enabled(False)
        else:
            model.set_lora_enabled(True)
            model.load_lora(str(ckpt))
        print(name, flush=True)
        for i, text in enumerate(sentences):
            wav = dest / f"{i}.wav"
            if wav.exists():
                continue
            try:
                audio = model.generate(text=text, prompt_wav_path=ref_path, prompt_text=ref_text,
                                       cfg_value=args.cfg, inference_timesteps=args.timesteps,
                                       denoise=False, seed=args.seed)
                sf.write(str(wav), audio, sr)
                print(f"  [{i}] ok  {len(audio) / sr:.1f}s", flush=True)
            except Exception as e:  # one bad render shouldn't sink the whole grid
                print(f"  [{i}] FAILED: {e}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sentences.json").write_text(json.dumps(
        {"sentences": sentences, "columns": [n for n, _ in columns], "reference": ref_path},
        indent=1), encoding="utf-8")
    title = "Checkpoint comparison" + (" — with reference clip" if ref_path else "")
    write_html(args.out, [Path(n) for n, _ in columns], sentences, title=title)
    print(f"\nOpen {args.out / 'compare.html'}")


if __name__ == "__main__":
    main()
