#!/usr/bin/env python3
"""Render one checkpoint under several generation settings, side by side, to chase a
sound quality problem by ear (e.g. "sharp" or "choppy").

    python scripts/render_variants.py --ckpt checkpoints/lora-mac-v2/step_0000240

Each variant is (name, cfg, timesteps, lora_strength). lora_strength scales the
fine-tune's effect: 1.0 is as trained, lower blends back toward the smoother base
voice. An "eq" column is the as-trained render through SOFT_FILTER, a tone-match EQ, to tell a
tonal problem (fixable after the fact) from a timing one (not).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from eval_checkpoints import TEST_SENTENCES, write_html  # noqa: E402

VARIANTS = [
    ("as_trained", 2.0, 25, 1.0),
    ("cfg1.5", 1.5, 25, 1.0),
    ("cfg1.5_steps50", 1.5, 50, 1.0),
    ("steps50", 2.0, 50, 1.0),
]
# Tone-match EQ: undoes the bumps the fine-tuned voice has relative to the real recordings
# (measured: +3 dB at 0.9-1.8 kHz, +1.5 dB at 5-7 kHz, +4.6 dB at 10-14 kHz). Cuts are ~2/3
# of the measured difference so it can't overshoot. Shared with speak.py.
SOFT_FILTER = ("equalizer=f=1250:t=q:w=1.0:g=-2.5,"
               "equalizer=f=6000:t=q:w=1.5:g=-1,"
               "equalizer=f=12000:t=q:w=1.2:g=-3.5")
# VoxCPM2 takes a bracketed style instruction before the text. Unprompted, the fine-tuned
# voice speaks ~30% faster than the recordings (3.4 vs 2.6 words/s); this brings it to ~2.8.
PACE_PREFIX = "(A relaxed, unhurried pace, speaking calmly and naturally)"


def set_lora_strength(model, strength):
    from voxcpm.modules.layers.lora import LoRALinear
    for m in model.tts_model.modules():
        if isinstance(m, LoRALinear):
            m.scaling.fill_(m._base_scaling * strength)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval/variants"))
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--no-pace", action="store_true", help="don't prepend the relaxed-pace instruction")
    args = ap.parse_args()

    from voxcpm.core import VoxCPM
    from voxcpm.model.voxcpm import LoRAConfig
    import soundfile as sf

    info = json.loads((args.ckpt / "lora_config.json").read_text(encoding="utf-8"))
    model = VoxCPM.from_pretrained(
        hf_model_id=info["base_model"], load_denoiser=False, optimize=False,
        lora_config=LoRAConfig(**info.get("lora_config", {})), lora_weights_path=str(args.ckpt),
    )
    sr = model.tts_model.sample_rate

    for name, cfg, steps, strength in VARIANTS:
        dest = args.out / name
        dest.mkdir(parents=True, exist_ok=True)
        set_lora_strength(model, strength)
        print(name, flush=True)
        for i, text in enumerate(TEST_SENTENCES):
            wav = dest / f"{i}.wav"
            if wav.exists():
                continue
            audio = model.generate(text=("" if args.no_pace else PACE_PREFIX) + text, cfg_value=cfg, inference_timesteps=steps,
                                   denoise=False, seed=args.seed)
            sf.write(str(wav), audio, sr)
            print(f"  [{i}] {len(audio) / sr:.1f}s", flush=True)

    soft = args.out / "as_trained_eq"
    soft.mkdir(exist_ok=True)
    for i in range(len(TEST_SENTENCES)):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(args.out / "as_trained" / f"{i}.wav"),
                        "-af", SOFT_FILTER, str(soft / f"{i}.wav")], check=True)

    cols = [Path(v[0]) for v in VARIANTS] + [Path("as_trained_eq")]
    write_html(args.out, cols, TEST_SENTENCES, title=f"{args.ckpt.name}: generation settings")
    print(f"\nOpen {args.out / 'compare.html'}")


if __name__ == "__main__":
    main()
