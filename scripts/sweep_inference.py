#!/usr/bin/env python3
"""Render a few checkpoints under different generation settings, for listening.

    python scripts/sweep_inference.py --ckpt-root checkpoints/lora-mac-long --steps 96,192

Generation settings matter as much as the checkpoint: `inference_timesteps` is how many
diffusion refinement passes each chunk of audio gets (more = cleaner, slower), and
`cfg_value` is classifier-free guidance strength (higher = sticks harder to the text and the
learned voice, too high gets strained). Writes eval/sweep/<step>_t<steps>_cfg<cfg>/ plus
sentences.json, so score_renders.py and the comparison page work on it unchanged.
"""

import argparse
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_checkpoints import TEST_SENTENCES, write_html  # noqa: E402

SETTINGS = [(10, 2.0), (25, 2.0), (25, 1.5), (25, 3.0)]  # (timesteps, cfg); first = current default


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", type=Path, required=True)
    ap.add_argument("--steps", default="96,192")
    ap.add_argument("--out", type=Path, default=Path("eval/sweep"))
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    from voxcpm.core import VoxCPM
    from voxcpm.model.voxcpm import LoRAConfig

    ckpts = [args.ckpt_root / f"step_{int(s):07d}" for s in args.steps.split(",")]
    info = json.loads((ckpts[0] / "lora_config.json").read_text(encoding="utf-8"))
    model = VoxCPM.from_pretrained(hf_model_id=info["base_model"], load_denoiser=False, optimize=False,
                                   lora_config=LoRAConfig(**info["lora_config"]),
                                   lora_weights_path=str(ckpts[0]))
    sr = model.tts_model.sample_rate

    columns = []
    for ckpt in ckpts:
        model.load_lora(str(ckpt))
        for steps, cfg in SETTINGS:
            name = f"{ckpt.name.replace('step_000', 's')}_t{steps}_cfg{cfg:g}"
            columns.append(name)
            dest = args.out / name
            dest.mkdir(parents=True, exist_ok=True)
            print(name, flush=True)
            for i, text in enumerate(TEST_SENTENCES):
                wav = dest / f"{i}.wav"
                if wav.exists():
                    continue
                audio = model.generate(text=text, cfg_value=cfg, inference_timesteps=steps,
                                       denoise=False, seed=args.seed)
                sf.write(str(wav), audio, sr)
                print(f"  [{i}] {len(audio) / sr:.1f}s", flush=True)

    (args.out / "sentences.json").write_text(json.dumps(
        {"sentences": TEST_SENTENCES, "columns": columns, "reference": None}, indent=1), encoding="utf-8")
    write_html(args.out, [Path(c) for c in columns], TEST_SENTENCES, title="Generation settings comparison")
    print(f"\nOpen {args.out / 'compare.html'}")


if __name__ == "__main__":
    main()
