# Cloud fallback — rent a GPU for the training run

Use this when ROCm stalls, or when you want a known-good reference adapter to compare your
local run against. Total cost is roughly **$1–2**; the actual training is 66 steps.

Your dataset is already built at this point — only the training step moves to the cloud.
Inference stays on your 7800 XT afterwards, where 16 GB is comfortable.

## Pick a box

Any 24 GB NVIDIA card. On RunPod or Vast.ai that's an RTX 4090 (~$0.35–0.70/hr), an A5000,
or an L4. Choose a **PyTorch 2.x + CUDA 12.x** template so torch is preinstalled and correct.

Don't pay for an A100 or H100. This is a LoRA on a 2B model for 66 steps — you'd be renting
capacity you can't use.

## Setup on the pod

```bash
git clone https://github.com/OpenBMB/VoxCPM && pip install -e VoxCPM
huggingface-cli download openbmb/VoxCPM2 --local-dir models/VoxCPM2
```

## Get your data up there

The manifest stores **absolute paths**, so the clips must land at the same path the JSONL
expects, or you rewrite the paths. Simplest is to upload and then fix the manifest in place:

```bash
# from your machine
rsync -avz data/clips/ root@<pod>:/workspace/say-me-tts/data/clips/
rsync -avz data/train.jsonl data/val.jsonl conf/ root@<pod>:/workspace/say-me-tts/

# on the pod — repoint the manifests at the new location
cd /workspace/say-me-tts
sed -i 's|"audio": "[^"]*/clips/|"audio": "/workspace/say-me-tts/data/clips/|' train.jsonl val.jsonl
head -1 train.jsonl   # eyeball one line before training
```

## Train

```bash
python VoxCPM/scripts/train_voxcpm_finetune.py --config_path conf/lora-cloud.yaml
```

## Bring the adapter home

The adapter is small — a LoRA checkpoint is about 12 MB, so pull **all** of them, not just
the last. You want them locally to A/B.

```bash
rsync -avz root@<pod>:/workspace/say-me-tts/checkpoints/lora-cloud/ checkpoints/lora-cloud/
```

Then **destroy the pod.** Idle GPU time is the only way this gets expensive.

## Evaluate locally

```bash
python scripts/eval_checkpoints.py --ckpt-root checkpoints/lora-cloud --voxcpm VoxCPM
```

Inference runs fine on the 7800 XT, or on the Mac via MPS (`device="auto"`) if you'd rather
— slower, but it works, and `mlx-audio` has native Apple Silicon support for VoxCPM 1.0/1.5
if you end up on that tier.

## If the cloud run is good and the local run wasn't

That tells you the problem was your ROCm setup, not your dataset or the recipe — which is
genuinely useful information, and worth the $2 on its own. You can then either keep
training in the cloud (it's cheap and it works) or go back to debugging ROCm with a
reference output to compare against.

If **neither** run sounds good, the problem is upstream of training: re-read
[the recording guide](01-recording.md) and rerun `validate_dataset.py`. No amount of
hyperparameter tuning fixes inconsistent microphone distance.
