# say-me-tts

Type text, hear it in your own voice. Runs locally on a Mac; nothing is sent anywhere.

```sh
say-me "Hello, this is my voice."
```

This is the shared part: the engines, the `say-me` command, the recording studio and the
training pipeline. It ships **no voice**. You make yours (a minute of clean recordings is
enough for the default engine), and keep it in your own repo with this one as a submodule.

Two engines:
- **[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)** (default): clones from about a
  minute of your recordings. No training. About a second per sentence on an M2 Max.
- **[VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) + LoRA** (`--engine voxcpm`): fine-tuned
  on about 40 minutes of you reading aloud. About an hour of training on an M2 Max.

## Install

You need an Apple Silicon Mac and about 3 GB of free disk space.

```sh
git clone https://github.com/PrenSJ2/say-me-tts.git
cd say-me-tts
./install.sh
```

The installer:
- gets Python, ffmpeg and uv through Homebrew if you don't have them
- sets up the ZONOS3 runtime and its own Python environment
- downloads 1.1 GB of ZONOS3-Mini weights and a small Whisper model (for timestamps) once
- adds the `say-me` command

Re-running it is safe. For VoxCPM2 too, run `./install.sh --voxcpm` (4.6 GB more).

## Make your voice

A voice is a directory. `say-me` reads `voices/me/` here, or wherever `SAY_VOICE` points.

1. **Record** about a minute of clean speech: `.venv/bin/python scripts/studio.py` opens a
   recording studio in your browser ([docs/01-recording.md](docs/01-recording.md)). Join up
   to 60 s of good takes into one `ref.wav` (no false starts; keep the gaps between clips
   short, as the voice copies the pauses too).
2. **Download the encoder** once (5.6 GB; you can delete it afterwards):
   `uvx --from huggingface_hub hf download Zyphra/ZONOS3-Mini --include 'gguf/zac-encoder.gguf' 'gguf/ssl-teacher.gguf' --local-dir models/zonos3`
3. **Encode** your reference:
   `mkdir -p voices/me && cd ZONOS3 && uv run --package zonos3-mlx python -m zonos3_mlx.tools encode ../models/zonos3/gguf/zac-encoder.gguf ../models/zonos3/gguf/ssl-teacher.gguf ../ref.wav ../voices/me/zonos_ref.codes.npy`
4. **Write** `voices/me/zonos.json`:
   ```json
   {
     "reference_codes": "zonos_ref.codes.npy",
     "speaker_cfg_scale": 1.5,
     "speaking_rate": 11.0,
     "language": "en_us"
   }
   ```

Then tune by ear. `speaking_rate` sets the pace (11.0 came out at about 2.9 words/s; with
no value the model ran about 3.9). If the clone sounds flat, add
`"controls": {"emotions.happy": 1, "expressive.expressive": 8}`. An optional `"finish"` key
replaces the ffmpeg finishing chain for this voice.

### Keep your voice in your own repo

Your voice is personal, so `voices/` is ignored here. Put it in a repo of your own:

```
my-voice/
  engine/        this repo, as a submodule
  voices/me/     your reference codes and settings
  bin/say-me     three lines: set SAY_VOICE (and SAY_NAME), run engine/scripts/speak.py
```

```sh
#!/bin/sh
ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
SAY_VOICE="$ROOT/voices/me" SAY_NAME=say-me exec "$ROOT/engine/.venv/bin/python" "$ROOT/engine/scripts/speak.py" "$@"
```

Install with `engine/install.sh --no-link`, then link your own command onto your `PATH`.
Improvements to the engines, studio or training go here, where everyone gets them.

## Use

```sh
say-me "Any text you like."              # saves say-me-<time>.wav here, then plays it
say-me -o hello.wav "Hello there."       # choose the file name
say-me -f notes.txt -o notes.wav         # read text from a file
echo "Piped text works too." | say-me
say-me --no-play "Just save it."
```

Each call takes about 5 seconds to start the voice, then about a second per sentence. Long
text is fine: it's spoken in sentence-sized pieces and joined with short pauses (0.3 s). A
blank line starts a new paragraph, with a longer pause (0.6 s). Pauses inside a piece are cut
to 0.3 s at most and the level is evened out, so it doesn't drag or swell up and down.

### Timestamps for voice-overs

```sh
say-me --timestamps -f script.txt -o vo.wav   # writes vo.wav, vo.json and vo.srt
say-me --json "Some text." > timing.json      # timing JSON on stdout
```

`vo.json` has every sentence (with its paragraph number) and every word of your script,
each with `start` and `end` in seconds into `vo.wav`; `vo.srt` has one subtitle per sentence.

```json
{
  "audio": "vo.wav", "engine": "zonos", "duration": 17.75, "words_matched": "40/42",
  "sentences": [
    { "index": 0, "paragraph": 0, "text": "Welcome to the dashboard.", "start": 0.0, "end": 1.1,
      "words": [ { "word": "Welcome", "start": 0.0, "end": 0.28 }, { "word": "to", "start": 0.28, "end": 0.58 }, ... ] },
    ...
  ]
}
```

For a demo, put each scene in its own paragraph (blank line between them) and use the
sentence `start` times to cue the edit.
Times come from Whisper, matched back to the words you wrote and snapped to the real pauses
in the audio, so they're accurate to about a tenth of a second. If Whisper can't hear a word,
it's placed between its neighbours; `words_matched` says how many words were heard directly.

### Other servers

`say-me` starts ZONOS3's MLX server (Apple Silicon) by default. To use another ZONOS3 server,
such as the CPU server on Linux (`servers/ggml` in ZONOS3), set `SAY_SERVE` to the command that
starts it; `say-me` adds `--port`:

```sh
SAY_SERVE="zonos3-server models/zonos3/gguf/backbone-ptq.gguf" say-me "Hello from Linux."
```

The server's log goes to `.cache/zonos3-server.log` here, or wherever `SAY_LOG` points (for an install
directory the user can't write to).

Other options:
- `--seed 42`: repeatable output (each run otherwise varies)
- `--raw`: skip the finishing: pause tightening, levelling (and, for VoxCPM, the EQ)
- `--keep-server`: leave the voice server running so the next calls start instantly;
  `say-me --stop-server` stops it
- `--engine voxcpm`: your fine-tuned VoxCPM2 voice

## Cleaning up

```sh
./cleanup.sh                 # remove the VoxCPM2 engine: ~6.5 GB (model, source, PyTorch in .venv)
./cleanup.sh --checkpoints   # also old training runs in checkpoints/ and eval/ (~9.5 GB)
./cleanup.sh --all           # uninstall say-me completely
./cleanup.sh --dry-run       # just show what would go
```

It lists what it will delete and asks first. It never touches your recordings (`data/`) or
your voice (`voices/`). `./install.sh --voxcpm` brings it back.

## What's in here

```
install.sh        one-step setup
cleanup.sh        remove the VoxCPM2 engine, old training runs, or everything
bin/say-me        the command
scripts/speak.py  what the command runs: engines, settings, finishing and timestamps
scripts/          recording studio, dataset prep, training evaluation
conf/             VoxCPM2 LoRA training configs (Mac, 16 GB GPU, cloud)
docs/             recording guide, cloud training
```

Not in the repo: recordings, training checkpoints, model weights and voices.

## Training a VoxCPM2 voice

Only for `--engine voxcpm` (install it with `./install.sh --voxcpm`). The default engine
needs no training.

1. **Record.** Run `.venv/bin/python scripts/studio.py`. A recording studio opens in your
   browser, with a teleprompter. Make a script to read with
   `scripts/make_recording_script.py`. See [docs/01-recording.md](docs/01-recording.md).
2. **Prepare.** Run `scripts/prepare_dataset.py --raw data/raw --out data`, then
   `scripts/filter_against_script.py --apply` and `scripts/validate_dataset.py --manifest data/train.jsonl`.
3. **Train.** Run `VoxCPM/scripts/train_voxcpm_finetune.py --config_path conf/lora-mac-v3.yaml`.
   On an M2 Max this takes about an hour, and the fans get loud. No suitable machine?
   [docs/02-cloud-training.md](docs/02-cloud-training.md).
4. **Pick by ear.** Run `scripts/eval_checkpoints.py --ckpt-root checkpoints/<run> --timesteps 25`,
   then `scripts/score_renders.py eval`. This renders the same sentences from each saved
   step so you can compare them. Earlier steps often sound better than later ones.
5. **Use it.** Copy the chosen step's `lora_config.json` and `lora_weights.safetensors` into
   your voice directory.

Lessons from the first voice trained with this:
- **Record through the studio.** It uses Apple's audio API. ffmpeg's recorder glitched on
  an iPhone mic, and those glitches trained in as a sharp, choppy sound.
- **Use plenty of different sentences.** Questions especially: the voice only gets
  question intonation right if it has heard many different questions.
- **Don't stop too early.** 48 steps was badly underfit; step 240 of 320 (about 9 epochs at
  batch 16) sounded best, and validation loss rose after that.
- **Expect to correct speed and loudness.** The fine-tuned voice spoke about 30% fast and
  ran loud. `speak.py` evens the level; ZONOS3 has a speaking-rate control, which is a big
  part of why it is the default.

## Contributing

Issues and pull requests are welcome: other platforms, new engines, better defaults, a
one-command voice builder. Never commit a voice or recordings.

## License

MIT for the code here ([LICENSE](LICENSE)). ZONOS3-Mini and VoxCPM2 are both Apache-2.0.
Clone your own voice, or one you have clear permission to use. Don't use this to
impersonate anyone.
