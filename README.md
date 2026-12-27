# EggPlant Studio

A local-first, lightweight MiniMind training and inference workspace.

## Current milestone

The runtime prototype now includes:

- MiniMind model execution without `transformers`
- Direct `tokenizers` integration
- Binary pretrain datasets without `datasets`, PyArrow, pandas, or NumPy
- FP32 training, checkpoint resume, RNG state, and stop-file checkpointing
- Dual-slot atomic checkpoints with generation numbers, hashes, journals, and corruption fallback
- Binary SFT datasets and full pretrain-to-SFT automation
- Ed25519-signed manifests, resumable downloads, SHA256 checks, and safe component unpacking
- Native Rust agent with detached training, stop-file recovery, and login recovery
- Minimal Tauri desktop UI with corpus drag-and-drop, task status, and chat
- Automatic shared Python environment bootstrap with only ten locked packages
- Reference parity tests and self-contained Windows CI smoke tests

Process-level and agent-level fault injection, native UI startup, UI-initiated training, and UI chat are implemented and tested. A long-duration soak test is not a release requirement.

## Runtime smoke test

```bash
python -m pip install --no-deps -r runtime/requirements-lock.txt
python tests/test_runtime_smoke.py
python tests/test_recovery.py
python tests/test_sft_smoke.py
python tests/test_pipeline_smoke.py
python tests/test_downloader.py
```

## Binary dataset preprocessing

```bash
python -m runtime.data.binary_pretrain input.jsonl \
  --tokenizer runtime/tokenizer \
  --output .work/dataset \
  --max-length 128 \
  --validation-every 256
```

## Training

```bash
python -m runtime.trainer.train_pretrain \
  --data_path .work/dataset \
  --output_dir .work/run/out \
  --checkpoint_dir .work/run/checkpoints \
  --epochs 1 \
  --batch_size 8 \
  --num_threads 2
```

Add `--resume` to continue from the latest checkpoint. Creating the file passed through `--stop_file` requests a checkpointed stop.

## Native desktop build

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-native.ps1
powershell -ExecutionPolicy Bypass -File scripts/dev-ui.ps1
```

The native build tools are development-only. End-user installers download Python and training components on first use.
