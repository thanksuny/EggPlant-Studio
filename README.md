# EggPlant Studio

A local-first, lightweight MiniMind training and inference workspace.

## Editions

- **Standard edition**: download `standard/EggPlant-Studio-Standard-Setup.exe` or use the [standard installer release](https://github.com/thanksuny/EggPlant-Studio/releases/tag/v0.1.0). No terminal is required.
- **Developer edition**: use this source tree, tests, runtime recipes, and build scripts. It is unchanged by the standard packaging.

See `standard/README.md` for standard-user instructions.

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
- Automatic CPU/CUDA detection and 25/50/75/100% training resource tiers
- One-stage 20/80 general/user pretraining and alignment with progressive loop depth
- Joint QAT, 2-bit packing, selectable 4/8-layer inference, and two-stage thinking
- Streaming mixed-corpus tokenizer training with full UTF-8 byte coverage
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

## Automatic training resources

The pipeline detects CPU threads, system RAM, CUDA availability, and VRAM. Select a resource level with `--resource_level 25`, `50`, `75`, or `100`; `50` is the default for interactive use.

```bash
python -m runtime.hardware --resource_level 50 --pipeline standard --pretty
python -m runtime.pipeline \
  --pretrain_jsonl input.jsonl \
  --sft_jsonl conversations.jsonl \
  --work_dir .work/run \
  --resource_level 50 \
  --device auto
```

CPU planning uses small batches with gradient accumulation when memory is limited. GPU planning selects larger batches from the VRAM budget. Peak-memory values are calibrated estimates; the resource level controls budgets and CPU threads rather than guaranteeing instantaneous hardware utilization. Explicit `--batch_size`, `--accumulation_steps`, and `--num_threads` values override automatic planning; manual batch configurations that exceed the estimate are marked `over_budget`. CUDA training currently requires a CUDA-enabled PyTorch runtime; other GPUs use the CPU path.

The selected plan is saved to `resource_plan.json` and included in desktop task status. Desktop users can adjust the same level from the settings-page slider without using a terminal. `manifests/hardware-tiers-v1.json` contains computed QAT examples for 8/16/32 GB system RAM and 2/4/8 GB VRAM.

## Native desktop build

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-native.ps1
powershell -ExecutionPolicy Bypass -File scripts/dev-ui.ps1
```

The native build tools are development-only. End-user installers download Python and training components on first use.

## Tokenizer training and scaling experiments

Train a compatible ByteLevel BPE while preserving MiniMind special-token IDs:

```bash
python -m runtime.tokenizer.train_bpe \
  --pretrain data/pretrain.jsonl \
  --sft data/sft.jsonl \
  --samples 10000 \
  --vocab-size 4096 \
  --output .work/tokenizer-4096
```

`runtime/tokenizer/scaling` experiments compare token density, truncation, parameter count, and fixed-sequence compute. Changing the tokenizer creates a new model architecture and cannot reuse existing embedding or output weights.

Add `--documents <file-or-directory...>` to train with approximately 80% user documents and 20% general corpus using bounded 4096-character shards. The trainer supports cyclic sampling with a finite shard limit and includes all 256 byte-level base characters for arbitrary UTF-8 coverage. See `manifests/tokenizer-universal-v1.json` for the latest mixed-corpus evaluation.

### Local tokenizer scaling measurements

The tokenizers were trained on the same 10,000 pretrain and 10,000 SFT records. Evaluation used disjoint subsequent samples. Fixed-sequence benchmarks used batch 8, sequence length 128, FP32, and two CPU threads.

| Tokenizer | Parameters | Tokens vs retrained 6400 | Fixed-sequence samples/s |
|---|---:|---:|---:|
| 6400 retrained | 16,651,264 | 1.000x | 2.567 |
| 4096 | 15,471,616 | 1.101x | 3.150 |
| 3200 | 15,012,864 | 1.171x | 3.661 |

The official 6400 tokenizer produced 28.1% more tokens than the retrained 6400 tokenizer on this corpus, showing that tokenizer training data and merge quality are significant. Perplexity values across different tokenizers are not directly comparable; use byte-normalized metrics for model-quality comparisons.

## Direct document ingestion

Create a trainable shard directly from a document or directory:

```bash
python -m runtime.ingest.pipeline ./documents \
  --tokenizer runtime/tokenizer \
  --output .work/document-shard
```

Supported inputs:

- TXT and Markdown with UTF-8/GBK detection
- CSV with optional `--csv-columns`
- DOCX using standard-library ZIP/XML streaming extraction
- PDF with an extractable basic text layer; scanned/encrypted/complex unsupported PDFs are rejected without OCR

The ingester packs paragraphs and sentences using actual BPE token counts, writes at most 126 content tokens plus BOS/EOS per 128-token record, skips duplicate file hashes, and resumes by truncating uncommitted record tails. No NumPy, PyArrow, python-docx, or OCR dependency is used.

The resulting directory is directly accepted by `runtime.trainer.train_pretrain --data_path`.
