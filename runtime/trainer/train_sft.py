import argparse
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from runtime.data import BinarySFTDataset
from runtime.trainer.model import MiniMindConfig
from runtime.trainer.progress import ProgressReporter
from runtime.trainer.checkpoint import CheckpointStore
from runtime.trainer.utils import SkipBatchSampler, build_checkpoint_state, get_lr, init_model, load_checkpoint, log, setup_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_path', required=True)
    parser.add_argument('--tokenizer_path', default=str(PROJECT / 'runtime' / 'tokenizer'))
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--checkpoint_dir', required=True)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--warmup_ratio', type=float, default=0.0)
    parser.add_argument('--hidden_size', type=int, default=512)
    parser.add_argument('--num_hidden_layers', type=int, default=8)
    parser.add_argument('--num_loops', type=int, default=2)
    parser.add_argument('--num_threads', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--log_interval', type=int, default=100)
    parser.add_argument('--save_interval', type=int, default=40)
    parser.add_argument('--from_weight', required=True)
    parser.add_argument('--use_bitlinear', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop_file', default='')
    parser.add_argument('--progress_file', default='')
    parser.add_argument('--stage_name', default='sft')
    parser.add_argument('--stage_index', type=int, default=0)
    parser.add_argument('--stage_count', type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    reporter = ProgressReporter(args.progress_file, args.stage_name, args.stage_index, args.stage_count, args.epochs, args.batch_size) if args.progress_file else None
    torch.set_num_threads(args.num_threads)
    setup_seed(args.seed)
    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_loops=args.num_loops,
        use_moe=False,
        use_bitlinear=args.use_bitlinear,
    )
    model, _ = init_model(config, args.tokenizer_path, args.from_weight or None)
    model = model.to(args.device)
    dataset = BinarySFTDataset(args.data_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    checkpoint_path = Path(args.checkpoint_dir) / f'full_sft_{args.hidden_size}_resume.pth'
    store = CheckpointStore(args.checkpoint_dir)
    checkpoint = None
    if args.resume:
        try:
            checkpoint, manifest = store.load()
            log(f'Loaded checkpoint generation={manifest["generation"]}, slot={manifest["slot"]}')
        except FileNotFoundError:
            if checkpoint_path.exists():
                checkpoint = load_checkpoint(checkpoint_path)
    start_epoch, start_step = 0, 0
    if checkpoint:
        if checkpoint['config']['hidden_size'] != args.hidden_size or checkpoint['config']['num_loops'] != args.num_loops:
            raise ValueError('Checkpoint architecture does not match requested configuration')
        compatibility = {
            'tokenizer_hash': dataset.manifest.get('tokenizer_sha256'),
            'vocab_size': config.vocab_size,
            'max_seq_len': dataset.manifest.get('max_length'),
        }
        for key, current in compatibility.items():
            if checkpoint.get(key) is not None and checkpoint[key] != current:
                raise ValueError(f'Checkpoint {key} mismatch: {checkpoint[key]} != {current}')
        if checkpoint['dataset_manifest']['sources'] != dataset.manifest['sources']:
            raise ValueError('Checkpoint dataset does not match current dataset')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch']
        start_step = checkpoint['step']
        log(f'Resuming at epoch={start_epoch}, step={start_step}')
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def save(epoch, step):
        model.eval()
        output = output_dir / f'full_sft_{args.hidden_size}.pth'
        temporary = output.with_suffix('.tmp')
        torch.save({key: value.float().cpu() for key, value in model.state_dict().items()}, temporary)
        os.replace(temporary, output)
        state = build_checkpoint_state(config, model, optimizer, epoch, step, args.batch_size, dataset.manifest)
        store.save(state)
        model.train()

    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        setup_seed(args.seed + epoch)
        indices = torch.randperm(len(dataset)).tolist()
        skip = start_step if epoch == start_epoch else 0
        sampler = SkipBatchSampler(indices, args.batch_size, skip)
        loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=args.device == 'cuda')
        iterations = len(loader) + skip
        model.train()
        for step, (input_ids, labels) in enumerate(loader, start=skip + 1):
            input_ids = input_ids.to(args.device, non_blocking=args.device == 'cuda')
            labels = labels.to(args.device, non_blocking=args.device == 'cuda')
            learning_rate = get_lr(epoch * iterations + step, args.epochs * iterations, args.learning_rate, args.warmup_ratio)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate
            has_supervision = bool(labels.ne(-100).any())
            result = model(input_ids, labels=labels if has_supervision else None)
            logits_loss = result.loss if has_supervision else result.logits.sum() * 0.0
            loss = (logits_loss + result.aux_loss) / args.accumulation_steps
            loss.backward()
            if step % args.accumulation_steps == 0 or step == iterations:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            stop_requested = args.stop_file and Path(args.stop_file).exists()
            if reporter:
                reporter.update(epoch, step, iterations, loss.item() * args.accumulation_steps, learning_rate, force=stop_requested or step == iterations)
            if step % args.log_interval == 0 or step == iterations:
                elapsed = time.perf_counter() - started
                log(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iterations}), loss: {loss.item() * args.accumulation_steps:.4f}, lr: {learning_rate:.8f}, elapsed: {elapsed:.1f}s')
            if stop_requested or step % args.save_interval == 0 or step == iterations:
                save(epoch, step)
            if stop_requested:
                log(f'Stop file detected; checkpoint saved at step {step}')
                dataset.close()
                return
        start_step = 0
    dataset.close()


if __name__ == '__main__':
    main()
