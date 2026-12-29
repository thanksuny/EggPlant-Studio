import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[2]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from runtime.data import MixtureDataset
from runtime.trainer.checkpoint import CheckpointStore
from runtime.trainer.model import MiniMindConfig
from runtime.trainer.progress import ProgressReporter
from runtime.trainer.utils import build_checkpoint_state, get_lr, init_model, log, setup_seed


def fast_probability(schedule, step, total_steps, fast_loop_probability=0.25,
                     depth_warmup_ratio=0.1, progressive_fast_ratio=0.5):
    if schedule == 'full':
        return 0.0
    if schedule == 'fast':
        return 1.0
    if schedule == 'random':
        warmup_steps = max(1, math.ceil(depth_warmup_ratio * total_steps))
        return 0.0 if step <= warmup_steps else fast_loop_probability
    if schedule == 'progressive':
        fast_steps = int(progressive_fast_ratio * total_steps)
        if step <= fast_steps:
            return 1.0
        return max(0.0, (total_steps - step) / max(1, total_steps - fast_steps))
    raise ValueError(f'Unknown loop schedule: {schedule}')


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--general_lm', required=True)
    parser.add_argument('--general_sft', required=True)
    parser.add_argument('--user_lm', required=True)
    parser.add_argument('--user_sft', default='')
    parser.add_argument('--tokenizer_path', default=str(PROJECT / 'runtime' / 'tokenizer'))
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--checkpoint_dir', required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--accumulation_steps', type=int, default=1)
    parser.add_argument('--learning_rate', type=float, default=5e-4)
    parser.add_argument('--warmup_ratio', type=float, default=0.1)
    parser.add_argument('--hidden_size', type=int, default=512)
    parser.add_argument('--num_hidden_layers', type=int, default=8)
    parser.add_argument('--num_loops', type=int, default=2)
    parser.add_argument('--num_threads', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--loop_schedule', choices=('full', 'fast', 'random', 'progressive'), default='random')
    parser.add_argument('--fast_loop_probability', type=float, default=0.25)
    parser.add_argument('--depth_warmup_ratio', type=float, default=0.1)
    parser.add_argument('--progressive_fast_ratio', type=float, default=0.5)
    parser.add_argument('--sparse_loss', action='store_true')
    parser.add_argument('--use_bitlinear', action='store_true')
    parser.add_argument('--from_weight', default='')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--log_interval', type=int, default=20)
    parser.add_argument('--save_interval', type=int, default=40)
    parser.add_argument('--stop_file', default='')
    parser.add_argument('--progress_file', default='')
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.fast_loop_probability <= 1 or not 0 <= args.depth_warmup_ratio <= 1:
        raise ValueError('Depth probabilities must be between zero and one')
    if not 0 <= args.progressive_fast_ratio <= 1:
        raise ValueError('progressive_fast_ratio must be between zero and one')
    if args.steps < 1 or args.batch_size < 1 or args.accumulation_steps < 1:
        raise ValueError('steps, batch_size and accumulation_steps must be positive')
    torch.set_num_threads(args.num_threads)
    setup_seed(args.seed)
    sources = {name: getattr(args, name) or None for name in ('general_lm', 'general_sft', 'user_lm', 'user_sft')}
    dataset = MixtureDataset(sources, args.steps * args.batch_size, seed=args.seed)
    config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers,
                            num_loops=args.num_loops, use_moe=False, use_bitlinear=args.use_bitlinear)
    model, _ = init_model(config, args.tokenizer_path, args.from_weight or None)
    model = model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    store = CheckpointStore(args.checkpoint_dir)
    start_step = 0
    depth_generator = torch.Generator().manual_seed(args.seed + 9176)
    schedule = {
        'method': 'unified-mixture-v1',
        'loop_schedule': args.loop_schedule,
        'fast_loop_probability': args.fast_loop_probability,
        'depth_warmup_ratio': args.depth_warmup_ratio,
        'sparse_loss': args.sparse_loss,
        'total_steps': args.steps,
        'mixture': dataset.manifest,
    }
    if args.loop_schedule == 'progressive':
        schedule['progressive_fast_ratio'] = args.progressive_fast_ratio
    if args.resume:
        checkpoint, manifest = store.load()
        log(f'Loaded checkpoint generation={manifest["generation"]}, slot={manifest["slot"]}')
        for key in ('hidden_size', 'num_hidden_layers', 'num_loops', 'use_bitlinear'):
            if checkpoint['config'][key] != getattr(config, key):
                raise ValueError(f'Checkpoint {key} does not match requested configuration')
        if checkpoint.get('training') != schedule:
            raise ValueError('Checkpoint data mixture or depth schedule does not match this run')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_step = checkpoint['step']
        if start_step > args.steps:
            raise ValueError('Checkpoint is beyond requested training steps')
        if args.loop_schedule in ('random', 'progressive'):
            depth_generator.set_state(checkpoint['depth_rng'])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reporter = ProgressReporter(args.progress_file, 'unified', 0, 1, 1, args.batch_size) if args.progress_file else None

    def save(step):
        model.eval()
        temporary = output_dir / f'unified_{args.hidden_size}.tmp'
        torch.save({key: value.float().cpu() for key, value in model.state_dict().items()}, temporary)
        os.replace(temporary, output_dir / f'unified_{args.hidden_size}.pth')
        state = build_checkpoint_state(config, model, optimizer, 0, step, args.batch_size, dataset.manifest)
        state['training'] = schedule
        state['depth_rng'] = depth_generator.get_state()
        store.save(state)
        model.train()

    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=0, pin_memory=args.device == 'cuda',
                        sampler=range(start_step * args.batch_size, args.steps * args.batch_size))
    started = time.perf_counter()
    processed_tokens = 0
    supervised_tokens = 0
    fast_batches = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device, non_blocking=args.device == 'cuda')
        labels = labels.to(args.device, non_blocking=args.device == 'cuda')
        learning_rate = get_lr(step, args.steps, args.learning_rate, args.warmup_ratio)
        for group in optimizer.param_groups:
            group['lr'] = learning_rate
        probability = fast_probability(
            args.loop_schedule, step, args.steps, args.fast_loop_probability,
            args.depth_warmup_ratio, args.progressive_fast_ratio,
        )
        fast = probability >= 1.0 or (
            probability > 0.0 and torch.rand((), generator=depth_generator).item() < probability
        )
        loop_count = 1 if fast else config.num_loops
        fast_batches += int(fast)
        has_supervision = bool(labels.ne(-100).any())
        result = model(input_ids, labels=labels if has_supervision or args.sparse_loss else None,
                       loop_count=loop_count, sparse_loss=args.sparse_loss)
        logits_loss = result.loss if result.loss is not None else result.logits.sum() * 0.0
        loss = (logits_loss + result.aux_loss) / args.accumulation_steps
        loss.backward()
        if step % args.accumulation_steps == 0 or step == args.steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        processed_tokens += input_ids.numel()
        supervised_tokens += labels.ne(-100).sum().item()
        stop_requested = args.stop_file and Path(args.stop_file).exists()
        if reporter:
            reporter.update(0, step, args.steps, loss.item() * args.accumulation_steps, learning_rate,
                            force=stop_requested or step == args.steps)
        if step % args.log_interval == 0 or step == args.steps:
            elapsed = time.perf_counter() - started
            log(json.dumps({
                'step': step, 'total_steps': args.steps, 'loss': round(loss.item() * args.accumulation_steps, 6),
                'lr': learning_rate, 'samples_per_second': round(processed_tokens / input_ids.size(1) / elapsed, 3),
                'fast_batch_ratio': round(fast_batches / (step - start_step), 4),
                'current_fast_probability': round(probability, 4),
                'source_counts': dataset.counts(step * args.batch_size),
                'supervised_token_ratio': round(supervised_tokens / processed_tokens, 4),
                'elapsed_seconds': round(elapsed, 3),
            }, ensure_ascii=False))
        if stop_requested or step % args.save_interval == 0 or step == args.steps:
            save(step)
        if stop_requested:
            log(f'Stop file detected; checkpoint saved at step {step}')
            dataset.close()
            return
    dataset.close()


if __name__ == '__main__':
    main()
