import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    vocab_size = int(sys.argv[1])
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, vocab_size=vocab_size, use_moe=False)
    model = MiniMindForCausalLM(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    input_ids = torch.randint(0, vocab_size, (8, 128))
    labels = input_ids.clone()
    model.train()
    start = time.perf_counter()
    for step in range(steps):
        result = model(input_ids, labels=labels)
        loss = result.loss + result.aux_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        print(f'vocab={vocab_size}, step={step + 1}, loss={loss.item():.4f}', flush=True)
    elapsed = time.perf_counter() - start
    params = sum(parameter.numel() for parameter in model.parameters())
    print(f'RESULT vocab={vocab_size}, params={params}, elapsed={elapsed:.3f}s, samples/s={steps * 8 / elapsed:.3f}', flush=True)


if __name__ == '__main__':
    main()
