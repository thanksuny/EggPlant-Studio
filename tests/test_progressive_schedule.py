import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.trainer.train_unified import fast_probability


def main():
    assert fast_probability('full', 50, 100) == 0.0
    assert fast_probability('fast', 1, 100) == 1.0
    assert fast_probability('random', 10, 100) == 0.0
    assert fast_probability('random', 11, 100) == 0.25
    expected = {1: 1.0, 32: 1.0, 33: 31 / 32, 48: 16 / 32, 63: 1 / 32, 64: 0.0}
    for step, probability in expected.items():
        assert fast_probability('progressive', step, 64) == probability
    generator = torch.Generator().manual_seed(42 + 9176)
    fast_steps = []
    for step in range(1, 65):
        probability = fast_probability('progressive', step, 64)
        fast = probability >= 1.0 or (probability > 0.0 and torch.rand((), generator=generator).item() < probability)
        if fast:
            fast_steps.append(step)
    assert fast_steps[:32] == list(range(1, 33))
    assert 64 not in fast_steps
    assert 32 < len(fast_steps) < 64
    print({'status': 'ok', 'fast_batches_at_64_steps': len(fast_steps), 'last_fast_step': fast_steps[-1]})


if __name__ == '__main__':
    main()
