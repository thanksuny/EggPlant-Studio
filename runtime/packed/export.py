import argparse
import os
from pathlib import Path

import torch

from runtime.packed.bitlinear import replace_bitlinear
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False, use_bitlinear=True)
    model = MiniMindForCausalLM(config)
    model.load_state_dict(torch.load(args.model, map_location='cpu'), strict=True)
    replace_bitlinear(model)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, output)
    print(f'Packed model: {output}, bytes={output.stat().st_size}')


if __name__ == '__main__':
    main()
