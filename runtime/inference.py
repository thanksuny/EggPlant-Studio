import argparse
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--num_threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.num_threads)
    config = MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False)
    model = MiniMindForCausalLM(config)
    model.load_state_dict(torch.load(args.model, map_location='cpu'), strict=True)
    model.eval()
    tokenizer = MiniMindTokenizer(PROJECT / 'runtime' / 'tokenizer')
    prompt = tokenizer.apply_chat_template([{'role': 'user', 'content': args.prompt}], add_generation_prompt=True)
    ids = torch.tensor([tokenizer.encode(prompt)])
    output = model.generate(inputs=ids, max_new_tokens=args.max_new_tokens, do_sample=False, eos_token_id=tokenizer.eos_token_id)
    response = tokenizer.decode(output[0][ids.shape[1]:].tolist(), skip_special_tokens=True)
    print(response)


if __name__ == '__main__':
    main()
