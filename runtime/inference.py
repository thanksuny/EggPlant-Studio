import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time

import torch

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from runtime.tokenizer import MiniMindTokenizer


@dataclass(frozen=True)
class Route:
    mode: str
    loop_count: int
    thinking: bool


def choose_route(prompt, mode='auto', thinking='auto'):
    if mode not in ('auto', 'fast', 'balanced', 'quality'):
        raise ValueError(f'Unknown inference mode: {mode}')
    if thinking not in ('auto', 'on', 'off'):
        raise ValueError(f'Unknown thinking mode: {thinking}')
    if mode == 'fast':
        loop_count, suggested_thinking = 1, False
    elif mode == 'balanced':
        loop_count, suggested_thinking = 2, False
    elif mode == 'quality':
        loop_count, suggested_thinking = 2, True
    else:
        markers = (
            '为什么', '推导', '证明', '计算', '解方程', '分析', '比较', '逐步', '多步',
            '逻辑', '调试', '排查', '设计一个', '优化方案', 'write code', 'debug',
            'prove', 'solve', 'calculate', 'reason', 'step by step',
        )
        lowered = prompt.lower()
        needs_reasoning = any(marker in lowered for marker in markers) or len(prompt) > 160
        loop_count = 2 if needs_reasoning or len(prompt) > 48 else 1
        suggested_thinking = needs_reasoning
    if thinking != 'auto':
        suggested_thinking = thinking == 'on'
    return Route(mode, loop_count, suggested_thinking)


class InferenceEngine:
    def __init__(self, model_path, tokenizer_path=PROJECT / 'runtime' / 'tokenizer', precision='auto', num_threads=2, config=None):
        self.model_path = Path(model_path)
        self.precision = ('2bit' if self.model_path.suffix == '.epack' else 'fp32') if precision == 'auto' else precision
        if self.precision == '2bit':
            from runtime.packed.model import MiniMindConfig, MiniMindForCausalLM
        elif self.precision == 'fp32':
            from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM
        else:
            raise ValueError(f'Unknown precision: {precision}')
        torch.set_num_threads(num_threads)
        self.tokenizer = MiniMindTokenizer(tokenizer_path)
        config = config or MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False)
        config.vocab_size = self.tokenizer.vocab_size
        self.model = MiniMindForCausalLM(config)
        self.model.load_state_dict(torch.load(self.model_path, map_location='cpu'), strict=True)
        self.model.eval()

    def generate(self, prompt, mode='auto', thinking='auto', max_new_tokens=64, stop_at_eos=True):
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        route = choose_route(prompt, mode, thinking)
        rendered = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], add_generation_prompt=True, open_thinking=route.thinking,
        )
        ids = torch.tensor([self.tokenizer.encode(rendered)])
        started = time.perf_counter()
        output = self.model.generate(
            inputs=ids, max_new_tokens=max_new_tokens, do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id if stop_at_eos else None, loop_count=route.loop_count,
        )
        elapsed = time.perf_counter() - started
        generated = output[0, ids.shape[1]:].tolist()
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        reasoning = ''
        thinking_complete = False
        if route.thinking:
            reasoning, separator, answer = text.partition('</think>')
            thinking_complete = bool(separator)
            if separator:
                text = answer
        return {
            'text': text.strip(), 'reasoning': reasoning.strip(), 'thinking_complete': thinking_complete,
            **asdict(route), 'effective_layers': self.model.model.layer_count(route.loop_count),
            'precision': self.precision, 'new_tokens': len(generated),
            'elapsed_seconds': round(elapsed, 6),
            'end_to_end_tokens_per_second': round(len(generated) / elapsed, 4),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--num_threads', type=int, default=2)
    parser.add_argument('--precision', choices=('auto', 'fp32', '2bit'), default='auto')
    parser.add_argument('--mode', choices=('auto', 'fast', 'balanced', 'quality'), default='auto')
    parser.add_argument('--thinking', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    engine = InferenceEngine(args.model, precision=args.precision, num_threads=args.num_threads)
    result = engine.generate(args.prompt, args.mode, args.thinking, args.max_new_tokens)
    print(json.dumps(result, ensure_ascii=False) if args.json else result['text'])


if __name__ == '__main__':
    main()
