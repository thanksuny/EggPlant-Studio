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


def find_subsequence(values, pattern):
    for index in range(len(values) - len(pattern) + 1):
        if values[index:index + len(pattern)] == pattern:
            return index
    return -1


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

    def _result(self, route, text, reasoning, thinking_complete, new_tokens, elapsed, **metadata):
        return {
            'text': text.strip(), 'reasoning': reasoning.strip(), 'thinking_complete': thinking_complete,
            **asdict(route), 'effective_layers': self.model.model.layer_count(route.loop_count),
            'precision': self.precision, 'new_tokens': new_tokens,
            'elapsed_seconds': round(elapsed, 6),
            'end_to_end_tokens_per_second': round(new_tokens / elapsed, 4),
            **metadata,
        }

    def generate(self, prompt, mode='auto', thinking='auto', max_new_tokens=64, stop_at_eos=True,
                 max_reasoning_tokens=32, structured_thinking=True):
        if max_new_tokens < 1:
            raise ValueError('max_new_tokens must be positive')
        route = choose_route(prompt, mode, thinking)
        rendered = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}], add_generation_prompt=True, open_thinking=route.thinking,
        )
        ids = torch.tensor([self.tokenizer.encode(rendered)])
        if route.thinking and structured_thinking:
            if max_reasoning_tokens < 1:
                raise ValueError('max_reasoning_tokens must be positive')
            return self._generate_structured(ids, route, max_new_tokens, max_reasoning_tokens, stop_at_eos)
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
        return self._result(route, text, reasoning, thinking_complete, len(generated), elapsed,
                            structured_thinking=False, thinking_closed_by_budget=False)

    def _generate_structured(self, ids, route, max_new_tokens, max_reasoning_tokens, stop_at_eos):
        started = time.perf_counter()
        close_ids = self.tokenizer.encode('</think>')
        reasoning_output = self.model.generate(
            inputs=ids, max_new_tokens=max_reasoning_tokens, do_sample=False,
            eos_token_id=None, loop_count=route.loop_count,
        )
        generated = reasoning_output[0, ids.shape[1]:].tolist()
        close_index = find_subsequence(generated, close_ids)
        natural_close = close_index >= 0
        if natural_close:
            reasoning_ids = generated[:close_index]
            answer_ids = generated[close_index + len(close_ids):]
            context = generated[:close_index + len(close_ids)]
        else:
            reasoning_ids = generated
            answer_ids = []
            context = generated + close_ids
        answer_ids = answer_ids[:max_new_tokens]
        answer_input = torch.cat([ids, torch.tensor([context], dtype=torch.long)], dim=1)
        remaining = max_new_tokens - len(answer_ids)
        second_tokens = 0
        if remaining:
            answer_output = self.model.generate(
                inputs=answer_input, max_new_tokens=remaining, do_sample=False,
                eos_token_id=self.tokenizer.eos_token_id if stop_at_eos else None,
                loop_count=route.loop_count,
            )
            second_ids = answer_output[0, answer_input.shape[1]:].tolist()
            second_tokens = len(second_ids)
            answer_ids += second_ids
        elapsed = time.perf_counter() - started
        reasoning = self.tokenizer.decode(reasoning_ids, skip_special_tokens=True)
        text = self.tokenizer.decode(answer_ids, skip_special_tokens=True)
        new_tokens = len(generated) + second_tokens
        return self._result(
            route, text, reasoning, natural_close, new_tokens, elapsed,
            structured_thinking=True, thinking_closed_by_budget=not natural_close,
            thinking_closed=True, injected_tokens=0 if natural_close else len(close_ids),
            reasoning_tokens=len(reasoning_ids), answer_tokens=len(answer_ids),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max_new_tokens', type=int, default=64)
    parser.add_argument('--max_reasoning_tokens', type=int, default=32)
    parser.add_argument('--no_structured_thinking', action='store_true')
    parser.add_argument('--num_threads', type=int, default=2)
    parser.add_argument('--precision', choices=('auto', 'fp32', '2bit'), default='auto')
    parser.add_argument('--mode', choices=('auto', 'fast', 'balanced', 'quality'), default='auto')
    parser.add_argument('--thinking', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    engine = InferenceEngine(args.model, precision=args.precision, num_threads=args.num_threads)
    result = engine.generate(args.prompt, args.mode, args.thinking, args.max_new_tokens,
                             max_reasoning_tokens=args.max_reasoning_tokens,
                             structured_thinking=not args.no_structured_thinking)
    print(json.dumps(result, ensure_ascii=False) if args.json else result['text'])


if __name__ == '__main__':
    main()
