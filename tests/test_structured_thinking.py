import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.inference import InferenceEngine
from runtime.tokenizer import MiniMindTokenizer


class FakeModel:
    def __init__(self, sequences):
        self.sequences = sequences
        self.calls = []
        self.model = SimpleNamespace(layer_count=lambda loops: loops * 4)

    def generate(self, inputs=None, max_new_tokens=1, **kwargs):
        index = len(self.calls)
        self.calls.append({'inputs': inputs.clone(), 'max_new_tokens': max_new_tokens, **kwargs})
        values = self.sequences[index][:max_new_tokens]
        return torch.cat([inputs, torch.tensor([values], dtype=torch.long)], dim=1)


def engine_for(tokenizer, sequences):
    engine = InferenceEngine.__new__(InferenceEngine)
    engine.tokenizer = tokenizer
    engine.precision = 'fp32'
    engine.model = FakeModel(sequences)
    return engine


def main():
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    close = tokenizer.encode('</think>')
    first = tokenizer.encode('一段思考')
    second = tokenizer.encode('最终答案')
    engine = engine_for(tokenizer, [first, second])
    result = engine.generate('测试', mode='quality', max_new_tokens=8, max_reasoning_tokens=8)
    assert result['reasoning'] == '一段思考' and result['text'] == '最终答案'
    assert not result['thinking_complete'] and result['thinking_closed_by_budget']
    assert result['thinking_closed'] and result['injected_tokens'] == len(close)
    assert result['new_tokens'] == len(first) + len(second)
    assert engine.model.calls[0]['eos_token_id'] is None
    assert engine.model.calls[1]['eos_token_id'] == tokenizer.eos_token_id
    assert engine.model.calls[1]['inputs'].shape[1] == engine.model.calls[0]['inputs'].shape[1] + len(first) + len(close)
    reasoning = tokenizer.encode('完整思考')
    prefix = tokenizer.encode('提前')
    suffix = tokenizer.encode('答案')
    natural = engine_for(tokenizer, [reasoning + close + prefix, suffix])
    result = natural.generate('测试', mode='quality', max_new_tokens=8, max_reasoning_tokens=16)
    assert result['thinking_complete'] and not result['thinking_closed_by_budget']
    assert result['injected_tokens'] == 0 and result['reasoning'] == '完整思考'
    assert result['text'] == '提前答案'
    assert result['new_tokens'] == len(reasoning) + len(close) + len(prefix) + len(suffix)
    assert natural.model.calls[1]['inputs'].shape[1] == natural.model.calls[0]['inputs'].shape[1] + len(reasoning) + len(close)
    raw = engine_for(tokenizer, [reasoning + close + suffix])
    result = raw.generate('测试', mode='quality', structured_thinking=False, max_new_tokens=16)
    assert result['thinking_complete'] and result['text'] == '答案'
    assert len(raw.model.calls) == 1 and not result['structured_thinking']
    print({'status': 'ok', 'natural_close': True, 'budget_close': True,
           'answer_prefix_preserved': True, 'single_stage_option': True})


if __name__ == '__main__':
    main()
