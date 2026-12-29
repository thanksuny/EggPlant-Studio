import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data import BinarySFTDataset, write_sft_dataset
from runtime.data.binary_sft import create_prompt, single_turn_samples
from runtime.tokenizer import MiniMindTokenizer


def write_rows(path, rows):
    path.write_text(''.join(json.dumps({'conversations': row}, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def main():
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
        long_reasoning = '先确认已知条件。' + '继续展开分析。' * 100
        conversations = [
            {'role': 'user', 'content': '为什么要检查已知条件？'},
            {'role': 'assistant', 'reasoning_content': long_reasoning, 'content': '检查条件可以减少推导错误。'},
            {'role': 'user', 'content': '你好'},
            {'role': 'assistant', 'content': '你好！'},
        ]
        samples = single_turn_samples(tokenizer, conversations, 128)
        assert len(samples) == 2
        class CountingTokenizer:
            def __init__(self, backend):
                self.backend = backend
                self.calls = 0

            def __getattr__(self, name):
                return getattr(self.backend, name)

            def encode(self, *args, **kwargs):
                self.calls += 1
                return self.backend.encode(*args, **kwargs)

        counting = CountingTokenizer(tokenizer)
        assert len(single_turn_samples(counting, conversations, 128)) == 2
        assert counting.calls <= 20
        compact_reasoning = samples[0][-1]['reasoning_content']
        assert 0 < len(compact_reasoning) < len(long_reasoning)
        assert compact_reasoning.endswith('。')
        assert all(len(tokenizer.encode(create_prompt(tokenizer, sample))) <= 128 for sample in samples)
        source = work / 'compact.jsonl'
        write_rows(source, [conversations])
        manifest = write_sft_dataset([source], tokenizer, work / 'compact', single_turn=True, tokenizer_hash='turns-test')
        assert manifest['records']['train'] == 2 and manifest['conversation_mode'] == 'single-turn-compact-v1'
        dataset = BinarySFTDataset(work / 'compact')
        supervised = []
        for index in range(2):
            _, labels = dataset[index]
            text = tokenizer.decode(labels[labels.ne(-100)].tolist(), skip_special_tokens=False)
            supervised.append(text)
            assert '</think>' in text and '<think>' in text
            for part in text.split('<think>\n')[1:]:
                assert '\n</think>' in part
        assert compact_reasoning in supervised[0] and '检查条件可以减少推导错误' in supervised[0]
        assert '为什么要检查已知条件' not in supervised[0]
        dataset.close()
        default_source = work / 'default.jsonl'
        write_rows(default_source, [conversations[:2], conversations[2:] + conversations[:2]])
        write_sft_dataset([default_source], tokenizer, work / 'default', tokenizer_hash='turns-test', mask_incomplete=True)
        default = BinarySFTDataset(work / 'default')
        try:
            assert default[0][1].eq(-100).all()
            labels = default[1][1]
            retained = tokenizer.decode(labels[labels.ne(-100)].tolist(), skip_special_tokens=False)
            assert '你好！' in retained
            assert '检查条件可以减少推导错误' not in retained
        finally:
            default.close()
        oversized_source = work / 'oversized.jsonl'
        write_rows(oversized_source, [[
            {'role': 'user', 'content': '长' * 300},
            {'role': 'assistant', 'content': '回答'},
        ]])
        oversized = write_sft_dataset([oversized_source], tokenizer, work / 'oversized', single_turn=True)
        assert oversized['records']['train'] == 0
    print({'status': 'ok', 'compact_turns': 2, 'complete_thinking': True,
           'complete_answers': True, 'truncated_answer_masked': True, 'oversized_skipped': True})


if __name__ == '__main__':
    main()
