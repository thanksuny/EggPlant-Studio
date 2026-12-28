import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.data import BinarySFTDataset, write_sft_dataset
from runtime.tokenizer import MiniMindTokenizer


def main():
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        source = work / 'thinking.jsonl'
        row = {'conversations': [
            {'role': 'user', 'content': '为什么需要检查计算过程？'},
            {'role': 'assistant', 'reasoning_content': '先确认每一步的已知条件，再检查推导是否一致。',
             'content': '检查计算过程可以及时发现并修正错误。'},
        ]}
        source.write_text(json.dumps(row, ensure_ascii=False) + '\n', encoding='utf-8')
        tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
        write_sft_dataset([source], tokenizer, work / 'dataset', tokenizer_hash='thinking-test')
        dataset = BinarySFTDataset(work / 'dataset')
        input_ids, labels = dataset[0]
        supervised = tokenizer.decode(labels[labels.ne(-100)].tolist(), skip_special_tokens=False)
        assert '先确认每一步的已知条件' in supervised
        assert '检查计算过程可以及时发现并修正错误' in supervised
        assert '为什么需要检查计算过程' not in supervised
        assert '<think>' in supervised and '</think>' in supervised
        empty_source = work / 'empty.jsonl'
        empty_source.write_text(json.dumps({'conversations': [
            {'role': 'user', 'content': '你好'}, {'role': 'assistant', 'content': '你好！'},
        ]}, ensure_ascii=False) + '\n', encoding='utf-8')
        write_sft_dataset([empty_source], tokenizer, work / 'empty-dataset', tokenizer_hash='thinking-test')
        empty_dataset = BinarySFTDataset(work / 'empty-dataset')
        _, empty_labels = empty_dataset[0]
        empty_supervised = tokenizer.decode(empty_labels[empty_labels.ne(-100)].tolist(), skip_special_tokens=False)
        assert '<think>\n\n</think>' in empty_supervised
        dataset.close()
        empty_dataset.close()
    print({'status': 'ok', 'reasoning_supervised': True, 'answer_supervised': True, 'empty_thinking_supervised': True})


if __name__ == '__main__':
    main()
