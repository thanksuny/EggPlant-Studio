import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.tokenizer import MiniMindTokenizer
from runtime.tokenizer.train_bpe import document_texts, train_bpe, weighted_texts
from runtime.ingest.extractors import detect_encoding


def main():
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        stats = {}
        shards = list(weighted_texts(iter(['通' * 16]), iter(['用' * 64]),
                                   user_ratio=0.8, shard_chars=16, stats=stats))
        assert stats == {'general_shards': 1, 'user_shards': 4,
                         'general_characters': 16, 'user_characters': 64}
        assert len(shards) == 5 and all(len(shard) <= 16 for shard in shards)
        cyclic_stats = {}
        cyclic = list(weighted_texts(lambda: iter(['通' * 16]), lambda: iter(['用' * 64]),
                                    shard_chars=16, stats=cyclic_stats, max_shards=10, cycle=True))
        assert len(cyclic) == 10
        assert cyclic_stats['general_shards'] == 2 and cyclic_stats['user_shards'] == 8
        assert cyclic_stats['general_cycles'] == cyclic_stats['user_cycles'] == 1
        try:
            list(weighted_texts(iter(['通用']), iter([])))
            raise AssertionError('empty user source was accepted')
        except ValueError:
            pass
        (work / 'a.md').write_text('中文\n\nEnglish', encoding='utf-8')
        (work / 'b.txt').write_text('茄子', encoding='gb18030')
        documents = list(document_texts([work]))
        assert documents == ['中文', 'English', '茄子'], documents
        boundary = work / 'boundary.txt'
        boundary.write_bytes(b'a' * 65535 + '茄'.encode('utf-8'))
        assert detect_encoding(boundary) == 'utf-8'
        general = iter(['通用中文语料，用于保持基本覆盖。'] * 20)
        user = iter(['用户文档包含 English、print("茄子")、emoji 🙂 和代码缩进。'] * 20)
        texts = weighted_texts(general, user, shard_chars=64)
        output = work / 'tokenizer'
        train_bpe(texts, 320, output, ROOT / 'runtime' / 'tokenizer', min_frequency=1)
        tokenizer = MiniMindTokenizer(output)
        assert 36 < tokenizer.vocab_size <= 320
        assert (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id) == (0, 1, 2)
        for text in ('中文 English\nprint("茄子")\n🙂 café 🚀', '多行文本\n第二行\t保留缩进'):
            assert tokenizer.decode(tokenizer.encode(text)) == text
    print({'status': 'ok', 'shard_ratio': '1:4', 'document_encodings': ['utf-8', 'gb18030'],
           'roundtrip': ['zh', 'en', 'code', 'emoji'], 'bounded_shards': True})


if __name__ == '__main__':
    main()
