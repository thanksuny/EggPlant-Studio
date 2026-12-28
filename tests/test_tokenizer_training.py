import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.tokenizer import MiniMindTokenizer
from runtime.tokenizer.train_bpe import train_bpe
from runtime.trainer.model import MiniMindConfig
from runtime.trainer.utils import init_model


def main():
    texts = ['茄子是一种蔬菜。', '机器学习从数据中学习规律。', '中文 tokenizer 测试。'] * 20
    output = ROOT / '.work' / 'tokenizer-training-test'
    train_bpe(texts, 320, output, ROOT / 'runtime' / 'tokenizer', min_frequency=1)
    tokenizer = MiniMindTokenizer(output)
    assert 36 < tokenizer.vocab_size <= 320
    assert (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id) == (0, 1, 2)
    text = '茄子与机器学习'
    assert tokenizer.decode(tokenizer.encode(text)) == text
    config = MiniMindConfig(hidden_size=128, num_hidden_layers=4, num_loops=2)
    model, _ = init_model(config, output)
    assert config.vocab_size == tokenizer.vocab_size
    assert model.model.embed_tokens.weight.shape == (tokenizer.vocab_size, 128)
    print({'status': 'ok', 'vocab_size': tokenizer.vocab_size, 'embedding_shape': list(model.model.embed_tokens.weight.shape)})


if __name__ == '__main__':
    main()
