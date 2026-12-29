import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.inference import InferenceEngine, choose_route
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM
from runtime.packed.model import MiniMindConfig as PackedConfig
from runtime.packed.model import MiniMindForCausalLM as PackedModel


def main():
    automatic = choose_route('你好', 'auto')
    assert automatic.loop_count == 1 and not automatic.thinking
    hard = choose_route('请逐步推导这个数学问题，并说明为什么。')
    assert hard.loop_count == 2 and hard.thinking
    assert choose_route('你好', 'balanced').loop_count == 2
    assert choose_route('你好', 'quality').thinking
    assert not choose_route('你好', 'quality', 'off').thinking
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    closed = tokenizer.apply_chat_template([{'role': 'user', 'content': '你好'}], add_generation_prompt=True)
    opened = tokenizer.apply_chat_template([{'role': 'user', 'content': '你好'}], add_generation_prompt=True, open_thinking=True)
    assert closed.endswith('<think>\n\n</think>\n\n')
    assert opened.endswith('<think>\n')
    config_kwargs = dict(hidden_size=64, num_hidden_layers=8, num_loops=2, num_attention_heads=4,
                         num_key_value_heads=2, intermediate_size=128, max_position_embeddings=128)
    torch.set_num_threads(2)
    (ROOT / '.work').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / '.work') as directory:
        work = Path(directory)
        torch.manual_seed(42)
        model = MiniMindForCausalLM(MiniMindConfig(**config_kwargs))
        torch.save(model.state_dict(), work / 'model.pth')
        engine = InferenceEngine(work / 'model.pth', config=MiniMindConfig(**config_kwargs))
        fast = engine.generate('你好', mode='fast', max_new_tokens=2)
        quality = engine.generate('请逐步推导。', mode='quality', max_new_tokens=2)
        assert fast['effective_layers'] == 4 and not fast['thinking']
        assert quality['effective_layers'] == 8 and quality['thinking']
        assert fast['precision'] == quality['precision'] == 'fp32'
        packed = PackedModel(PackedConfig(**config_kwargs))
        torch.save(packed.state_dict(), work / 'model.epack')
        packed.eval()
        ids = torch.tensor([tokenizer.encode(closed)])
        for loops in (1, 2):
            cached = packed.generate(inputs=ids, max_new_tokens=2, do_sample=False,
                                     eos_token_id=None, use_cache=True, loop_count=loops)
            direct = packed.generate(inputs=ids, max_new_tokens=2, do_sample=False,
                                     eos_token_id=None, use_cache=False, loop_count=loops)
            assert torch.equal(cached, direct)
        packed_engine = InferenceEngine(work / 'model.epack', config=PackedConfig(**config_kwargs))
        result = packed_engine.generate('你好', mode='fast', max_new_tokens=2)
        assert result['precision'] == '2bit' and result['effective_layers'] == 4
        result = packed_engine.generate('请逐步推导。', mode='quality', max_new_tokens=2)
        assert result['effective_layers'] == 8 and result['thinking']
    print({'status': 'ok', 'modes': ['fast', 'balanced', 'quality', 'auto'], 'precisions': ['fp32', '2bit'], 'thinking_template': True})


if __name__ == '__main__':
    main()
