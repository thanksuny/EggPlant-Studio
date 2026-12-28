import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    torch.set_num_threads(2)
    config = MiniMindConfig(hidden_size=64, num_hidden_layers=8, num_loops=2,
                            num_attention_heads=4, num_key_value_heads=2,
                            intermediate_size=128, vocab_size=64, max_position_embeddings=128)
    torch.manual_seed(42)
    model = MiniMindForCausalLM(config).eval()
    input_ids = torch.randint(0, 64, (2, 16))
    labels = input_ids.clone()
    keys = set(model.state_dict())
    for loops, layers in ((1, 4), (2, 8)):
        assert model.model.layer_count(loops) == layers
        model.train()
        result = model(input_ids, labels=labels, use_cache=True, loop_count=loops)
        assert result.logits.shape == (2, 16, 64)
        assert len(result.past_key_values) == layers
        assert torch.isfinite(result.loss)
        result.loss.backward()
        model.eval()
        generated_cached = model.generate(input_ids=input_ids, max_new_tokens=3, do_sample=False,
                                         use_cache=True, loop_count=loops)
        generated_direct = model.generate(input_ids=input_ids, max_new_tokens=3, do_sample=False,
                                         use_cache=False, loop_count=loops)
        assert torch.equal(generated_cached, generated_direct)
    assert set(model.state_dict()) == keys
    try:
        model(input_ids, loop_count=3)
        raise AssertionError('invalid loop_count was accepted')
    except ValueError:
        pass
    cached = model(input_ids, use_cache=True, loop_count=2).past_key_values
    try:
        model(input_ids[:, -1:], past_key_values=cached, use_cache=True, loop_count=1)
        raise AssertionError('incompatible cache was accepted')
    except ValueError:
        pass
    print({'status': 'ok', 'cache_layers': [4, 8], 'generation_cache_parity': True, 'checkpoint_keys_stable': True})


if __name__ == '__main__':
    main()
