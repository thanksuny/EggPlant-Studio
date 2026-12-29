import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def gradients(model):
    return {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = MiniMindForCausalLM(MiniMindConfig(
        hidden_size=64, num_hidden_layers=8, num_loops=2, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=128, vocab_size=64, max_position_embeddings=128,
    ))
    input_ids = torch.randint(0, 64, (2, 16))
    for labels in (input_ids.clone(), torch.full_like(input_ids, -100)):
        if labels[0, 0].item() != -100:
            labels[:, -3:] = -100
        else:
            labels[0, 5:9] = input_ids[0, 5:9]
            labels[1, 2:5] = input_ids[1, 2:5]
        for loops in (1, 2):
            model.zero_grad(set_to_none=True)
            reference = model(input_ids, labels=labels, loop_count=loops)
            reference.loss.backward()
            expected = gradients(model)
            model.zero_grad(set_to_none=True)
            actual = model(input_ids, labels=labels, sparse_loss=True, loop_count=loops)
            assert actual.logits.shape[0] == labels[..., 1:].ne(-100).sum()
            assert abs(reference.loss.item() - actual.loss.item()) < 1e-6
            actual.loss.backward()
            observed = gradients(model)
            assert expected.keys() == observed.keys()
            for name in expected:
                assert torch.allclose(expected[name], observed[name], atol=2e-6, rtol=2e-5), name
    empty = torch.full_like(input_ids, -100)
    result = model(input_ids, labels=empty, sparse_loss=True)
    assert result.loss.item() == 0.0 and result.logits.shape[0] == 0
    result.loss.backward()
    print({'status': 'ok', 'sparse_loss_gradient_parity': True, 'loop_counts': [1, 2]})


if __name__ == '__main__':
    main()
