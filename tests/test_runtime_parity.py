import importlib.util
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('EGGPLANT_WORKSPACE', str(ROOT.parent)))
RUNTIME = ROOT / 'runtime'
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(RUNTIME))
sys.path.insert(0, str(WORKSPACE / 'minimind'))
from tokenizer import MiniMindTokenizer
from data.binary_pretrain import BinaryPretrainDataset, write_pretrain_dataset


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    torch.set_num_threads(2)
    tokenizer_dir = RUNTIME / 'tokenizer'
    lite_tokenizer = MiniMindTokenizer(tokenizer_dir)
    reference_tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    samples = ['茄子是一种常见蔬菜。', 'Machine learning with 中文 text.', '多轮对话\n第二行']
    for text in samples:
        expected = reference_tokenizer(text, add_special_tokens=False).input_ids
        actual = lite_tokenizer.encode(text)
        assert actual == expected, (text, actual, expected)
        assert lite_tokenizer.decode(actual) == reference_tokenizer.decode(actual)
    messages = [
        {'role': 'system', 'content': '你是一个助手。'},
        {'role': 'user', 'content': '你好'},
        {'role': 'assistant', 'content': '你好！', 'reasoning_content': '用户正在问候。'},
    ]
    expected = reference_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    actual = lite_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert actual == expected, (actual, expected)
    print('Tokenizer parity: OK')

    reference_module = load_module('reference_model_parity', WORKSPACE / 'minimind' / 'model' / 'model_minimind.py')
    lite_module = load_module('lite_model_parity', RUNTIME / 'trainer' / 'model.py')
    reference_config = reference_module.MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False)
    lite_config = lite_module.MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False)
    reference_model = reference_module.MiniMindForCausalLM(reference_config)
    lite_model = lite_module.MiniMindForCausalLM(lite_config)
    checkpoint = torch.load(WORKSPACE / 'minimind' / 'checkpoints' / 'pretrain_512_resume_batch25_backup.pth', map_location='cpu')
    reference_model.load_state_dict(checkpoint['model'], strict=True)
    lite_model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    assert reference_model.state_dict().keys() == lite_model.state_dict().keys()
    torch.manual_seed(7)
    input_ids = torch.randint(0, 6400, (2, 128))
    labels = input_ids.clone()
    reference_model.eval()
    lite_model.eval()
    with torch.no_grad():
        reference = reference_model(input_ids, labels=labels)
        lite = lite_model(input_ids, labels=labels)
    logits_diff = (reference.logits - lite.logits).abs().max().item()
    loss_diff = abs(reference.loss.item() - lite.loss.item())
    assert torch.allclose(reference.logits, lite.logits, atol=1e-5, rtol=1e-5), logits_diff
    assert loss_diff < 1e-6, loss_diff
    print(f'Model parity: OK, max logits diff={logits_diff:.8f}, loss diff={loss_diff:.8f}')

    from dataset.lm_dataset import PretrainDataset
    source = WORKSPACE / '.smoke' / 'pretrain.jsonl'
    reference_data = PretrainDataset(str(source), reference_tokenizer, max_length=128)
    output = ROOT / '.work' / 'parity-data'
    manifest = write_pretrain_dataset([source], lite_tokenizer, output, max_length=128, tokenizer_hash='test')
    assert manifest['records']['train'] == len(reference_data)
    lite_data = BinaryPretrainDataset(output)
    for index in range(len(reference_data)):
        expected = reference_data[index]
        actual = lite_data[index]
        assert torch.equal(expected[0], actual[0]), index
        assert torch.equal(expected[1], actual[1]), index
    assert (output / 'train.bin').stat().st_size == len(reference_data) * 256
    lite_data.close()
    print(f'Binary dataset parity: OK, records={len(reference_data)}, bytes={(output / "train.bin").stat().st_size}')
    print(json.dumps({'status': 'ok', 'logits_diff': logits_diff, 'loss_diff': loss_diff}))


if __name__ == '__main__':
    main()
