import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.tokenizer import MiniMindTokenizer
from runtime.trainer.model import MiniMindConfig, MiniMindForCausalLM


def main():
    work = ROOT / '.work' / 'pipeline-self-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    pretrain = work / 'pretrain.jsonl'
    sft = work / 'sft.jsonl'
    texts = ['茄子是一种蔬菜。', '机器学习从数据中学习规律。', '清晨的阳光照进窗户。', '坚持学习需要合理计划。']
    conversations = [
        [{'role': 'user', 'content': '你好'}, {'role': 'assistant', 'content': '你好！'}],
        [{'role': 'user', 'content': '什么是机器学习？'}, {'role': 'assistant', 'content': '机器学习是从数据中学习规律的方法。'}],
        [{'role': 'user', 'content': '如何蒸茄子？'}, {'role': 'assistant', 'content': '洗净切段后蒸熟，再按口味调味。'}],
        [{'role': 'user', 'content': '给一句学习建议。'}, {'role': 'assistant', 'content': '每天完成一个小任务，并定期复习。'}],
    ]
    pretrain.write_text(''.join(json.dumps({'text': text}, ensure_ascii=False) + '\n' for text in texts), encoding='utf-8')
    sft.write_text(''.join(json.dumps({'conversations': row}, ensure_ascii=False) + '\n' for row in conversations), encoding='utf-8')
    command = [
        sys.executable, '-m', 'runtime.pipeline', '--pretrain_jsonl', str(pretrain), '--sft_jsonl', str(sft),
        '--work_dir', str(work / 'run'), '--epochs', '1', '--batch_size', '4', '--num_threads', '2', '--qat',
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    state_path = work / 'run' / 'pipeline.json'
    state = json.loads(state_path.read_text(encoding='utf-8'))
    artifact = Path(state['artifact'])
    assert state['status'] == 'complete' and artifact.exists()
    packed = Path(state['packed_artifact'])
    assert packed.exists() and packed.stat().st_size < 20_000_000
    progress = json.loads((work / 'run' / 'progress.json').read_text(encoding='utf-8'))
    assert progress['overall_percent'] == 100.0
    resource = json.loads((work / 'run' / 'resource_plan.json').read_text(encoding='utf-8'))
    assert resource['plan']['device'] == 'cpu'
    assert resource['plan']['batch_size'] == 4 and resource['plan']['accumulation_steps'] == 1
    assert resource['plan']['num_threads'] == 2 and resource['plan']['learning_rate_scale'] == 1.0
    assert resource['plan']['effective_batch_size'] == 4
    assert state['resource_plan'] == resource
    first_mtime = artifact.stat().st_mtime_ns
    subprocess.run(command, cwd=ROOT, check=True)
    assert artifact.stat().st_mtime_ns == first_mtime
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=512, num_hidden_layers=8, num_loops=2, use_moe=False))
    model.load_state_dict(torch.load(artifact, map_location='cpu'), strict=True)
    tokenizer = MiniMindTokenizer(ROOT / 'runtime' / 'tokenizer')
    ids = torch.tensor([tokenizer.encode('茄子是一种')])
    output = model.generate(inputs=ids, max_new_tokens=2, do_sample=False, eos_token_id=None)
    assert output.shape[1] == ids.shape[1] + 2
    result = subprocess.run([
        sys.executable, '-m', 'runtime.inference_packed', '--model', str(packed),
        '--prompt', '你好', '--max_new_tokens', '2', '--num_threads', '2',
    ], cwd=ROOT, check=False, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + '\n' + result.stderr
    print(json.dumps({'status': 'ok', 'artifact_bytes': artifact.stat().st_size, 'packed_bytes': packed.stat().st_size, 'generated_tokens': output.shape[1]}))


if __name__ == '__main__':
    main()
