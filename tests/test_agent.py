import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    agent = Path(os.environ.get('EGGPLANT_AGENT', ROOT / 'agent' / 'target' / 'debug' / 'eggplant-agent.exe'))
    assert agent.exists(), agent
    work = ROOT / '.work' / 'native-agent-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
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
    run = work / 'run'
    job = {
        'project': str(ROOT), 'python': sys.executable, 'work': str(run),
        'pretrain': str(pretrain), 'sft': str(sft), 'threads': 2,
    }
    run.mkdir()
    job_path = run / 'job.json'
    job_path.write_text(json.dumps(job), encoding='utf-8')
    subprocess.run([agent, 'start', '--job', job_path], check=True)
    deadline = time.monotonic() + 240
    last = None
    while time.monotonic() < deadline:
        output = subprocess.check_output([agent, 'status', '--work', run], text=True)
        status = json.loads(output)
        last = status
        if status.get('state') == 'complete':
            break
        time.sleep(2)
    assert last and last['state'] == 'complete', last
    result = subprocess.check_output([agent, 'start', '--job', job_path], text=True)
    assert 'Agent started' in result or 'already' in result
    assert (run / 'artifacts' / 'full_sft_512.pth').exists()
    print(json.dumps({'status': 'ok', 'agent_state': last['state'], 'artifact': 'full_sft_512.pth'}))


if __name__ == '__main__':
    main()
