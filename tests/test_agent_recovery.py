import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wait_state(agent, run, states, timeout=180):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = json.loads(subprocess.check_output([agent, 'status', '--work', run], text=True))
        if last.get('state') in states:
            return last
        time.sleep(1)
    raise AssertionError(last)


def main():
    agent = Path(os.environ.get('EGGPLANT_AGENT', ROOT / 'agent' / 'target' / 'debug' / 'eggplant-agent.exe'))
    work = ROOT / '.work' / 'agent-recovery-test'
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    pretrain = work / 'pretrain.jsonl'
    sft = work / 'sft.jsonl'
    texts = ['茄子是一种蔬菜。', '机器学习从数据中学习规律。', '清晨的阳光照进窗户。', '坚持学习需要合理计划。'] * 16
    conversation = [{'role': 'user', 'content': '你好'}, {'role': 'assistant', 'content': '你好！'}]
    pretrain.write_text(''.join(json.dumps({'text': text}, ensure_ascii=False) + '\n' for text in texts), encoding='utf-8')
    sft.write_text(''.join(json.dumps({'conversations': conversation}, ensure_ascii=False) + '\n' for _ in texts), encoding='utf-8')
    run = work / 'run'
    run.mkdir()
    job = {'project': str(ROOT), 'python': sys.executable, 'work': str(run), 'pretrain': str(pretrain), 'sft': str(sft), 'threads': 2}
    job_path = run / 'job.json'
    job_path.write_text(json.dumps(job), encoding='utf-8')
    subprocess.run([agent, 'start', '--job', job_path], check=True)
    status = wait_state(agent, run, {'running'}, 120)
    while not (run / 'pipeline.pid').exists():
        time.sleep(0.5)
    pipeline_pid = int((run / 'pipeline.pid').read_text().strip())
    subprocess.run(['taskkill', '/PID', str(status['agent_pid']), '/F'], check=True, capture_output=True)
    time.sleep(2)
    subprocess.run([agent, 'start', '--job', job_path], check=True)
    recovered = wait_state(agent, run, {'running'}, 60)
    assert recovered['pipeline_pid'] == pipeline_pid, (recovered, pipeline_pid)
    subprocess.run([agent, 'stop', '--work', run], check=True)
    stopped = wait_state(agent, run, {'stopped'}, 180)
    assert stopped['state'] == 'stopped'
    assert list((run / 'checkpoints').glob('*/latest.json'))
    subprocess.run([agent, 'start', '--job', job_path], check=True)
    complete = wait_state(agent, run, {'complete'}, 240)
    assert complete['state'] == 'complete'
    print(json.dumps({'status': 'ok', 'pipeline_pid_preserved': pipeline_pid, 'recovery': 'passed', 'resume': 'complete'}))


if __name__ == '__main__':
    main()
