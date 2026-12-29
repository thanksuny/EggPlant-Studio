import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    index = (ROOT / 'app' / 'dist' / 'index.html').read_text(encoding='utf-8')
    script = (ROOT / 'app' / 'dist' / 'app.js').read_text(encoding='utf-8')
    tauri = (ROOT / 'app' / 'src-tauri' / 'src' / 'main.rs').read_text(encoding='utf-8')
    agent = (ROOT / 'agent' / 'src' / 'main.rs').read_text(encoding='utf-8')
    for element in ('resource-level', 'resource-value', 'hardware-summary', 'plan-summary', 'device', 'threads'):
        assert f'id="{element}"' in index, element
    for value in ('training_plan', 'resourceLevel', 'hardware-summary', 'plan-summary'):
        assert value in script, value
    for value in ('training_plan', 'resource_plan.json', 'resourceLevel', 'default_resource_level'):
        assert value in tauri, value
    for value in ('resource_level', 'batch_size', 'num_threads', 'device'):
        assert value in agent, value
    subprocess.run(['node', '--check', str(ROOT / 'app' / 'dist' / 'app.js')], check=True, capture_output=True)
    print({'status': 'ok', 'resource_slider': True, 'hardware_preview': True,
           'agent_wiring': True, 'javascript_syntax': True})


if __name__ == '__main__':
    main()
