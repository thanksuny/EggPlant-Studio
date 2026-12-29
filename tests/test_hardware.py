import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.hardware import HardwareProfile, ResourceError, detect_hardware, plan_training, training_report


def cpu_profile():
    return HardwareProfile('CPU', 12, 16384, None, 0, False)


def gpu_profile(vram=4096):
    return HardwareProfile('CPU', 12, 16384, 'GPU', vram, True)


def expect_error(action):
    try:
        action()
        raise AssertionError('Expected resource error')
    except ResourceError:
        pass


def main():
    profile = cpu_profile()
    low = plan_training(profile, 25, pipeline='unified')
    assert (low.device, low.batch_size, low.accumulation_steps, low.effective_batch_size) == ('cpu', 4, 2, 8)
    assert low.num_threads == 2 and low.budget_mib == 1024 and low.estimated_peak_mib == 1000
    assert low.loop_schedule == 'progressive' and low.learning_rate_scale == 1.0
    low_qat = plan_training(profile, 25, pipeline='unified', qat=True)
    assert (low_qat.batch_size, low_qat.accumulation_steps, low_qat.effective_batch_size) == (1, 8, 8)
    assert low_qat.estimated_peak_mib == 990
    for level, threads, budget in ((50, 4, 2048), (75, 6, 3072), (100, 8, 4096)):
        plan = plan_training(profile, level, pipeline='unified', qat=True)
        assert plan.num_threads == threads and plan.budget_mib == budget
        assert plan.batch_size == 8 and plan.accumulation_steps == 1
    manual = plan_training(profile, 50, batch_size=4)
    assert manual.accumulation_steps == 1 and manual.effective_batch_size == 4
    assert manual.learning_rate_scale == 1.0 and manual.loop_schedule == 'full'
    over_budget = plan_training(profile, 50, batch_size=32)
    assert over_budget.over_budget and over_budget.batch_size == 32
    assert over_budget.accumulation_steps == 1 and over_budget.learning_rate_scale == 1.0
    expect_error(lambda: plan_training(cpu_profile(), 25, device='cuda'))
    expect_error(lambda: plan_training(HardwareProfile('CPU', 8, 8192, None, 0, False), 25))
    gpu = gpu_profile()
    balanced = plan_training(gpu, 50)
    assert balanced.device == 'cuda' and balanced.batch_size == 8 and balanced.budget_mib == 1843
    high = plan_training(gpu, 75)
    assert high.batch_size == 16 and high.learning_rate_scale == round(math.sqrt(2), 6)
    maximum = plan_training(gpu, 100)
    assert maximum.batch_size == 32 and maximum.learning_rate_scale == 2.0
    qat = plan_training(gpu, 100, qat=True)
    assert qat.batch_size == 16 and qat.estimated_peak_mib == 2700
    small_gpu = plan_training(gpu_profile(2048), 75, qat=True)
    assert small_gpu.batch_size == 2 and small_gpu.accumulation_steps == 4
    assert small_gpu.effective_batch_size == 8 and small_gpu.learning_rate_scale == 1.0
    fallback = plan_training(gpu_profile(512), 50)
    assert fallback.device == 'cpu' and fallback.reason == 'gpu-memory-insufficient'
    forced_cpu = plan_training(gpu, 50, device='cpu')
    assert forced_cpu.device == 'cpu' and forced_cpu.reason == 'cpu-requested'
    assert plan_training(profile, 50).estimated_peak_mib >= 1188
    assert plan_training(profile, 50, qat=True).estimated_peak_mib >= 1529
    json.dumps(training_report(profile, resource_level=50))
    detected = detect_hardware()
    assert detected.logical_threads > 0 and detected.ram_mib > 0
    output = subprocess.check_output([
        sys.executable, '-m', 'runtime.hardware', '--resource_level', '50', '--pipeline', 'unified', '--qat',
    ], cwd=ROOT, text=True)
    report = json.loads(output)
    assert report['plan']['resource_level'] == 50 and report['plan']['qat']
    print({'status': 'ok', 'cpu_tiers': [25, 50, 75, 100], 'gpu_estimates': [8, 16, 32],
           'manual_batch_compatibility': True, 'detected_device': report['plan']['device'],
           'detected_threads': report['plan']['num_threads']})


if __name__ == '__main__':
    main()
