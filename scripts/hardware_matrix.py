import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.hardware import HardwareProfile, ResourceError, plan_training


def main():
    profiles = {
        'cpu-8gb': HardwareProfile('12-thread CPU', 12, 8192, None, 0, False),
        'cpu-16gb': HardwareProfile('12-thread CPU', 12, 16384, None, 0, False),
        'cpu-32gb': HardwareProfile('12-thread CPU', 12, 32768, None, 0, False),
        'cuda-2gb': HardwareProfile('12-thread CPU', 12, 16384, 'CUDA GPU', 2048, True),
        'cuda-4gb': HardwareProfile('12-thread CPU', 12, 16384, 'CUDA GPU', 4096, True),
        'cuda-8gb': HardwareProfile('12-thread CPU', 12, 16384, 'CUDA GPU', 8192, True),
    }
    matrix = {}
    for name, profile in profiles.items():
        matrix[name] = {}
        for level in (25, 50, 75, 100):
            try:
                plan = plan_training(profile, level, pipeline='unified', qat=True)
                value = {
                    'device': plan.device,
                    'batch_size': plan.batch_size,
                    'accumulation_steps': plan.accumulation_steps,
                    'effective_batch_size': plan.effective_batch_size,
                    'num_threads': plan.num_threads,
                    'estimated_peak_mib': plan.estimated_peak_mib,
                    'budget_mib': plan.budget_mib,
                    'learning_rate_scale': plan.learning_rate_scale,
                }
            except ResourceError as error:
                value = {'status': 'unavailable', 'reason': str(error)}
            matrix[name][str(level)] = value
    report = {
        'status': 'computed-estimates',
        'scenario': '16.65M model, FP32 master weights, sequence length 128, unified progressive QAT',
        'calibration': {
            'cpu_fp32_batch8_peak_mib': 1231,
            'cpu_fast4_batch8_peak_mib': 916,
            'cpu_qat_batch8_peak_mib': 1529,
            'cpu_fp32_batch8_estimate_mib': 1280,
            'cpu_qat_batch8_estimate_mib': 1620,
            'cuda_measured': False,
        },
        'results': matrix,
    }
    output = ROOT / 'manifests' / 'hardware-tiers-v1.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'status': 'ok', 'output': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
