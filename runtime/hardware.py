import argparse
import ctypes
from dataclasses import asdict, dataclass
import json
import math
import os
import platform
import shutil
import subprocess

import torch


@dataclass(frozen=True)
class HardwareProfile:
    cpu: str
    logical_threads: int
    ram_mib: int
    gpu: str | None
    vram_mib: int
    cuda_available: bool


@dataclass(frozen=True)
class TrainingPlan:
    device: str
    pipeline: str
    qat: bool
    resource_level: int
    batch_size: int
    accumulation_steps: int
    effective_batch_size: int
    num_threads: int
    max_seq_len: int
    learning_rate_scale: float
    loop_schedule: str
    estimated_peak_mib: int
    budget_mib: int
    reason: str
    estimate_only: bool = True
    over_budget: bool = False


class ResourceError(ValueError):
    pass


def system_ram_mib():
    if os.name == 'nt':
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ('length', ctypes.c_ulong), ('memory_load', ctypes.c_ulong),
                ('total_physical', ctypes.c_ulonglong), ('available_physical', ctypes.c_ulonglong),
                ('total_page_file', ctypes.c_ulonglong), ('available_page_file', ctypes.c_ulonglong),
                ('total_virtual', ctypes.c_ulonglong), ('available_virtual', ctypes.c_ulonglong),
                ('available_extended_virtual', ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ResourceError('Unable to read system memory')
        return status.total_physical // 2**20
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') // 2**20
    except (AttributeError, OSError, ValueError) as error:
        raise ResourceError('Unable to read system memory') from error


def detect_physical_gpu():
    executable = shutil.which('nvidia-smi')
    if executable:
        try:
            output = subprocess.run([
                executable, '--query-gpu=name,memory.total', '--format=csv,noheader,nounits',
            ], capture_output=True, text=True, check=True, timeout=3).stdout
            name, memory = output.splitlines()[0].rsplit(',', 1)
            return name.strip(), int(float(memory.strip()))
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    if os.name == 'nt':
        script = ('Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | '
                  'ConvertTo-Json -Compress')
        try:
            output = subprocess.run([
                'powershell.exe', '-NoProfile', '-Command', script,
            ], capture_output=True, text=True, check=True, timeout=5).stdout
            records = json.loads(output)
            if isinstance(records, dict):
                records = [records]
            record = next((item for item in records if 'nvidia' in item.get('Name', '').lower()), records[0])
            return record['Name'], int(record.get('AdapterRAM') or 0) // 2**20
        except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError, TypeError):
            pass
    return None


def detect_hardware():
    try:
        logical_threads = len(os.sched_getaffinity(0))
    except AttributeError:
        logical_threads = os.cpu_count() or 1
    gpu = None
    vram_mib = 0
    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        properties = torch.cuda.get_device_properties(0)
        gpu = properties.name
        vram_mib = properties.total_memory // 2**20
    else:
        physical_gpu = detect_physical_gpu()
        if physical_gpu:
            gpu, vram_mib = physical_gpu
    return HardwareProfile(
        cpu=os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor() or platform.machine(),
        logical_threads=logical_threads,
        ram_mib=system_ram_mib(),
        gpu=gpu,
        vram_mib=vram_mib,
        cuda_available=cuda_available,
    )


def memory_parameters(device, qat):
    if device == 'cuda':
        return (1100, 100) if qat else (900, 80)
    return (900, 90) if qat else (720, 70)


def estimate_peak_mib(device, batch_size, qat):
    base, per_sample = memory_parameters(device, qat)
    return base + per_sample * batch_size


def plan_training(profile, resource_level=50, pipeline='standard', qat=False, device='auto',
                  batch_size=None, accumulation_steps=None, num_threads=None):
    if resource_level not in (25, 50, 75, 100):
        raise ResourceError('resource_level must be 25, 50, 75 or 100')
    if pipeline not in ('standard', 'unified'):
        raise ResourceError('pipeline must be standard or unified')
    if device not in ('auto', 'cpu', 'cuda'):
        raise ResourceError('device must be auto, cpu or cuda')
    if batch_size is not None and batch_size < 1:
        raise ResourceError('batch_size must be positive')
    if accumulation_steps is not None and accumulation_steps < 1:
        raise ResourceError('accumulation_steps must be positive')
    if num_threads is not None and num_threads < 1:
        raise ResourceError('num_threads must be positive')
    if device == 'cuda' and not profile.cuda_available:
        raise ResourceError('CUDA was requested but is unavailable')
    reason = ''
    if device == 'auto':
        if profile.cuda_available and profile.vram_mib >= estimate_peak_mib('cuda', 1, qat):
            device = 'cuda'
            reason = 'cuda-available'
        else:
            device = 'cpu'
            reason = 'gpu-memory-insufficient' if profile.cuda_available else 'no-compatible-gpu'
    elif device == 'cpu':
        reason = 'cpu-requested'
    else:
        reason = 'cuda-requested'
    if device == 'cuda':
        budget = math.floor(profile.vram_mib * resource_level * 0.9 / 100)
        candidates = (32, 16, 8, 4, 2, 1)
    else:
        budget = math.floor(profile.ram_mib * resource_level * 0.25 / 100)
        candidates = (8, 4, 2, 1)
    manual_batching = batch_size is not None or accumulation_steps is not None
    if batch_size is None:
        batch_size = next((size for size in candidates if estimate_peak_mib(device, size, qat) <= budget), None)
        if batch_size is None:
            minimum = estimate_peak_mib(device, 1, qat)
            raise ResourceError(f'Resource budget {budget} MiB is below the estimated minimum {minimum} MiB')
    estimated_peak = estimate_peak_mib(device, batch_size, qat)
    if estimated_peak > budget and not manual_batching:
        raise ResourceError(f'Estimated peak {estimated_peak} MiB exceeds resource budget {budget} MiB')
    if accumulation_steps is None:
        accumulation_steps = 1 if manual_batching else max(1, 8 // batch_size)
    effective_batch = batch_size * accumulation_steps
    threads = num_threads or min(8, profile.logical_threads,
                                max(1, math.ceil(profile.logical_threads * resource_level * 2 / 300)))
    scale = 1.0 if manual_batching else math.sqrt(effective_batch / 8)
    return TrainingPlan(
        device=device,
        pipeline=pipeline,
        qat=qat,
        resource_level=resource_level,
        batch_size=batch_size,
        accumulation_steps=accumulation_steps,
        effective_batch_size=effective_batch,
        num_threads=threads,
        max_seq_len=128,
        learning_rate_scale=round(scale, 6),
        loop_schedule='progressive' if pipeline == 'unified' else 'full',
        estimated_peak_mib=estimated_peak,
        budget_mib=budget,
        reason=reason,
        over_budget=estimated_peak > budget,
    )


def training_report(profile=None, **options):
    profile = profile or detect_hardware()
    return {'hardware': asdict(profile), 'plan': asdict(plan_training(profile, **options))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resource_level', type=int, default=50)
    parser.add_argument('--pipeline', choices=('standard', 'unified'), default='standard')
    parser.add_argument('--qat', action='store_true')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--batch_size', type=int)
    parser.add_argument('--accumulation_steps', type=int)
    parser.add_argument('--num_threads', type=int)
    parser.add_argument('--pretty', action='store_true')
    args = parser.parse_args()
    options = vars(args)
    pretty = options.pop('pretty')
    print(json.dumps(training_report(**options), ensure_ascii=False, indent=2 if pretty else None))


if __name__ == '__main__':
    main()
