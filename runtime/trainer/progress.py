import json
import os
import time
from pathlib import Path


class ProgressReporter:
    def __init__(self, path, stage, stage_index, stage_count, epochs, batch_size):
        self.path = Path(path)
        self.stage = stage
        self.stage_index = stage_index
        self.stage_count = max(1, stage_count)
        self.epochs = max(1, epochs)
        self.batch_size = batch_size
        self.last_write = 0.0

    def update(self, epoch, step, steps_per_epoch, loss, learning_rate, force=False):
        if not force and time.monotonic() - self.last_write < 1.0:
            return
        self.last_write = time.monotonic()
        steps_per_epoch = max(1, steps_per_epoch)
        stage_fraction = min(1.0, (epoch + step / steps_per_epoch) / self.epochs)
        overall = min(100.0, (self.stage_index + stage_fraction) / self.stage_count * 100.0)
        payload = {
            'schema_version': 1,
            'stage': self.stage,
            'stage_index': self.stage_index,
            'stage_count': self.stage_count,
            'epoch': epoch + 1,
            'epochs': self.epochs,
            'step': step,
            'steps_per_epoch': steps_per_epoch,
            'samples_seen': step * self.batch_size,
            'loss': loss,
            'learning_rate': learning_rate,
            'stage_percent': stage_fraction * 100.0,
            'overall_percent': overall,
            'updated_at': time.time(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix('.tmp')
        with open(temporary, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)
