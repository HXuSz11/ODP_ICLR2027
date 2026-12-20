"""Exercise real ODP optimization on tiny synthetic batches. No benchmark data required."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import train as runner
from datasets.memory_dataset import MemoryDataset
import run


def synthetic_loaders(args, size):
    rng = np.random.RandomState(123)
    counts = runner.class_counts(args)
    result = ([], [], [], list(enumerate(counts)))
    offset = 0
    for n in counts[:args.stop_at_task]:
        for split, copies in enumerate((2, 1, 1)):
            labels = list(range(offset, offset+n)) * copies
            images = rng.randint(0, 256, size=(len(labels), size, size, 3), dtype=np.uint8)
            ds = MemoryDataset({"x": images, "y": labels}, ToTensor())
            result[split].append(DataLoader(ds, batch_size=args.batch_size))
        offset += n
    return result


def check(dataset, module, profile, mode, cpu, epochs, stages, cycle="outer"):
    size = {"tiny": 64, "cifar100": 32, "cub200": 224, "imagenet100": 224}[dataset]
    with tempfile.TemporaryDirectory() as tmp:
        flags = run.arguments(dataset, 10, 0, module, profile, results=tmp, mode=mode,
                              log_every=1 if module == "study" else 0)
        flags += ["--cycle-gradient", cycle, "--stop-at-task", str(stages), "--nepochs", str(epochs), "--batch-size", "16",
                  "--num-workers", "0", "--N", "128", "--eval-batch-size", "16"]
        args, opts, cls = runner.parse_args(flags + (["--cpu"] if cpu else []))
        inputs = synthetic_loaders(args, size)
        stdout = io.StringIO()
        try:
            with contextlib.redirect_stdout(stdout):
                report = runner.train(args, opts, cls, loaders=inputs)
        except Exception:
            print(stdout.getvalue()[-1800:])
            raise
        assert report["tasks_completed"] == stages and 0 <= report["A_last_percent"] <= 100
        path, = Path(tmp).glob("*/summary.json")
        assert json.loads(path.read_text()) == report
        assert np.isfinite(np.loadtxt(path.parent / "results" / "acc_tag.txt")).all()
        if module == "study":
            with (path.parent / "drift_task1_epoch0.csv").open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == args.nc_first_task
            assert all(np.isfinite(float(row["mu_l2"])) for row in rows)
        print("PASS synthetic", dataset, module, profile, mode, cycle, stages, "stages", epochs, "epochs", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", action="store_true", help="Include 224px runs. Requires CUB checkpoint.")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    print("Device:", "cpu" if a.cpu or not torch.cuda.is_available() else torch.cuda.get_device_name(0))
    check("cifar100", "study", "odp", "supplied", a.cpu, 1, 3)
    check("tiny", "study", "odp", "normalized", a.cpu, 1, 3)
    check("cifar100", "base", "odp", "supplied", a.cpu, 2, 2)
    if a.full:
        check("cifar100", "study", "odp", "normalized", a.cpu, 1, 3, cycle="joint")
        check("tiny", "study", "odp", "supplied", a.cpu, 1, 2)
        check("imagenet100", "study", "odp", "supplied", a.cpu, 1, 2)
        check("cub200", "study", "odp", "supplied", a.cpu, 1, 2)
        check("cub200", "study", "gatf", "supplied", a.cpu, 1, 2)
