"""FACIL-style disk logging without redirecting the process-wide streams."""
import json
from pathlib import Path

import numpy as np
import torch

from loggers.exp_logger import ExperimentLogger


class Logger(ExperimentLogger):
    def __init__(self, log_path, exp_name, begin_time=None):
        super().__init__(log_path, exp_name, begin_time)
        self.root = Path(self.exp_path)
        for folder in ("results", "models"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)

    def log_scalar(self, task, iter, name, value, group=None, curtime=None):
        record = dict(task=task, iter=iter, name=name, value=value, group=group)
        with (self.root / "metrics.jsonl").open("a", encoding="utf8") as f:
            f.write(json.dumps(record)+"\n")

    def log_args(self, args):
        (self.root / "args.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True)+"\n",
                                            encoding="utf8")

    def log_result(self, array, name, step):
        np.savetxt(self.root / "results" / (name+".txt"), array, fmt="%.8f", delimiter="\t")

    def save_model(self, state_dict, task):
        torch.save(state_dict, self.root / "models" / ("task{}.ckpt".format(task)))
