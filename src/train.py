"""Train and evaluate Online Drift Projection on a sequence of tasks."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from approach.odp import OnlineDriftProjection
from approach.options import parse_options
from datasets.base_dataset import task_widths
from datasets.data_loader import get_loaders
from datasets.dataset_config import dataset_config
from loggers.exp_logger import MultiLogger
from utils import seed_everything

CLASSES = {"cifar100_icarl": 100, "tiny": 200, "imagenet_subset_kaggle": 100, "cub200": 200}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--approach", choices=("odp", "odp_ptr"), default="odp")
    p.add_argument("--datasets", choices=CLASSES, nargs=1, default=["cifar100_icarl"])
    p.add_argument("--num-tasks", type=int, default=10)
    p.add_argument("--nc-first-task", type=int)
    p.add_argument("--stop-at-task", type=int, default=0, help="Number of stages to run, 0 means all")
    p.add_argument("--nepochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--pin-memory", action="store_true")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=0, help="Index after CUDA_VISIBLE_DEVICES filtering")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--exp-name", default="")
    p.add_argument("--results-path", default="results")
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--check-config", action="store_true", help="Parse options and show split without accessing data")
    p.add_argument("--help-approach", action="store_true", help="Show the ODP training options")
    args, rest = p.parse_known_args(argv)
    opts = parse_options(["--help"] if args.help_approach else rest, refine=args.approach == "odp_ptr")
    count = CLASSES[args.datasets[0]]
    if not 2 <= args.num_tasks <= count:
        p.error("expected between 2 and {} tasks".format(count))
    if args.nc_first_task is None:
        args.nc_first_task = count // args.num_tasks
    if not 1 <= args.nc_first_task <= count - args.num_tasks + 1:
        p.error("invalid first-task size")
    if not 0 <= args.stop_at_task <= args.num_tasks:
        p.error("invalid --stop-at-task")
    if min(args.nepochs, args.eval_batch_size, args.batch_size, opts.S) <= 0 or args.num_workers < 0:
        p.error("invalid number of epochs, workers, batch size or prototype dimension")
    if opts.rotation and args.batch_size < 4:
        p.error("rotation requires --batch-size >= 4")
    if opts.N < 2 or not math.isfinite(opts.kappa) or opts.kappa < 0:
        p.error("require --N >= 2 and finite --kappa >= 0")
    if opts.dwd_mode != "supplied" and (opts.drift_proto_blend or opts.kd_boost_topk):
        p.error("blending and boosting are specific to the supplied implementation")
    if opts.pretrained_net and not opts.use_224:
        p.error("ImageNet-pretrained ResNet-18 requires --use-224")
    if args.datasets == ["cub200"] and not (opts.use_224 and opts.pretrained_net):
        p.error("CUB-200 requires --pretrained-net and --use-224")
    if opts.mixup_alpha or opts.cutmix_alpha:
        p.error("mixup and cutmix must be disabled")
    if opts.log_drift_every < 0:
        p.error("invalid drift snapshot frequency")
    if opts.kd_rampup_fraction < 0 or opts.kd_rampup_fraction > 1:
        p.error("invalid --kd-rampup-fraction")
    if args.seed < 0 or args.seed >= 2**32:
        p.error("seed must fit in an unsigned 32-bit integer")
    return args, opts, OnlineDriftProjection


def class_counts(args):
    return task_widths(CLASSES[args.datasets[0]], args.num_tasks, args.nc_first_task)


def weighted_scores(matrix, counts):
    """Average seen-task accuracies in proportion to the number of seen classes."""
    return np.array([np.average(row[:i+1], weights=counts[:i+1])
                     for i, row in enumerate(matrix)])


def train(args, opts, learner_cls, loaders=None):
    dataset = args.datasets[0]
    device = "cpu"
    if torch.cuda.is_available() and not args.cpu:
        torch.cuda.set_device(args.gpu)
        device = "cuda"
    else:
        print("Running on CPU.")
    name = args.exp_name.rstrip("/\\") or "T{}_seed{}".format(args.num_tasks, args.seed)
    exp = "{}_{}_{}_{}".format(dataset, args.approach, opts.dwd_mode, name)
    if "/" in name or "\\" in name or not name:
        raise ValueError("Use a single experiment name, with --results-path for the directory.")
    results = Path(args.results_path).expanduser()
    base = exp
    attempt = 0
    while True:
        try:
            (results / exp).mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            attempt += 1
            exp = "{}_run{}".format(base, attempt)
    logger = MultiLogger(str(results), exp,
                         loggers=["disk"], save_models=args.save_models)
    config = {**vars(args), **vars(opts), "device": device,
              "dataset_path": str(dataset_config[dataset]["path"])}
    logger.log_args(argparse.Namespace(**config))
    print(json.dumps(config, indent=2, sort_keys=True))
    print("Writing results to", logger.exp_path)
    seed_everything(args.seed)
    learner = learner_cls(args, opts, device, logger)
    seed_everything(args.seed)
    if loaders is None:
        loaders = get_loaders(args.datasets, args.num_tasks, args.nc_first_task, args.batch_size,
                              num_workers=args.num_workers, pin_memory=args.pin_memory, validation=0.1)
    train_loaders, val, test, taskcla = loaders
    counts = [int(n) for _, n in taskcla]
    if counts != class_counts(args):
        raise ValueError("Unexpected class split: {} (expected {})".format(counts, class_counts(args)))
    print("Classes per task", counts)
    order = train_loaders[0].dataset.class_indices
    if order is not None:
        order = [int(c) for c in order]
        if dataset == "imagenet_subset_kaggle":
            order = [dataset_config[dataset]["lbl_order"][i] for i in order]
        split = {"class_order": order, "class_counts": counts,
                 "train_sizes": [len(dl.dataset) for dl in train_loaders],
                 "validation_sizes": [len(dl.dataset) for dl in val],
                 "test_sizes": [len(dl.dataset) for dl in test]}
        Path(logger.exp_path, "split.json").write_text(json.dumps(split, indent=2)+"\n", encoding="utf8")
    tasks = args.stop_at_task or args.num_tasks
    # Preserve the dataset transforms and never use test images for training or drift logging.
    evaluate = [DataLoader(dl.dataset, batch_size=args.eval_batch_size, shuffle=False,
                           num_workers=args.num_workers, pin_memory=args.pin_memory) for dl in test[:tasks]]
    acc = {key: np.zeros((tasks, tasks)) for key in ("taw", "tag")}
    seed_everything(args.seed)
    for t in range(tasks):
        print("Task", t, flush=True)
        past_val = val[:t] if opts.log_drift_every else None
        learner.train(t, train_loaders[t], val[t], all_val_loader=past_val)
        train_loaders[t] = None
        if not torch.isfinite(learner.means).all() or not torch.isfinite(learner.covs_inverted).all():
            raise FloatingPointError("Non-finite class statistics after task {}".format(t))
        for u in range(t+1):
            _, taw, tag = learner.eval(u, evaluate[u])
            acc["taw"][t, u], acc["tag"][t, u] = taw, tag
            print("Test task {}   TAw {:.2%}   TAg {:.2%}".format(u, taw, tag))
            for kind, value in (("taw", taw), ("tag", tag)):
                logger.log_scalar(task=t, iter=u, name="acc_" + kind, group="test", value=100*value)
        for key, matrix in acc.items():
            logger.log_result(matrix[:t+1, :t+1], name="acc_" + key, step=t)
            logger.log_result(weighted_scores(matrix[:t+1], counts), name="wavg_accs_" + key, step=t)
        scores = weighted_scores(acc["tag"][:t+1], counts)
        report = {"tasks_completed": t+1, "class_counts": counts[:t+1],
                  "A_last_percent": float(100*scores[-1]), "A_inc_percent": float(100*scores.mean()),
                  "task_agnostic_percent": (100*scores).tolist(), "seed": args.seed}
        print(json.dumps(report), flush=True)
        Path(logger.exp_path, "summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
        if args.save_models:
            logger.save_model({"encoder": learner.model.state_dict(), "means": learner.means,
                               "covariances": learner.covs, "inverse_covariances": learner.covs_inverted,
                               "counts": counts[:t+1], "heads": learner.heads.state_dict(),
                               "config": config}, task=t)
    return report


def main(argv=None):
    start = time.time()
    args, opts, learner_cls = parse_args(argv)
    if args.check_config:
        print(json.dumps({**vars(args), **vars(opts), "class_counts": class_counts(args)}, indent=2))
        return
    train(args, opts, learner_cls)
    print("Elapsed: {:.1f} min".format((time.time() - start) / 60))


if __name__ == "__main__":
    main()
