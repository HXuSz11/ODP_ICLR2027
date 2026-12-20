"""Cross-platform ODP presets. Examples in README.md."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDY = "odp"
BASE = "odp_ptr"
# framework key, classes, default drift snapshot period
DATASETS = {
    "cifar100": ("cifar100_icarl", 100, 10),
    "tiny": ("tiny", 200, 0),
    "imagenet100": ("imagenet_subset_kaggle", 100, 0),
    "cub200": ("cub200", 200, 0),
}


def arguments(dataset, tasks, seed, module="study", cub_profile="odp", first=None,
              log_every=None, results="results", name=None, mode="supplied"):
    key, classes, period = DATASETS[dataset]
    nc = classes // tasks if first is None else first
    cub = dataset == "cub200"
    reference = cub and cub_profile == "gatf"
    if not cub and cub_profile != "odp":
        raise ValueError("--cub-profile only applies to CUB-200")
    if name is None:
        name = "T{}_first{}_seed{}".format(tasks, nc, seed)
        if cub:
            name += "_S32" if reference else "_S64"
    command = [
        "--approach", STUDY if module == "study" else BASE,
        "--datasets", key, "--num-tasks", str(tasks), "--nc-first-task", str(nc),
        "--nepochs", "200", "--batch-size", "256", "--seed", str(seed),
        "--criterion", "ce", "--distiller", "mlp", "--adapter", "mlp",
        "--classifier", "bayes", "--S", "32" if reference else "64",
        "--lamb", "5", "--lr", "0.1", "--weight-decay", "5e-4", "--normalize", "--rotation",
        "--distillation", "projected_bi", "--lambda-bi", "0.5" if reference else "5",
        "--lambda-cycle", "0.5" if reference else "1", "--lambda-iso", "0",
        "--aux-logit-kd", "--aux-logit-kd-weight", "5", "--aux-logit-kd-tau", "2",
        "--kd-rampup-fraction", "0.3", "--drift-scale", "1.0", "--drift-momentum", "0.5",
        "--proto-contrast", "--proto-contrast-weight", "1", "--proto-contrast-margin", "0.50",
        "--proto-contrast-topk", "5", "--dwd-mode", mode,
        "--exp-name", name, "--results-path", results,
    ]
    if dataset in ("imagenet100", "cub200"):
        command.append("--use-224")
    if cub:
        command += [
            "--pretrained-net", "--lr-backbone", "0.01", "--lambda-pair", "0",
            "--rho-ce", "0.5", "--lambda-fp-ce", "1", "--mixup-alpha", "0",
            "--cutmix-alpha", "0", "--fp-use-grad-norm", "--lambda-fp-gn", "1",
            "--DA-lr", "0.05", "--DA-wd", "1e-4",
        ]
    else:
        command += ["--pair-preserve", "--lambda-pair", "0.05"]
    if module == "study":
        command += ["--no-adapt-train", "--log-drift-every", str(period if log_every is None else log_every)]
    elif log_every:
        raise ValueError("Drift snapshots require --module study")
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--tasks", type=int, choices=(10, 20), default=10)
    parser.add_argument("--module", choices=("study", "base"), default="study")
    parser.add_argument("--cub-profile", choices=("odp", "gatf"), default="odp")
    parser.add_argument("--nc-first-task", type=int)
    parser.add_argument("--log-drift-every", type=int)
    parser.add_argument("--dwd-mode", choices=("supplied", "normalized", "uniform", "permuted"),
                        default="supplied")
    parser.add_argument("--results-path", default=os.environ.get("RESULTS", str(ROOT / "results")))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--exp-name")
    parser.add_argument("--print-only", action="store_true", help="Print the training command without importing torch")
    args, extra = parser.parse_known_args(argv)
    env = os.environ.copy()
    if "GPU" in env:
        env["CUDA_VISIBLE_DEVICES"] = env["GPU"]
    env.setdefault("PYTHONUTF8", "1")
    raw_seeds = env.get("SEEDS", env.get("SEED", "0"))
    seeds = [args.seed] if args.seed is not None else [int(s) for s in raw_seeds.replace(",", " ").split()]
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error("supply at least one seed and avoid duplicate seeds")
    if any(s.split("=")[0] in {"--num-tasks", "--datasets", "--approach"} for s in extra):
        parser.error("select the dataset, --tasks and --module in the preset launcher")
    for seed in seeds:
        name = args.exp_name
        if name and len(seeds) > 1:
            name += "_seed{}".format(seed)
        try:
            flags = arguments(args.dataset, args.tasks, seed, args.module, args.cub_profile,
                              args.nc_first_task, args.log_drift_every, args.results_path, name, args.dwd_mode)
        except ValueError as exc:
            parser.error(str(exc))
        command = [sys.executable, str(ROOT / "src" / "train.py"), *flags, *extra]
        if args.print_only:
            print(shlex.join(command))
        else:
            # Relative dataset, checkpoint and result paths always refer to the caller's directory.
            result = subprocess.run(command, env=env)
            if result.returncode:
                raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
