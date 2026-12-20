# Training protocol

[`scripts/run.py`](scripts/run.py) configures a shared [ODP learner](src/approach/odp.py) for four datasets. Each preset uses 10 or 20 equally sized tasks and seed 0 unless overridden. The [dataset guide](DATASETS.md) describes the required files.

## Dataset presets

| Setting | CIFAR-100 | Tiny ImageNet | ImageNet-100 | CUB-200 default | CUB-200 GATF profile |
| --- | --- | --- | --- | --- | --- |
| Stem / input | Small / 32 | Small / 64 | Standard / 224 | Standard / 224 | Standard / 224 |
| ImageNet weights | No | No | No | Yes | Yes |
| Classes per task, T=10 or 20 | 10 or 5 | 20 or 10 | 10 or 5 | 20 or 10 | 20 or 10 |
| Prototype dimension | 64 | 64 | 64 | 64 | 32 |
| Bidirectional / cycle / KD coefficients | 5 / 1 / 5 | 5 / 1 / 5 | 5 / 1 / 5 | 5 / 1 / 5 | 0.5 / 0.5 / 5 |
| Pairwise term | 0.05 | 0.05 | 0.05 | Off | Off |
| Task-0 feature perturbation | Off | Off | Off | On | On |
| Drift snapshot interval in epochs | 10 | Off | Off | Off | Off |

Use `--nc-first-task` for an uneven split. For example, `python scripts/run.py tiny --tasks 10 --nc-first-task 10` allocates 10 classes to the first task, 22 to the second and 21 to each remaining task. For the alternative 32-dimensional CUB configuration, pass `--cub-profile gatf`.

## Optimization

All presets use a ResNet-18 encoder, MLP projectors, cross-entropy and four rotations on the initial task. SGD runs for 200 epochs per task with a batch size of 256, momentum 0.9 and weight decay 0.0005. The initial learning rate is 0.1 and drops by a factor of ten at epochs 60, 120 and 180. On the three datasets trained from scratch, subsequent tasks start at 0.01. Features are detached for the first 1% of epochs to warm up the classifier.

Distillation uses temperature 2 and ramps up over the first 30% of training. Prototype contrast uses weight 1, margin 0.5 and the five nearest old classes. Use `--cycle-gradient joint` for the round-trip reconstruction loss in Eq. (5), where gradients pass through both maps. With `--cycle-gradient outer` each reconstruction updates only its outer map. Both routes detach the targets.

**Pretrained CUB-200.** The [stability module](src/approach/cub_stability.py) uses a backbone rate of 0.01. The final bottleneck bias shares the head rate of 0.1. Both projector groups use 0.05 and weight decay 0.0001. Mixup and CutMix are disabled. On task 0, the classifier receives detached features perturbed by 0.5 along the normalized cross-entropy gradient. The perturbed loss and gradient-norm penalty each have coefficient 1. This branch updates only the classifier.

## Task boundaries

ODP uses the jointly trained projector for transport. Each old Gaussian supplies 10,000 feature samples by default. [PrototypeBank](src/approach/prototypes.py) projects them and stores their sample mean and covariance. New-class statistics use current training images and their horizontal flips. For inference, the learner regularizes a copy of each covariance, normalizes it to a correlation matrix and caches its inverse. Evaluation uses a batch size of 512.

Use `--adapt-train` to refine the projector on current images for half the task epochs before transport. For the alternative refinement schedule, `--module base` selects `odp_ptr`. This schedule runs validation once at epoch index 9, disables drift snapshots and keeps the joint-training projector for future drift estimates. The regular schedule validates every ten epochs.

## Controls and diagnostics

For matched runs, hold the seed, task order, temperature and projection settings fixed. Uniform weighting keeps the distillation term active. Permutation preserves the weight multiset and fixes the class assignment within each task.

```bash
for mode in normalized uniform permuted; do
  python scripts/run.py tiny --tasks 10 --seed 0 --dwd-mode "$mode" --kappa 1 --cycle-gradient joint
done
```

The learner discards each completed training loader. With `--log-drift-every 10`, it measures displacement from the previous cache using held-out validation images every ten epochs. These measurements never supply training weights. File names use zero-based task and epoch indices. Use `--log-drift-every 0` to disable this analysis.

[Offline tests](tests) cover the eight schedules, data splits, gradient paths, CUB checkpoint loading, transport, inference and drift logging. They use synthetic inputs and do not measure benchmark performance.
