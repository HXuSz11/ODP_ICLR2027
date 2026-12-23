<p align="center">
  <img src="docs/odp.svg" width="166" alt="ODP">
</p>

<h1 align="center">Adaptive Distillation via Online Drift Projection<br> for Exemplar-Free Class-Incremental Learning</h1>

<p align="center">
  <strong>Accepted at ICLR 2027</strong><br>
  Hongye Xu &nbsp;·&nbsp; Bartosz Krawczyk<br>
  <sub>Chester F. Carlson Center for Imaging Science, Rochester Institute of Technology</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.33767"><strong>Paper on arXiv</strong></a> &nbsp;·&nbsp;
  <a href="https://openreview.net/forum?id=1kI6KlrEh1">OpenReview</a> &nbsp;·&nbsp;
  <a href="#how-odp-works">Method</a> &nbsp;·&nbsp;
  <a href="docs/odp-demo.html">Interactive figure</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="DATASETS.md">Datasets</a> &nbsp;·&nbsp;
  <a href="#code-guide">Code guide</a>
</p>

**Which old classes should receive more weight during distillation?** As an encoder learns new classes, some old classes shift farther than others in feature space. Online Drift Projection (ODP) estimates these shifts from cached class means, without replaying old images.

<p align="center">
  <a href="docs/motivation.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/motivation-dark.png">
      <img src="docs/motivation.png" width="850" alt="Three cached means move by different amounts. Uniform distillation gives each class the same weight. ODP assigns the largest coefficient to the orange triangle, which moves farthest.">
    </picture>
  </a>
</p>

**Follow the orange triangle.** Its arrow is the longest, so Class 3 receives the largest distillation coefficient. The gray bars show uniform weighting. The teal bars show how ODP redistributes that weight across the three classes.

> **[Try the interactive figure](docs/odp-demo.html)** · Download the HTML file and open it locally. Drag a filled marker, adjust the sigmoid sharpness, or select **Equal drift**. The three classes are illustrative. No dataset or Python installation is needed.

## How ODP works

The same forward projector serves two purposes. **During training**, ODP projects each old class mean to estimate drift. **At task end**, it projects samples from each cached Gaussian to update the class statistics.

<p align="center">
  <a href="docs/odp-method.png">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/odp-method-dark.png">
      <img src="docs/odp-method.png" width="900" alt="Two encoders process current images. Maps A and D align their features. Displacements under A weight old-class distillation. At task end, A transports samples from cached Gaussians to update the classifier.">
    </picture>
  </a>
</p>

1. **Align the feature spaces.** The frozen teacher and trainable student encode the same current image. The forward map $A$ learns to project old features into the new space. The inverse map $D$ goes the other way. Cycle consistency encourages a round trip to recover the starting features.
2. **Weight the old-class loss.** For each cached mean $\mu_c$, ODP estimates drift as $\delta_c = \lVert A(\mu_c)-\mu_c\rVert_2$. Drift-weighted distillation (DWD) uses these distances to scale the contribution of each old class to the teacher–student cross-entropy.
3. **Refresh the classifier.** ODP estimates each old class’s new mean and covariance from the projected samples. It combines them with statistics from new classes. At inference, a query (★) is classified by Mahalanobis distance across all seen classes, without a task ID.

<details>
<summary><b>From displacement to the distillation loss</b></summary>

Let $\mathcal C$ contain the old classes. Scale each displacement by the largest one, apply a sigmoid with sharpness $\kappa$, and divide by the mean score.

$$
s_c = \sigma\!\left(\kappa\frac{\delta_c}{\max_{j\in\mathcal C}\delta_j+\epsilon}\right),
\qquad
w_c = \frac{|\mathcal C|\,s_c}{\sum_{j\in\mathcal C}s_j}.
$$

The weights have mean one and are detached from the gradient computation. For a current image $x$, let $p^T$ and $q^S$ denote the teacher and student probabilities over old classes at the same temperature. The contribution of this image is

$$
\mathcal L_{\mathrm{DWD}}(x) = -\sum_{c\in\mathcal C} w_c\,p^T_c(x)\log q^S_c(x).
$$

At equal displacement, every coefficient is one. For a nonlinear projector, the projected mean $A(\mu_c)$ can differ from the mean of projected samples. This is why the two stages use different inputs to $A$.

</details>

## Quick start

Use Python 3.10 and a compatible PyTorch and torchvision pair. The commands below use CUDA 12.6.

```bash
conda create -n odp python=3.10 -y
conda activate odp
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

Run from the repository root. The first command checks the configuration without loading any images. For training, follow the [dataset setup](DATASETS.md) and point `DATA_ROOT` at your data directory.

```bash
python scripts/run.py cifar100 --tasks 10 --dwd-mode normalized --cycle-gradient joint --check-config

export DATA_ROOT=/path/to/datasets
python scripts/run.py cifar100 --tasks 10 --dwd-mode normalized --cycle-gradient joint --seed 0 --log-drift-every 0
```

### Dataset launchers

Each script name gives the number of tasks followed by the number of classes per task. Click a filename to inspect the launcher.

| Dataset | 10 tasks | 20 tasks | ResNet-18 |
| --- | --- | --- | --- |
| CIFAR-100 | [`cifar100_10x10`](scripts/cifar100_10x10_odp.sh) | [`cifar100_20x5`](scripts/cifar100_20x5_odp.sh) | 32 × 32 · scratch |
| Tiny ImageNet | [`tiny_10x20`](scripts/tiny_10x20_odp.sh) | [`tiny_20x10`](scripts/tiny_20x10_odp.sh) | 64 × 64 · scratch |
| ImageNet-100 | [`imagenet100_10x10`](scripts/imagenet100_10x10_odp.sh) | [`imagenet100_20x5`](scripts/imagenet100_20x5_odp.sh) | 224 × 224 · scratch |
| CUB-200 | [`cub200_10x20`](scripts/cub200_10x20_odp.sh) | [`cub200_20x10`](scripts/cub200_20x10_odp.sh) | 224 × 224 · pretrained |

<details>
<summary><b>CUB-200 weights, multiple seeds and Windows</b></summary>

Only CUB-200 requires the ImageNet-pretrained torchvision ResNet-18 weights. Set `RESNET18_WEIGHTS` to a local checkpoint, put `resnet18-f37072fd.pth` in the repository root, or use the Torch Hub checkpoint cache.

```bash
export RESNET18_WEIGHTS=/path/to/resnet18-f37072fd.pth
python scripts/run.py cub200 --tasks 20 --dwd-mode normalized --cycle-gradient joint
```

To populate the cache once from torchvision, run the following command with network access.

```bash
python -c "from torchvision.models import ResNet18_Weights as W; W.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)"
```

The Bash launchers run seeds sequentially. `GPU` sets the visible device, `RESULTS` sets the output root, and `--seed` overrides `SEEDS`.

```bash
GPU=0 SEEDS="0 1 2 3 4" RESULTS=./results bash scripts/tiny_10x20_odp.sh --dwd-mode normalized --cycle-gradient joint
```

For Windows PowerShell, use the Python launcher directly.

```powershell
$env:DATA_ROOT = "D:/datasets"
$env:GPU = "0"
python scripts/run.py imagenet100 --tasks 10 --dwd-mode normalized --cycle-gradient joint --num-workers 0
```

</details>

<details>
<summary><b>Installation checks and saved files</b></summary>

```bash
python -m unittest discover -s tests -v
python tests/smoke.py
python tests/smoke.py --full
```

These checks use synthetic inputs. The full smoke test also loads the CUB checkpoint. For a short run on your own data, append `--stop-at-task 2 --nepochs 2 --num-workers 0` to a training command.

Each run creates a separate folder under `results/`. Use `--exp-name` to label a run.

- `args.json` and `split.json` record the configuration, class order and split sizes.
- `metrics.jsonl`, `summary.json` and `results/*.txt` contain the per-task logs and accuracy matrices.
- `--save-models` saves the encoder, heads and class statistics for evaluation.
- `--log-drift-every 10` writes a diagnostic CSV every ten epochs during training. It measures displacement on held-out validation images. Those images do not provide the training weights.

</details>

## Code guide

Start with [`OnlineDriftProjection.train`](src/approach/odp.py). It follows one task from the frozen teacher to the updated classifier.

| Step | Where to look |
| --- | --- |
| Configure a run and split classes into tasks | [Presets](scripts/run.py) · [Training and evaluation](src/train.py) · [Task splits](src/datasets/base_dataset.py) |
| Learn the forward and inverse maps | [`distill_bidirectional`](src/approach/losses.py) · [CUB stabilization](src/approach/cub_stability.py) |
| Turn prototype displacement into class weights | [`_compute_class_drift_weights`](src/approach/losses.py) · [`class_weights`](src/approach/odp_utils.py) |
| Combine supervision, alignment and drift-weighted distillation | [`batch_objective`](src/approach/losses.py) |
| Transport old Gaussians, add new classes and predict | [`PrototypeBank`](src/approach/prototypes.py) |

See the [training protocol](PROTOCOL.md) for dataset settings, optional projector refinement and drift diagnostics. Run `python src/train.py --help-approach` for the full list of method options.

## Citation

```bibtex
@inproceedings{xu2027odp,
  title     = {Adaptive Distillation via Online Drift Projection for Exemplar-Free Class-Incremental Learning},
  author    = {Xu, Hongye and Krawczyk, Bartosz},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.33767}
}
```

## Acknowledgments

This implementation builds on [AdaGauss](https://github.com/grypesc/AdaGauss), [FACIL](https://github.com/mmasana/FACIL) and the shared GATF framework. ODP uses BiCyc’s bidirectional alignment and cycle consistency to learn the feature maps.
