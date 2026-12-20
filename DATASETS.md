# Dataset setup

Set `DATA_ROOT` before starting Python. It defaults to `data/` in this project. You only need the dataset selected by the experiment script. Each override in this table points directly to the corresponding dataset directory and takes precedence over `DATA_ROOT`.

| Dataset | `--datasets` key | Directory under `DATA_ROOT` | Override |
| --- | --- | --- | --- |
| CIFAR-100 | `cifar100_icarl` | `cifar100/` | `CIFAR100_ROOT` |
| Tiny ImageNet | `tiny` | `tiny-imagenet-200/` | `TINY_ROOT` |
| ImageNet-100 | `imagenet_subset_kaggle` | `imagenet1k/` | `IMAGENET100_ROOT` |
| CUB-200-2011 | `cub200` | `CUB_200_2011/` | `CUB200_ROOT` |

```bash
export DATA_ROOT=/mnt/datasets
export IMAGENET100_ROOT=/mnt/imagenet/ILSVRC2012
```

## CIFAR-100

Torchvision looks for `cifar-100-python/{train,test,meta}` under the dataset directory. Its download option is enabled, so provide a complete extracted copy for offline use. The fixed iCaRL permutation in [dataset_config.py](src/datasets/dataset_config.py) starts with `68, 56, 78, 8, 23`.

## Tiny ImageNet

Use the original archive layout or the class folders used by the reference framework.

```text
tiny-imagenet-200/
    train/<wnid>/images/*.JPEG
    val/images/*.JPEG
    val/val_annotations.txt
```

The grouped layout stores images under `train/<wnid>/` and `val/<wnid>/`. The loader uses all 200 classes, assigns base IDs by sorting training folder names and applies a NumPy permutation seeded by `--seed`. The labeled validation split provides the final evaluation set. Both splits are loaded into RAM.

## ImageNet-100

The folder loader takes the 100 WordNet IDs in `dataset_config["imagenet_subset_kaggle"]["lbl_order"]`, in that exact order. Either a full tree or just these 100 classes works. Each split must include every selected ID. Other classes are ignored.

```text
imagenet1k/
    train/<wnid>/*.JPEG
    val/<wnid>/*.JPEG
```

The loader also recognizes `data/train/` and `data/val/`. To use flat validation files or preserve a specific sample order, supply **both** `imagenet100_train.txt` and `imagenet100_val.txt` in the dataset directory. These lists take precedence over the folder scan. Generic `train.txt` and `test.txt` are ignored. Each UTF-8 line ends with a space and the zero-based position of the class in `lbl_order`. Paths can be absolute or relative to the dataset directory. For example, two rows of the training list could be

```text
train/n03710193/example_1.JPEG 0
train/n03089624/example_2.JPEG 1
```

Use the same mapping for validation. Check that each numeric label corresponds to the correct WordNet ID when supplying lists. The loader checks label coverage but cannot infer the class of an arbitrary filename.

## CUB-200-2011

Keep the official metadata beside the `images/` folder.

```text
CUB_200_2011/
    images/<species>/*.jpg
    images.txt
    image_class_labels.txt
    train_test_split.txt
```

The loader joins the three files by image ID. It uses the official split indicator (`1` for training and `0` for testing), subtracts one from the original species labels and follows classes 0 through 199 in order. ImageNet and CUB paths are held in memory. Neither loader writes to the dataset directory.

## Task splits and preprocessing

By default, the training entry point reserves approximately 10% of each training class for internal validation, rounded to the nearest image. The official test images or labeled validation images remain separate for evaluation. The seed controls this holdout. The reference folder loaders retain filesystem enumeration order within classes, so moving files between systems can change the sampled holdout even with the same seed.

| Dataset | Training transforms before normalization | Evaluation transforms before normalization |
| --- | --- | --- |
| CIFAR-100 | Random 32 × 32 crop with 4-pixel padding, horizontal flip, TrivialAugmentWide | Native 32 × 32 |
| Tiny ImageNet | Random 64 × 64 crop with 8-pixel padding, horizontal flip | Native 64 × 64 |
| ImageNet-100 and CUB-200 | Random resized 224 × 224 crop, horizontal flip | Resize shorter side to 256, center crop to 224 × 224 |

The active transforms in [data_loader.py](src/datasets/data_loader.py) use RGB means `(0.5071, 0.4867, 0.4408)` and standard deviations `(0.2675, 0.2565, 0.2761)` for CIFAR-100. The other three datasets use `(0.485, 0.456, 0.406)` and `(0.229, 0.224, 0.225)`.
