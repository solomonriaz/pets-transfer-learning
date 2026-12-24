# pets-transfer-learning

What ImageNet pre-training buys on a small dataset: 37 cat and dog
breeds from Oxford-IIIT Pets, with 3,680 training images (about 100 per
breed). Three models on the official trainval/test split, trained on an
Apple M4 (MPS).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Pre-training is most of the gain. small CNN from scratch 53.4%; ResNet-50, new last layer 92.9%; ResNet-50, fine-tuned 92.6%">
</picture>

## Results

From `metrics.json`, written by `python train.py`. Test set: 3,669
images. Guessing the most common breed gets 2.7%.

| Model | Trainable parameters | Epochs | Top-1 | Top-5 | Training time |
|---|---:|---:|---:|---:|---:|
| Small CNN from scratch | 1.18M | 30 | 53.4% | 84.8% | 55 min |
| **ResNet-50, frozen, new linear head** | 76K | 8 | **92.9%** | 99.6% | 4.5 min |
| **ResNet-50, fine-tuned end to end** | 23.6M | 8 | **92.6%** | 99.1% | 26 min |

- **Pre-training is most of the gain.** Training only a linear layer
  (76K parameters) on frozen ImageNet features reaches 92.9%, 39 points
  above the from-scratch CNN, in a fraction of the time.
- **Fine-tuning the whole network adds nothing here.** The two are 8 of
  3,669 test images apart, which is less than runs differ by chance.

An earlier version of this page said 90.7% for the frozen network, and
that fine-tuning adds 1.9 points. That came from a bug: the weights were
frozen, but the BatchNorm statistics still changed during training. With
the bug, a rerun gives 91.2%, and without it 92.9%.

## Where the fine-tuned model is wrong

Its worst breeds are close relatives, not random failures:

| Breed | Accuracy |
|---|---:|
| American Pit Bull Terrier | 56.0% |
| Staffordshire Bull Terrier | 68.5% |
| Ragdoll | 76.0% |
| British Shorthair | 84.0% |
| Miniature Pinscher | 87.0% |

The most common mistakes: Pit Bull → Staffordshire Bull Terrier (23
images), Ragdoll → Birman (14), Pit Bull → American Bulldog (13), and
Staffordshire → Pit Bull (11). Pit Bulls and Staffordshires look so
alike that human labellers disagree on them too, so part of this error
is probably label noise rather than the model.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py    # downloads ~800 MB via torchvision; ~1.5 h on an M4
```

## Limitations

- **Single run, single seed.** GPU training on MPS is not bit-for-bit
  deterministic, so a rerun can differ by a few tenths of a point.
- **The times are only a rough comparison.** The runs shared the GPU with
  other jobs, and the frozen network was trained again later.
- **No hyper-parameter search.** Epochs and learning rates were set once
  and not tuned on the test set (there is no validation split). Better
  schedules would score higher; published ResNet-50 results on Pets are
  around 93–94%.
- The from-scratch CNN is deliberately small. A larger network trained
  longer would close some of the gap, but needs far more data to match
  pre-training.

## Data

Oxford-IIIT Pet Dataset (Parkhi, Vedaldi, Zisserman & Jawahar, CVPR
2012), CC BY-SA 4.0, downloaded by torchvision and not included here.
ResNet-50 ImageNet weights (`IMAGENET1K_V2`) from torchvision (BSD).

## License

MIT, for the code in this repository.
