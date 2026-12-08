# ⌚️ Temporal Structure Matters for Efficient Test-Time Adaptation in Wearable Human Activity Recognition

<div>
    <a href="https://arxiv.org/abs/2605.04617"><img src="https://img.shields.io/badge/arXiv-2605.04617-b31b1b.svg" alt="arXiv"></a>&nbsp;
    <a href="https://github.com/zszhou21/SIGHT"><img src="https://img.shields.io/badge/github-repo-blue?logo=github" alt="GitHub Repository"></a>
</div>

This is the official repository for the paper ["Temporal Structure Matters for Efficient Test-Time Adaptation in Wearable Human Activity Recognition"](https://arxiv.org/abs/2605.04617) by Zishu Zhou, Zaipeng Xie, and Xuanyao Jie, which has been accepted to the Forty-First AAAI Conference on Artificial Intelligence (**AAAI 2027**).

## Overview

We propose **SIGHT**, a lightweight, backpropagation-free test-time adaptation (TTA) method tailored for real-time edge deployment in wearable human activity recognition (WHAR), which explicitly leverages the temporal structure of the WHAR streams. SIGHT quantifies predictive surprise to modulate temporal inertia by comparing the current feature against a prototype-based expected state, and then uses the deviation to direct geometry-aware transition routing via attentional prototype alignment, further informed by stream-level habit tracking.

## Environmental Setup

Before running the code, please install the required dependencies using the following command:

```bash
pip install torch numpy scikit-learn
```

## Usage

### Run SIGHT

Provide a compatible model checkpoint through `--ckpt`, then run TTA on a chronologically ordered target subject stream:

```bash
python run.py --data data/harth --target S032 --ckpt outputs/source_cnn.pt --num-classes 5
```

### Configuration Items

All hyperparameters are set via `argparse` in `run.py`:

| Arg | Default | Description |
|---|---|---|
| `--eta-mu` | 0.005 | Prototype evolution rate |
| `--omega-mu` | 0.01 | Source-prototype anchor rate |
| `--beta` | 1.0 | Surprise sensitivity |
| `--eta-h` | 0.05 | Habit-vector learning rate |
| `--tau` | 0.05 | KVA temperature |

Model architecture (channels, kernel sizes, etc.) is also configurable via CLI args.


## Citation

If you find this work useful, please cite:

```
@misc{zhou2026sight,
  title={Temporal Structure Matters for Efficient Test-Time Adaptation in Wearable Human Activity Recognition},
  author={Zhou, Zishu and Xie, Zaipeng and Jie, Xuanyao},
  journal={arXiv preprint arXiv:2605.04617},
  year={2026}
}
```
