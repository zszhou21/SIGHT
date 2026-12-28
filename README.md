# ⌚️ Temporal Structure Matters for Efficient Test-Time Adaptation in Wearable Human Activity Recognition

<div>
    <a href="https://arxiv.org/abs/2605.04617"><img src="https://img.shields.io/badge/arXiv-2605.04617-b31b1b.svg?logo=arXiv" alt="arXiv"></a>&nbsp;
    <a><img src="https://img.shields.io/badge/AAAI-2027_Oral-1C3C70.svg" alt="AAAI-27 Oral"></a>&nbsp;
    <a href="https://github.com/zszhou21/SIGHT"><img src="https://img.shields.io/badge/github-repo-blue?logo=github" alt="GitHub Repository"></a>&nbsp;
</div>

This is the official code repository for the paper ["Temporal Structure Matters for Efficient Test-Time Adaptation in Wearable Human Activity Recognition"](https://arxiv.org/abs/2605.04617) by Zishu Zhou, Zaipeng Xie, and Xuanyao Jie, which has been accepted to the Forty-First AAAI Conference on Artificial Intelligence (**AAAI-27**) as an **oral**.

## Overview

We propose **SIGHT**, a lightweight, backpropagation-free test-time adaptation (TTA) method tailored for real-time edge deployment in wearable human activity recognition (WHAR), which explicitly leverages the temporal structure of WHAR streams. SIGHT quantifies predictive surprise to modulate temporal inertia by comparing the current feature against a prototype-based expected state, and then uses the deviation to direct geometry-aware transition routing via attentional prototype alignment, further calibrated by stream-level habit tracking. Online, it continuously updates both the habit vector and source-anchored prototypes to track evolving shifts

## Environmental Setup

Before running the code, please install the required dependencies using the following command:

```bash
pip install torch numpy scikit-learn
```

## Usage

### Run SIGHT

Provide a model checkpoint through `--ckpt`, then run TTA on a chronologically ordered target subject stream:

```bash
python run_tta.py \
  --ckpt <PATH_TO_CHECKPOINT> \
  --data <PATH_TO_TARGET_DATA> \
  --target <TARGET_SUBJECT> \
  --num_classes <NUM_CLASSES> \
  ...
```

### Configuration Items

All hyperparameters are set via `argparse` in [`run_tta.py`](run_tta.py):

| Arg | Default | Description |
|---|---|---|
| `--eta-mu` | 0.005 | Prototype evolution rate |
| `--omega-mu` | 0.01 | Source-prototype anchor rate |
| `--beta` | 1.0 | Surprise sensitivity |
| `--eta-h` | 0.05 | Habit-vector learning rate |
| `--tau` | 0.05 | KVA temperature |

> Model architecture (channels, kernel sizes, etc.) and other settings are also configurable via CLI args. Please refer to the `argparse` section in [`run_tta.py`](run_tta.py) for a complete list of configurable parameters.


## Citation

If you find this work useful, please cite our paper:

```
@misc{zhou2026sight,
  title={Temporal Structure Matters for Efficient Test-Time Adaptation in Wearable Human Activity Recognition},
  author={Zhou, Zishu and Xie, Zaipeng and Jie, Xuanyao},
  journal={arXiv preprint arXiv:2605.04617},
  year={2026}
}
```
