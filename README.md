# DiffusionRank: Learning to Rank via Denoising Diffusion

> **About this fork.** This fork fixes one bug in the XGBoost baseline (`discriminative/xgb.py`) and reports what the
> fixed baseline scores. Apart from that fix, the only code change creates `xgb.py`'s output folders so it runs in a
> fresh clone. The original README follows below the line.

## XGBoost baseline: missing query groups

`discriminative/xgb.py` loads the query ids (`idx_train`, `idx_val`) but never passes them to XGBoost. Without group
information, XGBoost treats the whole dataset as **one query**:

- `rank:pairwise` (and `rank:ndcg`) form pairs between documents of *different* queries.
- The `ndcg@10` used for early stopping is computed over the entire validation set as a single query. With the
  original code it reads about 0.96 on Istella-S, far above any real per-query NDCG.

`discriminative/check_xgb_groups.py` shows this directly. With XGBoost 3.4.1, training without groups gives predictions
bit-for-bit identical to declaring one group that spans all rows, and different predictions from real per-query groups.
The pointwise model (`binary:logistic`) does not use groups and is unaffected.

### Commits in this fork

1. `Fix XGBoost baseline: pass query groups to train and validation DMatrix`: the only change that affects results.
2. `Add check_xgb_groups.py`: the demonstration above.
3. `xgb.py: create checkpoints/ and predictions/ before saving`: a fresh clone otherwise fails after training.

### Results

Test NDCG@10 at K = 1 (full training data), computed with this repository's own metric (`utils.calculate_metrics`).
"Paper" rows are copied from Tables 2 and 3 of the paper. "Rerun" rows run `xgb.py` unchanged, with seed 42, XGBoost
3.4.1 and the same hyperparameters as the original code; the fixed rows add only the query groups.

| Model | MSLR-WEB10K pointwise | MSLR-WEB10K pairwise | MSLR-WEB10K listwise | Istella-S pointwise | Istella-S pairwise | Istella-S listwise |
|---|---|---|---|---|---|---|
| XGBoost (paper) | 0.4866 | 0.4143 | - | 0.7851 | 0.5288 | - |
| XGBoost, original code (rerun) | 0.4847 | 0.4132 | - | 0.7852 | 0.5477 | - |
| **XGBoost, query groups fixed (rerun)** | - | **0.5188** | **0.5230** | - | **0.8218** | **0.8204** |
| Discriminative (paper) | 0.5123 | 0.5227 | - | 0.7742 | 0.7890 | - |
| DiffusionRank (paper) | 0.5202 | 0.5288 | - | 0.7828 | 0.7879 | - |

- The original code reproduces the paper's XGBoost numbers closely. The pairwise Istella-S number differs a little
  (0.548 vs 0.529), most likely because of the XGBoost version.
- With query groups, pairwise XGBoost rises by 0.106 on MSLR-WEB10K and by 0.27 on Istella-S. On Istella-S it scores
  0.034 above DiffusionRank. On MSLR-WEB10K it is 0.010 below DiffusionRank's pairwise model; the listwise objective
  (`--approach listwise`, supported by `xgb.py` but not reported in the paper) is 0.006 below it.
- The fixed XGBoost is still untuned (default learning rate 0.3; `max_depth` 32 on MSLR and 16 on Istella-S, as in the
  code; the paper states 32 for all datasets except MQ2007).
- The same predictions scored with standard NDCG@10 (gain 2^rel - 1) move in the same direction. On Istella-S, fixed
  pairwise scores 0.777 and listwise 0.778, vs 0.723 for pointwise. On MSLR-WEB10K they score 0.483 and 0.487, vs 0.439.
- MSLR-WEB30K is not included because its download link was unavailable when this was run. MQ2007 was not rerun.
- To run `xgb.py`, `utils.py` also needs `torch` and `tomli` installed.

### Stronger tree baselines

The fixed XGBoost above is untuned, so we also trained LightGBM `lambdarank` with published settings, on the same
splits. Test NDCG@10 at K = 1 with this repository's metric; standard NDCG@10 (gain 2^rel - 1, queries without relevant
documents scored 1) in parentheses where computed.

| Model | MSLR-WEB10K | Istella-S |
|---|---|---|
| Discriminative (paper, best of pointwise and pairwise) | 0.5227 | 0.7890 |
| DiffusionRank (paper, best of pointwise and pairwise) | 0.5288 | 0.7879 |
| XGBoost, query groups fixed (best of pairwise and listwise) | 0.5230 | 0.8218 |
| LightGBM, published settings, mean of 3 single models | 0.5412 (0.5054) | 0.8153 (0.7716) |
| LightGBM, published settings, 3-seed ensemble | 0.5447 (0.5092) | 0.8259 (0.7834) |
| Ensemble built by an LLM coding agent | 0.5675 (0.5348) | - |
| Same ensemble, trees only | 0.5655 (0.5310) | - |

- **LightGBM settings** follow Lyzhin et al., [Which Tricks are Important for Learning to
  Rank?](https://proceedings.mlr.press/v202/lyzhin23a.html) (ICML 2023), with up to 1,000 trees and the number of trees
  chosen on validation NDCG@10. MSLR-WEB10K: `learning_rate` 0.16656, `num_leaves` 97, `max_depth` 14,
  `min_data_in_leaf` 1, `lambda_l2` 73.06401. Istella-S: 0.22409, 256, 14, 9 and 0.74747. Seeds 0, 1 and 2; the
  ensemble averages within-query z-scores.
- **What this shows:** on Istella-S, fixing the query groups is enough for XGBoost to score above both neural models. On
  MSLR-WEB10K it is not (0.006 below DiffusionRank), but a single LightGBM model with published settings is 0.012 above it.
- **The coding-agent ensemble** is a large blend with engineered features, written over a 12-hour automated session
  and retrained from its final code. It is an indication of how much headroom the dataset has, not a like-for-like
  baseline, and its code is not in this repository.

### Scope, and a note on bolding in Table 2

The paper's main claim is that generative (diffusion) training beats the *same* network trained discriminatively. It
does not claim state-of-the-art results or superiority over tree models, and it states that XGBoost "is included
solely for comparison with traditional models and is not part of our core hypothesis". The fix above does not touch
that comparison. It only corrects the XGBoost rows, which readers may still use as a reference point for trees.

While checking the numbers we noticed that in Table 2 (pointwise; screenshot below, from the paper, CC BY 4.0), the
NDCG@10 bolding appears to skip XGBoost in a few cells:

- **K = 1, Istella-S:** XGBoost 0.7851 is the highest, but DiffusionRank's 0.7828 is bolded.
- **K = 2^-8, MQ2007:** XGBoost 0.3751 is the highest, but DiffusionRank's 0.3598 is bolded.
- **K = 2^-2, Istella-S:** XGBoost and DiffusionRank tie at 0.7697, and neither is bolded.

In the MAP@10 columns XGBoost is bolded when it is best, so this looks like an oversight rather than a convention.

![Table 2 of the paper](fork_notes/paper_table2.png)

Reproduce, from the repository root, after converting a dataset as described below:

```bash
mkdir -p run && cd run
PYTHONPATH=.. python ../discriminative/xgb.py --dataset Istella-S --k 1.0 --approach pairwise
```

---

Quick links: 📃 [Paper](https://dl.acm.org/doi/10.1145/3805713.3820437)

Official implementation of **DiffusionRank**, accepted at **ICTIR 2026** (*From Noise to Order: Learning to Rank via Denoising Diffusion*).


## Overview

DiffusionRank is a diffusion-based generative approach to Learning-to-Rank (LTR) that models the joint distribution over query-document features and relevance labels. It extends [TabDiff](https://github.com/MinkaiXu/TabDiff) to provide generative counterparts of classical **pointwise** and **pairwise** LTR objectives. At inference, relevance is predicted with a single reverse-diffusion step, keeping cost comparable to discriminative feedforward models.

### Key Features

- **Generative LTR**: Models the full joint distribution over features and relevance labels
- **Pointwise & Pairwise**: Supports both pointwise and pairwise training approaches
- **Efficient Inference**: Single-step denoising for relevance prediction, comparable to discriminative models
- **Flexible Architecture**: Uses feedforward networks with minimal parameter overhead


![DiffusionRank](DiffusionRank.jpg)


## Repository Structure

```
DiffusionRank/
├── generative/                        # DiffusionRank implementation
│   ├── main.py                        # Training and testing entry point
│   ├── tabdiff/                       # TabDiff-based diffusion modules
│   │   ├── models/                    # Diffusion model implementations
│   │   ├── modules/                   # Neural network modules
│   │   ├── trainer.py                 # Training logic
│   │   └── tabdiff_configs.toml       # Model configurations
│   └── synetune_launcher.py           # Hyperparameter tuning
├── discriminative/                    # Discriminative baseline models
│   ├── model.py                       # Neural network architecture
│   ├── pointwise.py                   # Pointwise discriminative model
│   ├── pairwise.py                    # Pairwise discriminative model (RankNet)
│   ├── pointwise_perturbed.py         # Pointwise with perturbed features
│   ├── pairwise_perturbed.py          # Pairwise with perturbed features
│   └── xgb.py                         # XGBoost baseline
├── EDA/                               # Exploratory data analysis
├── ltr_dataset_to_numpy.py            # Convert raw LTR data to numpy and create fraction subsets
├── compute_ranking_metrics.py         # Evaluation script
├── ndcg_significance_test.py          # Statistical significance testing
└── utils.py                           # Utility functions
```

## Installation

### Requirements

- Python 3.10+
- CUDA-capable GPU (recommended)

Install core dependencies:

```bash
pip install torch numpy scipy scikit-learn wandb xgboost tomli
```

## Data Preparation

### Downloading Datasets

Download Fold 1 splits and place them under `data/{dataset}/raw/Fold1/` as `train.txt`, `vali.txt`, and `test.txt`.

| Dataset | Source |
|---------|--------|
| MQ2007, MQ2008 | [LETOR 4.0](https://www.microsoft.com/en-us/research/project/letor-learning-rank-information-retrieval/letor-4-0/) |
| MSLR-WEB10K, MSLR-WEB30K | [MSLR benchmark](https://www.microsoft.com/en-us/research/project/mslr/) |
| Istella-S | [Istella LETOR](https://istella.ai/datasets/letor-dataset/) |

### Dataset Statistics (Fold 1)

| Dataset | Queries (Train / Val / Test) | Features | Labels |
|---------|------------------------------|----------|--------|
| MQ2007 | 1,017 / 339 / 336 | 46 | 3 (0–2) |
| MQ2008 | 471 / 157 / 156 | 46 | 3 (0–2) |
| MSLR-WEB10K | 6,000 / 2,000 / 2,000 | 136 | 5 (0–4) |
| MSLR-WEB30K | 18,919 / 6,306 / 6,306 | 136 | 5 (0–4) |
| Istella-S | 19,245 / 7,211 / 6,562 | 220 | 5 (0–4) |

### Convert to NumPy

The code has been designed to work with the datasets in the .npy format. To convert the datasets, run the following command. This script also creates fraction subsets of the datasets (k=1/1, 1/2, 1/4, 1/8, 1/16, 1/32) by query ID:

```bash
python ltr_dataset_to_numpy.py --dataset MQ2007 --fold 1
```

This writes fraction subsets to `data/{dataset}/by_fraction/Fold1/`:

```
data/
├── MQ2007/
│   └── by_fraction/
│       └── Fold1/
│           ├── k1.0/
│           │   ├── X_train.npy, y_train.npy, idx_train.npy
│           │   ├── X_train_non.npy, y_train_non.npy, idx_train_non.npy
│           │   ├── X_val.npy, y_val.npy, idx_val.npy
│           │   └── X_test.npy, y_test.npy, idx_test.npy
│           ├── k0.5/
│           ├── k0.25/
│           └── ...
└── ...
```

## Training

### Recommended Hyperparameters

| Setting | MQ2007 / MQ2008 | MSLR-WEB10K / WEB30K / Istella-S |
|---------|-----------------|----------------------------------|
| Hidden dim (`--dim_t` / `--num_hidden_nodes`) | 256 | 1024 |
| Training steps (`--steps`) | 15,000 | 10,000 |
| Learning rate | 5e-6 | 5e-6 |
| Batch size | 4096 | 4096 |

Add `--non_learnable_schedule` to DiffusionRank runs to match the fixed noise schedule used in the paper experiments.

### DiffusionRank (Generative)

Run from `generative/`:

#### Pointwise

```bash
cd generative
python main.py \
    --dataname MQ2007 \
    --approach pointwise \
    --mode train \
    --non_learnable_schedule \
    --steps 15000 \
    --lr 5e-6 \
    --batch_size 4096 \
    --dim_t 256 \
    --num_layers 4 \
    --device cuda:0
```

#### Pairwise

```bash
cd generative
python main.py \
    --dataname MQ2007 \
    --approach pairwise \
    --mode train \
    --non_learnable_schedule \
    --steps 15000 \
    --lr 5e-6 \
    --batch_size 4096 \
    --dim_t 256 \
    --num_layers 4 \
    --device cuda:0
```

#### Training with Data Fractions

Use the `--k` parameter to train with a subset of data:

```bash
cd generative
python main.py \
    --dataname MSLR-WEB10K \
    --approach pointwise \
    --mode train \
    --non_learnable_schedule \
    --dim_t 1024 \
    --steps 10000 \
    --k 0.25 \
    --device cuda:0
```

Checkpoints are saved under `generative/checkpoints/{dataset}/{exp_name}/`.

### Discriminative Baselines

Run from `discriminative/`:

#### Pointwise

```bash
cd discriminative
python pointwise.py \
    --dataset MQ2007 \
    --task train \
    --num_hidden_nodes 256 \
    --lr 5e-6 \
    --k 1.0 \
    --device cuda:0
```

#### Pairwise (RankNet)

```bash
cd discriminative
python pairwise.py \
    --dataset MQ2007 \
    --task train \
    --num_hidden_nodes 256 \
    --lr 5e-6 \
    --k 1.0 \
    --device cuda:0
```

#### Perturbed-Feature Baselines

For the robustness experiments in the paper:

```bash
cd discriminative
python pointwise_perturbed.py --dataset MQ2007 --task train --num_hidden_nodes 256 --k 1.0
python pairwise_perturbed.py --dataset MQ2007 --task train --num_hidden_nodes 256 --k 1.0
```

### XGBoost Baseline

```bash
cd discriminative
python xgb.py \
    --dataset MQ2007 \
    --approach pointwise \
    --k 1.0
```

## Testing & Evaluation

### Testing DiffusionRank

```bash
cd generative
python main.py \
    --dataname MQ2007 \
    --approach pointwise \
    --mode test \
    --non_learnable_schedule \
    --ckpt_path checkpoints/MQ2007/your_experiment/best_model.pt \
    --device cuda:0
```

If `--ckpt_path` is omitted, the best checkpoint under `checkpoints/{dataset}/{exp_name}/` is used automatically.

### Computing Ranking Metrics

Evaluate predictions using NDCG@10 and MAP@10:

```bash
python compute_ranking_metrics.py --run_file predictions/your_predictions.txt
```

## Key Arguments

### Generative Model (`generative/main.py`)

| Argument | Description | Default |
|----------|-------------|---------|
| `--dataname` | Dataset (MQ2007, MQ2008, MSLR-WEB10K, MSLR-WEB30K, Istella-S) | - |
| `--approach` | Training approach (`pointwise`, `pairwise`) | `pointwise` |
| `--mode` | `train` or `test` | `train` |
| `--steps` | Training steps | 15000 |
| `--lr` | Learning rate | 5e-6 |
| `--batch_size` | Batch size | 4096 |
| `--dim_t` | Hidden dimension | 256 |
| `--num_layers` | Number of hidden layers | 4 |
| `--k` | Fraction of training queries to use | 1.0 |
| `--device` | Device (`cuda:0`, `cpu`, …) | `cuda:0` |
| `--non_learnable_schedule` | Use fixed (non-learnable) noise schedule | off |
| `--exp_name` | Experiment name for checkpoints / W&B | auto |
| `--ckpt_path` | Checkpoint path (testing / finetuning) | auto |
| `--no_wandb` | Disable Weights & Biases logging | False |

### Discriminative Models

| Argument | Description | Default |
|----------|-------------|---------|
| `--dataset` | Dataset name | - |
| `--task` | `train` or `test` | - |
| `--num_hidden_nodes` | Hidden layer size | - |
| `--lr` | Learning rate | 5e-6 |
| `--k` | Fraction of training data | 1.0 |
| `--device` | Device | `cuda:0` |
| `--checkpoint` | Path to model checkpoint (for testing) | None |
| `--no_wandb` | Disable Weights & Biases logging | False |

## Model Architecture Comparison

DiffusionRank extends the discriminative model architecture by:

1. **Input**: Adding the (possibly masked) relevance label and diffusion time step as additional inputs
2. **Output**: Jointly predicting the relevance label and the noise added to features


## Results

DiffusionRank consistently improves over discriminative neural baselines on MQ2007, MSLR-WEB10K, and MSLR-WEB30K in both pointwise and pairwise settings, with additional gains on Istella-S in the pointwise setting. Improvements hold across multiple training-data fractions and remain statistically significant against perturbed-feature discriminative baselines. See the paper for full tables and analysis.


## Citation

If you use this code or build on DiffusionRank, please cite:

```bibtex
@article{ebrahimi2026noise,
  title={From Noise to Order: Learning to Rank via Denoising Diffusion},
  author={Ebrahimi, Sajad and Mitra, Bhaskar and Arabzadeh, Negar and Yuan, Ye and Wu, Haolun and Zarrinkalam, Fattane and Bagheri, Ebrahim},
  journal={arXiv preprint arXiv:2602.11453},
  year={2026}
}
```


## Acknowledgements

This work builds upon [TabDiff](https://github.com/MinkaiXu/TabDiff), a mixed-type diffusion model for tabular data generation.
