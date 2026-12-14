# Attention modules in a lightweight medical CNN: CBAM, Coordinate Attention, SimAM and FcaNet in MedNet

Code, evaluation scripts and per-run results for the paper:

> S. S. Belgaumwala, A. Pandey and Ranvijay. *Improving a Lightweight Attention-Augmented CNN for Medical Image Classification: A Controlled Comparison of CBAM, Coordinate Attention, SimAM and FcaNet.* Ninth International Conference on Futuristic Trends in Networks and Computing Technologies (FTNCT09), 2026. [Status / DOI to be added]

This work was carried out as part of the first author's MTech thesis in the Department of Computer Science and Engineering, Motilal Nehru National Institute of Technology Allahabad, under the supervision of Dr. Ranvijay.

## What this repository does

We keep the MedNet backbone (Ferdous et al., *Scientific Reports* 15:41936, 2025) fixed and change only its attention module. The four variants are CBAM (MedNet's default), Coordinate Attention, SimAM and FcaNet. Every variant is trained under one protocol. For each seed, all four models start from identical backbone weights and see identical batches and augmentations, so the attention module is the only thing that differs.

- **Training data:** DermaMNIST-C (dermoscopy, 7 classes) and OrganAMNIST (abdominal CT, 11 classes), both at 224×224.
- **External test set:** DermaMNIST-E (ISIC 2018 images), used for testing only.
- **Seeds:** 42, 43 and 44, giving 24 trained models in total.
- **Evaluation:**
  - macro-F1, balanced accuracy, macro AUC, accuracy and ECE;
  - a paired bootstrap with Holm correction for all six module pairs;
  - variance decomposition and ranking stability;
  - per-model temperature scaling;
  - five synthetic corruptions at three strengths;
  - latency and throughput;
  - Grad-CAM.

## Main results

Mean ± SD over three seeds:

| Module | Attention params | DermaMNIST-C macro-F1 | OrganAMNIST macro-F1 | DermaMNIST-E AUC (external) | Throughput (img/s, batch 64) |
|---|---:|---:|---:|---:|---:|
| CBAM | 177 K | 0.683 ± 0.029 | 0.963 ± 0.002 | 0.911 ± 0.004 | 2,247 |
| CoordAtt | 138 K | 0.633 ± 0.023 | 0.959 ± 0.002 | 0.921 ± 0.004 | 2,318 |
| SimAM | 0 | 0.667 ± 0.010 | 0.961 ± 0.002 | **0.930 ± 0.002** | 1,670 |
| FcaNet | 175 K | 0.643 ± 0.034 | 0.952 ± 0.002 | 0.918 ± 0.002 | **2,497** |

- **DermaMNIST-C:** no pair of modules differs significantly, and the seed accounts for about half of the variation in macro-F1.
- **DermaMNIST-E:** SimAM has a significantly higher AUC than each of the other three modules. CBAM, the in-distribution leader, is the lowest.
- **OrganAMNIST:** FcaNet is significantly worse than the other three.
- **Calibration:** raw ECE differs strongly between modules, but fitting one temperature per model removes every significant difference.
- **Speed:** parameter counts do not track measured speed. SimAM adds no parameters but is the slowest; FcaNet is the fastest.

See the paper for confidence intervals and the full robustness and calibration results.

## Repository layout

```
.
├── config.py                 # paths, seeds, image size and training hyperparameters
├── data.py                   # dataset download (md5-checked), loading, normalisation, augmentation
├── utils.py                  # prediction, checkpoint loading, table export
├── train.py                  # trains models for 50 epochs and evaluates the final model
├── models/
│   ├── attention.py          # CBAM, CoordAtt, SimAM, FcaNet
│   └── mednet.py             # MedNet backbone; build(name, n_classes, seed)
├── eval/
│   ├── metrics.py            # macro-F1, balanced accuracy, AUC, accuracy, ECE (15 bins)
│   ├── tables.py             # Table 2, per-class F1, confusion matrices
│   ├── bootstrap.py          # Table 3: paired bootstrap, Holm correction
│   ├── variance.py           # Table 4: two-way ANOVA, Kendall's W, Kendall's tau
│   ├── export_logits.py      # validation/test logits for temperature scaling
│   ├── temperature.py        # Table 5: per-model temperature scaling and ECE tests
│   ├── robustness.py         # Table 6 / Fig. 3: five corruptions at three strengths
│   ├── speed.py              # Table 6: parameters, GMac, latency, throughput
│   └── gradcam.py            # Fig. 4: Grad-CAM at stage 5
├── notebooks/
│   └── Conference_Paper.ipynb  # original notebook, with the outputs of the runs reported in the paper
├── figures/
│   ├── architecture.py       # Fig. 1
│   ├── paper_figures.py      # Fig. 2 (reliability) and Fig. 3 (robustness)
│   └── output/               # generated figures
└── results/
    ├── runs/                 # per model: .json (test metrics), .npz (test probabilities), .csv (training log)
    ├── robustness/           # per model: metrics under every corruption
    ├── logits/               # per model: validation and test logits
    └── tables/               # every table and statistics file behind the paper
```

`notebooks/Conference_Paper.ipynb` is the notebook in which the experiments were run, kept with its outputs as a record. It also contains an earlier exploration with early stopping (70 epochs, patience 15) that is not used in the paper. The scripts in this repository reproduce the paper.

Runs are named `{dataset}__{module}__{seed}`, for example `derma_c__SimAM__42`. Here `derma_c` is DermaMNIST-C and `organ_a` is OrganAMNIST; DermaMNIST-C runs also store their DermaMNIST-E (`external`) results.

## Setup

```bash
git clone https://github.com/<user>/mednet-attention-comparison.git
cd mednet-attention-comparison
pip install -r requirements.txt
```

The experiments ran with PyTorch 2.8.0 (CUDA 12.9) and bfloat16 autocast. Training used NVIDIA A100 GPUs (40 GB and 80 GB), and all speed measurements were taken on a single A100-SXM4 80 GB.

## Data

You don't need to download anything by hand. `data.py` downloads the 224×224 files from Zenodo on first use, checks their MD5 checksums and stores them in `data/`:

- **DermaMNIST-C and DermaMNIST-E:** Abhishek et al., *Scientific Data* 12:196 (2025), Zenodo record 12739457.
- **OrganAMNIST:** MedMNIST+, Zenodo record 10519652.

Training keeps all images on the GPU, which takes about 5 GB of GPU memory for the images alone.

## Reproducing the paper

Everything except training, robustness, speed, Grad-CAM and logit export runs on a CPU from the files in `results/`. Run all commands from the repository root.

| Paper item | Command | Output | Needs |
|---|---|---|---|
| Table 2, per-class F1 | `python -m eval.tables` | `results/tables/main_*.csv`, `per_class_*.csv` | CPU |
| Table 3 | `python -m eval.bootstrap` | `results/tables/stats_*.csv` | CPU, ~2 min |
| Table 4 | `python -m eval.variance` | `results/tables/variance_decomposition.csv`, `ranking_stability.csv` | CPU |
| Table 5 | `python -m eval.temperature` | `results/tables/ts_*.csv`, `raw_bootstrap.csv` | CPU |
| Table 6 (robustness), Fig. 3 data | `python -m eval.robustness --tables` | `results/tables/robustness_*.csv` | CPU |
| Table 6 (speed) | `python -m eval.speed` | `results/tables/speed.csv` | GPU |
| Fig. 1 | `python figures/architecture.py` | `figures/output/fig1_architecture.png` | CPU |
| Figs. 2 and 3 | `python figures/paper_figures.py` | `figures/output/fig2_reliability.png`, `fig3_robustness.png` | CPU |
| Fig. 4 | `python -m eval.gradcam` | `figures/output/gradcam_*.pdf` | checkpoints |

The CPU scripts reproduce the paper's statistics files exactly from the stored results. The bootstrap uses a fixed random seed.

`results/tables/speed.csv` holds the values measured for the paper. Speed depends on the GPU, so rerunning `eval.speed` on other hardware will give different numbers.

### Retraining from scratch

```bash
python train.py                                            # all 24 runs
python train.py --dataset derma_c --attention SimAM --seed 42
python -m eval.robustness                                  # corrupted test sets, then tables
python -m eval.export_logits                               # logits for temperature scaling
```

Valid values:
- `--dataset`: `derma_c`, `organ_a`, `all`
- `--attention`: `CBAM`, `CoordAtt`, `SimAM`, `FcaNet`, `all`
- `--seed`: `42`, `43`, `44`, or `0` for all three

A run that already has a `.json` file is skipped. An interrupted run resumes from its `.resume.pt`.

Retraining writes into `results/`. A retrained model gets the same initial weights, batches and augmentations, but GPU nondeterminism means its metrics will match the stored ones closely rather than exactly.

### Trained models

The 24 final checkpoints (about 13 MB each) are attached to the [release](../../releases) as `checkpoints.zip`. Unzip them into `results/runs/`, so that each `{dataset}__{module}__{seed}.final.pt` sits beside its `.json`. They're needed only for `eval.robustness`, `eval.export_logits` and `eval.gradcam`.

## Training protocol

| Setting | Value |
|---|---|
| Epochs | 50, no early stopping (the final model is evaluated; validation is only monitored) |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4, batch size 64 |
| Schedule | cosine annealing over 50 epochs down to 1e-6 |
| Loss | focal loss (γ = 2), class weights ∝ n^-0.5, normalised to mean 1 |
| Augmentation | random affine on 50% of images (±20° rotation, ±10% shift and scale); brightness/contrast ±20% on 20% of images |
| Flips | horizontal and vertical, for skin images only; CT is never flipped because flipping swaps left and right organs |
| Input | 224×224, ImageNet normalisation; CT slices replicated to 3 channels |
| Precision | bfloat16 autocast |
| Reproducibility | batches and augmentations depend only on seed and epoch; attention is created after the backbone, so every module starts from the same backbone weights for a given seed |

Attention settings:

| Module | Settings | Added parameters |
|---|---|---:|
| CBAM | reduction ratio 16, 7×7 spatial convolution | 177,195 |
| CoordAtt | reduction ratio 32, at least 8 hidden channels, hard-swish | 137,816 |
| SimAM | λ = 1e-4, statistics computed in fp32 | 0 |
| FcaNet | 16 DCT frequencies (FcaNet-TS selection), reduction ratio 16; DCT grids 56/28/14/7/7 for stages 1–5 | 174,592 |

With identical weights, our backbone gives the same outputs as the original MedNet implementation, both with and without CBAM.

## Citation

```bibtex
@inproceedings{belgaumwala2026attention,
  title     = {Improving a Lightweight Attention-Augmented CNN for Medical Image Classification:
               A Controlled Comparison of CBAM, Coordinate Attention, SimAM and FcaNet},
  author    = {Belgaumwala, Sufiyan Shakil and Pandey, Akshay and Ranvijay},
  booktitle = {Ninth International Conference on Futuristic Trends in Networks and Computing Technologies (FTNCT09)},
  year      = {2026},
  note      = {Under review}
}
```

Please also cite MedNet (Ferdous et al., *Scientific Reports* 15:41936, 2025), the datasets and the original attention-module papers.

## Licence

MIT. See `LICENSE`.
