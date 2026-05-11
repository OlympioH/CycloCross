# CycloCross

**Conditional CycleGAN for cross-species and batch-effect correction in single-cell RNA-seq data.**

CycloCross trains a pair of conditional generators to translate gene-expression profiles between biological conditions (species, donors, batches) while preserving cell-type identity via a conditioning signal.

---

## Repository layout

```
CycloCross/
├── cycle_GAN/
│   ├── 01_data_processing_humans.ipynb          # Preprocess & recode human datasets
│   ├── 02_data_processing_multispecies.ipynb    # Preprocess human / macaque / mouse data
│   ├── 03_train_cyclocross_human.ipynb          # Train CycloCross on human donors (WT ↔ GATA4/6 dKO)
│   ├── 04_train_cyclocross_interspecies.ipynb   # Train CycloCross on human ↔ macaque / mouse
│   ├── 05_batch_effect_study.ipynb              # Benchmark batch-correction on Dataset 5
│   ├── 06_batch_integration_analysis.ipynb      # Quantitative evaluation & figure generation
│   ├── evaluation.py                            # Shared evaluation helpers (UMAP, RF classifier, …)
│   ├── evaluation_utils.R                       # R helpers (kBET wrapper)
│   ├── run_kBET_d5.R                            # kBET script for Dataset 5
│   ├── cycle_GAN.yml                            # Conda environment specification
│   ├── batch_effect/dataset5/                   # Benchmark expression matrices (b*_exprs.txt via LFS)
│   ├── results_batch_dataset5_conditional/      # Pre-trained batch-correction generators (via LFS)
│   ├── results_conditional_cycle_GAN/           # Pre-trained human generators (via LFS)
│   ├── results_conditional_cycle_GAN_monkey_mouse/ # Pre-trained interspecies generators (via LFS)
│   ├── results_recode_Humans/                   # Human recode checkpoints (via LFS)
│   ├── results_recode_Human_Mouse/              # Human↔Mouse recode checkpoints (via LFS)
│   └── results_recode_Macaque_Human/            # Macaque↔Human recode checkpoints (via LFS)
├── processed_data/                              # Preprocessed .h5ad files (via LFS)
├── single_cell_sorted/                          # Per-timepoint sorted .h5ad files + ortholog lists (via LFS)
├── .gitattributes                               # Git LFS patterns for large binary files
└── README.md
```

---

## Environment setup

### Option A — Conda (recommended)

```bash
conda env create -f cycle_GAN/cycle_GAN.yml
conda activate cycle_GAN
pip install harmonypy
```

### Option B — pip

```bash
python -m pip install \
    torch==2.5.* torchvision==0.20.* \
    numpy scipy pandas matplotlib scikit-learn \
    anndata scanpy umap-learn h5py harmonypy \
    jupyterlab
```

> **GPU**: a CUDA 12.1-compatible GPU is strongly recommended for training notebooks (03, 04, 05). Inference in the analysis notebooks (01, 02, 06) can run on CPU.

### R dependencies (for kBET evaluation)

```r
install.packages("BiocManager")
BiocManager::install("kBET")   # or from https://github.com/theislab/kBET
```

---

## Large-file storage (Git LFS)

Files larger than 100 MB are tracked with **Git LFS**. Install it before cloning:

```bash
# macOS
brew install git-lfs

# Ubuntu / Debian
sudo apt-get install git-lfs

# then once, globally
git lfs install
```

After cloning, all LFS pointers are resolved automatically. Without LFS the notebooks that load pre-trained weights or expression matrices will fail.

### Required large files

| Path | Used by | Approx. size |
|------|---------|-------------|
| `processed_data/Human1_recode_TF.h5ad` | 01, 03 | ~7 GB |
| `processed_data/Human2_recode_TF.h5ad` | 01, 02, 04 | ~5 GB |
| `processed_data/Human_1_TF.h5ad` | 01 | ~6 GB |
| `processed_data/Human_2_TF.h5ad` | 01, 04 | ~5 GB |
| `processed_data/Macaque_recode_TF.h5ad` | 02, 04 | ~4 GB |
| `processed_data/Mouse_recode_TF.h5ad` | 02 | — |
| `processed_data/WT_recode_TF.h5ad` | 03 | — |
| `processed_data/GATA46_recode_TF.h5ad` | 03 | — |
| `cycle_GAN/batch_effect/dataset5/b1_exprs.txt` | 05, 06 | ~522 MB |
| `cycle_GAN/batch_effect/dataset5/b2_exprs.txt` | 05, 06 | ~476 MB |
| `cycle_GAN/results_conditional_cycle_GAN/expe_2110_all_genes_loss_increasing_humans/generator{12,21}_weights_step_20000` | 01 | ~125 MB each |
| `cycle_GAN/results_recode_Humans/generator{12,21}_weights_step_16000` | 01 | ~132 MB each |
| `cycle_GAN/results_conditional_cycle_GAN_monkey_mouse/expe_2301_macaque_mouse_corrected_ESC/generator{12,21}_weights_step_18000` | 02 | ~120 MB each |
| `cycle_GAN/results_recode_Human_Mouse/generator{12,21}_weights_step_20000` | 02 | — |
| `cycle_GAN/results_recode_Macaque_Human/generator{12,21}_weights_step_20000` | 02 | — |
| `cycle_GAN/results_batch_dataset5_conditional/expe_060226_ratio_condition_2/generator{12,21}_weights_step_28000` | 05, 06 | ~60 MB each |
| `cycle_GAN/results_batch_dataset5_conditional/expe_120226_ratio_condition_10/generator{12,21}_weights_step_24000` | 06 | ~60 MB each |

---

## Notebook workflow

Run notebooks in order within `cycle_GAN/`:

1. **`01_data_processing_humans.ipynb`** — load raw human scRNA-seq, select TF genes, recode. Produces `Human{1,2}_recode_TF.h5ad`.
2. **`02_data_processing_multispecies.ipynb`** — same pipeline for macaque and mouse; maps orthologs. Uses `orthologs_*.txt` from `single_cell_sorted/`.
3. **`03_train_cyclocross_human.ipynb`** — conditional CycleGAN training on WT vs GATA4/6-dKO human germ cells.
4. **`04_train_cyclocross_interspecies.ipynb`** — conditional CycleGAN training on human ↔ macaque / mouse.
5. **`05_batch_effect_study.ipynb`** — train and evaluate batch integration on the PBMC benchmark (Dataset 5).
6. **`06_batch_integration_analysis.ipynb`** — load pre-trained models, compute UMAP / kBET / silhouette metrics, generate figures.

---

## Citation

If you use CycloCross, please cite the associated publication (to be added).
