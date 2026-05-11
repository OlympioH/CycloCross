# CycloCross

**Conditional CycleGAN for cross-species and batch-effect correction in single-cell RNA-seq data.**

CycloCross trains a pair of conditional generators to translate gene-expression profiles between biological conditions (species, donors, batches) while preserving cell-type identity via a conditioning signal.

---


## Environment setup

### Option A — Conda 

```bash
conda env create -f cycle_GAN/cycle_GAN.yml
conda activate cycle_GAN
pip install harmonypy
```

### Option B — uv

```
uv init CycloCross
```

> **GPU**: a CUDA 12.1-compatible GPU is strongly recommended for training notebooks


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
| `processed_data/Macaque_recode_TF.h5ad` | 02, 04 | ~4 GB |
| `processed_data/Mouse_recode_TF.h5ad` | 02 | — |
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

## Citation

If you use CycloCross, please cite the associated publication (to be added).
