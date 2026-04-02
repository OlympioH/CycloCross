# scGAN Demo Environment Setup

## Environment Status

The previous `cycle_GAN` environment was not stable: `import torch` segfaulted because the environment mixed Conda GPU libraries with pip-installed CUDA packages, and the host NVIDIA driver is not available in this session.

This project now uses a clean CPU-only Conda environment defined in `cycle_GAN.yml`.

## Environment Design

The replacement environment is intentionally conservative:

- Python 3.11 instead of 3.13
- Conda-only scientific stack
- CPU-only PyTorch
- No CUDA, cuDNN, NCCL, or pip-installed `nvidia-*` packages

This is the most reliable setup for the notebooks in this workspace until GPU driver support is restored.

## Recreate the Environment

```bash
conda env remove -n cycle_GAN -y
conda env create -f cycle_GAN.yml
conda activate cycle_GAN
python -m ipykernel install --user --name cycle_GAN --display-name "Python 3.11 (cycle_GAN)"
```

## Included Packages

The clean environment includes the packages required by the active PyTorch notebooks and evaluation utilities:

- PyTorch
- torchvision
- scanpy
- anndata
- umap-learn
- numpy
- scipy
- pandas
- matplotlib
- scikit-learn
- h5py
- ipykernel
- jupyterlab

## What This Environment Supports

- `cycle_GAN.py`
- `cycle_GAN_GPU.py` running on CPU fallback
- `conditional_cycle_GAN_GPU_interspecies.ipynb`
- `conditional_cycle_GAN_GPU_human.ipynb`
- `evaluation.py`
- most data-processing notebooks that depend on Scanpy/AnnData

## What It Does Not Support

The legacy `scGAN/` TensorFlow 1.x code is not included in this environment. That code needs a separate legacy environment and should not share dependencies with the current PyTorch notebooks.

## Validation

After creating the environment, verify the critical imports:

```bash
python -c "import torch, anndata, scanpy, umap; print(torch.__version__, torch.cuda.is_available())"
```

Expected result:

- imports complete without a crash
- `torch.cuda.is_available()` returns `False`

## Notes

- If GPU support is needed later, fix the system NVIDIA driver first.
- After that, create a separate GPU environment rather than mixing CPU and GPU packages into this one.
