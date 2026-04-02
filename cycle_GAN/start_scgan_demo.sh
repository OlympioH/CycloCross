#!/bin/bash

# Quick Start Script for scGAN Demo
# This script activates the environment and launches the notebook

echo "=========================================="
echo "  scGAN Demo - Quick Start"
echo "=========================================="
echo ""

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Error: conda not found"
    echo "Please install Miniconda or Anaconda first"
    exit 1
fi

# Check if cycle_GAN environment exists
if ! conda env list | grep -q "cycle_GAN"; then
    echo "❌ Error: cycle_GAN environment not found"
    echo "Creating cycle_GAN environment..."
    conda create -n cycle_GAN python=3.13 -y
    conda activate cycle_GAN
    conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
    pip install scanpy anndata umap-learn matplotlib pandas numpy jupyter
else
    echo "✅ cycle_GAN environment found"
fi

# Activate environment
echo ""
echo "Activating cycle_GAN environment..."
source $(conda info --base)/etc/profile.d/conda.sh
conda activate cycle_GAN

# Verify installation
echo ""
echo "Verifying packages..."
python << 'EOF'
import torch
import scanpy as sc
import anndata

print(f"✅ PyTorch {torch.__version__} (CUDA: {torch.cuda.is_available()})")
print(f"✅ Scanpy {sc.__version__}")
print(f"✅ AnnData {anndata.__version__}")
print("")
print("Environment is ready!")
EOF

# Launch options
echo ""
echo "=========================================="
echo "  Launch Options"
echo "=========================================="
echo ""
echo "1. Open scGAN_demo.ipynb in VS Code and select kernel: Python 3.13.7 ('cycle_GAN')"
echo ""
echo "2. Or launch JupyterLab:"
echo "   jupyter lab scGAN_demo.ipynb"
echo ""
echo "3. Or run Python interactively:"
echo "   python"
echo ""
echo "=========================================="
