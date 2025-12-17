# TGQ - Tensor train informed Grouping for efficient low-bit Quantization

This repository contains code for TGQ that performs efficient low bit quantization on diffusion transformers. It includes utilities to calibrate, quantize, test and analyze quantized models.


## Repository layout

- `quant_main.py` - Main entry script for running experiments and evaluation.
- `quantization.py` - Quantization algorithms and helper functions (TT-SVD, activation quantizers, helpers).
- `datautils.py` - Calibration dataset loader and gradient utilities.
- `models/` - Model definitions and helpers.
- `pretrained_models/` - Suggested place for large pretrained weights.
- `cali_data/` - (ignored) Calibration data `.pth` files used by the calibration routines.
- `final_paper_results/` - Output/results from experiments.
- `evaluations/` - Evaluation utilities and data references (follows ADM Tensorflow evaluation suite. Refer to [https://github.com/openai/guided-diffusion/tree/main/evaluations](https://github.com/openai/guided-diffusion/tree/main/evaluations) for enviornment setup for the evaluations.)
- `utils/` - Download & logger helpers.

## Quick prerequisites

- Conda (Miniconda or Anaconda) installed and available on your PATH.
- A GPU with a supported CUDA driver is recommended for reasonable speed; CPU-only will also work but significantly slower.

## Create a conda environment (recommended)

Create and activate an environment with Python 3.10 (example):

```bash
conda create -n tgq python=3.10 -y
conda activate tgq
pip install -r requirements.txt
```

## Prepare data & pretrained weights

- Put large pretrained files (for example, `DiT-XL-2-256x256.pt`, safetensors, VAE weights) in `pretrained_models/`.
- Put calibration data (e.g. `cali_data_256.pth`, `cali_data_512.pth`) in `cali_data/`.


## Running the code

- The project entrypoint is `quant_main.py`. Use the `--help` flag to see available options and arguments:

Example Script:
```bash
python quant_main.py --wbits 4 --abits 8 --num-fid-samples 1000 --cfg-scale 1.5 --image-size 256
```

## Tips and troubleshooting

- GPU memory: quantization and calibration can be memory-hungry. If you encounter OOMs, reduce `batch_size` or use fewer calibration samples.
- CUDA/toolkit mismatch: If PyTorch cannot see the GPU, make sure the NVIDIA driver and CUDA toolkit are compatible with the PyTorch CUDA build you installed.
- If you run into import errors for missing packages, install them via `pip install <package>`.
