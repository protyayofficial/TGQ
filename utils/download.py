# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Functions for downloading pre-trained DiT models
"""
from torchvision.datasets.utils import download_url
import torch
import os
import shutil
try:
    from huggingface_hub import snapshot_download
except Exception:
    snapshot_download = None


pretrained_models = {'DiT-XL-2-512x512.pt', 'DiT-XL-2-256x256.pt'}


def find_model(model_name):
    """
    Finds a pre-trained DiT model, downloading it if necessary. Alternatively, loads a model from a local path.
    """
    if model_name in pretrained_models:  # Find/download our pre-trained DiT checkpoints
        return download_model(model_name)
    else:  # Load a custom DiT checkpoint:
        assert os.path.isfile(model_name), f'Could not find DiT checkpoint at {model_name}'
        checkpoint = torch.load(model_name, map_location=lambda storage, loc: storage)
        if "ema" in checkpoint:  # supports checkpoints from train.py
            checkpoint = checkpoint["ema"]
        return checkpoint


def download_model(model_name):
    """
    Downloads a pre-trained DiT model from the web.
    """
    assert model_name in pretrained_models
    local_path = f'./pretrained_models/{model_name}'
    if not os.path.isfile(local_path):
        os.makedirs('./pretrained_models', exist_ok=True)
        web_path = f'https://dl.fbaipublicfiles.com/DiT/models/{model_name}'
        # download to the local pretrained_models directory
        download_url(web_path, './pretrained_models')
    model = torch.load(local_path, map_location=lambda storage, loc: storage)
    return model


def ensure_sd_vae(vae_name: str = "mse") -> str:
    """Ensure SD VAE checkpoint directory exists under `./pretrained_models/sd-vae-ft-{vae_name}`.

    If missing, attempt to download from Hugging Face (requires `huggingface_hub`).
    Returns the local directory path for the VAE.
    """
    repo_map = {
        "mse": "stabilityai/sd-vae-ft-mse",
        "ema": "stabilityai/sd-vae-ft-ema",
    }
    repo_id = repo_map.get(vae_name, f"stabilityai/sd-vae-ft-{vae_name}")
    target_dir = os.path.join("./pretrained_models", f"sd-vae-ft-{vae_name}")
    # Quick existence check: look for a config or model file
    if os.path.isdir(target_dir) and os.listdir(target_dir):
        return target_dir

    if snapshot_download is None:
        raise RuntimeError(
            "huggingface_hub is not installed. Install it with `pip install huggingface-hub` to enable auto-download of SD VAE models."
        )

    os.makedirs("./pretrained_models", exist_ok=True)
    print(f"SD VAE directory missing; downloading {repo_id} from Hugging Face...")
    local_repo = snapshot_download(repo_id)
    # copy snapshot into pretrained_models folder
    try:
        shutil.copytree(local_repo, target_dir, dirs_exist_ok=True)
    except Exception:
        # fallback: try to move if copy fails
        try:
            shutil.copy(local_repo, target_dir)
        except Exception:
            pass
    return target_dir


if __name__ == "__main__":
    # Download all DiT checkpoints
    for model in pretrained_models:
        download_model(model)
    print('Done.')
