"""
Main Script for TT_SVD Quantization with Flexible Precision Support - OPTIMIZED
FULL TT-GROUP ACTIVATION PIPELINE IMPLEMENTED - MEMORY EFFICIENT & FAST
Supports FP32, FP16, and various quantization settings (W4A16, W16A8, etc.)
"""

import argparse
import os
import re
from typing import Dict, Iterable, Tuple, Optional
import numpy as np
import torch
import math
from PIL import Image
from pytorch_lightning import seed_everything
from tqdm import tqdm
from torchvision.utils import make_grid
from torchvision.transforms.functional import to_pil_image
from torch.cuda.amp import autocast
from glob import glob

from diffusion import create_diffusion
from diffusers.models import AutoencoderKL
from utils.download import find_model, ensure_sd_vae
from models.models import DiT_models
from utils.logger_setup import create_logger
import time
# Import the OPTIMIZED quantization functions
from quantization import (
    apply_global_tt_svd_quantization,
    apply_timestep_aware_activation_quantization,
    verify_quantization,
    enable_fast_inference_mode,
    enable_memory_efficient_mode,
    clear_weight_cache,
    get_loader,
    compute_layerwise_errors,
    compute_weight_errors,
)

# ================================================================================
# Model size helpers
# ================================================================================

def benchmark_latency(args, model, diffusion, vae, device, num_warmup=3, num_iters=10):
    """
    Measure end-to-end sampling latency (UNet + diffusion loop + VAE decode)
    in ms / image.

    Runs:
      - num_warmup warm-up iterations (not timed)
      - num_iters timed iterations

    Returns:
      (mean_latency_ms_per_image, std_latency_ms_per_image)
    """
    model.eval()
    using_cfg = args.cfg_scale > 1.0
    n = args.batch_size

    # Use same autocast policy as validate_model/sample_fid
    sample_context = autocast() if getattr(args, "use_fp16", False) else torch.cuda.amp.autocast(enabled=False)

    times_per_image = []

    for it in range(num_warmup + num_iters):
        # --------------------------
        # 1) Build a synthetic batch
        # --------------------------
        z = torch.randn(
            n,
            model.in_channels,
            model.input_size,
            model.input_size,
            device=device,
        )
        y = torch.randint(0, args.num_classes, (n,), device=device)

        if using_cfg:
            z = torch.cat([z, z], 0)
            y_null = torch.full((n,), 1000, device=device, dtype=y.dtype)
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
        else:
            model_kwargs = dict(y=y)

        # Match precision mode
        if getattr(args, "use_fp16", False):
            z = z.half()

        # --------------------------
        # 2) Time full sampling pass
        # --------------------------
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with sample_context:
            samples = diffusion.ddim_sample_loop(
                model,
                z.shape,
                z,
                clip_denoised=False,
                model_kwargs=model_kwargs,
                progress=False,
                device=device,
            )

        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)

        # Decode with VAE (end-to-end latency)
        samples = vae.decode(samples / 0.18215).sample

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        # --------------------------
        # 3) Record latency
        # --------------------------
        if it >= num_warmup:  # skip warmup
            batch_time_s = t1 - t0
            ms_per_image = 1000.0 * batch_time_s / float(n)
            times_per_image.append(ms_per_image)

        # Clean up
        del z, y, samples
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mean_ms = float(np.mean(times_per_image))
    std_ms = float(np.std(times_per_image))
    return mean_ms, std_ms


def _format_bytes(nbytes: int) -> str:
    units = ["B","KB","MB","GB","TB"]
    x = float(nbytes)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            return f"{x:.2f} {u}"
        x /= 1024.0

def bytes_of_state_dict(
    state_dict: Dict[str, torch.Tensor],
    exclude: Optional[Iterable[str]] = None,
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
) -> Tuple[int, Dict[torch.dtype, int]]:
    """Compute true byte size of state_dict with storage de-duplication"""
    exclude = set(exclude or [])
    inc_pat = re.compile(include_regex) if include_regex else None
    exc_pat = re.compile(exclude_regex) if exclude_regex else None

    seen_storage_ptrs = set()
    total_bytes = 0
    by_dtype: Dict[torch.dtype, int] = {}

    for k, v in state_dict.items():
        if not torch.is_tensor(v):
            continue
        if k in exclude:
            continue
        if inc_pat and not inc_pat.search(k):
            continue
        if exc_pat and exc_pat.search(k):
            continue

        try:
            stor = v.untyped_storage()
            ptr = stor.data_ptr()
            nbytes = stor.nbytes()
        except AttributeError:
            stor = v.storage()
            ptr = stor.data_ptr()
            nbytes = stor.nbytes()

        if ptr in seen_storage_ptrs:
            continue
        seen_storage_ptrs.add(ptr)

        total_bytes += nbytes
        by_dtype[v.dtype] = by_dtype.get(v.dtype, 0) + nbytes

    return total_bytes, by_dtype

def calculate_model_size(
    model: torch.nn.Module,
    *,
    exclude: Optional[Iterable[str]] = None,
    include_regex: Optional[str] = None,
    exclude_regex: Optional[str] = None,
    verbose: bool = False,
) -> float:
    """Return total size (MB) of model state_dict with storage de-duplication"""
    sd = model.state_dict()
    total_bytes, by_dtype = bytes_of_state_dict(
        sd, exclude=exclude, include_regex=include_regex, exclude_regex=exclude_regex
    )
    if verbose:
        print("\n--- Model size report ---")
        print(f"Total persistent size: {_format_bytes(total_bytes)}")
        if by_dtype:
            print("By dtype:")
            for dtype, b in sorted(by_dtype.items(), key=lambda x: -x[1]):
                print(f"  {str(dtype):>12}: {_format_bytes(b)}")
    return total_bytes / (1024 * 1024)


def create_npz_from_sample_folder(sample_dir, num=50_000):
    """Create NPZ file from generated samples"""
    samples = []
    for i in tqdm(range(num), desc="Building .npz"):
        sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples.append(sample_np)
    samples = np.stack(samples)
    npz_path = f"{sample_dir}.npz"
    np.savez(npz_path, arr_0=samples)
    print(f"Saved: {npz_path}")
    return npz_path


def validate_model(args, model, diffusion, vae):
    """Generate validation samples"""
    seed_everything(args.seed)
    device = next(model.parameters()).device
    using_cfg = args.cfg_scale > 1.0

    # class_labels = [207, 360, 387, 974, 88, 979, 417, 279, 453, 653, 689, 669, 310, 10, 150, 847]
    class_labels = [207, 360, 387, 974, 88, 979, 417, 279, 353, 598, 555, 819, 950, 654, 366, 538]
    n = len(class_labels)
    z = torch.randn(n, 4, model.input_size, model.input_size, device=device)
    y = torch.tensor(class_labels, device=device)

    if using_cfg:
        z = torch.cat([z, z], 0)
        y_null = torch.tensor([1000] * n, device=device)
        y = torch.cat([y, y_null], 0)
        model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
    else:
        model_kwargs = dict(y=y)

    # Cast to appropriate precision
    if args.use_fp16:
        z = z.half()
    
    sample_context = autocast() if args.use_fp16 else torch.cuda.amp.autocast(enabled=False)
    
    with sample_context:
        samples = diffusion.ddim_sample_loop(
            model, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, progress=False, device=device
        )

    if using_cfg:
        samples, _ = samples.chunk(2, dim=0)

    samples = vae.decode(samples / 0.18215).sample
    samples = samples.detach().clamp_(-1, 1)

    os.makedirs(args.experiment_dir, exist_ok=True)
    per_img_dir = os.path.join(args.experiment_dir, "samples_png")
    os.makedirs(per_img_dir, exist_ok=True)

    # Save grid at 800 DPI
    grid = make_grid(samples, nrow=4, normalize=True, value_range=(-1, 1))
    grid_pil = to_pil_image(grid)
    grid_path = os.path.join(args.experiment_dir, "sample_grid.png")
    grid_pil.save(grid_path, dpi=(800, 800))

    # Save individual images
    for i, img in enumerate(samples):
        img01 = ((img + 1) / 2).clamp_(0, 1)
        pil = to_pil_image(img01)
        cls = class_labels[i] if i < len(class_labels) else i
        img_path = os.path.join(per_img_dir, f"{i:03d}_cls{int(cls)}.png")
        pil.save(img_path, dpi=(800, 800))

    print(f"Saved validation samples to: {grid_path}")


def sample_fid(args, model, diffusion, vae):
    """Generate FID samples"""
    seed_everything(args.seed)
    device = next(model.parameters()).device
    using_cfg = args.cfg_scale > 1.0
    
    sample_dir = f"{args.experiment_dir}/samples"
    os.makedirs(sample_dir, exist_ok=True)
    
    n = args.batch_size
    total_samples = int(math.ceil(args.num_fid_samples / n) * n)
    iterations = total_samples // n
    
    sample_context = autocast() if args.use_fp16 else torch.cuda.amp.autocast(enabled=False)
    
    total = 0
    for _ in tqdm(range(iterations), desc="Generating FID samples"):
        z = torch.randn(n, model.in_channels, model.input_size, model.input_size, device=device)
        y = torch.randint(0, args.num_classes, (n,), device=device)
        
        if using_cfg:
            z = torch.cat([z, z], 0)
            y_null = torch.tensor([1000] * n, device=device)
            y = torch.cat([y, y_null], 0)
            model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
        else:
            model_kwargs = dict(y=y)
        
        # Cast to appropriate precision
        if args.use_fp16:
            z = z.half()
        
        with sample_context:
            samples = diffusion.ddim_sample_loop(
                model, z.shape, z, clip_denoised=False,
                model_kwargs=model_kwargs, progress=False, device=device
            )
        
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)
        
        samples = vae.decode(samples / 0.18215).sample
        samples = torch.clamp(127.5 * samples + 128.0, 0, 255)
        samples = samples.permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()
        
        for i, sample in enumerate(samples):
            Image.fromarray(sample).save(f"{sample_dir}/{total + i:06d}.png")
        total += n
    
    create_npz_from_sample_folder(sample_dir, args.num_fid_samples)

def main():
    args = create_argparser().parse_args()
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Determine precision mode
    use_fp32 = (args.wbits == 32 and args.abits == 32)
    use_fp16_only = (args.wbits == 16 and args.abits == 16)
    use_quantization = not (use_fp32 or use_fp16_only)
    
    # Set flag for FP16 usage in sampling (quantized runs + FP16 baseline)
    args.use_fp16 = use_fp16_only or use_quantization
    
    # Setup directories
    os.makedirs(args.results_dir, exist_ok=True)
    experiment_index = len(glob(f"{args.results_dir}/*"))
    
    if use_fp32:
        exp_name = "fp32_baseline"
    elif use_fp16_only:
        exp_name = "fp16_baseline"
    else:
        exp_name = (
            f"tt_svd_w{args.wbits}a{args.abits}_cfg{args.cfg_scale}"
            f"_steps{args.num_sampling_steps}_image_{args.image_size}_seed{args.seed}"
        )
    
    experiment_dir = f"{args.results_dir}/{experiment_index:03d}-{exp_name}"
    args.experiment_dir = experiment_dir
    os.makedirs(experiment_dir, exist_ok=True)
    
    logger = create_logger(experiment_dir)
    
    print("\n" + "=" * 80)
    if use_fp32:
        print("FP32 BASELINE MODE")
        print("=" * 80)
        print("Running with full precision (no quantization)")
    elif use_fp16_only:
        print("FP16 BASELINE MODE")
        print("=" * 80)
        print("Running with half precision (no quantization)")
    else:
        print("TT SVD QUANTIZATION MODE - OPTIMIZED")
        print("=" * 80)
        print(f"Configuration: W{args.wbits}A{args.abits}")
        print("FULL TT-GROUP ACTIVATION PIPELINE: ENABLED")
        print("MEMORY EFFICIENT MODE: ENABLED")
        print("FAST INFERENCE MODE: AVAILABLE")
    
    print(f"Results: {experiment_dir}")
    print("=" * 80 + "\n")
    
    # -------------------------------------------------------------------------
    # Load baseline FP32 model
    # -------------------------------------------------------------------------
    latent_size = args.image_size // 8
    model = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    ).to(device)
    
    ckpt_path = args.ckpt or f"DiT-XL-2-{args.image_size}x{args.image_size}.pt"
    state_dict = find_model(ckpt_path)
    model.load_state_dict(state_dict)
    model.eval()
    
    # ------------------------ BASELINE SIZE (FP32) ---------------------------
    print("\n" + "=" * 80)
    print("BASELINE MODEL SIZE (Pre-Processing)")
    print("=" * 80)
    baseline_fp32_mb = calculate_model_size(model, verbose=args.size_verbose)
    print(f"Baseline (FP32) total: {baseline_fp32_mb:.2f} MB")
    
    # ------------------------ BASELINE SIZE (FP16) ---------------------------
    # This is the "pure FP16" baseline many papers report against
    model_fp16_baseline = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    ).to(device)
    model_fp16_baseline.load_state_dict(state_dict)
    model_fp16_baseline = model_fp16_baseline.half()
    model_fp16_baseline.eval()
    baseline_fp16_mb = calculate_model_size(model_fp16_baseline, verbose=False)
    del model_fp16_baseline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    print(f"Baseline (FP16) total: {baseline_fp16_mb:.2f} MB\n")
    
    diffusion = create_diffusion(str(args.num_sampling_steps))
    # Ensure SD VAE weights are available locally (auto-download from Hugging Face if needed)
    try:
        ensure_sd_vae(args.vae)
    except Exception as e:
        print(f"Warning: could not auto-download SD VAE: {e}")
        print(f"Make sure ./pretrained_models/sd-vae-ft-{args.vae} exists before running.")
    vae = AutoencoderKL.from_pretrained(
        f"./pretrained_models/sd-vae-ft-{args.vae}"
    ).to(device)
    
    # Reference FP32 model for error computation
    print("Creating reference model for error computation...")
    original_model_ref = DiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes
    ).to(device)
    original_model_ref.load_state_dict(state_dict)
    original_model_ref.eval()
    
    # Will hold model size right after quantization / precision conversion
    post_mb = baseline_fp32_mb
    
    # -------------------------------------------------------------------------
    # Branch based on precision mode
    # -------------------------------------------------------------------------
    if use_fp32:
        # FP32 mode: Keep model as is
        print("=" * 80)
        print("SKIPPING QUANTIZATION (FP32 Mode)")
        print("=" * 80)
        print("Model will run in full FP32 precision\n")
        
        post_mb = baseline_fp32_mb
    
    elif use_fp16_only:
        # FP16 mode: Convert to half precision
        print("=" * 80)
        print("CONVERTING TO FP16")
        print("=" * 80)
        model = model.half()
        print("Model converted to FP16 precision\n")
        
        post_mb = calculate_model_size(model, verbose=args.size_verbose)
        print(f"FP16 model size (current dtype): {post_mb:.2f} MB")
        if baseline_fp32_mb > 0:
            print(
                f"Size reduction vs FP32: {baseline_fp32_mb - post_mb:.2f} MB "
                f"({100 * (1 - post_mb / baseline_fp32_mb):.1f}% smaller)\n"
            )
    
    else:
        # ---------------------------------------------------------------------
        # TT-SVD Quantization mode with FULL TT-GROUP ACTIVATION PIPELINE
        # ---------------------------------------------------------------------
        mapping_dir = f"{experiment_dir}/tt_svd_mappings"
        os.makedirs(mapping_dir, exist_ok=True)
        
        # Parse group sizes (TT-SVD will override these with optimal ones)
        args.weight_group_size = eval(args.weight_group_size) if isinstance(args.weight_group_size, str) else args.weight_group_size
        args.act_group_size = eval(args.act_group_size) if isinstance(args.act_group_size, str) else args.act_group_size
        
        # STEP 1: Apply TT-SVD Weight Quantization (EXPORTS TT GROUPS)
        print("=" * 80)
        print("STEP 1: Applying TT-SVD Weight Quantization")
        print("=" * 80)
        print("This step will export TT groups for activation quantization...")
        print("MEMORY EFFICIENT MODE: ENABLED (No pre-dequantization)")
        
        # Get calibration data for better candidate evaluation
        calibration_loader = get_loader(args.calib_data_path, nsamples=128, batch_size=16)
        
        model = apply_global_tt_svd_quantization(model, args, calibration_loader, logger=logger)
        
        # STEP 2: Apply TT-Group Aware Activation Quantization
        if args.abits < 16:
            print("=" * 80)
            print("STEP 2: Applying TT-Group Aware Activation Quantization")
            print("=" * 80)
            print("Using TT groups from weight quantization for activation alignment...")
            
            model = apply_timestep_aware_activation_quantization(model, args, calibration_loader, logger=logger)
        else:
            print("=" * 80)
            print("STEP 2: SKIPPING Activation Quantization (abits >= 16)")
            print("=" * 80)
            print("Activations will remain in FP16 precision\n")
        
        # STEP 3: Verify Quantization with TT-Group Check
        print("=" * 80)
        print("STEP 3: Verifying TT-Group Quantization Pipeline")
        print("=" * 80)
        quantization_ok = verify_quantization(model, args, logger=logger)
        if not quantization_ok:
            print("\nWARNING: TT-SVD QUANTIZATION VERIFICATION FAILED")
            print("Proceeding anyway, but results may be unexpected\n")
        
        # Model size AFTER TT-SVD, at current dtypes (usually FP32 weights + int weights + FP32 scales)
        print("\n" + "=" * 80)
        print("MODEL SIZE CALCULATION (Post-TT-SVD Processing, current dtype)")
        print("=" * 80)
        post_mb = calculate_model_size(model, verbose=args.size_verbose)
        print(f"Post-TT-SVD size (current dtype): {post_mb:.2f} MB")
        
        if post_mb > 0 and baseline_fp32_mb > 0:
            print(
                f"Compression vs FP32 (current dtype): {baseline_fp32_mb / post_mb:.2f}x "
                f"({baseline_fp32_mb:.2f} MB -> {post_mb:.2f} MB)"
            )
            print(
                f"Size reduction vs FP32: {baseline_fp32_mb - post_mb:.2f} MB "
                f"({100 * (1 - post_mb / baseline_fp32_mb):.1f}% smaller)"
            )
        print("=" * 80 + "\n")
        
        # STEP 4: Error Analysis (done in FP32 for both models)
        print("=" * 80)
        print("STEP 4: ERROR ANALYSIS")
        print("=" * 80)
        
        # Get calibration dataloader for error computation
        error_dataloader = get_loader(args.calib_data_path, nsamples=64, batch_size=8)
        
        # Convert both models to FP32 for fair error comparison
        print("Converting models to FP32 for error computation...")
        original_model_ref_fp32 = original_model_ref.float()
        quantized_model_fp32 = model.float()
        
        # Compute activation errors
        print("Computing activation errors...")
        activation_errors_df = compute_layerwise_errors(
            original_model_ref_fp32, quantized_model_fp32, error_dataloader, device, args
        )
        
        # Compute weight errors  
        print("Computing weight errors...")
        weight_errors_df = compute_weight_errors(
            original_model_ref_fp32, quantized_model_fp32, args
        )
        
        print("Error computation completed!")
        
        # Convert quantized model back to appropriate precision for sampling
        print("Converting quantized model back to FP16 for sampling...")
        model = model.half()
    
    # -------------------------------------------------------------------------
    # FINAL STEP: Generate Samples
    # -------------------------------------------------------------------------
    print("=" * 80)
    print("GENERATING SAMPLES")
    print("=" * 80)
    
    model.to(device)
    
    # Enable fast inference for quantized models
    if use_quantization:
        print("Enabling FAST INFERENCE mode for sampling...")
        model = enable_fast_inference_mode(model, logger)
        print("   Cached weights for fast sampling")
    
    # Set precision for sampling
    if not use_fp32:
        model = model.half()
    
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    torch.set_grad_enabled(False)
    
    # -------------------------------------------------
    # LATENCY BENCHMARK (this is what you put in paper)
    # -------------------------------------------------
    # print("\nBenchmarking sampling latency...")
    # avg_ms, std_ms = benchmark_latency(args, model, diffusion, vae, device)
    # print(
    #     f"Latency: {avg_ms:.2f} ± {std_ms:.2f} ms / image "
    #     f"(batch = {args.batch_size}, steps = {args.num_sampling_steps})"
    # )
    model = enable_fast_inference_mode(model, logger)
    
    print("Generating validation samples...")
    validate_model(args, model, diffusion, vae)
    
    if args.num_fid_samples > 0:
        print(f"\nGenerating {args.num_fid_samples} FID samples...")
        sample_fid(args, model, diffusion, vae)
    
    # Switch back to memory efficient mode after sampling to save memory
    if use_quantization:
        print("Switching back to MEMORY EFFICIENT mode...")
        model = enable_memory_efficient_mode(model, logger)
        print("   Cleared weight caches, using on-the-fly dequantization")
    
    # -------------------------------------------------------------------------
    # FINAL PERSISTENT MODEL SIZE (THIS IS WHAT YOU QUOTE IN THE PAPER)
    # -------------------------------------------------------------------------
    final_mb = calculate_model_size(model, verbose=args.size_verbose)
    
    print("\n" + "=" * 80)
    print("FINAL MODEL SIZE (Persistent, deployable checkpoint)")
    print("=" * 80)
    print(f"Final model size: {final_mb:.2f} MB")
    
    if baseline_fp32_mb > 0 and final_mb > 0:
        print(
            f"Compression vs FP32: {baseline_fp32_mb / final_mb:.2f}x "
            f"({baseline_fp32_mb:.2f} MB -> {final_mb:.2f} MB)"
        )
    if baseline_fp16_mb > 0 and final_mb > 0:
        print(
            f"Compression vs FP16: {baseline_fp16_mb / final_mb:.2f}x "
            f"({baseline_fp16_mb:.2f} MB -> {final_mb:.2f} MB)"
        )
    print("=" * 80 + "\n")
    
    print("COMPLETE!")
    print(f"\nResults saved to: {experiment_dir}")
    
    if use_quantization:
        tt_groups_map = getattr(model, 'tt_groups_map', {})
        print(f"TT-Group Pipeline: {len(tt_groups_map)} layers with aligned weight/activation groups")
        print("Current Mode: MEMORY_EFFICIENT (optimal for storage)")
        print("Use enable_fast_inference_mode() for faster sampling if needed")
    print()


def create_argparser():
    parser = argparse.ArgumentParser()
    
    # Quantization settings
    parser.add_argument('--wbits', type=int, default=4,
                       help='Weight bits (4, 8, 16, 32). Use 32 for FP32, 16 for FP16.')
    parser.add_argument('--abits', type=int, default=8,
                       help='Activation bits (4, 8, 16, 32). Use 32 for FP32, 16 for FP16.')
    parser.add_argument('--w_sym', action='store_true',
                       help='Use symmetric quantization for weights')
    parser.add_argument('--a_sym', action='store_true',
                       help='Use symmetric quantization for activations')
    parser.add_argument('--weight_group_size', type=str, default='128',
                       help='Group size for weight quantization (TT-SVD will override)')
    parser.add_argument('--act_group_size', type=str, default='128',
                       help='Group size for activation quantization (TT-SVD will override)')
    parser.add_argument('--w_clip_ratio', type=float, default=1.0,
                       help='Clipping ratio for weight quantization')
    parser.add_argument('--a_clip_ratio', type=float, default=1.0,
                       help='Clipping ratio for activation quantization')
    parser.add_argument('--memory_budget', type=float, default=0.0,
                       help='Memory budget in MB for global optimization (0 = auto)')
    parser.add_argument('--num_timestep_buckets', type=int, default=8,
                       help='Number of timestep buckets for activation stats')
    parser.add_argument('--smoothing_factor', type=float, default=0.0,
                       help='SmoothQuant smoothing factor (0.0-1.0)')
    
    # Model settings
    parser.add_argument("--model", type=str, default="DiT-XL/2",
                       choices=['DiT-XL/2', 'DiT-XL/4', 'DiT-XL/8', 
                               'DiT-L/2', 'DiT-L/4', 'DiT-L/8',
                               'DiT-B/2', 'DiT-B/4', 'DiT-B/8',
                               'DiT-S/2', 'DiT-S/4', 'DiT-S/8'])
    parser.add_argument("--vae", type=str, default="mse",
                       choices=["ema", "mse"])
    parser.add_argument("--image-size", type=int, default=256,
                       choices=[256, 512])
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--ckpt", type=str, default=None,
                       help='Path to model checkpoint')
    
    parser.add_argument('--calib_data_path', type=str, default='./cali_data/cali_data_256.pth')
    
    # Sampling settings
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--cfg-scale", type=float, default=1.5,
                       help='Classifier-free guidance scale')
    parser.add_argument("--num-sampling-steps", type=int, default=100,
                       help='Number of DDIM sampling steps')
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-fid-samples", type=int, default=10000,
                       help='Number of samples for FID calculation (0 = skip)')
    
    # Misc
    parser.add_argument("--results-dir", type=str, default="./final_results")
    parser.add_argument("--tf32", action="store_true",
                       help='Enable TF32 for faster computation on Ampere GPUs')
    parser.add_argument("--size-verbose", action="store_true",
                       help="Print dtype breakdowns for size reports")
    
    return parser


if __name__ == "__main__":
    main()