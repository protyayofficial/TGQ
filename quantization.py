"""
BULLETPROOF MATHEMATICAL TT-SVD QUANTIZATION - OPTIMIZED VERSION
With global optimization, timestep-aware activation handling, and MEMORY EFFICIENCY
FULL TT-GROUP ACTIVATION PIPELINE IMPLEMENTED - SPEED & MEMORY OPTIMIZED
PERFORMANCE OPTIMIZATIONS: Precomputed boundaries (optional, no logic changes)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import os
from scipy.optimize import linear_sum_assignment
import pandas as pd
from tqdm import tqdm
import math

# ============================================================================
# SECTION 1: OPTIMIZED MATHEMATICAL TT-SVD DECOMPOSITION
# ============================================================================

class MathematicalTTSVD:
    """
    Pure mathematical TT-SVD based on Oseledets' original algorithm
    Enhanced with structural priors for quantization
    """
    
    def __init__(self, num_sampling_steps: int = 100, relative_error: float = 1e-3):
        self.num_sampling_steps = num_sampling_steps
        self.relative_error = relative_error
        self.timesteps = self._compute_uniform_timesteps(num_sampling_steps)
    
    def _compute_uniform_timesteps(self, num_steps: int) -> List[int]:
        """Compute mathematically uniform timestep distribution"""
        if num_steps <= 10:
            return list(range(num_steps))
        else:
            step_interval = max(1, num_steps // 10)
            timesteps = [i * step_interval for i in range(10)]
            timesteps[-1] = num_steps - 1
            return timesteps
    
    def optimal_tensor_shape(self, matrix_shape: Tuple[int, int]) -> Tuple[int, ...]:
        """
        4-way balanced tensorization using nearest square factors
        """
        m, n = matrix_shape
        
        # Find d1: factor of m closest to sqrt(m)
        d1 = self._nearest_factor(m, int(np.sqrt(m)))
        d2 = m // d1
        
        # Find d3: factor of n closest to sqrt(n)
        d3 = self._nearest_factor(n, int(np.sqrt(n)))
        d4 = n // d3
        
        return (d1, d2, d3, d4)
    
    def _mathematical_factors(self, n: int) -> List[int]:
        """Mathematical factorization preferring balanced dimensions"""
        factors = []
        for i in range(1, int(np.sqrt(n)) + 1):
            if n % i == 0:
                factors.append(i)
                if i != n // i:
                    factors.append(n // i)
        return sorted(factors, key=lambda x: abs(x - np.sqrt(n)))
    
    def _svd_informed_shape(self, matrix_shape: Tuple[int, int]) -> Tuple[int, ...]:
        """Use SVD to determine mathematically optimal tensor shape"""
        m, n = matrix_shape
        
        # For large matrices, use balanced 4D tensorization
        if m * n >= 4096:
            d1 = self._nearest_factor(m, int(np.sqrt(m)))
            d2 = m // d1
            d3 = self._nearest_factor(n, int(np.sqrt(n)))
            d4 = n // d3
            return (d1, d2, d3, d4)
        else:
            # For smaller matrices, use 2D or 3D
            return (m, n)
    
    def _nearest_factor(self, n: int, target: int) -> int:
        """Find factor of n closest to target"""
        factors = [f for f in self._mathematical_factors(n) if f <= n]
        return min(factors, key=lambda x: abs(x - target))
    
    def true_tt_decomposition(self, weight: torch.Tensor) -> Tuple[List[torch.Tensor], List[int]]:
        """
        Correct TT-SVD (Oseledets) with dynamic ranks and energy criterion.
        Returns:
        cores: list of tensors with shapes (r_k, s_k, r_{k+1})
        ranks: [r_1=1, r_2, ..., r_{d+1}=1]
        """
        shape = self.optimal_tensor_shape(weight.shape)          # (d1, d2, d3, 16)
        tensor = weight.reshape(shape)

        # Treat as (r1=1, n1, n2, ..., nd)
        modes = list(shape)
        cores: List[torch.Tensor] = []
        ranks: List[int] = [1]

        # Ensure we have a relative error tolerance
        rel_err = float(getattr(self, "relative_error", 1e-3))

        # Current tensor has shape (r_k, n_k, ..., n_d); start with r1=1
        current = tensor.unsqueeze(0)  # (1, n1, n2, ..., nd)

        for k in range(len(modes) - 1):
            r_k = ranks[-1]
            n_k = current.shape[1]
            rest = int(np.prod(list(current.shape[2:])))  # n_{k+1}...n_d

            # Matricize: (r_k * n_k) x (rest)
            M = current.reshape(r_k * n_k, rest)

            # SVD
            U, S, Vh = torch.linalg.svd(M, full_matrices=False)

            # Rank selection by energy (1 - rel_err coverage)
            energy = (S ** 2)
            total = energy.sum()
            cutoff = (1.0 - rel_err) * total
            r_next = int((torch.cumsum(energy, dim=0) >= cutoff).nonzero()[0].item() + 1)
            r_next = max(1, min(r_next, U.shape[1]))

            # Core k: reshape U[:, :r_next] -> (r_k, n_k, r_{k+1})
            core_k = U[:, :r_next].reshape(r_k, n_k, r_next)
            cores.append(core_k)
            ranks.append(r_next)

            # Propagate residual: (r_{k+1}, n_{k+1}, ..., n_d)
            current = (torch.diag(S[:r_next]) @ Vh[:r_next, :]).reshape(r_next, *current.shape[2:])

        # Final core: (r_d, n_d, r_{d+1}=1)
        r_d = ranks[-1]
        n_d = current.shape[1]
        cores.append(current.reshape(r_d, n_d, 1))
        ranks.append(1)

        return cores, ranks

    
    def compute_channel_signatures(self, weight: torch.Tensor) -> torch.Tensor:
        """
        Compute per-channel signatures using TT-SVD structural priors
        Returns feature matrix of shape [in_features, feature_dim]
        """
        out_features, in_features = weight.shape
        
        try:
            # Perform TT-SVD to get structural information
            cores, ranks = self.true_tt_decomposition(weight)
            
            # Compute multiple channel importance measures
            features = []
            
            # 1. Column norms (classical importance)
            col_norms = torch.norm(weight, dim=0, p=2)  # [in_features]
            features.append(col_norms)
            
            # 2. Column max absolute values (sensitivity proxy)
            col_max = torch.max(torch.abs(weight), dim=0)[0]  # [in_features]
            features.append(col_max)
            
            # 3. TT-core energy contributions (structural importance)
            if len(cores) >= 2:
                # Use first core that contains input channel information
                first_core = cores[0]
                if first_core.dim() >= 2:
                    core_energy = torch.norm(first_core, dim=tuple(range(1, first_core.dim())), p=2)
                    # Interpolate to match in_features if needed
                    if core_energy.shape[0] != in_features:
                        core_energy = F.interpolate(
                            core_energy.unsqueeze(0).unsqueeze(0),
                            size=in_features,
                            mode='linear'
                        ).squeeze()
                    features.append(core_energy)
            
            # 4. Singular value energy distribution - FIXED VERSION
            try:
                # SVD of weight matrix
                U, s, Vh = torch.linalg.svd(weight.float(), full_matrices=False)
                energy_ratios = s / (s.sum() + 1e-8)  # [rank]
                # Vh shape: [rank, in_features]
                # FIXED: Proper weighted sum across singular vectors
                channel_energy = (torch.abs(Vh) * energy_ratios.unsqueeze(1)).sum(dim=0)  # [in_features]
                
                if channel_energy.shape[0] != in_features:
                    channel_energy = F.interpolate(
                        channel_energy.unsqueeze(0).unsqueeze(0),
                        size=in_features,
                        mode='linear'
                    ).squeeze()
                features.append(channel_energy)
            except:
                pass
            
            # Stack all features
            feature_matrix = torch.stack(features, dim=1)  # [in_features, num_features]
            
            # Normalize features
            feature_matrix = feature_matrix / (torch.norm(feature_matrix, dim=0, keepdim=True) + 1e-8)
            
            return feature_matrix
            
        except Exception as e:
            # Fallback: use simple norms
            col_norms = torch.norm(weight, dim=0, p=2)
            col_max = torch.max(torch.abs(weight), dim=0)[0]
            feature_matrix = torch.stack([col_norms, col_max], dim=1)
            feature_matrix = feature_matrix / (torch.norm(feature_matrix, dim=0, keepdim=True) + 1e-8)
            return feature_matrix
    
    def generate_grouping_candidates(self, weight: torch.Tensor, 
                                   min_groups: int = 8, max_groups: int = 64) -> List[List[int]]:
        """
        Generate multiple grouping candidates using TT-SVD structural priors
        Returns list of grouping configurations
        """
        out_features, in_features = weight.shape
        
        # Get channel signatures
        feature_matrix = self.compute_channel_signatures(weight)
        
        candidates = []
        
        # Generate candidates with different granularities
        target_group_sizes = [16, 32, 64, 128]
        
        for target_size in target_group_sizes:
            if target_size >= in_features:
                continue
                
            # Simple uniform grouping candidate
            uniform_groups = self._uniform_grouping(in_features, target_size)
            candidates.append(uniform_groups)
            
            # K-means based grouping (simplified)
            try:
                kmeans_groups = self._kmeans_grouping(feature_matrix, target_size, in_features)
                if kmeans_groups and sum(kmeans_groups) == in_features:
                    candidates.append(kmeans_groups)
            except:
                pass
        
        tt_groups = self._tt_informed_grouping(weight, in_features)
        if tt_groups and sum(tt_groups) == in_features:
            candidates.append(tt_groups)

        
        # Remove duplicates
        unique_candidates = []
        seen_configs = set()
        for candidate in candidates:
            config_str = ','.join(map(str, candidate))
            if config_str not in seen_configs:
                seen_configs.add(config_str)
                unique_candidates.append(candidate)
        
        return unique_candidates
    
    def _uniform_grouping(self, total_size: int, target_group_size: int) -> List[int]:
        """Create uniform grouping"""
        num_full_groups = total_size // target_group_size
        remainder = total_size % target_group_size
        
        groups = [target_group_size] * num_full_groups
        if remainder > 0:
            groups.append(remainder)
        
        return groups
    
    def _kmeans_grouping(self, features: torch.Tensor, target_size: int, in_features: int) -> List[int]:
        """Simple k-means like grouping (simplified for speed)"""
        # Use random projection for fast clustering
        np_features = features.cpu().numpy()
        
        # Simple sorting-based clustering (fast approximation)
        scores = np_features.mean(axis=1)
        sorted_indices = np.argsort(scores)
        
        # Create balanced groups
        num_groups = max(1, in_features // target_size)
        groups = []
        current_group = 0
        
        for i in range(num_groups):
            group_size = in_features // num_groups
            if i < in_features % num_groups:
                group_size += 1
            groups.append(group_size)
        
        return groups
    
    def _tt_informed_grouping(self, weight: torch.Tensor, in_features: int) -> List[int]:
        """TT-SVD informed grouping based on structural ranks"""
        try:
            cores, ranks = self.true_tt_decomposition(weight)
            avg_rank = float(np.mean(ranks[1:-1])) if len(ranks) > 2 else float(ranks[0])
            
            # Group size inversely proportional to rank (more structure = smaller groups)
            base_size = max(16, int(in_features / (avg_rank * 2)))
            base_size = min(base_size, in_features)
            
            return self._uniform_grouping(in_features, base_size)
        except:
            return [in_features]



# ============================================================================
# SECTION 2: GLOBAL OPTIMIZATION SOLVER
# ============================================================================

class GlobalQuantizationSolver:
    """
    Global optimization solver for mixed-precision quantization
    Solves multiple-choice knapsack problem for optimal candidate selection
    """
    
    def __init__(self, budget_type: str = "memory", budget_value: float = 0.5):
        self.budget_type = budget_type  # "memory" or "distortion"
        self.budget_value = budget_value
        self.layer_data = {}
    
    def add_layer_candidates(self, layer_name: str, candidates: List[Dict]):
        """Add candidate data for a layer"""
        self.layer_data[layer_name] = candidates
    
    def solve_knapsack(self) -> Dict[str, Dict]:
        """
        Solve multiple-choice knapsack problem
        Returns selected candidate for each layer
        """
        layer_names = list(self.layer_data.keys())
        if not layer_names:
            return {}
        
        # Discretize budget for DP
        if self.budget_type == "memory":
            total_budget = self.budget_value * 1024 * 1024  # Convert MB to bytes
            slot_size = 1024  # 1KB slots
            budget_slots = int(total_budget // slot_size)
            num_slots = budget_slots + 1  # Ensure we have slots from 0 to budget_slots
            budget_readable_mb = total_budget / 1024 / 1024  # FIX: Define for print
        else:
            # For distortion budget, we'll use normalized units
            slot_size = 0.01
            budget_slots = int(self.budget_value // slot_size)
            num_slots = budget_slots + 1
            budget_readable_mb = self.budget_value  # FIX: Define for print
        
        print(f"Global solver: budget={budget_readable_mb:.1f}MB, budget_slots={budget_slots}")  # FIX: Use defined variable
        
        # Initialize DP tables
        dp = [float('inf')] * (num_slots + 1)
        dp[0] = 0
        choices = [{} for _ in range(num_slots + 1)]
        
        # Dynamic programming
        for layer_idx, layer_name in enumerate(layer_names):
            new_dp = [float('inf')] * (num_slots + 1)
            new_choices = [{} for _ in range(num_slots + 1)]
            
            for slot in range(num_slots + 1):
                if dp[slot] == float('inf'):
                    continue
                
                for cand_idx, candidate in enumerate(self.layer_data[layer_name]):
                    if self.budget_type == "memory":
                        cost = candidate.get('memory_bytes', 0)
                        value = candidate.get('distortion', 0)
                    else:
                        cost = candidate.get('distortion', 0)
                        value = candidate.get('memory_bytes', 0)
                    
                    cost_slots = int(cost // slot_size)
                    new_slot = min(num_slots, slot + cost_slots)
                    
                    new_value = dp[slot] + value
                    if new_value < new_dp[new_slot]:
                        new_dp[new_slot] = new_value
                        new_choices[new_slot] = choices[slot].copy()
                        new_choices[new_slot][layer_name] = candidate
            
            dp = new_dp
            choices = new_choices
        
        # Find best solution under budget - ENFORCE BUDGET CONSTRAINT
        best_slot = None
        best_value = float('inf')
        
        for slot in range(budget_slots + 1):  # Only consider slots within budget
            if dp[slot] < best_value:
                best_value = dp[slot]
                best_slot = slot
        
        # Fallback if no solution found within budget
        if best_slot is None:
            print("Warning: No solution found within budget, using greedy fallback")
            return self.solve_greedy()
        
        print(f"Global solver: best_slot={best_slot}, best_value={best_value:.6f}")
        return choices[best_slot] if best_slot < len(choices) else {}
    
    def solve_greedy(self) -> Dict[str, Dict]:
        """
        Greedy solver as fallback
        Selects candidates with best distortion-memory tradeoff
        """
        selected = {}
        
        for layer_name, candidates in self.layer_data.items():
            if not candidates:
                continue
            
            # Find candidate with best distortion per memory
            best_score = float('inf')
            best_candidate = None
            
            for candidate in candidates:
                distortion = candidate.get('distortion', 0)
                memory = candidate.get('memory_bytes', 1)
                score = distortion / memory
                
                if score < best_score:
                    best_score = score
                    best_candidate = candidate
            
            if best_candidate:
                selected[layer_name] = best_candidate
        
        return selected

# ============================================================================
# SECTION 3: OPTIMIZED MATHEMATICAL QUANTIZED LINEAR - MEMORY EFFICIENT
# ============================================================================

class MathematicalTTLinear(nn.Module):
    """
    OPTIMIZED Linear layer with mathematically principled TT-SVD quantization
    - MEMORY EFFICIENT: No pre-dequantization storage
    - FAST INFERENCE: Optional weight caching
    - GLOBAL OPTIMIZATION: Multiple candidate evaluation
    """
    
    def __init__(self, original_layer, args, tt_svd, layer_name, logger=None):
        super().__init__()
        self.args = args
        self.layer_name = layer_name
        self.logger = logger
        self.tt_svd = tt_svd
        
        self.out_features = original_layer.weight.shape[0]
        self.in_features = original_layer.weight.shape[1]
        
        # Store original weight and bias
        self.weight_fp16_original = original_layer.weight.data.clone()
        if original_layer.bias is not None:
            self.register_buffer('bias', original_layer.bias.data.clone())
        else:
            self.bias = None
        
        # Candidate storage
        self.candidates = []
        self.selected_candidate = None
        
        # Quantization buffers - ONLY STORE QUANTIZED WEIGHTS
        self.register_buffer('weight_int', None)
        self.register_buffer('scales', None)
        self.register_buffer('zeros', None)
        
        # Cache for fast inference (optional) - PROPERLY INITIALIZE
        self.register_buffer('_cached_weight', None)  # FIX: Use register_buffer
        
        self.quantized = False
        self.memory_efficient = True  # Default to memory efficient mode
        
        if logger:
            logger.info(f"Mathematical TT-SVD: {layer_name}")
            logger.info(f"   Dimensions: {self.out_features} x {self.in_features}")
    
    def generate_candidates(self, calibration_inputs: Optional[torch.Tensor] = None) -> List[Dict]:
        """Generate and evaluate quantization candidates using forward error"""
        if self.logger:
            self.logger.info(f"Generating candidates for {self.layer_name}")
        
        # Generate grouping candidates
        grouping_candidates = self.tt_svd.generate_grouping_candidates(
            self.weight_fp16_original
        )
        
        candidates = []
        
        for i, groups in enumerate(grouping_candidates):
            candidate_data = self._evaluate_candidate(groups, i, calibration_inputs)
            if candidate_data:
                candidates.append(candidate_data)
        
        self.candidates = candidates
        return candidates
    
    def _evaluate_candidate(self, groups: List[int], candidate_id: int, 
                      calibration_inputs: Optional[torch.Tensor] = None) -> Dict:
        """Evaluate a specific candidate grouping using forward error - MEMORY EFFICIENT"""
        try:
            # Quantize with this grouping
            w_int, scales, zeros = quantize_weight_per_group_real(
                self.weight_fp16_original,
                n_bits=self.args.wbits,
                groups=groups,
                sym=self.args.w_sym,
                clip_ratio=self.args.w_clip_ratio
            )
            
            # Compute distortion - USE FORWARD ERROR IF CALIBRATION INPUTS AVAILABLE
            if calibration_inputs is not None and calibration_inputs.shape[0] > 0:
                # Dequantize temporarily for evaluation
                weight_dequant = dequantize_weight_per_group_fast(
                    w_int, scales, zeros, groups,
                    self.args.wbits, self.args.w_sym, self.in_features,
                    dtype=calibration_inputs.dtype
                )
                
                # Compute forward pass with both original and quantized weights
                with torch.no_grad():
                    batch_size = min(16, calibration_inputs.shape[0])
                    total_rmse = 0.0
                    total_y_norm = 0.0
                    total_el = 0
                    
                    for i in range(0, calibration_inputs.shape[0], batch_size):
                        end_idx = min(i + batch_size, calibration_inputs.shape[0])
                        batch_inputs = calibration_inputs[i:end_idx]
                        
                        inputs_batch = batch_inputs.to(weight_dequant.device).to(weight_dequant.dtype)
                        weight_orig_converted = self.weight_fp16_original.to(weight_dequant.dtype)
                        bias_converted = self.bias.to(weight_dequant.dtype) if self.bias is not None else None
                        
                        # Original forward
                        Y_fp16 = F.linear(inputs_batch, weight_orig_converted, bias_converted)
                        
                        # Quantized forward
                        Y_quant = F.linear(inputs_batch, weight_dequant, bias_converted)
                        
                        # Compute batch RMSE and norm
                        error = Y_quant - Y_fp16
                        batch_rmse = torch.sum(error ** 2).item()
                        batch_y_norm = torch.sum(Y_fp16 ** 2).item()
                        batch_el = error.numel()
                        
                        total_rmse += batch_rmse
                        total_y_norm += batch_y_norm
                        total_el += batch_el
                        
                        # Clear batch from GPU
                        del inputs_batch, Y_fp16, Y_quant, error, weight_orig_converted
                        if bias_converted is not None and bias_converted is not self.bias:
                            del bias_converted
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    
                    # Compute overall relative error
                    if total_el > 0:
                        rmse = math.sqrt(total_rmse / total_el)
                        ref_norm = math.sqrt(total_y_norm / total_el)
                        distortion = rmse / (ref_norm + 1e-8)  # Relative error
                    else:
                        distortion = float('inf')
                    
                    if self.logger:
                        self.logger.info(f"   Candidate {candidate_id}: groups={len(groups)}, forward_rmse={distortion:.6f}, total_el={total_el}")
            else:
                # Fallback to weight error if no calibration data
                weight_dequant = dequantize_weight_per_group_fast(
                    w_int, scales, zeros, groups,
                    self.args.wbits, self.args.w_sym, self.in_features,
                    dtype=torch.float32
                )
                weight_orig_converted = self.weight_fp16_original.to(weight_dequant.dtype)
                error = weight_dequant - weight_orig_converted
                distortion = torch.sqrt(torch.mean(error ** 2)).item()
                if self.logger:
                    self.logger.info(f"   Candidate {candidate_id}: groups={len(groups)}, weight_rmse={distortion:.6f}")
            
            # Compute memory usage
            memory_bytes = self._compute_memory_usage(w_int, scales, zeros)
            
            candidate_data = {
                'candidate_id': candidate_id,
                'groups': groups,
                'distortion': distortion,
                'memory_bytes': memory_bytes,
                'weight_int': w_int,
                'scales': scales,
                'zeros': zeros,
                'num_groups': len(groups),
                'avg_group_size': sum(groups) / len(groups) if groups else 0
            }
            
            # Clean up
            del weight_dequant
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return candidate_data
            
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Candidate evaluation failed: {e}")
            return None
    
    def _compute_memory_usage(self, w_int: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> float:
        """Compute memory usage in bytes - ONLY QUANTIZED STORAGE"""
        w_bytes = w_int.numel() * w_int.element_size()
        scales_bytes = scales.numel() * scales.element_size()
        zeros_bytes = zeros.numel() * zeros.element_size()
        
        return w_bytes + scales_bytes + zeros_bytes
    
    def select_candidate(self, candidate_data: Dict):
        """Select and apply a specific candidate - NO PRE-DEQUANTIZATION"""
        self.selected_candidate = candidate_data
        
        # Store quantized tensors ONLY
        self.weight_int = candidate_data['weight_int']
        self.scales = candidate_data['scales']
        self.zeros = candidate_data['zeros']
        
        # CRITICAL: Don't pre-dequantize - we'll dequantize on-the-fly or cache
        self.quantized = True
        self.memory_efficient = True  # Start in memory efficient mode
        
        if self.logger:
            self.logger.info(f"Selected candidate for {self.layer_name}:")
            self.logger.info(f"   Groups: {len(candidate_data['groups'])}")
            self.logger.info(f"   Avg size: {candidate_data['avg_group_size']:.1f}")
            self.logger.info(f"   Distortion: {candidate_data['distortion']:.6f}")
            self.logger.info(f"   Memory: {candidate_data['memory_bytes'] / 1024:.1f} KB")
            self.logger.info(f"   Mode: MEMORY_EFFICIENT")
    
    def quantize_weights(self):
        """Quantize weights (legacy support)"""
        if self.args.wbits >= 16 or not self.candidates:
            self.register_buffer('weight_fp16', self.weight_fp16_original)
            self.quantized = False
            return
        
        # Select best candidate by distortion
        best_candidate = min(self.candidates, key=lambda x: x['distortion'])
        self.select_candidate(best_candidate)
        
        del self.weight_fp16_original
    
    def forward(self, x):
        """OPTIMIZED forward pass with memory efficiency and speed options"""
        if not self.quantized:
            # FP16 path
            weight = self.weight_fp16_original
        elif self._cached_weight is not None:
            # FAST PATH: Use cached dequantized weights
            weight = self._cached_weight
        else:
            # MEMORY EFFICIENT PATH: On-the-fly dequantization
            weight = dequantize_weight_per_group_fast(
                self.weight_int, self.scales, self.zeros, 
                self.selected_candidate['groups'], self.args.wbits, self.args.w_sym,
                self.in_features, dtype=x.dtype
            )
        
        # Ensure dtype matching
        if weight.dtype != x.dtype:
            weight = weight.to(x.dtype)
        
        if self.bias is not None:
            if self.bias.dtype != x.dtype:
                bias = self.bias.to(x.dtype)
            else:
                bias = self.bias
        else:
            bias = None
        
        return F.linear(x, weight, bias)
    
    def use_memory_efficient_mode(self):
        """Switch to memory efficient mode (no caching)"""
        # FIX: Set to None instead of deleting
        self._cached_weight = None
        self.memory_efficient = True
        
    def use_fast_inference_mode(self):
        """Pre-dequantize and cache weights for fast inference"""
        if self.quantized and self._cached_weight is None:  # FIX: Check for None
            with torch.no_grad():
                self._cached_weight = dequantize_weight_per_group_fast(
                    self.weight_int, self.scales, self.zeros,
                    self.selected_candidate['groups'], self.args.wbits, self.args.w_sym,
                    self.in_features, dtype=torch.float16
                )
            self.memory_efficient = False

# ============================================================================
# SECTION 4: TIMESTEP-AWARE ACTIVATION QUANTIZATION WITH TT-GROUP SUPPORT
# ============================================================================

class TimestepAwareActivationQuantizer:
    """
    Timestep-aware activation quantization with SmoothQuant-like scaling
    Handles diffusion timestep-dependent outliers with TT-group alignment
    """
    
    def __init__(self, num_timestep_buckets: int = 8, smoothing_factor: float = 0.5):
        self.num_timestep_buckets = num_timestep_buckets
        self.smoothing_factor = smoothing_factor
        self.activation_stats = {}
        self.scaling_factors = {}
    
    def compute_timestep_buckets(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Convert timesteps to bucket indices"""
        # Normalize timesteps to [0, 1]
        if timesteps.max() > 1.0:
            timesteps_norm = timesteps.float() / 1000.0
        else:
            timesteps_norm = timesteps.float()
        
        # Assign to buckets
        bucket_size = 1.0 / self.num_timestep_buckets
        bucket_indices = (timesteps_norm / bucket_size).long()
        bucket_indices = torch.clamp(bucket_indices, 0, self.num_timestep_buckets - 1)
        
        return bucket_indices
    
    def collect_activation_stats(self, layer_name: str, activations: torch.Tensor, 
                               timesteps: torch.Tensor, groups: Optional[List[int]] = None):
        """Collect activation statistics per timestep bucket with TT group support"""
        if layer_name not in self.activation_stats:
            # Initialize with proper dimensions based on groups
            if groups is not None:
                num_groups = len(groups)
                self.activation_stats[layer_name] = {
                    'max_vals': torch.zeros(self.num_timestep_buckets, num_groups, 
                                          device=activations.device),
                    'counts': torch.zeros(self.num_timestep_buckets, device=activations.device),
                    'has_groups': True
                }
            else:
                # Use last dimension as channels for transformer activations
                channel_dim = activations.shape[-1]
                self.activation_stats[layer_name] = {
                    'max_vals': torch.zeros(self.num_timestep_buckets, channel_dim, 
                                          device=activations.device),
                    'counts': torch.zeros(self.num_timestep_buckets, device=activations.device),
                    'has_groups': False
                }
        
        bucket_indices = self.compute_timestep_buckets(timesteps)
        
        # Update statistics for each bucket
        for bucket_idx in range(self.num_timestep_buckets):
            bucket_mask = bucket_indices == bucket_idx
            if bucket_mask.any():
                bucket_activations = activations[bucket_mask]
                
                # Proper dimension handling for transformer activations
                if activations.dim() > 2:
                    # For [B, N, C] or [B, H, W, C] shapes, flatten batch and spatial dims
                    batch_size = bucket_activations.shape[0]
                    spatial_dims = bucket_activations.shape[1:-1]
                    spatial_size = np.prod(spatial_dims) if spatial_dims else 1
                    flattened_activations = bucket_activations.reshape(batch_size * spatial_size, -1)
                else:
                    # For [B, C] already flattened
                    flattened_activations = bucket_activations
                
                # TT-group aware max computation
                if groups is not None:
                    # Compute max per group instead of per channel
                    start_idx = 0
                    group_maxes = []
                    for group_size in groups:
                        end_idx = start_idx + group_size
                        
                        # Take slice along channel dimension (last dim after flattening)
                        group_activations = flattened_activations[:, start_idx:end_idx]
                        
                        # Max over batch*spatial and group channels
                        group_max = group_activations.abs().amax(dim=0)  # Max over batch
                        group_max = group_max.max()  # Max over the group channels
                        
                        group_maxes.append(group_max)
                        start_idx = end_idx
                    
                    channel_max = torch.stack(group_maxes)  # [num_groups]
                else:
                    # Original per-channel behavior
                    channel_max = flattened_activations.abs().amax(dim=0)  # [channels]
                
                current_max = self.activation_stats[layer_name]['max_vals'][bucket_idx]
                self.activation_stats[layer_name]['max_vals'][bucket_idx] = torch.maximum(
                    current_max, channel_max
                )
                self.activation_stats[layer_name]['counts'][bucket_idx] += bucket_mask.sum()
    
    def compute_scaling_factors(self, layer_name: str, weight: torch.Tensor, 
                              groups: Optional[List[int]] = None) -> torch.Tensor:
        """Compute SmoothQuant-like scaling factors with TT group support"""
        if layer_name not in self.activation_stats:
            return torch.ones(weight.shape[1], device=weight.device)
        
        # Get worst-case activation max across timestep buckets
        activation_max = self.activation_stats[layer_name]['max_vals'].amax(dim=0)
        activation_max = torch.clamp(activation_max, min=1e-8)
        
        # TT-group aware weight statistics
        if groups is not None and self.activation_stats[layer_name].get('has_groups', False):
            # Compute per-group weight max
            start_idx = 0
            weight_maxes = []
            for group_size in groups:
                end_idx = start_idx + group_size
                weight_group = weight[:, start_idx:end_idx]
                weight_max = weight_group.abs().amax()  # Max over entire group
                weight_maxes.append(weight_max)
                start_idx = end_idx
            
            weight_max = torch.stack(weight_maxes)  # [num_groups]
            weight_max = torch.clamp(weight_max, min=1e-8)
            
            # Apply SmoothQuant per group
            α = self.smoothing_factor
            scale_g = (activation_max ** α) / (weight_max ** (1 - α))
            
            # Expand from per-group to per-channel
            scaling_factors = []
            for i, group_size in enumerate(groups):
                scaling_factors.extend([scale_g[i]] * group_size)
            scaling = torch.tensor(scaling_factors, device=weight.device, dtype=weight.dtype)
            
        else:
            # Original per-channel logic
            weight_max = weight.abs().amax(dim=0)
            weight_max = torch.clamp(weight_max, min=1e-8)
            
            α = self.smoothing_factor
            scaling = (activation_max ** α) / (weight_max ** (1 - α))
        
        # Normalize scaling factors to avoid magnitude drift
        scaling = scaling / (scaling.mean() + 1e-8)
        
        self.scaling_factors[layer_name] = scaling
        return scaling
    
    def apply_scaling(self, layer_name: str, activations: torch.Tensor) -> torch.Tensor:
        """Apply scaling to activations"""
        if layer_name not in self.scaling_factors:
            return activations
        
        scaling = self.scaling_factors[layer_name]
        
        # Apply per-channel scaling
        if activations.dim() == 4:
            # CNN style: [B, C, H, W]
            scaling = scaling.view(1, -1, 1, 1)
        else:
            # Linear style: [B, C]
            scaling = scaling.view(1, -1)
        
        return activations / scaling

class OptimizedActivationQuantWrapper(nn.Module):
    """
    OPTIMIZED Activation quantization wrapper with timestep awareness and TT-group support
    """
    
    def __init__(self, module, args, layer_name, timestep_quantizer: TimestepAwareActivationQuantizer = None, logger=None):
        super().__init__()
        self.module = module
        self.args = args
        self.layer_name = layer_name
        self.logger = logger
        self.timestep_quantizer = timestep_quantizer
        self.quantization_enabled = True
        
        # Store scaling factors for this layer
        self.register_buffer('scaling_factors', None)
        
        # Store TT groups for activation quantization
        self.tt_groups = None
    
    def set_scaling_factors(self, scaling_factors: torch.Tensor):
        """Set pre-computed scaling factors"""
        self.scaling_factors = scaling_factors
    
    def forward(self, *args, **kwargs):
        # Extract timestep if available
        timestep = None
        if 'timestep' in kwargs:
            timestep = kwargs['timestep']
        elif len(args) > 1:
            # Assume second argument is timestep (common in diffusion models)
            timestep = args[1] if torch.is_tensor(args[1]) and args[1].dim() == 0 else None
        
        output = self.module(*args, **kwargs)
        
        # Only apply quantization to specific linear layers, not entire blocks
        if (self.quantization_enabled and self.args.abits < 16 and 
            hasattr(self.module, 'weight_fp16_original') and  # This ensures it's a linear layer
            output.shape[-1] == self.scaling_factors.shape[0] if self.scaling_factors is not None else True):
            
            # Apply scaling if available
            if self.scaling_factors is not None:
                if output.dim() == 4:
                    scaling = self.scaling_factors.view(1, -1, 1, 1)
                else:
                    scaling = self.scaling_factors.view(1, -1)
                output = output / scaling
            
            # TT-group aware activation quantization
            if hasattr(self, 'tt_groups') and self.tt_groups is not None:
                # Use TT-group quantization
                output = quantize_activation_per_group(
                    output,
                    groups=self.tt_groups,
                    n_bits=self.args.abits,
                    sym=self.args.a_sym,
                    clip_ratio=self.args.a_clip_ratio
                )
            else:
                # Fallback to standard activation quantization
                output = quantize_activation(
                    output,
                    n_bits=self.args.abits,
                    group_size=self.args.act_group_size if isinstance(self.args.act_group_size, int) else 0,
                    sym=self.args.a_sym,
                    clip_ratio=self.args.a_clip_ratio
                )
            
            # Remove scaling if applied
            if self.scaling_factors is not None:
                if output.dim() == 4:
                    scaling = self.scaling_factors.view(1, -1, 1, 1)
                else:
                    scaling = self.scaling_factors.view(1, -1)
                output = output * scaling
        
        return output
    
    def enable_quantization(self):
        self.quantization_enabled = True
    
    def disable_quantization(self):
        self.quantization_enabled = False

# ============================================================================
# SECTION 5: OPTIMIZED QUANTIZATION FUNCTIONS WITH TT-GROUP ACTIVATION SUPPORT
# ============================================================================

def pack_int4_to_uint8_fast(int4_tensor: torch.Tensor) -> torch.Tensor:
    """Fast packing: 2 int4 values -> 1 uint8 byte"""
    assert int4_tensor.dtype == torch.int8
    out_features, in_features = int4_tensor.shape
    
    if in_features % 2 != 0:
        pad = torch.zeros(out_features, 1, dtype=torch.int8, device=int4_tensor.device)
        int4_tensor = torch.cat([int4_tensor, pad], dim=1)
        in_features += 1
    
    int4_uint = int4_tensor.to(torch.uint8) & 0x0F
    packed = int4_uint[:, 0::2] | (int4_uint[:, 1::2] << 4)
    
    return packed

def unpack_uint8_to_int4_fast(packed_tensor: torch.Tensor, original_in_features: int, sym: bool = False) -> torch.Tensor:
    """Fast unpacking: 1 uint8 byte -> 2 int4 values using tensor operations"""
    out_features, packed_features = packed_tensor.shape
    
    # Use bit operations directly on tensors
    low_bits = packed_tensor & 0x0F
    high_bits = (packed_tensor >> 4) & 0x0F
    
    # Interleave low and high bits
    unpacked = torch.stack([low_bits, high_bits], dim=-1)
    unpacked = unpacked.reshape(out_features, packed_features * 2)
    unpacked = unpacked[:, :original_in_features].to(torch.int8)
    
    if sym:
        unpacked = torch.where(unpacked > 7, unpacked - 16, unpacked)
    
    return unpacked

@torch.no_grad()
def quantize_weight_per_group_real(W: torch.Tensor, n_bits: int, groups: List[int],
                                   sym: bool = True, clip_ratio: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mathematical quantization function"""
    if not W.is_contiguous():
        W = W.contiguous()
    
    assert sum(groups) == W.shape[1], f"Group sum mismatch: {sum(groups)} != {W.shape[1]}"
    assert all(g > 0 for g in groups), "Zero-sized groups are mathematically invalid"
    
    out_features, in_features = W.shape
    num_groups = len(groups)
    
    if sym:
        q_max = 2**(n_bits - 1) - 1
        q_min = -(2**(n_bits - 1))
    else:
        q_max = 2**n_bits - 1
        q_min = 0
    
    if n_bits <= 8:
        w_dtype = torch.uint8 if (not sym and n_bits == 8) else torch.int8
        w_int = torch.zeros(out_features, in_features, dtype=w_dtype, device=W.device)
    else:
        w_int = torch.zeros(out_features, in_features, dtype=torch.int16, device=W.device)
    
    scales = torch.zeros(out_features, num_groups, dtype=W.dtype, device=W.device)
    zeros = torch.zeros(out_features, num_groups, dtype=W.dtype, device=W.device)
    
    start_idx = 0
    for group_idx, group_size in enumerate(groups):
        end_idx = start_idx + group_size
        w_group = W[:, start_idx:end_idx].contiguous()
        
        if sym:
            w_max = w_group.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
            w_max = w_max * clip_ratio
            scale = w_max / q_max
            zero = torch.zeros_like(scale)
        else:
            w_max = w_group.amax(dim=-1, keepdim=True)
            w_min = w_group.amin(dim=-1, keepdim=True)
            w_max = w_max * clip_ratio
            w_min = w_min * clip_ratio
            scale = (w_max - w_min).clamp(min=1e-10) / q_max
            zero = torch.round(-w_min / scale).clamp_(min=q_min, max=q_max)
        
        w_q_int = torch.clamp(torch.round(w_group / scale) + zero, q_min, q_max)
        
        if n_bits <= 8:
            target_dtype = torch.uint8 if (not sym and n_bits == 8) else torch.int8
            w_int[:, start_idx:end_idx] = w_q_int.to(target_dtype)
        else:
            w_int[:, start_idx:end_idx] = w_q_int.to(torch.int16)

        
        scales[:, group_idx:group_idx+1] = scale
        zeros[:, group_idx:group_idx+1] = zero
        start_idx = end_idx
    
    if n_bits == 4:
        if not sym:
            w_int = w_int - q_min
        w_int = pack_int4_to_uint8_fast(w_int)
    
    return w_int, scales, zeros

def dequantize_weight_per_group_fast(w_int: torch.Tensor, scales: torch.Tensor, 
                                    zeros: torch.Tensor, groups: List[int],
                                    n_bits: int, sym: bool, original_in_features: int,
                                    dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """FAST dequantization function - optimized for speed"""
    out_features = w_int.shape[0]
    
    if n_bits == 4:
        w_int = unpack_uint8_to_int4_fast(w_int, original_in_features, sym=sym)
        if not sym:
            q_min = 0
            w_int = w_int.to(torch.int16) + q_min
    
    in_features = w_int.shape[1]
    w_float = torch.empty(out_features, in_features, dtype=dtype, device=w_int.device)
    
    start_idx = 0
    for group_idx, group_size in enumerate(groups):
        end_idx = start_idx + group_size
        w_q_int = w_int[:, start_idx:end_idx].to(dtype)
        scale = scales[:, group_idx:group_idx+1]
        zero = zeros[:, group_idx:group_idx+1]
        
        # Vectorized dequantization
        w_float[:, start_idx:end_idx] = (w_q_int - zero) * scale
        start_idx = end_idx
    
    return w_float

@torch.no_grad()
def quantize_activation(x: torch.Tensor, n_bits: int, group_size: int = 0,
                       sym: bool = False, clip_ratio: float = 1.0) -> torch.Tensor:
    """Mathematical activation quantization"""
    if n_bits >= 16:
        return x
    
    saved_shape = x.shape
    x = x.reshape(-1, saved_shape[-1])
    
    if group_size > 0 and saved_shape[-1] % group_size == 0:
        x = x.reshape(-1, group_size)
    
    if sym:
        x_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
        q_max = 2**(n_bits - 1) - 1
        q_min = -(2**(n_bits - 1))
        x_max = x_max * clip_ratio
        scales = x_max / q_max
        base = torch.zeros_like(scales)
    else:
        x_max = x.amax(dim=-1, keepdim=True)
        x_min = x.amin(dim=-1, keepdim=True)
        q_max = 2**n_bits - 1
        q_min = 0
        x_max = x_max * clip_ratio
        x_min = x_min * clip_ratio
        scales = (x_max - x_min).clamp(min=1e-10) / q_max
        base = torch.round(-x_min / scales).clamp_(min=q_min, max=q_max)
    
    x_q = torch.clamp(torch.round(x / scales) + base, q_min, q_max)
    x_q = (x_q - base) * scales
    
    return x_q.reshape(saved_shape)

@torch.no_grad()
def quantize_activation_per_group(x: torch.Tensor, groups: List[int], n_bits: int,
                                 sym: bool = False, clip_ratio: float = 1.0) -> torch.Tensor:
    """Mathematical activation quantization with TT groups"""
    if n_bits >= 16:
        return x
    
    saved_shape = x.shape
    x = x.reshape(-1, saved_shape[-1])  # [batch*spatial, in_features]
    
    # Split the input channels into TT groups
    start_idx = 0
    x_quant = torch.zeros_like(x)
    
    for group_size in groups:
        end_idx = start_idx + group_size
        x_group = x[:, start_idx:end_idx]
        
        # Quantize each group independently
        if sym:
            x_max = x_group.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
            q_max = 2**(n_bits - 1) - 1
            q_min = -(2**(n_bits - 1))
            x_max = x_max * clip_ratio
            scales = x_max / q_max
            base = torch.zeros_like(scales)
        else:
            x_max = x_group.amax(dim=-1, keepdim=True)
            x_min = x_group.amin(dim=-1, keepdim=True)
            q_max = 2**n_bits - 1
            q_min = 0
            x_max = x_max * clip_ratio
            x_min = x_min * clip_ratio
            scales = (x_max - x_min).clamp(min=1e-10) / q_max
            base = torch.round(-x_min / scales).clamp_(min=q_min, max=q_max)
        
        x_group_q = torch.clamp(torch.round(x_group / scales) + base, q_min, q_max)
        x_group_q = (x_group_q - base) * scales
        
        x_quant[:, start_idx:end_idx] = x_group_q
        start_idx = end_idx
    
    return x_quant.reshape(saved_shape)

# ============================================================================
# SECTION 6: OPTIMIZED MODEL APPLICATION FUNCTIONS WITH TT-GROUP SUPPORT
# ============================================================================

def apply_global_tt_svd_quantization(model, args, calibration_loader=None, logger=None):
    """Apply globally optimized TT-SVD quantization with TT-group export"""
    if logger:
        logger.info("\nApplying GLOBALLY OPTIMIZED TT-SVD Quantization...")
        logger.info(f"   Weight Bits: {args.wbits}")
        logger.info(f"   Activation Bits: {args.abits}")
        logger.info(f"   Global Optimization: ENABLED")
        logger.info(f"   Memory Efficient: ENABLED")
    else:
        print("\nApplying GLOBALLY OPTIMIZED TT-SVD Quantization...")
        print(f"   Weight Bits: {args.wbits}")
        print(f"   Activation Bits: {args.abits}")
        print(f"   Global Optimization: ENABLED")
        print(f"   Memory Efficient: ENABLED")
    
    tt_svd = MathematicalTTSVD(
        num_sampling_steps=args.num_sampling_steps,
        relative_error=1e-3
    )
    
    # Collect calibration data if provided
    calibration_data = {}
    if calibration_loader is not None:
        if logger:
            logger.info("Collecting calibration data...")
        calibration_data = collect_calibration_data(model, calibration_loader)
        if logger:
            logger.info(f"Collected calibration data for {len(calibration_data)} layers")
    
    # Calculate baseline memory usage for budget setting
    baseline_memory = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Estimate memory for uniform group size 16 (most expensive)
            in_features = module.weight.shape[1]
            groups = [16] * (in_features // 16)
            if in_features % 16 != 0:
                groups.append(in_features % 16)
            
            # Estimate memory for this candidate
            # w_bytes = (in_features * module.weight.shape[0] * 4) // 8  # 4 bits packed to uint8
            # scales_bytes = len(groups) * module.weight.shape[0] * 2  # FP16 scales
            # zeros_bytes = len(groups) * module.weight.shape[0] * 2  # FP16 zeros
            # baseline_memory += w_bytes + scales_bytes + zeros_bytes
            bits = getattr(args, "wbits", 4)
            if bits == 4:
                # 2 values per byte when packed
                w_bytes = (in_features * module.weight.shape[0]) // 2
            else:
                # 6/8-bit currently stored un-packed: 1 byte each ((bits+7)//8 == 1)
                w_bytes = in_features * module.weight.shape[0] * ((bits + 7) // 8)

            scales_bytes = len(groups) * module.weight.shape[0] * 2     # FP16 scales
            zeros_bytes  = len(groups) * module.weight.shape[0] * 2     # FP16 zeros
            baseline_memory += w_bytes + scales_bytes + zeros_bytes
    
    # Set meaningful budget - tight enough to force diversity
    if not hasattr(args, 'memory_budget') or args.memory_budget <= 0:
        # Use 60% of baseline as tight budget
        args.memory_budget = baseline_memory * 0.6 / (1024 * 1024)  # Convert to MB
        if logger:
            logger.info(f"Auto-set memory budget: {args.memory_budget:.1f} MB")
    
    # Initialize global solver
    global_solver = GlobalQuantizationSolver(
        budget_type="memory",
        budget_value=args.memory_budget
    )
    
    layers_data = {}
    tt_groups_map = {}  # Store TT groups for activation quantization
    
    # Generate candidates for all layers
    for block_idx in range(len(model.blocks)):
        block = model.blocks[block_idx]
        
        target_configs = [
            ('qkv', block.attn, 'qkv', f'blocks.{block_idx}.attn.qkv'),
            ('proj', block.attn, 'proj', f'blocks.{block_idx}.attn.proj'),
            ('fc1', block.mlp, 'fc1', f'blocks.{block_idx}.mlp.fc1'),
            ('fc2', block.mlp, 'fc2', f'blocks.{block_idx}.mlp.fc2'),
        ]
        
        if hasattr(block, 'adaLN_modulation'):
            for idx, layer in enumerate(block.adaLN_modulation):
                if isinstance(layer, nn.Linear):
                    layer_name = f'blocks.{block_idx}.adaLN_modulation.{idx}'
                    target_configs.append((f'adaLN_{idx}', block.adaLN_modulation, str(idx), layer_name))
        
        for attr_name, parent_module, layer_attr, layer_full_name in target_configs:
            if layer_attr.isdigit():
                original_layer = parent_module[int(layer_attr)]
            else:
                original_layer = getattr(parent_module, layer_attr)
            
            if not isinstance(original_layer, nn.Linear):
                continue
            
            # Create quantized layer and generate candidates WITH CALIBRATION DATA
            quant_layer = MathematicalTTLinear(original_layer, args, tt_svd, layer_full_name, logger)
            
            # Get calibration inputs for this layer if available
            calibration_inputs = calibration_data.get(layer_full_name, None)
            candidates = quant_layer.generate_candidates(calibration_inputs)
            
            # Store layer data
            layers_data[layer_full_name] = {
                'quant_layer': quant_layer,
                'parent_module': parent_module,
                'layer_attr': layer_attr,
                'candidates': candidates
            }
            
            # Add to global solver
            global_solver.add_layer_candidates(layer_full_name, candidates)
            
            if logger:
                logger.info(f"   {layer_full_name}: {len(candidates)} candidates")
    
    # Final layer processing
    if hasattr(model, 'final_layer') and hasattr(model.final_layer, 'adaLN_modulation'):
        for idx, layer in enumerate(model.final_layer.adaLN_modulation):
            if isinstance(layer, nn.Linear):
                layer_name = f'final_layer.adaLN_modulation.{idx}'
                quant_layer = MathematicalTTLinear(layer, args, tt_svd, layer_name, logger)
                
                # Get calibration inputs for this layer if available
                calibration_inputs = calibration_data.get(layer_name, None)
                candidates = quant_layer.generate_candidates(calibration_inputs)
                
                layers_data[layer_name] = {
                    'quant_layer': quant_layer,
                    'parent_module': model.final_layer.adaLN_modulation,
                    'layer_attr': str(idx),
                    'candidates': candidates
                }
                
                global_solver.add_layer_candidates(layer_name, candidates)
                
                if logger:
                    logger.info(f"   {layer_name}: {len(candidates)} candidates")
    
    # Solve global optimization
    if logger:
        logger.info("Solving global optimization...")
    
    selected_candidates = global_solver.solve_knapsack()
    
    if not selected_candidates:
        if logger:
            logger.warning("Global solver failed, using greedy selection")
        selected_candidates = global_solver.solve_greedy()
    
    # Apply selected candidates AND STORE TT GROUPS
    layers_quantized = 0
    for layer_name, candidate_data in selected_candidates.items():
        if layer_name in layers_data:
            quant_layer = layers_data[layer_name]['quant_layer']
            parent_module = layers_data[layer_name]['parent_module']
            layer_attr = layers_data[layer_name]['layer_attr']
            
            quant_layer.select_candidate(candidate_data)
            
            # Store TT groups for activation quantization
            tt_groups_map[layer_name] = candidate_data['groups']
            
            if layer_attr.isdigit():
                parent_module[int(layer_attr)] = quant_layer
            else:
                setattr(parent_module, layer_attr, quant_layer)
            
            layers_quantized += 1
    
    # Attach TT groups map to model for activation quantization
    model.tt_groups_map = tt_groups_map
    
    # Start in memory efficient mode by default
    model = enable_memory_efficient_mode(model, logger)
    
    # Log selection summary
    if logger:
        logger.info(f"Globally optimized {layers_quantized} layers")
        logger.info(f"   Selected {len(selected_candidates)} candidates")
        logger.info(f"   TT groups exported for {len(tt_groups_map)} layers")
        logger.info(f"   Default mode: MEMORY_EFFICIENT")
        
        # Log per-layer tradeoff table
        logger.info("\nPER-LAYER SELECTION SUMMARY:")
        logger.info(f"{'Layer':<50} {'Groups':<8} {'Avg Size':<10} {'Distortion':<12} {'Memory (KB)':<12}")
        logger.info("-" * 100)
        total_memory = 0
        for layer_name, candidate in selected_candidates.items():
            memory_kb = candidate['memory_bytes'] / 1024
            total_memory += memory_kb
            logger.info(f"{layer_name:<50} {candidate['num_groups']:<8} {candidate['avg_group_size']:<10.1f} "
                       f"{candidate['distortion']:<12.6f} {memory_kb:<12.1f}")
        logger.info(f"Total memory: {total_memory/1024:.2f} MB")
    
    return model

def apply_tt_svd_weight_quantization(model, args, logger=None):
    """Legacy function for backward compatibility"""
    return apply_global_tt_svd_quantization(model, args, None, logger)

def collect_timestep_activation_stats(model, timestep_quantizer, calibration_loader, num_batches: int = 16):
    """Collect timestep-aware activation statistics with TT group support - FIXED VERSION"""
    model.eval()
    device = next(model.parameters()).device
    
    # Get TT groups map from model
    tt_groups_map = getattr(model, 'tt_groups_map', {})
    
    # Store the last timestep in a way that hooks can access it
    model.last_timestep = None
    
    # Hook function to collect stats with TT group support - FIXED
    def hook_fn(module, input, output, layer_name):
        if len(input) > 0 and torch.is_tensor(input[0]):
            activations = input[0]
            timesteps = model.last_timestep  # Get from model attribute
            
            if timesteps is not None and activations is not None:
                # Ensure timesteps has the right shape
                if timesteps.dim() == 0:
                    # Single timestep for all batch
                    timesteps = timesteps.expand(activations.shape[0])
                elif timesteps.shape[0] == 1 and activations.shape[0] > 1:
                    # Single timestep repeated for batch
                    timesteps = timesteps.expand(activations.shape[0])
                
                # Get TT groups for this layer
                groups = tt_groups_map.get(layer_name, None)
                timestep_quantizer.collect_activation_stats(layer_name, activations, timesteps, groups)
    
    # Register hooks - FIXED: Hook individual linear layers
    hooks = []
    for name, module in model.named_modules():
        # Hook both regular Linear and our MathematicalTTLinear layers
        if isinstance(module, (nn.Linear, MathematicalTTLinear)):
            # Only hook layers that are likely to be in our quantization targets
            if any(x in name for x in ['qkv', 'proj', 'fc1', 'fc2', 'adaLN']):
                hook = module.register_forward_hook(
                    lambda m, i, o, n=name: hook_fn(m, i, o, n)
                )
                hooks.append(hook)
                print(f"Registered hook for: {name}")  # Debug
    
    # Run calibration - FIXED: Properly handle timestep storage
    with torch.no_grad():
        for batch_idx, (calib_x, calib_t, calib_y) in enumerate(calibration_loader):
            if batch_idx >= num_batches:
                break
            
            calib_x = calib_x.to(device)
            calib_t = calib_t.to(device)
            calib_y = calib_y.to(device)
            
            # Store timestep where hooks can access it
            model.last_timestep = calib_t
            
            # Forward pass
            _ = model(calib_x, calib_t, calib_y)
            
            # Clear for next batch
            model.last_timestep = None
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Debug: print collected stats
    print(f"Collected stats for {len(timestep_quantizer.activation_stats)} layers")
    for layer_name, stats in timestep_quantizer.activation_stats.items():
        print(f"  {layer_name}: counts={stats['counts'].sum().item()}")
    
    return timestep_quantizer.activation_stats

def apply_timestep_aware_activation_quantization(model, args, calibration_loader=None, logger=None):
    """Apply timestep-aware activation quantization with TT group support"""
    if args.abits >= 16:
        if logger:
            logger.info("Skipping activation quantization (abits >= 16)")
        return model
    
    if logger:
        logger.info(f"\nApplying TIMESTEP-AWARE activation quantization (A{args.abits})...")
    
    # Initialize timestep-aware quantizer
    timestep_quantizer = TimestepAwareActivationQuantizer(
        num_timestep_buckets=args.num_timestep_buckets if hasattr(args, 'num_timestep_buckets') else 8,
        smoothing_factor=args.smoothing_factor if hasattr(args, 'smoothing_factor') else 0.5
    )
    
    # Get TT groups map from model
    tt_groups_map = getattr(model, 'tt_groups_map', {})
    
    # Collect activation statistics if calibration data is provided
    if calibration_loader is not None:
        if logger:
            logger.info("Collecting timestep-aware activation statistics...")
        collect_timestep_activation_stats(model, timestep_quantizer, calibration_loader)
        if logger:
            logger.info(f"Collected stats for {len(timestep_quantizer.activation_stats)} layers")
    
    layers_wrapped = 0
    
    # Only wrap individual linear layers, not entire blocks
    for block_idx, block in enumerate(model.blocks):
        # Wrap individual linear layers instead of entire blocks
        linear_layers_to_wrap = [
            ('qkv', block.attn, 'qkv', f'blocks.{block_idx}.attn.qkv'),
            ('proj', block.attn, 'proj', f'blocks.{block_idx}.attn.proj'),
            ('fc1', block.mlp, 'fc1', f'blocks.{block_idx}.mlp.fc1'), 
            ('fc2', block.mlp, 'fc2', f'blocks.{block_idx}.mlp.fc2'),
        ]
        
        for attr_name, parent_module, layer_attr, layer_full_name in linear_layers_to_wrap:
            # Get the original layer
            if hasattr(parent_module, layer_attr):
                original_layer = getattr(parent_module, layer_attr)
                
                # Only wrap if it's a linear layer (MathematicalTTLinear or nn.Linear)
                if isinstance(original_layer, (nn.Linear, MathematicalTTLinear)):
                    # Get TT groups for this specific layer
                    groups = tt_groups_map.get(layer_full_name, None)
                    
                    # Compute scaling factors for this specific layer
                    scaling = None
                    if hasattr(original_layer, 'weight_fp16_original'):
                        scaling = timestep_quantizer.compute_scaling_factors(
                            layer_full_name, original_layer.weight_fp16_original, groups
                        )
                        if logger and scaling is not None:
                            logger.info(f"Computed scaling for {layer_full_name}: {scaling.shape[0]} channels")
                    
                    # Create wrapper for this specific linear layer
                    wrapper = OptimizedActivationQuantWrapper(
                        original_layer, args, layer_full_name, timestep_quantizer, logger
                    )
                    wrapper.tt_groups = groups
                    if scaling is not None:
                        wrapper.set_scaling_factors(scaling)
                    
                    # Replace the original layer with the wrapped version
                    setattr(parent_module, layer_attr, wrapper)
                    layers_wrapped += 1
                    if logger:
                        logger.info(f"Wrapped {layer_full_name} with TT groups")
    
    # Also wrap adaLN layers if they exist and have TT groups
    for block_idx, block in enumerate(model.blocks):
        if hasattr(block, 'adaLN_modulation'):
            for idx, layer in enumerate(block.adaLN_modulation):
                if isinstance(layer, (nn.Linear, MathematicalTTLinear)):
                    layer_name = f'blocks.{block_idx}.adaLN_modulation.{idx}'
                    groups = tt_groups_map.get(layer_name, None)
                    
                    if hasattr(layer, 'weight_fp16_original'):
                        scaling = timestep_quantizer.compute_scaling_factors(
                            layer_name, layer.weight_fp16_original, groups
                        )
                        
                        # Create wrapper for adaLN layer
                        wrapper = OptimizedActivationQuantWrapper(
                            layer, args, layer_name, timestep_quantizer, logger
                        )
                        wrapper.tt_groups = groups
                        if scaling is not None:
                            wrapper.set_scaling_factors(scaling)
                        
                        block.adaLN_modulation[idx] = wrapper
                        layers_wrapped += 1
                        if logger:
                            logger.info(f"Wrapped {layer_name} with TT groups")
    
    # Wrap final_layer adaLN if exists
    if hasattr(model, 'final_layer') and hasattr(model.final_layer, 'adaLN_modulation'):
        for idx, layer in enumerate(model.final_layer.adaLN_modulation):
            if isinstance(layer, (nn.Linear, MathematicalTTLinear)):
                layer_name = f'final_layer.adaLN_modulation.{idx}'
                groups = tt_groups_map.get(layer_name, None)
                
                if hasattr(layer, 'weight_fp16_original'):
                    scaling = timestep_quantizer.compute_scaling_factors(
                        layer_name, layer.weight_fp16_original, groups
                    )
                    
                    # Create wrapper for final_layer adaLN
                    wrapper = OptimizedActivationQuantWrapper(
                        layer, args, layer_name, timestep_quantizer, logger
                    )
                    wrapper.tt_groups = groups
                    if scaling is not None:
                        wrapper.set_scaling_factors(scaling)
                    
                    model.final_layer.adaLN_modulation[idx] = wrapper
                    layers_wrapped += 1
                    if logger:
                        logger.info(f"Wrapped {layer_name} with TT groups")
    
    if logger:
        logger.info(f"Timestep-aware wrapped {layers_wrapped} linear layers with TT group support")
        logger.info(f"TT groups used for {len([v for v in tt_groups_map.values() if v is not None])} layers")
    
    return model

def apply_activation_quantization(model, args, logger=None):
    """Legacy function for backward compatibility"""
    return apply_timestep_aware_activation_quantization(model, args, None, logger)

def collect_calibration_data(model, calibration_loader, num_batches: int = 8, max_samples_per_layer: int = 32):
    """Collect calibration data for global optimization - PROPER SHAPE HANDLING"""
    calibration_data = {}
    model.eval()
    
    device = next(model.parameters()).device
    
    # Hook to capture layer inputs - store with proper shape
    layer_inputs = {}
    hooks = []
    
    def make_hook(layer_name):
        def hook(module, input):
            if len(input) > 0 and torch.is_tensor(input[0]):
                # Store input activations with proper shape
                if layer_name not in layer_inputs:
                    layer_inputs[layer_name] = []
                
                # Store with original shape and dtype
                input_cpu = input[0].detach().clone().cpu()
                layer_inputs[layer_name].append(input_cpu)
                
                # Limit the number of samples per layer to save memory
                if len(layer_inputs[layer_name]) > max_samples_per_layer:
                    layer_inputs[layer_name] = layer_inputs[layer_name][-max_samples_per_layer:]
        return hook
    
    # Register hooks for all linear layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(x in name for x in ['qkv', 'proj', 'fc1', 'fc2', 'adaLN']):
            hook = module.register_forward_pre_hook(make_hook(name))
            hooks.append(hook)
    
    try:
        with torch.no_grad():
            for batch_idx, (calib_x, calib_t, calib_y) in enumerate(calibration_loader):
                if batch_idx >= num_batches:
                    break
                    
                print(f"Calibration batch {batch_idx + 1}/{num_batches}")
                
                calib_x = calib_x.to(device)
                calib_t = calib_t.to(device)
                calib_y = calib_y.to(device)
                
                # Forward pass to collect activations
                _ = model(calib_x, calib_t, calib_y)
                
                # Clear GPU cache after each batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        # Process collected inputs - PRESERVE SHAPE FOR LINEAR LAYERS
        for layer_name, inputs_list in layer_inputs.items():
            if inputs_list:
                try:
                    # Concatenate all inputs along batch dimension
                    all_inputs = torch.cat(inputs_list, dim=0)
                    
                    # If we have too many samples, take a random subset
                    if all_inputs.shape[0] > max_samples_per_layer:
                        indices = torch.randperm(all_inputs.shape[0])[:max_samples_per_layer]
                        all_inputs = all_inputs[indices]
                    
                    # CRITICAL FIX: Proper reshaping for linear layers
                    # For linear layers, we need (batch, in_features)
                    # But inputs might be from conv/attention layers with different shapes
                    
                    # Get the expected in_features for this layer
                    for name, module in model.named_modules():
                        if name == layer_name and isinstance(module, nn.Linear):
                            expected_in_features = module.in_features
                            break
                    else:
                        # If we can't find the module, use a fallback
                        print(f"Warning: Could not find layer {layer_name}, using fallback reshaping")
                        expected_in_features = None
                    
                    # Reshape to 2D: (batch, features)
                    if all_inputs.dim() > 2:
                        # For convolutional/attention outputs, flatten spatial dimensions
                        # but preserve the feature dimension
                        if expected_in_features is not None:
                            # Reshape to (batch, expected_in_features)
                            total_elements = all_inputs.numel() // all_inputs.shape[0]
                            if total_elements == expected_in_features:
                                # Simple case: already the right number of features
                                all_inputs = all_inputs.reshape(all_inputs.shape[0], -1)
                            else:
                                # Complex case: need to interpolate or select
                                print(f"Reshaping {layer_name}: {all_inputs.shape} -> ({all_inputs.shape[0]}, {expected_in_features})")
                                # Use adaptive avg pooling or interpolation if needed
                                if all_inputs.dim() == 4:  # CNN output
                                    # Global average pooling + linear projection
                                    all_inputs = F.adaptive_avg_pool2d(all_inputs, (1, 1))
                                    all_inputs = all_inputs.reshape(all_inputs.shape[0], -1)
                                    if all_inputs.shape[1] != expected_in_features:
                                        # Project to correct dimension
                                        all_inputs = F.interpolate(
                                            all_inputs.unsqueeze(1), 
                                            size=expected_in_features, 
                                            mode='linear'
                                        ).squeeze(1)
                                else:
                                    # For other cases, use interpolation
                                    all_inputs = all_inputs.reshape(all_inputs.shape[0], -1)
                                    if all_inputs.shape[1] != expected_in_features:
                                        all_inputs = F.interpolate(
                                            all_inputs.unsqueeze(1), 
                                            size=expected_in_features, 
                                            mode='linear'
                                        ).squeeze(1)
                        else:
                            # Fallback: flatten all but batch dimension
                            all_inputs = all_inputs.reshape(all_inputs.shape[0], -1)
                    
                    # Final shape validation
                    if expected_in_features is not None and all_inputs.shape[1] != expected_in_features:
                        print(f"Warning: {layer_name} input features {all_inputs.shape[1]} != expected {expected_in_features}")
                        # Force reshape to expected features
                        if all_inputs.shape[1] > expected_in_features:
                            all_inputs = all_inputs[:, :expected_in_features]
                        else:
                            # Pad with zeros if needed
                            pad_size = expected_in_features - all_inputs.shape[1]
                            all_inputs = F.pad(all_inputs, (0, pad_size))
                    
                    # Store the properly shaped inputs
                    calibration_data[layer_name] = all_inputs
                    print(f"Collected {all_inputs.shape[0]} samples for {layer_name} (shape: {all_inputs.shape})")
                    
                    # Clear memory
                    del all_inputs
                    
                except Exception as e:
                    print(f"Error processing layer {layer_name}: {e}")
                    continue
    
    except Exception as e:
        print(f"Error during calibration data collection: {e}")
    
    finally:
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Clear GPU cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    print(f"Successfully collected calibration data for {len(calibration_data)} layers")
    return calibration_data

# ============================================================================
# SECTION 7: MEMORY AND SPEED OPTIMIZATION FUNCTIONS
# ============================================================================

def enable_memory_efficient_mode(model, logger=None):
    """Switch to memory efficient mode (no caching)"""
    if logger:
        logger.info("Enabling MEMORY EFFICIENT mode...")
    
    memory_efficient_count = 0
    for module in model.modules():
        if hasattr(module, 'use_memory_efficient_mode'):
            module.use_memory_efficient_mode()
            memory_efficient_count += 1
    
    if logger:
        logger.info(f"   Memory efficient mode enabled for {memory_efficient_count} modules")
    
    return model

def enable_fast_inference_mode(model, logger=None):
    """Switch to fast inference mode (with caching)"""
    if logger:
        logger.info("Enabling FAST INFERENCE mode...")
    
    fast_inference_count = 0
    for module in model.modules():
        if hasattr(module, 'use_fast_inference_mode'):
            module.use_fast_inference_mode()
            fast_inference_count += 1
    
    if logger:
        logger.info(f"   Fast inference mode enabled for {fast_inference_count} modules")
    
    return model

def clear_weight_cache(model):
    """Clear all weight caches to free memory"""
    for module in model.modules():
        if hasattr(module, '_cached_weight'):
            del module._cached_weight

def disable_activation_quantization(model, logger=None):
    """Disable activation quantization for fast inference"""
    activation_modules = 0
    for module in model.modules():
        if hasattr(module, 'disable_quantization'):
            module.disable_quantization()
            activation_modules += 1
    
    if logger:
        logger.info(f"   Disabled activation quantization in {activation_modules} modules")
    
    return model

def enable_activation_quantization(model, logger=None):
    """Enable activation quantization"""
    activation_modules = 0
    for module in model.modules():
        if hasattr(module, 'enable_quantization'):
            module.enable_quantization()
            activation_modules += 1
    
    if logger:
        logger.info(f"   Enabled activation quantization in {activation_modules} modules")
    
    return model

# ============================================================================
# SECTION 8: VERIFICATION AND ANALYSIS - UPDATED
# ============================================================================

def verify_quantization(model, args, logger=None):
    """Enhanced verification with memory efficiency analysis"""
    if logger:
        logger.info("\n" + "="*80)
        logger.info("GLOBALLY OPTIMIZED QUANTIZATION VERIFICATION")
        logger.info("="*80)
    else:
        print("\n" + "="*80)
        print("GLOBALLY OPTIMIZED QUANTIZATION VERIFICATION")
        print("="*80)
    
    quantized_layers = 0
    memory_efficient_layers = 0
    cached_layers = 0
    total_int_storage = 0
    total_scale_storage = 0
    total_cache_storage = 0
    candidate_info = []
    
    for name, module in model.named_modules():
        if hasattr(module, 'quantized') and module.quantized:
            quantized_layers += 1
            
            if hasattr(module, 'memory_efficient') and module.memory_efficient:
                memory_efficient_layers += 1
            
            if hasattr(module, '_cached_weight') and module._cached_weight is not None:
                cached_layers += 1
                cache_bytes = module._cached_weight.numel() * module._cached_weight.element_size()
                total_cache_storage += cache_bytes
            
            if module.weight_int is not None:
                int_bytes = module.weight_int.numel() * module.weight_int.element_size()
                scale_bytes = module.scales.numel() * module.scales.element_size()
                zero_bytes = module.zeros.numel() * module.zeros.element_size()
                total_int_storage += int_bytes
                total_scale_storage += scale_bytes + zero_bytes
                
                # Collect candidate information
                if hasattr(module, 'selected_candidate') and module.selected_candidate:
                    cand = module.selected_candidate
                    candidate_info.append({
                        'layer': name,
                        'num_groups': cand.get('num_groups', 0),
                        'avg_group_size': cand.get('avg_group_size', 0),
                        'distortion': cand.get('distortion', 0),
                        'memory_kb': cand.get('memory_bytes', 0) / 1024
                    })
                
                if logger:
                    mode = "CACHED" if hasattr(module, '_cached_weight') and module._cached_weight is not None else "MEMORY_EFFICIENT"
                    logger.info(f"QUANTIZED {name}: {module.weight_int.dtype}, {int_bytes/1024:.2f} KB [{mode}]")
    
    # Print candidate summary
    if candidate_info and logger:
        logger.info("\nCANDIDATE SELECTION SUMMARY:")
        logger.info(f"{'Layer':<40} {'Groups':<8} {'Avg Size':<10} {'Distortion':<12} {'Memory (KB)':<12}")
        logger.info("-" * 90)
        for info in candidate_info:
            logger.info(f"{info['layer']:<40} {info['num_groups']:<8} {info['avg_group_size']:<10.1f} "
                       f"{info['distortion']:<12.6f} {info['memory_kb']:<12.2f}")
    
    # Check TT groups
    tt_groups_map = getattr(model, 'tt_groups_map', {})
    if tt_groups_map and logger:
        logger.info(f"\nTT Groups exported for {len(tt_groups_map)} layers")
        for layer_name, groups in list(tt_groups_map.items())[:5]:  # Show first 5
            logger.info(f"  {layer_name}: {len(groups)} groups, sizes: {groups}")
        if len(tt_groups_map) > 5:
            logger.info(f"  ... and {len(tt_groups_map) - 5} more layers")
    
    if logger:
        logger.info(f"\nOptimized Summary:")
        logger.info(f"  Quantized Layers: {quantized_layers}")
        logger.info(f"  Memory Efficient Layers: {memory_efficient_layers}")
        logger.info(f"  Cached Layers: {cached_layers}")
        logger.info(f"  Integer Storage: {total_int_storage/(1024*1024):.2f} MB")
        logger.info(f"  Scale/Zero Storage: {total_scale_storage/(1024*1024):.2f} MB")
        logger.info(f"  Cache Storage: {total_cache_storage/(1024*1024):.2f} MB")
        logger.info(f"  Total Quantized Storage: {(total_int_storage + total_scale_storage)/(1024*1024):.2f} MB")
        logger.info(f"  TT Groups: {len(tt_groups_map)} layers")
        logger.info("="*80 + "\n")
    else:
        print(f"\nOptimized Summary:")
        print(f"  Quantized Layers: {quantized_layers}")
        print(f"  Memory Efficient Layers: {memory_efficient_layers}")
        print(f"  Cached Layers: {cached_layers}")
        print(f"  Integer Storage: {total_int_storage/(1024*1024):.2f} MB")
        print(f"  Scale/Zero Storage: {total_scale_storage/(1024*1024):.2f} MB")
        print(f"  Cache Storage: {total_cache_storage/(1024*1024):.2f} MB")
        print(f"  Total Quantized Storage: {(total_int_storage + total_scale_storage)/(1024*1024):.2f} MB")
        print(f"  TT Groups: {len(tt_groups_map)} layers")
        print("="*80 + "\n")
    
    return quantized_layers > 0

# ============================================================================
# SECTION 9: DATA UTILITIES
# ============================================================================

from torch.utils.data import DataLoader, SubsetRandomSampler
from pytorch_lightning import seed_everything
from torch.utils.data.dataset import Dataset

class CalibDataset(Dataset):
    def __init__(self, cali_data_path):
        data = torch.load(cali_data_path, map_location='cpu')
        assert(len(data) == 3)
        self.xt = []
        self.t = []
        self.y = []
        nr_samples = data[0].shape[0]
        for i in range(nr_samples):
            self.xt.append(data[0][i])
            self.t.append(data[1][i])
            self.y.append(data[2][i])

    def __len__(self):
        return len(self.xt)
    
    def __getitem__(self, idx):
        return self.xt[idx], self.t[idx], self.y[idx]

class CalibDataset_t(Dataset):
    def __init__(self, cali_data_path, t):
        data = torch.load(cali_data_path, map_location='cpu')
        assert(len(data) == 3)
        self.xt = []
        self.t = []
        self.y = []
        nr_samples = data[0].shape[0]
        for i in range(nr_samples):
            if data[1][i] == t:
                self.xt.append(data[0][i])
                self.t.append(data[1][i])
                self.y.append(data[2][i])

    def __len__(self):
        return len(self.xt)
    
    def __getitem__(self, idx):
        return self.xt[idx], self.t[idx], self.y[idx]

def get_loader(dataset_path, nsamples=1024, batch_size=32):
    seed_everything(0)
    dataset = CalibDataset(dataset_path)
    all_indices = list(range(len(dataset)))
    np.random.shuffle(all_indices)
    subset_indices = all_indices[:nsamples]
    sampler = SubsetRandomSampler(subset_indices)
    return DataLoader(dataset=dataset, batch_size=batch_size, sampler=sampler)

# ============================================================================
# SECTION 10: ERROR CALCULATION FUNCTIONS
# ============================================================================

import pandas as pd
from tqdm import tqdm

def compute_layerwise_errors(original_model, quantized_model, dataloader, device, args, save_path=None):
    """
    Compute layer-wise errors (L1, RMSE, Max Error) between original and quantized models
    Updated for MathematicalTTLinear classes
    """
    print("Computing layer-wise errors...")
    
    # Ensure models are on the same device and in eval mode
    original_model = original_model.to(device).eval()
    quantized_model = quantized_model.to(device).eval()
    
    # Get all linear layers from both models
    original_layers = {}
    quantized_layers = {}
    
    # Collect ALL linear layers from original model
    for name, module in original_model.named_modules():
        if isinstance(module, nn.Linear):
            original_layers[name] = module
    
    # Collect ALL quantized linear layers from quantized model  
    for name, module in quantized_model.named_modules():
        if isinstance(module, MathematicalTTLinear):
            quantized_layers[name] = module
    
    print(f"Found {len(original_layers)} layers in original model")
    print(f"Found {len(quantized_layers)} layers in quantized model")
    
    # Debug: Print some layer names to see what we found
    print("\nSample original layers:")
    for i, (name, _) in enumerate(list(original_layers.items())[:10]):
        print(f"  {i}: {name}")
    
    print("\nSample quantized layers:")
    for i, (name, _) in enumerate(list(quantized_layers.items())[:10]):
        print(f"  {i}: {name}")
    
    # Find common layers - handle the .module pattern from ActivationQuantWrapper
    common_layers = []
    
    def map_original_to_quantized_name(original_name):
        """Map original layer names to quantized layer names with .module pattern"""
        # Handle the ActivationQuantWrapper naming pattern
        if 'attn.' in original_name and '.module.' not in original_name:
            return original_name.replace('attn.', 'attn.module.')
        elif 'mlp.' in original_name and '.module.' not in original_name:
            return original_name.replace('mlp.', 'mlp.module.')
        else:
            return original_name
    
    # Strategy 1: Direct mapping with .module pattern
    for orig_name, orig_layer in original_layers.items():
        quant_name = map_original_to_quantized_name(orig_name)
        if quant_name in quantized_layers:
            common_layers.append((orig_name, quant_name, orig_layer, quantized_layers[quant_name]))
    
    print(f"Direct mapping found {len(common_layers)} layers")
    
    # Strategy 2: Try alternative patterns
    if len(common_layers) < len(original_layers) // 2:  # If we're missing many layers
        print("Trying alternative patterns...")
        for orig_name, orig_layer in original_layers.items():
            if any(x in orig_name for x in ['qkv', 'proj', 'fc1', 'fc2', 'adaLN']):
                # Try different patterns
                patterns_to_try = [
                    orig_name,
                    orig_name.replace('attn.', 'attn.module.'),
                    orig_name.replace('mlp.', 'mlp.module.'),
                    orig_name.replace('blocks.', 'blocks.'),  # Keep as is for adaLN
                ]
                
                for pattern in patterns_to_try:
                    if pattern in quantized_layers and (orig_name, pattern) not in [(o, q) for o, q, _, _ in common_layers]:
                        common_layers.append((orig_name, pattern, orig_layer, quantized_layers[pattern]))
                        break
    
    print(f"Alternative patterns found {len(common_layers)} layers")
    
    # Strategy 3: Manual mapping for known DiT layers
    if len(common_layers) < len(quantized_layers):  # If we're still missing layers
        print("Trying manual mapping...")
        
        # Get block count from model
        num_blocks = len(quantized_model.blocks) if hasattr(quantized_model, 'blocks') else 28
        
        for block_idx in range(num_blocks):
            # Define mapping patterns
            layer_mappings = [
                # (original_pattern, quantized_pattern)
                (f'blocks.{block_idx}.attn.qkv', f'blocks.{block_idx}.attn.module.qkv'),
                (f'blocks.{block_idx}.attn.proj', f'blocks.{block_idx}.attn.module.proj'),
                (f'blocks.{block_idx}.mlp.fc1', f'blocks.{block_idx}.mlp.module.fc1'),
                (f'blocks.{block_idx}.mlp.fc2', f'blocks.{block_idx}.mlp.module.fc2'),
                # adaLN layers don't get .module wrapper
                (f'blocks.{block_idx}.adaLN_modulation.0', f'blocks.{block_idx}.adaLN_modulation.0'),
                (f'blocks.{block_idx}.adaLN_modulation.1', f'blocks.{block_idx}.adaLN_modulation.1'),
            ]
            
            for orig_pattern, quant_pattern in layer_mappings:
                if orig_pattern in original_layers and quant_pattern in quantized_layers:
                    if (orig_pattern, quant_pattern) not in [(o, q) for o, q, _, _ in common_layers]:
                        common_layers.append((orig_pattern, quant_pattern, 
                                            original_layers[orig_pattern], 
                                            quantized_layers[quant_pattern]))
    
    print(f"Manual mapping found {len(common_layers)} layers")
    
    # Remove duplicates
    unique_common_layers = []
    seen_pairs = set()
    for orig_name, quant_name, orig_layer, quant_layer in common_layers:
        pair = (orig_name, quant_name)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            unique_common_layers.append((orig_name, quant_name, orig_layer, quant_layer))
    
    common_layers = unique_common_layers
    print(f"After deduplication: {len(common_layers)} layers")
    
    if len(common_layers) == 0:
        print("Warning: Using fallback layer matching...")
        # Fallback: match by order and type
        orig_target_layers = [(name, module) for name, module in original_layers.items() 
                             if any(x in name for x in ['qkv', 'proj', 'fc1', 'fc2', 'adaLN'])]
        quant_target_layers = [(name, module) for name, module in quantized_layers.items()]
        
        min_layers = min(len(orig_target_layers), len(quant_target_layers))
        for i in range(min_layers):
            orig_name, orig_layer = orig_target_layers[i]
            quant_name, quant_layer = quant_target_layers[i]
            common_layers.append((orig_name, quant_name, orig_layer, quant_layer))
        print(f"Fallback matched {len(common_layers)} layers")
    
    if len(common_layers) == 0:
        raise ValueError("No common layers could be found between models")
    
    print(f"\nFinal common layers: {len(common_layers)}")
    for i, (orig_name, quant_name, _, _) in enumerate(common_layers[:20]):  # Show first 20
        print(f"  {i}: {orig_name} -> {quant_name}")
    
    # Dictionary to store errors
    errors = []
    
    # Hook to capture outputs
    original_outputs = {}
    quantized_outputs = {}
    
    def get_hook(storage_dict, name):
        def hook(module, input, output):
            storage_dict[name] = output.detach().clone()
        return hook
    
    # Register hooks for common layers
    hooks = []
    for orig_name, quant_name, orig_layer, quant_layer in common_layers:
        hooks.append(orig_layer.register_forward_hook(get_hook(original_outputs, orig_name)))
        hooks.append(quant_layer.register_forward_hook(get_hook(quantized_outputs, quant_name)))
    
    try:
        # Process calibration data
        with torch.no_grad():
            for batch_idx, (calib_x, calib_t, calib_y) in enumerate(tqdm(dataloader, desc="Computing errors")):
                if batch_idx >= 5:  # Use first 5 batches for error computation
                    break
                    
                # Move to device with correct dtypes
                calib_x = calib_x.to(device).float()
                calib_t = calib_t.to(device).long()
                calib_y = calib_y.to(device).long()
                
                # Forward pass through both models
                _ = original_model(calib_x, calib_t, calib_y)
                _ = quantized_model(calib_x, calib_t, calib_y)
                
                # Compute errors for this batch for all common layers
                for orig_name, quant_name, orig_layer, quant_layer in common_layers:
                    if orig_name not in original_outputs or quant_name not in quantized_outputs:
                        continue
                    
                    orig_out = original_outputs[orig_name].float()
                    quant_out = quantized_outputs[quant_name].float()
                    
                    # Ensure same shape - handle potential shape mismatches
                    if orig_out.shape != quant_out.shape:
                        min_shape = tuple(min(orig_out.shape[i], quant_out.shape[i]) for i in range(orig_out.dim()))
                        
                        orig_slices = tuple(slice(0, dim) for dim in min_shape)
                        quant_slices = tuple(slice(0, dim) for dim in min_shape)
                        
                        orig_out = orig_out[orig_slices]
                        quant_out = quant_out[quant_slices]
                    
                    error = orig_out - quant_out
                    
                    # Compute metrics
                    l1_error = error.abs().mean().item()
                    rmse = torch.sqrt((error ** 2).mean()).item()
                    max_error = error.abs().max().item()
                    
                    # Check if we already have this layer in errors
                    layer_found = False
                    for error_dict in errors:
                        if error_dict['original_layer'] == orig_name and error_dict['quantized_layer'] == quant_name:
                            error_dict['l1_errors'].append(l1_error)
                            error_dict['rmse_errors'].append(rmse)
                            error_dict['max_errors'].append(max_error)
                            layer_found = True
                            break
                    
                    if not layer_found:
                        errors.append({
                            'original_layer': orig_name,
                            'quantized_layer': quant_name,
                            'l1_errors': [l1_error],
                            'rmse_errors': [rmse],
                            'max_errors': [max_error],
                            'original_mean': orig_out.mean().item(),
                            'original_std': orig_out.std().item(),
                            'quantized_mean': quant_out.mean().item(),
                            'quantized_std': quant_out.std().item(),
                        })
                
                # Clear outputs for next batch
                original_outputs.clear()
                quantized_outputs.clear()
    
    finally:
        # Remove hooks
        for hook in hooks:
            hook.remove()
    
    # Aggregate errors across batches and create final DataFrame
    final_errors = []
    for error_dict in errors:
        final_errors.append({
            'original_layer': error_dict['original_layer'],
            'quantized_layer': error_dict['quantized_layer'],
            'l1_error_mean': np.mean(error_dict['l1_errors']),
            'l1_error_std': np.std(error_dict['l1_errors']),
            'rmse_mean': np.mean(error_dict['rmse_errors']),
            'rmse_std': np.std(error_dict['rmse_errors']),
            'max_error_mean': np.mean(error_dict['max_errors']),
            'max_error_max': np.max(error_dict['max_errors']),
            'original_activation_mean': error_dict['original_mean'],
            'original_activation_std': error_dict['original_std'],
            'quantized_activation_mean': error_dict['quantized_mean'],
            'quantized_activation_std': error_dict['quantized_std'],
        })
    
    # Create DataFrame
    df = pd.DataFrame(final_errors)
    
    # Add summary row
    if len(final_errors) > 0:
        summary_row = {
            'original_layer': 'OVERALL',
            'quantized_layer': 'OVERALL', 
            'l1_error_mean': df['l1_error_mean'].mean(),
            'l1_error_std': df['l1_error_std'].mean(),
            'rmse_mean': df['rmse_mean'].mean(),
            'rmse_std': df['rmse_std'].mean(),
            'max_error_mean': df['max_error_mean'].mean(),
            'max_error_max': df['max_error_max'].max(),
            'original_activation_mean': df['original_activation_mean'].mean(),
            'original_activation_std': df['original_activation_std'].mean(),
            'quantized_activation_mean': df['quantized_activation_mean'].mean(),
            'quantized_activation_std': df['quantized_activation_std'].mean(),
        }
        df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)
    
    # Save to CSV
    if save_path is None:
        save_path = f"{args.experiment_dir}/layerwise_errors.csv"
    
    df.to_csv(save_path, index=False)
    print(f"Layer-wise errors saved to: {save_path}")
    
    # Print summary
    print("\n" + "="*100)
    print("LAYER-WISE ERROR SUMMARY")
    print("="*100)
    print(f"{'Original Layer':<40} {'L1 Error':<12} {'RMSE':<12} {'Max Error':<12}")
    print("-"*100)
    
    for _, row in df.iterrows():
        if row['original_layer'] == 'OVERALL':
            print("-"*100)
        print(f"{row['original_layer']:<40} {row['l1_error_mean']:<12.6f} {row['rmse_mean']:<12.6f} {row['max_error_mean']:<12.6f}")
    
    return df

def compute_weight_errors(original_model, quantized_model, args, save_path=None):
    """
    Compute weight errors between original and quantized models
    Updated for MathematicalTTLinear classes
    """
    print("Computing weight errors...")
    
    weight_errors = []
    
    # Get state dicts
    original_state_dict = original_model.state_dict()
    quantized_state_dict = quantized_model.state_dict()
    
    # Find common weight keys
    common_keys = set(original_state_dict.keys()) & set(quantized_state_dict.keys())
    
    print(f"Found {len(common_keys)} common weight tensors")
    
    for key in common_keys:
        if 'weight' in key and original_state_dict[key] is not None and quantized_state_dict[key] is not None:
            param_orig = original_state_dict[key]
            param_quant = quantized_state_dict[key]
            
            # Handle shape mismatches
            if param_orig.shape != param_quant.shape:
                print(f"Warning: Shape mismatch for {key}: {param_orig.shape} vs {param_quant.shape}")
                continue
            
            error = param_orig - param_quant
            
            l1_error = error.abs().mean().item()
            rmse = torch.sqrt((error ** 2).mean()).item()
            max_error = error.abs().max().item()
            
            weight_errors.append({
                'weight_name': key,
                'l1_error': l1_error,
                'rmse': rmse,
                'max_error': max_error,
                'original_mean': param_orig.mean().item(),
                'original_std': param_orig.std().item(),
                'quantized_mean': param_quant.mean().item(),
                'quantized_std': param_quant.std().item(),
                'num_params': param_orig.numel()
            })
    
    # Create DataFrame
    df = pd.DataFrame(weight_errors)
    
    # Add summary row if we have data
    if len(weight_errors) > 0:
        summary_row = {
            'weight_name': 'OVERALL',
            'l1_error': df['l1_error'].mean(),
            'rmse': df['rmse'].mean(),
            'max_error': df['max_error'].max(),
            'original_mean': df['original_mean'].mean(),
            'original_std': df['original_std'].mean(),
            'quantized_mean': df['quantized_mean'].mean(),
            'quantized_std': df['quantized_std'].mean(),
            'num_params': df['num_params'].sum()
        }
        df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)
    
    # Save to CSV
    if save_path is None:
        save_path = f"{args.experiment_dir}/weight_errors.csv"
    
    df.to_csv(save_path, index=False)
    print(f"Weight errors saved to: {save_path}")
    
    return df