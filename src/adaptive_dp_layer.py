#!/usr/bin/env python3
"""
Adaptive Differential Privacy Layer
Sensitivity-aware epsilon allocation and encrypted noise injection
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
import logging
from Pyfhel import Pyfhel, PyCtxt
from hierarchical_fhe_engine import SecurityTier

logger = logging.getLogger(__name__)


@dataclass
class DPConfig:
    """Differential privacy configuration per tier"""
    epsilon: float          # Privacy parameter (lower = more private)
    delta: float           # Failure probability
    sensitivity: float     # Global sensitivity
    noise_scale: float     # Laplace noise scale


class AdaptiveDPLayer:
    """
    Adaptive Differential Privacy with tier-specific epsilon allocation
    Implements encrypted noise injection without decryption
    """
    
    DP_CONFIGS = {
        SecurityTier.CRITICAL: DPConfig(
            epsilon=0.1,      # Strictest privacy
            delta=1e-6,
            sensitivity=1.0,
            noise_scale=10.0
        ),
        SecurityTier.HIGH: DPConfig(
            epsilon=0.5,
            delta=1e-5,
            sensitivity=1.0,
            noise_scale=2.0
        ),
        SecurityTier.MEDIUM: DPConfig(
            epsilon=1.0,
            delta=1e-5,
            sensitivity=1.0,
            noise_scale=1.0
        ),
        SecurityTier.LOW: DPConfig(
            epsilon=2.0,
            delta=1e-4,
            sensitivity=1.0,
            noise_scale=0.5
        )
    }
    
    def __init__(self, total_budget: float = 10.0):
        self.total_budget = total_budget
        self.spent_budget = 0.0
        self.query_log = []
        
    def get_noise_scale_for_tier(self, tier: SecurityTier) -> float:
        """Calculate Laplace noise scale: Δf/ε"""
        config = self.DP_CONFIGS[tier]
        return config.sensitivity / config.epsilon
    
    def generate_laplace_noise(self, scale: float) -> float:
        """Generate Laplace noise with given scale"""
        return np.random.laplace(0, scale)
    
    def add_noise_plaintext(self, value: float, tier: SecurityTier) -> float:
        """
        Add DP noise to plaintext value (before encryption)
        Traditional approach - for comparison
        """
        config = self.DP_CONFIGS[tier]
        scale = self.get_noise_scale_for_tier(tier)
        noise = self.generate_laplace_noise(scale)
        
        # Track budget
        self.spent_budget += config.epsilon
        self.query_log.append({
            'tier': tier.name,
            'epsilon': config.epsilon,
            'noise_scale': scale
        })
        
        return value + noise
    
    def add_noise_encrypted(self, encrypted_value: PyCtxt, tier: SecurityTier,
                           fhe_context: Pyfhel, scale_factor: int = 1000) -> PyCtxt:
        """
        NOVEL: Add DP noise in encrypted domain
        This is the key innovation - never expose plaintext!
        
        Args:
            encrypted_value: Already encrypted value
            tier: Security tier (determines epsilon)
            fhe_context: FHE context for this tier
            scale_factor: Integer scaling factor
            
        Returns:
            Encrypted value with DP noise added (homomorphically)
        """
        config = self.DP_CONFIGS[tier]
        
        # Generate Laplace noise
        noise_scale = self.get_noise_scale_for_tier(tier)
        noise = self.generate_laplace_noise(noise_scale)
        
        # Scale noise to integer (for BFV encryption)
        noise_int = int(noise * scale_factor)
        
        # Encrypt the noise
        encrypted_noise = fhe_context.encryptInt(np.array([noise_int], dtype=np.int64))
        
        # Homomorphic addition: E(value) + E(noise) = E(value + noise)
        noisy_encrypted = encrypted_value + encrypted_noise
        
        # Track budget
        self.spent_budget += config.epsilon
        self.query_log.append({
            'tier': tier.name,
            'epsilon': config.epsilon,
            'method': 'encrypted_injection',
            'noise_magnitude': abs(noise)
        })
        
        logger.debug(f"Added encrypted noise: tier={tier.name}, ε={config.epsilon}, "
                    f"scale={noise_scale:.3f}")
        
        return noisy_encrypted
    
    def get_remaining_budget(self) -> float:
        """Get remaining privacy budget"""
        return max(0, self.total_budget - self.spent_budget)
    
    def compute_composed_epsilon(self) -> Tuple[float, float]:
        """
        Compute total privacy loss using advanced composition
        
        Returns:
            (epsilon_total, delta_total) after composition
        """
        if not self.query_log:
            return (0.0, 0.0)
        
        # Simple composition (conservative)
        epsilon_simple = sum(log['epsilon'] for log in self.query_log)
        
        # Advanced composition (tighter bound)
        k = len(self.query_log)
        max_epsilon = max(log['epsilon'] for log in self.query_log)
        max_delta = max(self.DP_CONFIGS[tier].delta for tier in SecurityTier)
        
        epsilon_advanced = np.sqrt(2 * k * np.log(1/max_delta)) * max_epsilon
        delta_advanced = k * max_delta
        
        return (epsilon_advanced, delta_advanced)
    
    def check_budget_exceeded(self) -> bool:
        """Check if privacy budget is exceeded"""
        return self.spent_budget > self.total_budget
    
    def reset_budget(self):
        """Reset privacy budget (new analysis session)"""
        self.spent_budget = 0.0
        self.query_log = []
        logger.info("Privacy budget reset")
    
    def get_statistics(self) -> Dict:
        """Get DP layer statistics"""
        epsilon_total, delta_total = self.compute_composed_epsilon()
        
        tier_usage = {}
        for tier in SecurityTier:
            tier_queries = [log for log in self.query_log if log['tier'] == tier.name]
            tier_usage[tier.name] = {
                'queries': len(tier_queries),
                'epsilon_spent': sum(log['epsilon'] for log in tier_queries),
                'config_epsilon': self.DP_CONFIGS[tier].epsilon
            }
        
        return {
            'total_budget': self.total_budget,
            'spent_budget': self.spent_budget,
            'remaining_budget': self.get_remaining_budget(),
            'composed_epsilon': epsilon_total,
            'composed_delta': delta_total,
            'total_queries': len(self.query_log),
            'tier_breakdown': tier_usage,
            'budget_exceeded': self.check_budget_exceeded()
        }
