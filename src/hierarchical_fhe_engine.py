#!/usr/bin/env python3
"""
Hierarchical FHE Engine - Multi-Tier Encryption System
Complete implementation of 4-tier security architecture
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
import logging
from Pyfhel import Pyfhel, PyCtxt
import time

logger = logging.getLogger(__name__)


class SecurityTier(Enum):
    """Four-tier security classification"""
    CRITICAL = 1  # SSN, MRN, Credit Card - 256-bit
    HIGH = 2      # Email, Phone, IP - 192-bit
    MEDIUM = 3    # Name, DOB - 128-bit
    LOW = 4       # Age, Zip - 128-bit efficient


@dataclass
class TierParameters:
    """FHE parameters for each security tier"""
    tier: SecurityTier
    security_bits: int
    poly_modulus: int
    plaintext_modulus: int
    scale_factor: int


class HierarchicalFHEEngine:
    """
    Core engine for multi-tier FHE encryption
    Manages 4 separate FHE contexts with different security levels
    """
    
    TIER_CONFIGS = {
        SecurityTier.CRITICAL: TierParameters(
            tier=SecurityTier.CRITICAL,
            security_bits=256,
            poly_modulus=32768,
            plaintext_modulus=65537,  # Batching-compatible prime
            scale_factor=10  # Small scale to avoid wraparound
        ),
        SecurityTier.HIGH: TierParameters(
            tier=SecurityTier.HIGH,
            security_bits=192,
            poly_modulus=16384,
            plaintext_modulus=65537,
            scale_factor=10
        ),
        SecurityTier.MEDIUM: TierParameters(
            tier=SecurityTier.MEDIUM,
            security_bits=128,
            poly_modulus=8192,
            plaintext_modulus=65537,
            scale_factor=10
        ),
        SecurityTier.LOW: TierParameters(
            tier=SecurityTier.LOW,
            security_bits=128,
            poly_modulus=4096,
            plaintext_modulus=65537,
            scale_factor=10
        )
    }
    
    # PII type to tier mapping
    PII_TIER_MAP = {
        'ssn': SecurityTier.CRITICAL,
        'mrn': SecurityTier.CRITICAL,
        'medical_id': SecurityTier.CRITICAL,
        'credit_card': SecurityTier.CRITICAL,
        'email': SecurityTier.HIGH,
        'phone': SecurityTier.HIGH,
        'ip_address': SecurityTier.HIGH,
        'address': SecurityTier.HIGH,
        'name': SecurityTier.MEDIUM,
        'dob': SecurityTier.MEDIUM,
        'age': SecurityTier.LOW,
        'zip_code': SecurityTier.LOW,
        'medical_context': SecurityTier.LOW
    }
    
    def __init__(self):
        self.contexts: Dict[SecurityTier, Pyfhel] = {}
        self.tier_stats = {tier: {'encryptions': 0, 'time': 0.0} for tier in SecurityTier}
        self._initialize_all_contexts()
        
    def _initialize_all_contexts(self):
        """Initialize FHE context for each tier"""
        logger.info("Initializing hierarchical FHE contexts...")
        
        for tier, config in self.TIER_CONFIGS.items():
            start = time.time()
            HE = Pyfhel()
            HE.contextGen(
                scheme='BFV',
                n=config.poly_modulus,
                t=config.plaintext_modulus,
                sec=config.security_bits
            )
            HE.keyGen()
            HE.relinKeyGen()  # Enable homomorphic multiplication
            self.contexts[tier] = HE
            
            elapsed = time.time() - start
            logger.info(f"  ✓ {tier.name}: n={config.poly_modulus}, "
                       f"{config.security_bits}-bit ({elapsed:.2f}s)")
    
    def get_tier_for_pii(self, pii_type: str) -> SecurityTier:
        """Determine security tier for PII type"""
        return self.PII_TIER_MAP.get(pii_type.lower(), SecurityTier.MEDIUM)
    
    def encrypt_value(self, value: float, tier: SecurityTier) -> PyCtxt:
        """Encrypt a single value with specified tier"""
        start = time.time()
        
        HE = self.contexts[tier]
        config = self.TIER_CONFIGS[tier]
        
        # Scale to integer
        value_int = int(value * config.scale_factor)
        
        # Encrypt
        encrypted = HE.encryptInt(np.array([value_int], dtype=np.int64))
        
        # Update stats
        self.tier_stats[tier]['encryptions'] += 1
        self.tier_stats[tier]['time'] += time.time() - start
        
        return encrypted
    
    def decrypt_value(self, encrypted: PyCtxt, tier: SecurityTier) -> float:
        """Decrypt value using specified tier"""
        HE = self.contexts[tier]
        config = self.TIER_CONFIGS[tier]
        
        decrypted_int = HE.decryptInt(encrypted)[0]
        return decrypted_int / config.scale_factor
    
    def encrypt_batch(self, values: List[float], tier: SecurityTier) -> List[PyCtxt]:
        """Encrypt multiple values with same tier"""
        return [self.encrypt_value(v, tier) for v in values]
    
    def homomorphic_add(self, enc1: PyCtxt, enc2: PyCtxt, tier: SecurityTier) -> PyCtxt:
        """Add two encrypted values (must be same tier)"""
        return enc1 + enc2
    
    def homomorphic_multiply_plain(self, encrypted: PyCtxt, plaintext: float, 
                                   tier: SecurityTier) -> PyCtxt:
        """Multiply encrypted value by plaintext scalar"""
        HE = self.contexts[tier]
        config = self.TIER_CONFIGS[tier]
        
        # For BFV, use repeated addition for multiplication
        result = HE.encryptInt(np.array([0], dtype=np.int64))
        plaintext_scaled = int(plaintext * config.scale_factor)
        
        for _ in range(abs(plaintext_scaled)):
            if plaintext_scaled > 0:
                result = result + encrypted
            else:
                result = result - encrypted
        
        return result
    
    def get_statistics(self) -> Dict:
        """Get usage statistics"""
        return {
            tier.name: {
                'encryptions': stats['encryptions'],
                'avg_time_ms': (stats['time'] / stats['encryptions'] * 1000) 
                               if stats['encryptions'] > 0 else 0
            }
            for tier, stats in self.tier_stats.items()
        }
