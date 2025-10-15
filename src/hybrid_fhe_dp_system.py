#!/usr/bin/env python3
"""
Complete Hybrid Hierarchical FHE-DP System
Integrates all layers: Hierarchical FHE + Adaptive DP + Co-occurrence Analysis
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
import time
from Pyfhel import PyCtxt

from hierarchical_fhe_engine import HierarchicalFHEEngine, SecurityTier
from adaptive_dp_layer import AdaptiveDPLayer
from cooccurrence_analyzer import CooccurrenceAnalyzer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class HybridFHEDPSystem:
    """
    Main system combining:
    1. Hierarchical FHE (4-tier encryption)
    2. Adaptive DP (sensitivity-aware epsilon)
    3. Co-occurrence detection (dynamic tier adjustment)
    4. Encrypted noise injection (novel contribution)
    """
    
    def __init__(self, privacy_budget: float = 10.0):
        """
        Initialize the complete hybrid system
        
        Args:
            privacy_budget: Total privacy budget for DP
        """
        logger.info("="*70)
        logger.info("INITIALIZING HYBRID HIERARCHICAL FHE-DP SYSTEM")
        logger.info("="*70)
        
        # Layer 1: Hierarchical FHE Engine
        logger.info("\n[Layer 1] Initializing Hierarchical FHE Engine...")
        self.fhe_engine = HierarchicalFHEEngine()
        
        # Layer 2: Adaptive DP Layer
        logger.info("\n[Layer 2] Initializing Adaptive DP Layer...")
        self.dp_layer = AdaptiveDPLayer(total_budget=privacy_budget)
        logger.info(f"  Privacy budget: {privacy_budget}")
        
        # Layer 3: Co-occurrence Analyzer
        logger.info("\n[Layer 3] Initializing Co-occurrence Analyzer...")
        self.cooccurrence = CooccurrenceAnalyzer()
        
        # Processing statistics
        self.processing_stats = {
            'total_features_encrypted': 0,
            'total_processing_time': 0.0,
            'features_by_tier': {tier: 0 for tier in SecurityTier}
        }
        
        logger.info("\n✓ System initialized successfully!")
        logger.info("="*70 + "\n")
    
    def classify_features(self, features: Dict[str, float]) -> Dict[str, SecurityTier]:
        """
        Step 1: Classify each feature into initial security tier
        
        Args:
            features: Dictionary of {pii_type: value}
            
        Returns:
            Dictionary of {pii_type: SecurityTier}
        """
        classifications = {}
        
        for pii_type in features.keys():
            # Extract base PII type (remove suffixes like _present, _count)
            base_type = pii_type.replace('_present', '').replace('_count', '')
            tier = self.fhe_engine.get_tier_for_pii(base_type)
            classifications[pii_type] = tier
        
        return classifications
    
    def adjust_for_cooccurrence(self, features: Dict[str, float],
                                base_tiers: Dict[str, SecurityTier]) -> Dict[str, SecurityTier]:
        """
        Step 2: Adjust tiers based on PII co-occurrence patterns
        
        Args:
            features: Feature values
            base_tiers: Initial tier assignments
            
        Returns:
            Adjusted tier assignments
        """
        present_pii = self.cooccurrence.detect_pii_types(features)
        adjusted_tiers = self.cooccurrence.adjust_tiers(base_tiers, present_pii)
        
        return adjusted_tiers
    
    def encrypt_with_dp(self, value: float, pii_type: str, tier: SecurityTier,
                       apply_dp: bool = True) -> Tuple[PyCtxt, Dict]:
        """
        Step 3: Encrypt value with tier-specific FHE and add DP noise
        
        This is the CORE OPERATION combining both innovations!
        
        Args:
            value: Plaintext value
            pii_type: Type of PII
            tier: Security tier to use
            apply_dp: Whether to add DP noise
            
        Returns:
            (encrypted_value, metadata)
        """
        start_time = time.time()
        metadata = {
            'pii_type': pii_type,
            'tier': tier.name,
            'dp_applied': apply_dp
        }
        
        # Get FHE context for this tier
        fhe_context = self.fhe_engine.contexts[tier]
        config = self.fhe_engine.TIER_CONFIGS[tier]
        
        # Step 3a: Encrypt the value
        encrypted_value = self.fhe_engine.encrypt_value(value, tier)
        metadata['encryption_time'] = time.time() - start_time
        
        # Step 3b: Add DP noise in encrypted domain (NOVEL!)
        if apply_dp:
            dp_start = time.time()
            encrypted_value = self.dp_layer.add_noise_encrypted(
                encrypted_value,
                tier,
                fhe_context,
                scale_factor=config.scale_factor
            )
            metadata['dp_time'] = time.time() - dp_start
            metadata['epsilon'] = self.dp_layer.DP_CONFIGS[tier].epsilon
        
        metadata['total_time'] = time.time() - start_time
        
        return encrypted_value, metadata
    
    def process_features(self, features: Dict[str, float],
                        apply_dp: bool = True,
                        adjust_tiers: bool = True) -> Dict[str, Tuple[PyCtxt, SecurityTier, Dict]]:
        """
        MAIN PROCESSING PIPELINE
        
        Complete workflow:
        1. Classify features into base tiers
        2. Detect co-occurrence and adjust tiers
        3. Encrypt with hierarchical FHE
        4. Add DP noise in encrypted domain
        
        Args:
            features: Dictionary of {pii_type: value}
            apply_dp: Whether to apply differential privacy
            adjust_tiers: Whether to adjust for co-occurrence
            
        Returns:
            Dictionary of {pii_type: (encrypted_value, tier, metadata)}
        """
        logger.info("\n" + "="*70)
        logger.info("PROCESSING FEATURES WITH HYBRID SYSTEM")
        logger.info("="*70)
        
        start_time = time.time()
        
        # Step 1: Classify into base tiers
        logger.info("\n[Step 1] Classifying features into security tiers...")
        base_tiers = self.classify_features(features)
        
        for pii_type, tier in base_tiers.items():
            logger.info(f"  {pii_type:25s} → {tier.name}")
        
        # Step 2: Adjust for co-occurrence
        if adjust_tiers:
            logger.info("\n[Step 2] Analyzing co-occurrence patterns...")
            final_tiers = self.adjust_for_cooccurrence(features, base_tiers)
            
            # Show upgrades
            upgrades = {pt: (base_tiers[pt], final_tiers[pt]) 
                       for pt in base_tiers if base_tiers[pt] != final_tiers[pt]}
            if upgrades:
                logger.info("  Tier upgrades due to co-occurrence:")
                for pt, (old, new) in upgrades.items():
                    logger.info(f"    {pt}: {old.name} → {new.name}")
            else:
                logger.info("  No tier adjustments needed")
        else:
            final_tiers = base_tiers
        
        # Step 3: Encrypt with FHE + DP
        logger.info("\n[Step 3] Encrypting with hierarchical FHE and adaptive DP...")
        encrypted_features = {}
        
        for pii_type, value in features.items():
            tier = final_tiers[pii_type]
            encrypted, metadata = self.encrypt_with_dp(value, pii_type, tier, apply_dp)
            encrypted_features[pii_type] = (encrypted, tier, metadata)
            
            # Update stats
            self.processing_stats['total_features_encrypted'] += 1
            self.processing_stats['features_by_tier'][tier] += 1
        
        total_time = time.time() - start_time
        self.processing_stats['total_processing_time'] += total_time
        
        logger.info(f"\n✓ Processed {len(features)} features in {total_time:.3f}s")
        logger.info("="*70 + "\n")
        
        return encrypted_features
    
    def decrypt_features(self, encrypted_features: Dict[str, Tuple[PyCtxt, SecurityTier, Dict]]) -> Dict[str, float]:
        """
        Decrypt all features (for verification/testing)
        
        Args:
            encrypted_features: Output from process_features()
            
        Returns:
            Dictionary of {pii_type: decrypted_value}
        """
        decrypted = {}
        
        for pii_type, (encrypted, tier, _) in encrypted_features.items():
            decrypted_value = self.fhe_engine.decrypt_value(encrypted, tier)
            decrypted[pii_type] = decrypted_value
        
        return decrypted
    
    def homomorphic_risk_score(self, encrypted_features: Dict[str, Tuple[PyCtxt, SecurityTier, Dict]],
                               weights: Optional[Dict[str, float]] = None) -> Tuple[PyCtxt, SecurityTier]:
        """
        Compute risk score on encrypted features (homomorphic computation)
        
        Args:
            encrypted_features: Encrypted features with tiers
            weights: Optional weights for each PII type
            
        Returns:
            (encrypted_risk_score, computation_tier)
        """
        logger.info("\n[Homomorphic Computation] Computing risk score...")
        
        # Use highest security tier for computation
        comp_tier = SecurityTier.CRITICAL
        comp_context = self.fhe_engine.contexts[comp_tier]
        
        # Default weights based on tier
        tier_weights = {
            SecurityTier.CRITICAL: 4.0,
            SecurityTier.HIGH: 2.0,
            SecurityTier.MEDIUM: 1.0,
            SecurityTier.LOW: 0.5
        }

        weighted_values = []
        for pii_type, (enc_value, tier, _) in encrypted_features.items():
            if tier != comp_tier:
                logger.debug(f"  Skipping {pii_type} (different tier)")
                continue

            weight = weights.get(pii_type, tier_weights[tier]) if weights else tier_weights[tier]
            weight_ptxt = comp_context.encodeInt(np.array([int(weight * 1000)], dtype=np.int64))
            weighted_values.append(enc_value * weight_ptxt)

        # Use optimized batch addition with sum()
        if not weighted_values:
            result = comp_context.encryptInt(np.array([0], dtype=np.int64))
        else:
            result = sum(weighted_values)

        logger.info("  ✓ Risk score computed (still encrypted)")
        return result, comp_tier
    
    def get_comprehensive_statistics(self) -> Dict:
        """
        Get complete system statistics
        
        Returns:
            Comprehensive stats from all layers
        """
        return {
            'fhe_engine': self.fhe_engine.get_statistics(),
            'dp_layer': self.dp_layer.get_statistics(),
            'cooccurrence': self.cooccurrence.get_upgrade_statistics(),
            'processing': self.processing_stats
        }
    
    def print_statistics(self):
        """Print formatted statistics"""
        stats = self.get_comprehensive_statistics()
        
        print("\n" + "="*70)
        print("COMPREHENSIVE SYSTEM STATISTICS")
        print("="*70)
        
        print("\n📊 FHE Engine (Hierarchical Encryption):")
        for tier_name, tier_stats in stats['fhe_engine'].items():
            print(f"  {tier_name:12s}: {tier_stats['encryptions']:4d} operations, "
                  f"avg {tier_stats['avg_time_ms']:.2f}ms")
        
        print("\n🔒 DP Layer (Adaptive Privacy):")
        dp_stats = stats['dp_layer']
        print(f"  Privacy Budget:")
        print(f"    Total: {dp_stats['total_budget']:.2f}")
        print(f"    Spent: {dp_stats['spent_budget']:.2f}")
        print(f"    Remaining: {dp_stats['remaining_budget']:.2f}")
        print(f"  Composed (ε, δ): ({dp_stats['composed_epsilon']:.3f}, "
              f"{dp_stats['composed_delta']:.2e})")
        print(f"  Total Queries: {dp_stats['total_queries']}")
        print(f"  Budget Status: {'⚠️  EXCEEDED' if dp_stats['budget_exceeded'] else '✓ OK'}")
        
        print("\n🔗 Co-occurrence Analyzer:")
        cooc_stats = stats['cooccurrence']
        print(f"  Analyses: {cooc_stats['total_analyses']}")
        print(f"  Tier Upgrades: {cooc_stats['total_upgrades']}")
        print(f"  Avg Upgrades/Analysis: {cooc_stats['avg_upgrades_per_analysis']:.2f}")
        print(f"  Risky Combinations Found: {cooc_stats['risky_combinations_found']}")
        
        print("\n📈 Processing Statistics:")
        proc_stats = stats['processing']
        print(f"  Total Features Encrypted: {proc_stats['total_features_encrypted']}")
        print(f"  Total Time: {proc_stats['total_processing_time']:.3f}s")
        print(f"  Features by Tier:")
        for tier, count in proc_stats['features_by_tier'].items():
            if count > 0:
                print(f"    {tier.name:12s}: {count}")
        
        print("\n" + "="*70 + "\n")
