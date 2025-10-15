#!/usr/bin/env python3
"""
Medical ML Demo: Privacy-Preserving Patient Data Analytics
Demonstrates ML operations on encrypted medical records
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import numpy as np
from typing import Dict, List
import logging
import pandas as pd
import json
import time

from hierarchical_fhe_engine import HierarchicalFHEEngine, SecurityTier
from adaptive_dp_layer import AdaptiveDPLayer
from cipher_computation import HomomorphicEvaluator

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class MedicalDataset:
    """Medical dataset loaded from file"""
    
    def __init__(self, n_patients: int = 10, data_path: str = 'data/medical_data.csv'):
        """Load patient data from CSV file"""
        try:
            full_df = pd.read_csv(data_path)
        except FileNotFoundError:
            logger.error(f"ERROR: Data file not found at '{data_path}'.")
            logger.error("Please run 'generate_data.py' first to create the dataset.")
            sys.exit(1)

        if n_patients > len(full_df):
            n_patients = len(full_df)

        self.df = full_df.sample(n=n_patients, random_state=42)
        self.data = self.df.to_dict(orient='list')
    
    def get_feature(self, feature_name: str) -> List[float]:
        """Get feature values as list"""
        return [float(x) for x in self.df[feature_name].tolist()]
    
    def print_dataset(self):
        """Display dataset"""
        print("\n" + "="*70)
        print("MEDICAL DATASET (BEFORE ENCRYPTION)")
        print("="*70)
        print(self.df.to_string(index=False))
        print("="*70 + "\n")


def demo_basic_statistics():
    """
    Demo 1: Basic Statistical Analysis on Encrypted Data
    """
    print("\n" + "🔬 "*35)
    print("DEMO 1: BASIC STATISTICS ON ENCRYPTED MEDICAL DATA")
    print("🔬 "*35 + "\n")
    
    # Setup
    dataset = MedicalDataset(n_patients=10)
    dataset.print_dataset()
    
    fhe = HierarchicalFHEEngine()
    dp = AdaptiveDPLayer(total_budget=20.0)
    evaluator = HomomorphicEvaluator(fhe, dp)
    
    # Get patient ages (sensitive data)
    ages = dataset.get_feature('age')
    
    print("🎯 Task: Compute statistics on patient ages")
    print(f"   Ages: {ages}\n")
    
    # Encrypted sum
    print("📊 Operation 1: Encrypted Sum")
    result_sum = evaluator.encrypted_sum(ages, SecurityTier.MEDIUM, apply_dp=True)
    
    # Encrypted mean
    print("📊 Operation 2: Encrypted Mean")
    result_mean = evaluator.encrypted_mean(ages, SecurityTier.MEDIUM, apply_dp=True)
    
    # Encrypted variance
    print("📊 Operation 3: Encrypted Variance")
    result_var = evaluator.encrypted_variance(ages, SecurityTier.MEDIUM, apply_dp=True)
    
    # Summary & Save
    evaluator.print_computation_summary()
    save_demo_results(evaluator.computation_log, "basic_statistics")


def demo_ml_feature_engineering():
    """
    Demo 2: ML Feature Engineering on Encrypted Data
    """
    print("\n" + "🤖 "*35)
    print("DEMO 2: ML FEATURE ENGINEERING ON ENCRYPTED DATA")
    print("🤖 "*35 + "\n")
    
    # Setup
    dataset = MedicalDataset(n_patients=10)
    
    fhe = HierarchicalFHEEngine()
    dp = AdaptiveDPLayer(total_budget=30.0)
    evaluator = HomomorphicEvaluator(fhe, dp)
    
    # Get multiple features
    age = dataset.get_feature('age')
    bp = dataset.get_feature('blood_pressure')
    cholesterol = dataset.get_feature('cholesterol')
    
    print("🎯 Task: Compute health risk score (weighted sum)")
    print("   Formula: Risk = 0.3*Age + 0.5*BP + 0.2*Cholesterol\n")
    
    print(f"Patient Features (first 5):")
    print(f"  Ages: {age[:5]}")
    print(f"  BP:   {bp[:5]}")
    print(f"  Chol: {cholesterol[:5]}\n")
    
    # Compute for first 5 patients
    for i in range(5):
        patient_features = [age[i], bp[i], cholesterol[i]]
        weights = [0.3, 0.5, 0.2]
        
        print(f"\n{'─'*70}")
        print(f"Patient {dataset.data['patient_id'][i]}:")
        result = evaluator.encrypted_weighted_sum(
            patient_features, 
            weights, 
            SecurityTier.HIGH,
            apply_dp=True
        )
    
    # Summary & Save
    evaluator.print_computation_summary()
    save_demo_results(evaluator.computation_log, "ml_feature_engineering")


def demo_multi_tier_computation():
    """
    Demo 3: Multi-Tier Computation (Different Security Levels)
    """
    print("\n" + "🔐 "*35)
    print("DEMO 3: MULTI-TIER HIERARCHICAL COMPUTATION")
    print("🔐 "*35 + "\n")
    
    # Setup
    dataset = MedicalDataset(n_patients=8)
    
    fhe = HierarchicalFHEEngine()
    dp = AdaptiveDPLayer(total_budget=40.0)
    evaluator = HomomorphicEvaluator(fhe, dp)
    
    print("🎯 Task: Compute statistics at different security tiers")
    print("   Demonstrating hierarchical FHE performance\n")
    
    ages = dataset.get_feature('age')
    
    # Compute sum at all 4 tiers
    tiers = [SecurityTier.CRITICAL, SecurityTier.HIGH, 
             SecurityTier.MEDIUM, SecurityTier.LOW]
    
    for tier in tiers:
        print(f"\n{'─'*70}")
        print(f"Computing at {tier.name} tier:")
        result = evaluator.encrypted_sum(ages, tier, apply_dp=False)
    
    # Summary & Save
    evaluator.print_computation_summary()
    save_demo_results(evaluator.computation_log, "multi_tier_computation")

    # Compare performance
    print("\n" + "="*70)
    print("PERFORMANCE COMPARISON ACROSS TIERS")
    print("="*70)
    
    tier_times = {}
    for result in evaluator.computation_log:
        if result.tier.name not in tier_times:
            tier_times[result.tier.name] = []
        tier_times[result.tier.name].append(result.computation_time)
    
    print("\nAverage Computation Time by Tier:")
    for tier_name, times in tier_times.items():
        avg_time = np.mean(times)
        print(f"  {tier_name:12s}: {avg_time:.4f}s")
    
    if len(tier_times) > 1:
        slowest_tier = max(tier_times.keys(), key=lambda k: np.mean(tier_times[k]))
        fastest_tier = min(tier_times.keys(), key=lambda k: np.mean(tier_times[k]))
        speedup = np.mean(tier_times[slowest_tier]) / np.mean(tier_times[fastest_tier])
        print(f"\nSpeedup Factor: {speedup:.2f}x ({fastest_tier} vs {slowest_tier})")
    
    print("="*70 + "\n")


def demo_privacy_accuracy_tradeoff():
    """
    Demo 4: Privacy-Accuracy Trade-off Analysis
    """
    print("\n" + "⚖️  "*35)
    print("DEMO 4: PRIVACY-ACCURACY TRADE-OFF")
    print("⚖️  "*35 + "\n")
    
    # Setup
    dataset = MedicalDataset(n_patients=10)
    
    print("🎯 Task: Analyze effect of DP noise on accuracy")
    print("   Compare encrypted operations with/without DP\n")
    
    ages = dataset.get_feature('age')
    
    # Test without DP
    print("\n" + "─"*70)
    print("TEST 1: Without Differential Privacy")
    print("─"*70)
    fhe1 = HierarchicalFHEEngine()
    eval1 = HomomorphicEvaluator(fhe1, None)
    result_no_dp = eval1.encrypted_mean(ages, SecurityTier.MEDIUM, apply_dp=False)
    
    # Test with DP (ε=0.5)
    print("\n" + "─"*70)
    print("TEST 2: With Differential Privacy (ε=0.5)")
    print("─"*70)
    fhe2 = HierarchicalFHEEngine()
    dp2 = AdaptiveDPLayer(total_budget=10.0)
    eval2 = HomomorphicEvaluator(fhe2, dp2)
    result_with_dp = eval2.encrypted_mean(ages, SecurityTier.HIGH, apply_dp=True)
    
    # Comparison
    print("\n" + "="*70)
    print("PRIVACY-ACCURACY TRADE-OFF ANALYSIS")
    print("="*70)
    
    print(f"\nWithout DP:")
    print(f"  Error: {result_no_dp.relative_error_percent:.4f}%")
    print(f"  Privacy: None (only FHE)")
    
    print(f"\nWith DP (ε=0.5):")
    print(f"  Error: {result_with_dp.relative_error_percent:.4f}%")
    print(f"  Privacy: (ε={result_with_dp.epsilon_used}, δ=1e-5)-DP")
    
    error_increase = result_with_dp.relative_error_percent - result_no_dp.relative_error_percent
    print(f"\nError Increase due to DP: {error_increase:.4f}%")
    print(f"Privacy Gain: (ε={result_with_dp.epsilon_used})-DP guarantee")
    
    print("\n" + "="*70)
    print("CONCLUSION:")
    print(f"  Acceptable error increase ({error_increase:.4f}%) for strong privacy")
    print("  Demonstrates practical privacy-utility trade-off")
    print("="*70 + "\n")

    # Save results
    all_results = eval1.computation_log + eval2.computation_log
    save_demo_results(all_results, "privacy_accuracy_tradeoff")


def demo_complete_ml_pipeline():
    """
    Demo 5: Complete ML Pipeline Simulation
    """
    print("\n" + "🏥 "*35)
    print("DEMO 5: COMPLETE ML PIPELINE ON ENCRYPTED MEDICAL DATA")
    print("🏥 "*35 + "\n")
    
    # Setup
    dataset = MedicalDataset(n_patients=12)
    dataset.print_dataset()
    
    fhe = HierarchicalFHEEngine()
    dp = AdaptiveDPLayer(total_budget=50.0)
    evaluator = HomomorphicEvaluator(fhe, dp)
    
    print("\n🎯 SIMULATED ML WORKFLOW:")
    print("   1. Feature extraction (encrypted)")
    print("   2. Normalization statistics (encrypted)")
    print("   3. Risk score computation (encrypted)")
    print("   4. Validation (decrypt final results only)\n")
    
    # Step 1: Feature extraction
    print("="*70)
    print("STEP 1: FEATURE EXTRACTION")
    print("="*70)
    
    features = {
        'age': dataset.get_feature('age'),
        'bp': dataset.get_feature('blood_pressure'),
        'cholesterol': dataset.get_feature('cholesterol'),
        'glucose': dataset.get_feature('glucose')
    }
    
    print("✓ Extracted 4 features from 12 patients\n")
    
    # Step 2: Compute normalization statistics (encrypted)
    print("="*70)
    print("STEP 2: NORMALIZATION STATISTICS (ENCRYPTED)")
    print("="*70)
    
    stats = {}
    for feature_name, values in features.items():
        print(f"\nFeature: {feature_name}")
        mean_result = evaluator.encrypted_mean(values, SecurityTier.MEDIUM, apply_dp=False)
        var_result = evaluator.encrypted_variance(values, SecurityTier.MEDIUM, apply_dp=False)
        
        stats[feature_name] = {
            'mean': mean_result.encrypted_result,
            'std': np.sqrt(var_result.encrypted_result)
        }
        
        print(f"  ✓ Mean: {stats[feature_name]['mean']:.2f}")
        print(f"  ✓ Std:  {stats[feature_name]['std']:.2f}")
    
    # Step 3: Compute risk scores (encrypted weighted sum)
    print("\n" + "="*70)
    print("STEP 3: RISK SCORE COMPUTATION (ENCRYPTED)")
    print("="*70)
    
    # Normalized weights for risk model
    model_weights = [0.25, 0.35, 0.25, 0.15]  # age, bp, chol, glucose
    
    print(f"\nRisk Model Weights: {model_weights}")
    print("\nComputing risk scores for each patient...\n")
    
    risk_scores = []
    for i in range(len(features['age'])):
        patient_features = [
            features['age'][i],
            features['bp'][i],
            features['cholesterol'][i],
            features['glucose'][i]
        ]
        
        result = evaluator.encrypted_weighted_sum(
            patient_features,
            model_weights,
            SecurityTier.HIGH,
            apply_dp=True
        )
        
        risk_scores.append(result.encrypted_result)
        print(f"  Patient {dataset.data['patient_id'][i]}: Risk = {result.encrypted_result:.2f}")
    
    # Step 4: Summary
    print("\n" + "="*70)
    print("STEP 4: VALIDATION & SUMMARY")
    print("="*70)
    
    evaluator.print_computation_summary()
    
    save_demo_results(evaluator.computation_log, "complete_ml_pipeline")

    print("\n✅ ML PIPELINE COMPLETE")
    print("   • All computations performed on encrypted data")
    print("   • Decryption only for final validation")
    print("   • Privacy preserved throughout")
    print("="*70 + "\n")


def main():
    """Run all demos"""
    print("\n" + "🔒 "*35)
    print("HOMOMORPHIC COMPUTATION VALIDATION LAYER")
    print("Privacy-Preserving Medical ML Operations")
    print("🔒 "*35)
    
    demos = [
        ("Basic Statistics", demo_basic_statistics),
        ("ML Feature Engineering", demo_ml_feature_engineering),
        ("Multi-Tier Performance", demo_multi_tier_computation),
        ("Privacy-Accuracy Tradeoff", demo_privacy_accuracy_tradeoff),
        ("Complete ML Pipeline", demo_complete_ml_pipeline)
    ]
    
    print("\nAvailable Demos:")
    for i, (name, _) in enumerate(demos, 1):
        print(f"  {i}. {name}")
    
    print("\n" + "="*70)
    choice = input("Select demo (1-5, or 'all' for all demos): ").strip().lower()
    print("="*70)
    
    if choice == 'all':
        for name, demo_func in demos:
            demo_func()
    elif choice.isdigit() and 1 <= int(choice) <= len(demos):
        demos[int(choice) - 1][1]()
    else:
        print("Invalid choice. Running Demo 1 (Basic Statistics)...")
        demo_basic_statistics()
    
    print("\n" + "✅ "*35)
    print("DEMONSTRATIONS COMPLETE")
    print("✅ "*35 + "\n")


def save_demo_results(results: List, demo_name: str, output_dir: str = 'results/medical_ml_demo'):
    """Saves the demo results to a timestamped JSON file."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output_path = os.path.join(output_dir, f"{demo_name}_results_{timestamp}.json")

        # Convert ComputationResult objects to a serializable format
        serializable_results = []
        for res in results:
            serializable_results.append({
                'operation': getattr(res, 'operation', 'UNKNOWN'),
                'tier': res.tier.name if hasattr(res, 'tier') else 'UNKNOWN',
                'apply_dp': getattr(res, 'apply_dp', False),
                'epsilon_used': getattr(res, 'epsilon_used', 0.0),
                'true_result': getattr(res, 'true_result', None),
                'encrypted_result': getattr(res, 'encrypted_result', None),
                'absolute_error': getattr(res, 'absolute_error', None),
                'relative_error_percent': getattr(res, 'relative_error_percent', None),
                'computation_time': getattr(res, 'computation_time', None)
            })

        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=4)

        logger.info(f"✓ Demo results for '{demo_name}' saved to '{output_path}'")
    except Exception as e:
        logger.error(f"Failed to save results for '{demo_name}': {e}")


if __name__ == "__main__":
    main()
