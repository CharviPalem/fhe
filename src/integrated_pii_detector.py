#!/usr/bin/env python3
"""
Integrated PII Detector with Hybrid FHE-DP System
Complete integration with existing NLP pipeline
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

import logging
from typing import Dict, List, Tuple
import time
import re
import json
from tqdm import tqdm

from hybrid_fhe_dp_system import HybridFHEDPSystem, SecurityTier
from Pyfhel import PyCtxt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntegratedPIIDetector:
    """
    Complete PII detection system integrating:
    - NLP feature extraction
    - Hierarchical FHE encryption
    - Adaptive DP noise
    - Co-occurrence analysis
    - Homomorphic risk computation
    """
    
    # PII detection patterns
    PII_PATTERNS = {
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b',
        'dob': r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        'mrn': r'\b(mrn|MRN)[:\s]*\d+\b',
        'credit_card': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
        'ip_address': r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
        'address': r'\b\d+\s+[A-Za-z\s]+(?:street|st|avenue|ave|road|rd|drive|dr)\b',
        'name': r'\b(?:mr|mrs|ms|dr|prof)\.?\s+[A-Z][a-z]+\s+[A-Z][a-z]+\b',
        'zip_code': r'\b\d{5}(?:-\d{4})?\b'
    }
    
    def __init__(self, privacy_budget: float = 10.0):
        """Initialize integrated detector"""
        logger.info("\n" + "="*70)
        logger.info("INITIALIZING INTEGRATED PII DETECTOR")
        logger.info("="*70 + "\n")
        
        # Initialize hybrid system
        self.hybrid_system = HybridFHEDPSystem(privacy_budget=privacy_budget)
        
        # Detection statistics
        self.detection_stats = {
            'texts_processed': 0,
            'total_pii_detected': 0,
            'pii_by_type': {}
        }
        
        logger.info("✓ Integrated PII Detector ready!\n")
    
    def extract_pii_features(self, text: str) -> Dict[str, float]:
        """
        Extract PII features from text
        
        Args:
            text: Input medical text
            
        Returns:
            Dictionary of PII features with values
        """
        features = {}
        text_lower = text.lower()
        
        # Pattern-based detection
        for pii_type, pattern in self.PII_PATTERNS.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            features[f'{pii_type}_count'] = len(matches)
            features[f'{pii_type}_present'] = 1.0 if matches else 0.0
        
        # Contextual features
        medical_keywords = ['patient', 'diagnosis', 'treatment', 'medication', 
                          'hospital', 'clinic', 'doctor', 'nurse']
        features['medical_context'] = sum(1.0 for kw in medical_keywords 
                                         if kw in text_lower) / len(medical_keywords)
        
        # Age extraction
        age_match = re.search(r'\b(?:age|aged)\s*(\d{1,3})\b', text_lower)
        features['age'] = float(age_match.group(1)) if age_match else 0.0
        
        return features
    
    def detect_pii(self, text: str, apply_dp: bool = True, 
                  adjust_tiers: bool = True) -> Dict:
        """
        Complete PII detection pipeline
        
        Args:
            text: Input medical text
            apply_dp: Apply differential privacy
            adjust_tiers: Adjust tiers based on co-occurrence
            
        Returns:
            Detection results with encrypted features and risk score
        """
        logger.info("\n" + "="*70)
        logger.info("COMPLETE PII DETECTION PIPELINE")
        logger.info("="*70)
        logger.info(f"\nInput Text: {text[:100]}{'...' if len(text) > 100 else ''}")
        
        start_time = time.time()
        
        # Step 1: Extract PII features
        logger.info("\n[Step 1] Extracting PII features...")
        features = self.extract_pii_features(text)
        
        detected_pii = {pii_type.replace('_present', ''): count 
                       for pii_type, count in features.items() 
                       if pii_type.endswith('_present') and count > 0}
        
        logger.info(f"  Detected PII types: {list(detected_pii.keys())}")
        
        # Step 2: Process with hybrid system
        encrypted_features = self.hybrid_system.process_features(
            features,
            apply_dp=apply_dp,
            adjust_tiers=adjust_tiers
        )
        
        # Step 3: Compute risk score (homomorphically)
        logger.info("\n[Step 4] Computing risk score on encrypted data...")
        encrypted_risk, risk_tier = self.hybrid_system.homomorphic_risk_score(
            encrypted_features
        )
        
        # Decrypt for display (in production, would send encrypted to authorized party)
        decrypted_risk = self.hybrid_system.fhe_engine.decrypt_value(
            encrypted_risk, risk_tier
        )
        
        # Update statistics
        self.detection_stats['texts_processed'] += 1
        self.detection_stats['total_pii_detected'] += len(detected_pii)
        for pii_type in detected_pii:
            self.detection_stats['pii_by_type'][pii_type] = \
                self.detection_stats['pii_by_type'].get(pii_type, 0) + 1
        
        total_time = time.time() - start_time
        
        # Compile results
        results = {
            'text': text,
            'detected_pii': detected_pii,
            'raw_features': features,
            'encrypted_features': encrypted_features,
            'risk_score': decrypted_risk,
            'risk_tier': risk_tier.name,
            'is_high_risk': decrypted_risk > 5000,  # Threshold for high risk
            'processing_time': total_time,
            'privacy_stats': self.hybrid_system.dp_layer.get_statistics(),
            'timestamp': time.time()
        }
        
        logger.info(f"\n{'='*70}")
        logger.info(f"DETECTION COMPLETE")
        logger.info(f"{'='*70}")
        logger.info(f"Risk Score: {decrypted_risk:.2f}")
        logger.info(f"Classification: {'⚠️  HIGH RISK' if results['is_high_risk'] else '✓ LOW RISK'}")
        logger.info(f"Processing Time: {total_time:.3f}s")
        logger.info(f"{'='*70}\n")
        
        return results
    
    def batch_detect(self, texts: List[str], **kwargs) -> List[Dict]:
        """
        Process multiple texts in batch
        
        Args:
            texts: List of medical texts
            **kwargs: Arguments for detect_pii
            
        Returns:
            List of detection results
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"BATCH PROCESSING {len(texts)} TEXTS")
        logger.info(f"{'='*70}\n")
        
        results = []
        for text in tqdm(texts, desc="Batch Processing PII", unit="texts"):
            result = self.detect_pii(text, **kwargs)
            results.append(result)
        
        logger.info(f"\n{'='*70}")
        logger.info(f"BATCH PROCESSING COMPLETE")
        logger.info(f"{'='*70}\n")
        
        return results
    
    def get_system_statistics(self) -> Dict:
        """Get comprehensive system statistics"""
        hybrid_stats = self.hybrid_system.get_comprehensive_statistics()
        
        return {
            'detection': self.detection_stats,
            'hybrid_system': hybrid_stats
        }
    
    def print_full_statistics(self):
        """Print all statistics"""
        print("\n" + "="*70)
        print("COMPLETE SYSTEM STATISTICS")
        print("="*70)
        
        print("\n📝 Detection Statistics:")
        print(f"  Texts Processed: {self.detection_stats['texts_processed']}")
        print(f"  Total PII Detected: {self.detection_stats['total_pii_detected']}")
        print(f"  PII by Type:")
        for pii_type, count in sorted(self.detection_stats['pii_by_type'].items()):
            print(f"    {pii_type:15s}: {count}")
        
        # Print hybrid system stats
        self.hybrid_system.print_statistics()


def load_test_texts(data_path: str = 'data/pii_test_texts.txt') -> List[str]:
    """Load test texts from a file."""
    try:
        with open(data_path, 'r') as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        logger.error(f"ERROR: Data file not found at '{data_path}'.")
        logger.error("Please run 'generate_data.py' first to create the dataset.")
        sys.exit(1)

def demo_integrated_system():
    """
    Comprehensive demonstration of the integrated system
    """
    print("\n" + "="*70)
    print("INTEGRATED PII DETECTOR DEMONSTRATION")
    print("Hybrid Hierarchical FHE-DP System")
    print("="*70 + "\n")
    
    # Initialize detector
    detector = IntegratedPIIDetector(privacy_budget=15.0)
    
    # Load test cases from file
    logger.info("Loading test data...")
    test_texts = load_test_texts()
    logger.info(f"✓ Loaded {len(test_texts)} records for PII detection.")

    # Process batch
    results = detector.batch_detect(test_texts, apply_dp=True, adjust_tiers=True)
    
    # Print summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    for i, result in enumerate(results, 1):
        print(f"\nText {i}:")
        print(f"  PII Detected: {list(result['detected_pii'].keys())}")
        print(f"  Risk Score: {result['risk_score']:.2f}")
        print(f"  Classification: {'HIGH RISK' if result['is_high_risk'] else 'LOW RISK'}")
        print(f"  Time: {result['processing_time']:.3f}s")
    
    # Save results to file
    save_results_to_json(results)

    # Print full statistics
    detector.print_full_statistics()
    
    print("\n" + "="*70)
    print("✅ DEMONSTRATION COMPLETE")
    print("="*70)
    print("\nKey Features Demonstrated:")
    print("  ✓ Hierarchical FHE (4 security tiers)")
    print("  ✓ Adaptive DP (sensitivity-aware epsilon)")
    print("  ✓ Encrypted noise injection")
    print("  ✓ Co-occurrence detection")
    print("  ✓ Homomorphic risk computation")
    print("  ✓ Complete privacy-utility trade-off")
    print("\n" + "="*70 + "\n")


def save_results_to_json(results: List[Dict], output_dir: str = 'results/integrated_pii_detector'):
    """Saves the detection results to a timestamped JSON file."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        output_path = os.path.join(output_dir, f"detection_results_{timestamp}.json")

        # Convert non-serializable items
        for result in results:
            if 'encrypted_features' in result:
                # This is a simplified representation. In a real scenario, you might
                # want to store metadata rather than the encrypted objects themselves.
                result['encrypted_features'] = {k: f"(encrypted_data_{v.tier.name})" for k, v in result['encrypted_features'].items()}

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=4)

        logger.info(f"✓ Results saved to '{output_path}'")
    except Exception as e:
        logger.error(f"Failed to save results: {e}")

if __name__ == "__main__":
    demo_integrated_system()
