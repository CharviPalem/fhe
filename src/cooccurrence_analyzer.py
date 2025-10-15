#!/usr/bin/env python3
"""
PII Co-occurrence Analyzer
Detects risky combinations and dynamically adjusts security tiers
"""

from typing import Dict, List, Set, Tuple
from collections import defaultdict
import logging
from hierarchical_fhe_engine import SecurityTier

logger = logging.getLogger(__name__)


class CooccurrenceAnalyzer:
    """
    Analyzes PII co-occurrence patterns and upgrades security tiers
    when risky combinations are detected
    """
    
    # Risky combinations that require tier upgrades
    RISKY_COMBINATIONS = {
        # If these appear together, upgrade related PII
        frozenset(['ssn', 'name']): 'CRITICAL',  # Full identity
        frozenset(['ssn', 'dob']): 'CRITICAL',
        frozenset(['ssn', 'address']): 'CRITICAL',
        frozenset(['name', 'dob', 'address']): 'HIGH',  # Quasi-identifier set
        frozenset(['email', 'phone', 'address']): 'HIGH',  # Contact cluster
        frozenset(['mrn', 'name']): 'CRITICAL',  # Medical identity
    }
    
    # Tier upgrade rules
    UPGRADE_RULES = {
        'has_critical': {
            SecurityTier.HIGH: SecurityTier.CRITICAL,
            SecurityTier.MEDIUM: SecurityTier.HIGH,
            SecurityTier.LOW: SecurityTier.MEDIUM
        },
        'has_multiple_high': {
            SecurityTier.MEDIUM: SecurityTier.HIGH,
            SecurityTier.LOW: SecurityTier.MEDIUM
        }
    }
    
    def __init__(self):
        self.cooccurrence_history = []
        self.upgrade_count = defaultdict(int)
        
    def detect_pii_types(self, features: Dict[str, float]) -> Set[str]:
        """
        Extract PII types that are present (non-zero values)
        
        Args:
            features: Dictionary of {pii_type: value}
            
        Returns:
            Set of PII types that are present
        """
        present_pii = set()
        
        for pii_type, value in features.items():
            # Check different naming patterns
            if pii_type.endswith('_present') or pii_type.endswith('_count'):
                base_type = pii_type.replace('_present', '').replace('_count', '')
                if value > 0:
                    present_pii.add(base_type)
            elif value > 0:
                present_pii.add(pii_type)
        
        return present_pii
    
    def check_risky_combinations(self, present_pii: Set[str]) -> List[Tuple[Set[str], str]]:
        """
        Check if any risky PII combinations are present
        
        Args:
            present_pii: Set of PII types found
            
        Returns:
            List of (combination, severity) tuples
        """
        risky_found = []
        
        for combo, severity in self.RISKY_COMBINATIONS.items():
            if combo.issubset(present_pii):
                risky_found.append((combo, severity))
                logger.warning(f"Risky combination detected: {combo} -> {severity}")
        
        return risky_found
    
    def analyze_pii_context(self, present_pii: Set[str]) -> Dict[str, any]:
        """
        Analyze the context of PII present
        
        Returns:
            Context analysis including risk level and recommendations
        """
        context = {
            'total_pii_types': len(present_pii),
            'has_critical': any(pii in ['ssn', 'mrn', 'medical_id', 'credit_card'] 
                               for pii in present_pii),
            'has_high': any(pii in ['email', 'phone', 'ip_address', 'address'] 
                           for pii in present_pii),
            'critical_count': sum(1 for pii in present_pii 
                                 if pii in ['ssn', 'mrn', 'medical_id', 'credit_card']),
            'high_count': sum(1 for pii in present_pii 
                             if pii in ['email', 'phone', 'ip_address', 'address']),
            'risky_combinations': self.check_risky_combinations(present_pii)
        }
        
        # Determine overall risk level
        if context['has_critical'] or context['risky_combinations']:
            context['risk_level'] = 'CRITICAL'
        elif context['has_high'] or context['high_count'] >= 2:
            context['risk_level'] = 'HIGH'
        elif context['total_pii_types'] >= 3:
            context['risk_level'] = 'MEDIUM'
        else:
            context['risk_level'] = 'LOW'
        
        return context
    
    def adjust_tiers(self, base_tiers: Dict[str, SecurityTier], 
                     present_pii: Set[str]) -> Dict[str, SecurityTier]:
        """
        Dynamically adjust security tiers based on co-occurrence
        
        Args:
            base_tiers: Initial tier assignments
            present_pii: PII types detected
            
        Returns:
            Adjusted tier assignments
        """
        adjusted_tiers = base_tiers.copy()
        context = self.analyze_pii_context(present_pii)
        
        logger.info(f"Co-occurrence analysis: Risk={context['risk_level']}, "
                   f"PII count={context['total_pii_types']}")
        
        # Rule 1: If critical PII present, upgrade adjacent PII
        if context['has_critical']:
            for pii_type, tier in base_tiers.items():
                if tier != SecurityTier.CRITICAL and pii_type in present_pii:
                    new_tier = self.UPGRADE_RULES['has_critical'].get(tier, tier)
                    if new_tier != tier:
                        adjusted_tiers[pii_type] = new_tier
                        self.upgrade_count[f"{tier.name}->{new_tier.name}"] += 1
                        logger.info(f"  ⬆ Upgraded {pii_type}: {tier.name} -> {new_tier.name}")
        
        # Rule 2: If multiple high-risk PII, upgrade medium/low
        elif context['high_count'] >= 2:
            for pii_type, tier in base_tiers.items():
                if tier in [SecurityTier.MEDIUM, SecurityTier.LOW] and pii_type in present_pii:
                    new_tier = self.UPGRADE_RULES['has_multiple_high'].get(tier, tier)
                    if new_tier != tier:
                        adjusted_tiers[pii_type] = new_tier
                        self.upgrade_count[f"{tier.name}->{new_tier.name}"] += 1
                        logger.info(f"  ⬆ Upgraded {pii_type}: {tier.name} -> {new_tier.name}")
        
        # Rule 3: Specific risky combinations
        for combo, severity in context['risky_combinations']:
            severity_tier = getattr(SecurityTier, severity)
            for pii_type in combo:
                if pii_type in adjusted_tiers:
                    current_tier = adjusted_tiers[pii_type]
                    if current_tier.value > severity_tier.value:  # Lower value = higher security
                        adjusted_tiers[pii_type] = severity_tier
                        self.upgrade_count[f"combo->{severity}"] += 1
                        logger.warning(f"  ⬆⬆ Upgraded {pii_type} due to risky combo: "
                                     f"{current_tier.name} -> {severity}")
        
        # Record this analysis
        self.cooccurrence_history.append({
            'present_pii': present_pii,
            'context': context,
            'upgrades': sum(1 for pt in base_tiers if adjusted_tiers[pt] != base_tiers[pt])
        })
        
        return adjusted_tiers
    
    def get_upgrade_statistics(self) -> Dict:
        """Get statistics on tier upgrades"""
        total_analyses = len(self.cooccurrence_history)
        total_upgrades = sum(h['upgrades'] for h in self.cooccurrence_history)
        
        return {
            'total_analyses': total_analyses,
            'total_upgrades': total_upgrades,
            'avg_upgrades_per_analysis': total_upgrades / total_analyses if total_analyses > 0 else 0,
            'upgrade_types': dict(self.upgrade_count),
            'risky_combinations_found': sum(
                len(h['context']['risky_combinations']) 
                for h in self.cooccurrence_history
            )
        }
