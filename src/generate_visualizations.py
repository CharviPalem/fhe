#!/usr/bin/env python3
"""
Generate Visualizations from Medical ML Demo Results

This script reads the JSON output files from the medical_ml_demo, processes the
data, and generates publication-quality visualizations.
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

RESULTS_DIR = 'results/medical_ml_demo'
PLOTS_DIR = 'results/plots'


def load_all_results(directory: str) -> pd.DataFrame:
    """Load all JSON result files from a directory into a single DataFrame."""
    all_results = []
    if not os.path.exists(directory):
        print(f"Error: Results directory not found at '{directory}'")
        return pd.DataFrame()

    for filename in os.listdir(directory):
        if filename.endswith('.json'):
            file_path = os.path.join(directory, filename)
            with open(file_path, 'r') as f:
                data = json.load(f)
                demo_name = filename.replace('_results', '').split('_')[0]
                for record in data:
                    record['demo_name'] = demo_name
                    all_results.append(record)
    
    if not all_results:
        print(f"No JSON results found in '{directory}'. Please run 'medical_ml_demo.py' first.")
        return pd.DataFrame()

    return pd.DataFrame(all_results)

def plot_performance_heatmap(df: pd.DataFrame, output_path: str):
    """Generate a heatmap of computation time vs. security tier and operation."""
    print("\nGenerating Performance vs. Security Heatmap...")
    
    # Filter for relevant data and drop nulls
    perf_df = df[['operation', 'tier', 'computation_time']].copy()
    perf_df.dropna(subset=['computation_time'], inplace=True)

    if perf_df.empty:
        print("  Skipping heatmap: No data available for computation time.")
        return

    # Create a pivot table for the heatmap
    pivot_table = perf_df.pivot_table(
        values='computation_time',
        index='operation',
        columns='tier',
        aggfunc='mean'
    )
    
    # Order tiers correctly
    tier_order = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
    pivot_table = pivot_table.reindex(columns=[t for t in tier_order if t in pivot_table.columns])

    plt.figure(figsize=(12, 8))
    sns.heatmap(pivot_table, annot=True, fmt=".4f", cmap="viridis", 
                linewidths=.5, cbar_kws={'label': 'Average Computation Time (s)'})
    
    plt.title('Performance: Computation Time (s) vs. Security Tier',
              fontsize=16, pad=20)
    plt.xlabel('Security Tier', fontsize=12)
    plt.ylabel('Homomorphic Operation', fontsize=12)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  ✓ Saved heatmap to '{output_path}'")

def plot_privacy_accuracy_tradeoff(df: pd.DataFrame, output_path: str):
    """Generate a bar chart illustrating the privacy-accuracy trade-off."""
    print("\nGenerating Privacy-Accuracy Trade-off Plot...")
    
    tradeoff_df = df[df['demo_name'] == 'privacyaccuracy'].copy()
    tradeoff_df.dropna(subset=['relative_error_percent'], inplace=True)

    if tradeoff_df.empty or len(tradeoff_df) < 2:
        print("  Skipping trade-off plot: Not enough data from 'privacy_accuracy_tradeoff' demo.")
        return

    # Assign labels for plotting
    tradeoff_df['Condition'] = tradeoff_df['apply_dp'].apply(lambda x: 'With DP (ε=0.5)' if x else 'Without DP')

    plt.figure(figsize=(10, 7))
    ax = sns.barplot(x='Condition', y='relative_error_percent', data=tradeoff_df, 
                     palette=['#55a868', '#c44e52'], ci=None)
    
    # Add annotations
    for p in ax.patches:
        ax.annotate(f'{p.get_height():.4f}%', 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', 
                    xytext=(0, 9), 
                    textcoords='offset points')

    plt.title('Privacy-Accuracy Trade-off', fontsize=16, pad=20)
    plt.xlabel('Condition', fontsize=12)
    plt.ylabel('Relative Error (%)', fontsize=12)
    plt.ylim(0, max(tradeoff_df['relative_error_percent']) * 1.2)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  ✓ Saved trade-off plot to '{output_path}'")

def plot_error_distribution(df: pd.DataFrame, output_path: str):
    """Generate a boxplot of relative error across different operations."""
    print("\nGenerating Error Distribution Boxplot...")
    
    error_df = df[['operation', 'relative_error_percent']].copy()
    error_df.dropna(subset=['relative_error_percent'], inplace=True)
    error_df = error_df[error_df['relative_error_percent'] < 100] # Exclude extreme outliers

    if error_df.empty:
        print("  Skipping error distribution plot: No data available for relative error.")
        return

    plt.figure(figsize=(12, 8))
    sns.boxplot(x='operation', y='relative_error_percent', data=error_df, palette='pastel')
    sns.stripplot(x='operation', y='relative_error_percent', data=error_df, color='0.25', size=4, jitter=True)

    plt.title('Distribution of Relative Error by Operation', fontsize=16, pad=20)
    plt.xlabel('Homomorphic Operation', fontsize=12)
    plt.ylabel('Relative Error (%)', fontsize=12)
    plt.xticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"  ✓ Saved error distribution plot to '{output_path}'")

def main():
    """Main function to load data and generate all plots."""
    print("="*70)
    print("Generating Visualizations for Medical ML Demo Results")
    print("="*70)

    # Ensure the output directory exists
    os.makedirs(PLOTS_DIR, exist_ok=True)

    # Load data
    df = load_all_results(RESULTS_DIR)

    if df.empty:
        return

    # Generate plots
    plot_performance_heatmap(df, os.path.join(PLOTS_DIR, 'performance_heatmap.png'))
    plot_privacy_accuracy_tradeoff(df, os.path.join(PLOTS_DIR, 'privacy_accuracy_tradeoff.png'))
    plot_error_distribution(df, os.path.join(PLOTS_DIR, 'error_distribution_boxplot.png'))

    print("\n" + "="*70)
    print("✅ All visualizations generated successfully!")
    print(f"Plots saved in: '{PLOTS_DIR}'")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
