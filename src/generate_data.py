#!/usr/bin/env python3
"""
Data Generation Script

Generates synthetic datasets for:
1. Medical ML demo (structured tabular data)
2. PII detection demo (unstructured text data)
"""

import os
import numpy as np
import pandas as pd
from faker import Faker
import random

def generate_medical_dataset(n_patients: int = 1000, output_path: str = 'data/medical_data.csv'):
    """Generates a synthetic medical dataset and saves it as a CSV file."""
    np.random.seed(42)

    data = {
        'patient_id': list(range(101, 101 + n_patients)),
        'age': np.random.randint(25, 80, n_patients).tolist(),
        'blood_pressure': np.random.randint(110, 160, n_patients).tolist(),
        'cholesterol': np.random.randint(150, 280, n_patients).tolist(),
        'glucose': np.random.randint(70, 140, n_patients).tolist(),
        'diagnosis': np.random.choice(
            ['Normal', 'Hypertension', 'Diabetes', 'Heart Disease'],
            n_patients
        ).tolist()
    }

    df = pd.DataFrame(data)

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    df.to_csv(output_path, index=False)
    print(f"✓ Medical dataset with {n_patients} records saved to '{output_path}'")

def generate_pii_test_texts(n_texts: int = 1000, output_path: str = 'data/pii_test_texts.txt'):
    """Generates test texts for PII detection and saves them to a file."""
    fake = Faker()

    pii_generators = [
        lambda: f"Patient {fake.name()}, SSN {fake.ssn()}, phone {fake.phone_number()}, email {fake.email()}",
        lambda: f"Medical record for {fake.name()}, age {fake.random_int(min=18, max=90)}, diagnosed with {random.choice(['hypertension', 'diabetes', 'flu', 'migraine'])}.",
        lambda: f"Patient {fake.name()}, MRN {fake.random_number(digits=6)}, DOB {fake.date_of_birth(minimum_age=18, maximum_age=90).strftime('%Y-%m-%d')}, address {fake.address().replace('\\n', ', ')}.",
        lambda: f"Dr. {fake.name()}'s patient, {fake.name()}, needs a follow-up. Their phone is {fake.phone_number()}",
        lambda: f"Credit card on file: {fake.credit_card_number()} for billing purposes.",
        lambda: f"Patient's IP address for portal access: {fake.ipv4()}. Zip code: {fake.zipcode()}",
        lambda: f"A regular medical note without any significant PII, discussing patient's general well-being.",
        lambda: f"Contact {fake.name()} at {fake.email()} regarding the recent lab results."
    ]

    test_texts = [random.choice(pii_generators)() for _ in range(n_texts)]

    # Ensure the output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for line in test_texts:
            f.write(line + '\n')

    print(f"✓ {n_texts} PII test texts saved to '{output_path}'")

if __name__ == "__main__":
    print("Generating datasets...\n")
    generate_medical_dataset(n_patients=1000)
    generate_pii_test_texts(n_texts=1000)
    print("\n✅ Dataset generation complete.")
