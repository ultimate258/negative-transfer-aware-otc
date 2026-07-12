#!/usr/bin/env python3
"""
Script to collect and compare OTC results with different gamma values.
"""

import os
import re
import argparse

def extract_results_from_file(filepath):
    """Extract results from otc_main.py output."""
    if not os.path.exists(filepath):
        return None

    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Find summary section
    summary_pattern = r'Summary: OTC-MF \(gamma=(\d+\.\d+)\)\s*\n(?:-+\n)?(City.*?)(?:\n\n|$)'
    matches = re.findall(summary_pattern, content, re.DOTALL)

    if matches:
        gamma = matches[0][0]
        table_part = matches[0][1]

        # Parse table rows
        results = {'gamma': gamma}

        # Split into lines and skip header
        lines = table_part.strip().split('\n')
        for line in lines[1:]:  # Skip header
            if line.strip():
                parts = re.split(r'\s{2,}', line.strip())
                if len(parts) >= 7:
                    city = parts[0].strip()
                    base_rec = float(parts[1])
                    otc_rec = float(parts[2])
                    improv_rec = float(parts[3].replace('%', ''))
                    base_ndcg = float(parts[4])
                    otc_ndcg = float(parts[5])
                    improv_ndcg = float(parts[6].replace('%', ''))

                    results[city] = {
                        'Rec@20': {'base': base_rec, 'otc': otc_rec, 'improv': improv_rec},
                        'nDCG@20': {'base': base_ndcg, 'otc': otc_ndcg, 'improv': improv_ndcg}
                    }

        return results

    return None

def main():
    parser = argparse.ArgumentParser(description="Collect OTC experiment summaries.")
    parser.add_argument(
        "--output_dir",
        default="results",
        help="Directory containing captured .output experiment logs.",
    )
    args = parser.parse_args()
    output_dir = os.path.abspath(args.output_dir)

    if not os.path.exists(output_dir):
        print(f"Output directory not found: {output_dir}")
        return

    # Find relevant files
    files = [f for f in os.listdir(output_dir) if f.startswith(('b', 'o')) and f.endswith('.output')]

    print("OTC Parameter Tuning Results Collection\n" + "="*50)

    all_results = {}

    for file in files:
        filepath = os.path.join(output_dir, file)
        results = extract_results_from_file(filepath)

        if results:
            gamma = results['gamma']
            all_results[gamma] = results

    # Sort by gamma
    sorted_gammas = sorted(all_results.keys(), key=lambda x: float(x))

    print(f"\nFound {len(sorted_gammas)} experiments:")
    for gamma in sorted_gammas:
        print(f"- gamma={gamma}")

    # Create comparison table
    if len(all_results) > 0:
        print("\nRecall@20 Improvement Comparison:")
        gamma_header = " ".join(f"gamma={gamma:<6}" for gamma in sorted_gammas)
        print(f"{'City':<12} {gamma_header}")
        print("-" * 50)

        cities = ['Chicago', 'NYC', 'Singapore', 'Tokyo']
        for city in cities:
            row = f"{city:<12}"
            for gamma in sorted_gammas:
                if city in all_results[gamma]:
                    improv = all_results[gamma][city]['Rec@20']['improv']
                    row += f" {improv:+6.1f}%"
                else:
                    row += "  N/A   "
            print(row)

        print("\nnDCG@20 Improvement Comparison:")
        print(f"{'City':<12} {gamma_header}")
        print("-" * 50)

        for city in cities:
            row = f"{city:<12}"
            for gamma in sorted_gammas:
                if city in all_results[gamma]:
                    improv = all_results[gamma][city]['nDCG@20']['improv']
                    row += f" {improv:+6.1f}%"
                else:
                    row += "  N/A   "
            print(row)

        # Calculate average improvements
        print("\nAverage Improvement:")
        print(f"{'Gamma':<10} {'Rec@20 Avg':<12} {'nDCG@20 Avg':<12}")
        print("-" * 38)

        for gamma in sorted_gammas:
            rec_improvs = []
            ndcg_improvs = []
            for city in cities:
                if city in all_results[gamma]:
                    rec_improvs.append(all_results[gamma][city]['Rec@20']['improv'])
                    ndcg_improvs.append(all_results[gamma][city]['nDCG@20']['improv'])

            avg_rec = sum(rec_improvs) / len(rec_improvs)
            avg_ndcg = sum(ndcg_improvs) / len(ndcg_improvs)
            print(f"{gamma:<10} {avg_rec:+6.1f}%       {avg_ndcg:+6.1f}%")

    else:
        print("No experiment summaries were found. Run the experiments first.")

if __name__ == "__main__":
    main()
