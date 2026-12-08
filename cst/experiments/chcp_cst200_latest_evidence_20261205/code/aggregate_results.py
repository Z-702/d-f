"""
Aggregate results from all experiments and generate summary tables.

Usage:
    python code/aggregate_results.py --output reports/summary.md
"""

import argparse
import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def find_experiment_runs(output_dir, experiment_name):
    """Find all runs for a given experiment."""
    output_dir = Path(output_dir)
    runs = []

    for run_dir in output_dir.glob(f"{experiment_name}_fold*"):
        # Extract fold number
        fold = None
        for part in run_dir.name.split('_'):
            if part.startswith('fold'):
                fold = int(part.replace('fold', ''))
                break

        if fold is None:
            continue

        # Load results
        results_file = run_dir / 'test_results.json'
        if not results_file.exists():
            print(f"Warning: {results_file} not found")
            continue

        with open(results_file) as f:
            results = json.load(f)

        runs.append({'fold': fold, 'dir': run_dir, 'results': results})

    return sorted(runs, key=lambda x: x['fold'])


def aggregate_metrics(runs):
    """Compute mean and std across folds."""
    metrics = defaultdict(list)

    for run in runs:
        for key, value in run['results'].items():
            if isinstance(value, (int, float)):
                metrics[key].append(value)

    # Compute statistics
    stats = {}
    for key, values in metrics.items():
        stats[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'values': values
        }

    return stats


def format_metric(stats, key):
    """Format metric with mean ± std."""
    if key not in stats:
        return "N/A"
    mean = stats[key]['mean']
    std = stats[key]['std']
    return f"{mean:.4f} ± {std:.4f}"


def generate_markdown_table(all_experiments):
    """Generate markdown table comparing all experiments."""
    lines = []

    lines.append("# Improved Evidence Model - Results Summary\n")
    lines.append(f"Generated: {Path.cwd()}\n")

    # Table 1: Overall performance
    lines.append("## Table 1: Overall Performance Across Datasets\n")
    lines.append("| Dataset | Metric | Mean ± Std | Min | Max |")
    lines.append("|---------|--------|------------|-----|-----|")

    for exp_name, stats in all_experiments.items():
        lines.append(f"| **{exp_name}** | | | | |")

        for metric in ['accuracy', 'base_accuracy', 'improvement', 'macro_f1', 'macro_auc']:
            if metric in stats:
                s = stats[metric]
                lines.append(f"| | {metric} | {s['mean']:.4f} ± {s['std']:.4f} | {s['min']:.4f} | {s['max']:.4f} |")

    lines.append("")

    # Table 2: Per-class F1 (if available)
    lines.append("## Table 2: Per-Class F1 Scores\n")

    for exp_name, stats in all_experiments.items():
        if 'per_class_f1' in stats:
            lines.append(f"### {exp_name}\n")
            lines.append("| Class | F1 Score |")
            lines.append("|-------|----------|")

            per_class = stats['per_class_f1']['values']
            num_classes = len(per_class[0])

            for cls in range(num_classes):
                cls_scores = [fold[cls] for fold in per_class]
                mean_score = np.mean(cls_scores)
                std_score = np.std(cls_scores)
                lines.append(f"| Class {cls} | {mean_score:.4f} ± {std_score:.4f} |")

            lines.append("")

    # Table 3: Comparison with baseline
    lines.append("## Table 3: Improvement Over Baseline (Geometry Only)\n")
    lines.append("| Dataset | Baseline Acc | Improved Acc | Absolute Δ | Relative Δ |")
    lines.append("|---------|--------------|--------------|------------|------------|")

    for exp_name, stats in all_experiments.items():
        if 'base_accuracy' in stats and 'accuracy' in stats:
            base_acc = stats['base_accuracy']['mean']
            improved_acc = stats['accuracy']['mean']
            absolute_delta = improved_acc - base_acc
            relative_delta = (absolute_delta / base_acc) * 100

            lines.append(
                f"| {exp_name} | {base_acc:.4f} | {improved_acc:.4f} | "
                f"{absolute_delta:+.4f} | {relative_delta:+.2f}% |"
            )

    lines.append("")

    # Detailed fold-by-fold results
    lines.append("## Detailed Fold-by-Fold Results\n")

    for exp_name, runs_data in all_experiments.items():
        if 'runs' not in runs_data:
            continue

        lines.append(f"### {exp_name}\n")
        lines.append("| Fold | Accuracy | Macro F1 | Macro AUC | Improvement |")
        lines.append("|------|----------|----------|-----------|-------------|")

        for run in runs_data['runs']:
            r = run['results']
            lines.append(
                f"| {run['fold']} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | "
                f"{r['macro_auc']:.4f} | {r['improvement']:+.4f} |"
            )

        lines.append("")

    return "\n".join(lines)


def generate_latex_table(all_experiments):
    """Generate LaTeX table for paper."""
    lines = []

    lines.append("% Improved Evidence Model Results")
    lines.append("\\begin{table}[h]")
    lines.append("\\centering")
    lines.append("\\caption{Performance comparison across three independent datasets}")
    lines.append("\\label{tab:improved_results}")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\hline")
    lines.append("Dataset & Accuracy & Macro F1 & Macro AUC & Baseline & $\\Delta$ \\\\")
    lines.append("\\hline")

    for exp_name, stats in all_experiments.items():
        acc = stats['accuracy']['mean']
        acc_std = stats['accuracy']['std']
        f1 = stats['macro_f1']['mean']
        f1_std = stats['macro_f1']['std']
        auc = stats['macro_auc']['mean']
        auc_std = stats['macro_auc']['std']
        base = stats['base_accuracy']['mean']
        delta = stats['improvement']['mean']

        lines.append(
            f"{exp_name} & "
            f"{acc:.3f}$\\pm${acc_std:.3f} & "
            f"{f1:.3f}$\\pm${f1_std:.3f} & "
            f"{auc:.3f}$\\pm${auc_std:.3f} & "
            f"{base:.3f} & "
            f"{delta:+.3f} \\\\"
        )

    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description='Aggregate experiment results')
    parser.add_argument('--base-dir', type=str,
                        default='/data01/zixi/ISBI/result/chcp_cst200_latest_evidence_20261205',
                        help='Base directory containing all runs')
    parser.add_argument('--output', type=str, default=None,
                        help='Output markdown file (default: print to stdout)')
    parser.add_argument('--latex', action='store_true',
                        help='Also generate LaTeX table')
    args = parser.parse_args()

    base_dir = Path(args.base_dir)

    # Experiment configurations
    experiments = {
        'CST 4-way': {
            'output_dir': base_dir / 'improved_runs',
            'experiment_name': 'cst_improved_evidence'
        },
        'AF Broca': {
            'output_dir': base_dir.parent / 'af_broca_improved' / 'runs',
            'experiment_name': 'af_broca_improved_evidence'
        },
        'AF Wernicke': {
            'output_dir': base_dir.parent / 'af_wernicke_improved' / 'runs',
            'experiment_name': 'af_wernicke_improved_evidence'
        }
    }

    # Collect results
    all_experiments = {}

    print("Collecting results...\n")

    for exp_name, config in experiments.items():
        output_dir = config['output_dir']
        exp_prefix = config['experiment_name']

        if not output_dir.exists():
            print(f"Warning: {output_dir} not found, skipping {exp_name}")
            continue

        runs = find_experiment_runs(output_dir, exp_prefix)

        if not runs:
            print(f"Warning: No runs found for {exp_name}")
            continue

        print(f"Found {len(runs)} folds for {exp_name}")

        stats = aggregate_metrics(runs)
        stats['runs'] = runs  # Keep raw data for detailed table

        all_experiments[exp_name] = stats

    if not all_experiments:
        print("Error: No results found!")
        return

    # Generate markdown report
    print("\nGenerating report...\n")
    markdown = generate_markdown_table(all_experiments)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(markdown)
        print(f"Markdown report saved to {output_path}")

        if args.latex:
            latex = generate_latex_table(all_experiments)
            latex_path = output_path.with_suffix('.tex')
            with open(latex_path, 'w') as f:
                f.write(latex)
            print(f"LaTeX table saved to {latex_path}")
    else:
        print(markdown)

    # Print summary to console
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    for exp_name, stats in all_experiments.items():
        print(f"\n{exp_name}:")
        print(f"  Accuracy:    {format_metric(stats, 'accuracy')}")
        print(f"  Macro F1:    {format_metric(stats, 'macro_f1')}")
        print(f"  Macro AUC:   {format_metric(stats, 'macro_auc')}")
        print(f"  Improvement: {format_metric(stats, 'improvement')}")


if __name__ == '__main__':
    main()
