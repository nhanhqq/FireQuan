"""Summarize test results across completed seeds, guarding split consistency."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seeds', nargs='+', type=int, required=True)
    args = parser.parse_args()
    groups = defaultdict(dict)
    splits = {}
    for path in sorted(args.output.glob('*/*/*.json')):
        result = json.loads(path.read_text())
        dataset, model, seed = (result[k] for k in ('dataset', 'model', 'seed'))
        if seed not in args.seeds:
            continue
        fingerprint = result['split_sha256']
        if splits.setdefault(dataset, fingerprint) != fingerprint:
            parser.error(f'inconsistent data splits for {dataset}')
        groups[dataset, model][seed] = result
    if not groups:
        parser.error('no completed runs')
    expected = set(args.seeds)
    if any(set(rows) != expected for rows in groups.values()):
        parser.error('at least one dataset/model group is missing requested seeds')

    writer = csv.writer(sys.stdout)
    writer.writerow(['dataset', 'model', 'n_seeds', 'trainable_parameters',
                     'accuracy_mean_pct', 'accuracy_sd_pct', 'macro_f1_mean_pct', 'macro_f1_sd_pct'])
    for (dataset, model), rows in sorted(groups.items()):
        values = list(rows.values())
        row = [dataset, model, len(values), values[0]['trainable_parameters']]
        for metric in ('accuracy', 'f1'):
            scores = [100 * value['test'][metric] for value in values]
            row.extend([statistics.mean(scores), statistics.stdev(scores) if len(scores) > 1 else ''])
        writer.writerow(row)


if __name__ == '__main__':
    main()
