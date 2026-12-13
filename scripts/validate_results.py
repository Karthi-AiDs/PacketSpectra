#!/usr/bin/env python3
"""Check PacketSpectra output for well-formed scores and optional input coverage."""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/anomalies.csv'))
    parser.add_argument('--input', type=Path)
    args = parser.parse_args()
    with args.results.open(newline='') as file:
        rows = list(csv.DictReader(file))
    required = {'window_id', 'mean', 'stddev', 'peak', 'high_frequency_ratio',
                'anomaly_score', 'flagged', 'injected_anomaly'}
    if not rows or not required.issubset(rows[0]):
        raise ValueError('Missing rows or output fields')
    for i, row in enumerate(rows):
        if int(row['window_id']) != i:
            raise ValueError(f'Bad window index in row {i}')
        for key in ('mean', 'stddev', 'peak', 'high_frequency_ratio', 'anomaly_score'):
            value = float(row[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid {key} in row {i}')
        if not -1e-5 <= float(row['high_frequency_ratio']) <= 1.00001:
            raise ValueError('Spectral ratio outside 0..1')
        if row['flagged'] not in {'0', '1'}:
            raise ValueError('Invalid flagged value')
    if args.input:
        with args.input.open(newline='') as file:
            input_rows = list(csv.DictReader(file))
        unique = {int(row['window_id']) for row in input_rows}
        if unique != set(range(len(rows))):
            raise ValueError('Input and output window IDs differ')
    print(f'PASS: {len(rows)} windows checked; {sum(int(r["flagged"]) for r in rows)} flagged')
    print('NOTE: This checks output structure, not numerical accuracy or detection quality.')


if __name__ == '__main__':
    main()
