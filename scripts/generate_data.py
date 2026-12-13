#!/usr/bin/env python3
"""Generate synthetic packet-count windows for the CUDA capstone (standard library)."""
import argparse
import csv
import math
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=int, default=128)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('data/traffic.csv'))
    args = parser.parse_args()
    if not 1 <= args.windows <= 65536:
        parser.error('windows must be between 1 and 65536')
    if not 64 <= args.samples <= 2048 or args.samples & (args.samples - 1):
        parser.error('samples must be a power of two in 64..2048')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    generator = random.Random(args.seed)
    with args.output.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['window_id', 'sample_index', 'packet_count'])
        for w in range(args.windows):
            anomaly = w % 17 == 7
            for i in range(args.samples):
                value = 100.0 + generator.gauss(0.0, 5.0)
                if anomaly:
                    value += 28.0 * math.sin(2.0 * math.pi * i / 4.0)
                    if i == args.samples // 2:
                        value += 135.0
                writer.writerow((w, i, f'{max(0.0, value):.6f}'))
    print(f'Generated {args.windows * args.samples} packet counts at {args.output}')


if __name__ == '__main__':
    main()
