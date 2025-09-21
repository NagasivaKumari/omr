"""Auto-generate labels.csv from extracted patches metadata using rule-based suggestion

Usage:
    python scripts/auto_label_from_metadata.py --patch-dir data/training/patches
"""
import os
import argparse
import json
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch-dir', default='data/training/patches')
    parser.add_argument('--out', default='data/training/labels.csv')
    args = parser.parse_args()

    meta_path = os.path.join(args.patch_dir, 'metadata.json')
    if not os.path.exists(meta_path):
        print('metadata.json not found; run extractor first')
        return

    with open(meta_path, 'r') as fh:
        meta = json.load(fh)

    rows = []
    for item in meta:
        patch = item.get('patch')
        suggested = item.get('is_marked_rule', False)
        label = 'marked' if suggested else 'unmarked'
        rows.append({'patch': patch, 'label': label})

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f'Wrote {len(df)} labels to {args.out}')


if __name__ == '__main__':
    main()
