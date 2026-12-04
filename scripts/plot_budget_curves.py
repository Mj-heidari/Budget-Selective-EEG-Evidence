"""Plot held-out coverage versus accepted error from saved target-sweep runs.

Each input folder must contain budget_predictions.csv and run_config.json.
Every point is a release-held-out operating point; this is an empirical
risk-coverage curve, not a conformal or distribution-free guarantee.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def collect(folders, model):
    frames = []
    cohort = None
    source_fingerprint = None
    for folder in folders:
        folder = Path(folder)
        config = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
        environment = json.loads((folder / 'environment.json').read_text(encoding='utf-8'))
        fingerprint = environment['feature_table_sha256']
        if source_fingerprint is None:
            source_fingerprint = fingerprint
        elif fingerprint != source_fingerprint:
            raise ValueError('Different feature tables across policy targets')
        data = pd.read_csv(folder / 'budget_predictions.csv')
        data = data[data.model == model]
        if data.empty:
            raise ValueError(f'No policy rows for {model} in {folder}')
        for policy, part in data.groupby('policy'):
            if part.participant_id.duplicated().any():
                raise ValueError('Duplicate policy participant')
            ids = part.set_index('participant_id')[['group_id', 'release', 'label']].sort_index()
            if cohort is None:
                cohort = ids
            elif not cohort.equals(ids):
                raise ValueError('Different participants, labels, groups or releases across targets/policies')
            target = 1 - float(config['budget_target_error'])
            for release, sub in [('pooled', part), *part.groupby('release')]:
                accepted = sub[sub.accepted]
                frames.append({'run': folder.name, 'target_accuracy': target, 'policy': policy,
                               'release': release, 'n': len(sub), 'accepted': len(accepted),
                               'coverage': float(len(accepted)/len(sub)),
                               'risk': float((accepted.prediction != accepted.label).mean()) if len(accepted) else float('nan'),
                               'mean_clean_seconds': float(sub.duration.mean())})
    return pd.DataFrame(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--model', default='proposed_guided')
    parser.add_argument('--out', type=Path, required=True, help='PNG destination; CSV uses the same stem')
    args = parser.parse_args()
    frame = collect(args.runs, args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out.with_suffix('.csv'), index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (release, policy), part in frame.groupby(['release', 'policy']):
        part = part.sort_values('coverage')
        ax.plot(part.coverage, part.risk, marker='o', label=f'{release}: {policy}',
                alpha=1 if release == 'pooled' else .65)
    ax.set(xlabel='Held-out coverage', ylabel='Error among accepted participants',
           title='Selective risk by release (descriptive; no guarantee)', xlim=(0, 1))
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(args.out, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
