"""Audit existing release-held-out budget outputs without model fitting.

Compare selective predictions with the fixed 40 s model on the SAME accepted
participants. Report each release separately and paired cluster intervals.
No formal selective-risk guarantee or cross-release uncertainty is inferred.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score


def measures(rows):
    if rows.empty:
        return {'n': 0, 'accuracy': None, 'balanced_accuracy': None}
    return {'n': int(len(rows)), 'accuracy': float((rows.prediction == rows.label).mean()),
            'balanced_accuracy': float(balanced_accuracy_score(rows.label, rows.prediction))
            if rows.label.nunique() == 2 else None}


def bootstrap(rows, repeats, seed):
    rng = np.random.default_rng(seed)
    groups = [part.index.to_numpy() for _, part in rows.groupby('group_id', sort=False)]
    differences = {'accepted_ba': [], 'accepted_accuracy': [], 'coverage': [], 'duration': []}
    for _ in range(repeats):
        ids = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        sampled = rows.loc[ids]
        accepted = sampled[sampled.accepted]
        differences['coverage'].append(float(sampled.accepted.mean()))
        differences['duration'].append(float(sampled.duration.mean()))
        if len(accepted):
            differences['accepted_accuracy'].append(float((accepted.prediction == accepted.label).mean() -
                                                          (accepted.fixed_prediction == accepted.label).mean()))
            if accepted.label.nunique() == 2:
                differences['accepted_ba'].append(float(balanced_accuracy_score(accepted.label, accepted.prediction) -
                                                        balanced_accuracy_score(accepted.label, accepted.fixed_prediction)))
    return {name: np.quantile(values, [.025, .975]).tolist() if values else None
            for name, values in differences.items()}


def audit(folder, model='proposed_guided', repeats=2000, seed=2026, features=None):
    folder = Path(folder)
    selective = pd.read_csv(folder / 'budget_predictions.csv')
    fixed = pd.read_csv(folder / 'oof_predictions.csv')
    config = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
    chosen = selective[selective.model == model].copy()
    reference = fixed[(fixed.model == model) & (fixed.duration == config['training_duration'])]
    if chosen.empty or reference.empty:
        raise ValueError(f'No policy and fixed-budget predictions for {model}')
    reference = reference[['participant_id', 'group_id', 'release', 'label', 'prediction']].rename(
        columns={'prediction': 'fixed_prediction'})
    if reference.participant_id.duplicated().any():
        raise ValueError('Duplicate fixed-budget participant')
    output = {'model': model, 'fixed_duration': int(config['training_duration']),
              'development_target_accuracy': 1 - float(config['budget_target_error']),
              'interpretation': 'Paired, conditional intervals for already fitted models; coverage is not accuracy and these estimates do not guarantee risk under shift.',
              'policies': {}}
    if features is not None:
        metadata = pd.read_csv(features, usecols=['participant_id', 'age', 'sex'])
        conflicts = metadata.groupby('participant_id', dropna=False)[['age', 'sex']].nunique(dropna=False)
        if (conflicts > 1).any().any():
            raise ValueError('Conflicting age or sex for the same participant')
        metadata = metadata.drop_duplicates('participant_id')
    else:
        metadata = None
    for policy, part in chosen.groupby('policy'):
        joined = part.merge(reference, on='participant_id', suffixes=('', '_fixed'), validate='one_to_one')
        if len(joined) != len(reference) or len(part) != len(reference):
            raise ValueError('Selective and fixed predictions have different participants')
        for col in ('group_id', 'release', 'label'):
            if not (joined[col] == joined[col + '_fixed']).all():
                raise ValueError(f'Mismatched {col}')
        joined = joined.drop(columns=[c + '_fixed' for c in ('group_id', 'release', 'label')]).reset_index(drop=True)
        if metadata is not None:
            joined = joined.merge(metadata, on='participant_id', validate='one_to_one')
            if len(joined) != len(part):
                raise ValueError('Missing subgroup data for some participants')
        def summarize(frame):
            accepted = frame[frame.accepted]
            fixed_same = accepted.copy()
            fixed_same['prediction'] = accepted.fixed_prediction
            fixed_all = frame.copy()
            fixed_all['prediction'] = frame.fixed_prediction
            point = {'n': len(frame), 'coverage': float(frame.accepted.mean()),
                     'accepted_n': len(accepted), 'mean_clean_seconds_per_condition': float(frame.duration.mean()),
                     'selective_accepted': measures(accepted), 'fixed40_same_accepted': measures(fixed_same),
                     'fixed40_all': measures(fixed_all)}
            if len(accepted):
                point['delta_accuracy_same_accepted'] = point['selective_accepted']['accuracy'] - point['fixed40_same_accepted']['accuracy']
                a, b = point['selective_accepted']['balanced_accuracy'], point['fixed40_same_accepted']['balanced_accuracy']
                point['delta_ba_same_accepted'] = a - b if a is not None and b is not None else None
            else:
                point['delta_accuracy_same_accepted'] = point['delta_ba_same_accepted'] = None
            return point
        report = {'pooled': summarize(joined), 'by_release': {},
                  'paired_bootstrap_ci95': bootstrap(joined, repeats, seed)}
        for release, sub in joined.groupby('release'):
            report['by_release'][release] = {**summarize(sub),
                                             'paired_bootstrap_ci95': bootstrap(sub.reset_index(drop=True), repeats, seed)}
        if metadata is not None:
            report['by_sex'] = {str(value): summarize(sub) for value, sub in joined.groupby('sex', dropna=False)}
            report['by_age_quartile'] = {}
            groups = pd.qcut(joined.age, q=4, duplicates='drop')
            for interval, sub in joined.groupby(groups, observed=True):
                report['by_age_quartile'][str(interval)] = summarize(sub)
            report['near_age_10'] = {str(radius): summarize(joined[(joined.age >= 10-radius) & (joined.age < 10+radius)])
                                     for radius in (.5, 1.)}
        output['policies'][str(policy)] = report
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--model', default='proposed_guided')
    parser.add_argument('--features', type=Path, help='Optional original feature CSV for age and sex summaries')
    parser.add_argument('--repeats', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    result = audit(args.run, args.model, args.repeats, args.seed, args.features)
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.out:
        args.out.write_text(payload, encoding='utf-8')
    else:
        print(payload, end='')


if __name__ == '__main__':
    main()
