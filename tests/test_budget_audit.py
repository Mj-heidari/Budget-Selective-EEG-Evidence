"""Verify same-subject comparison for saved selective predictions."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


class SavedBudgetAudit(unittest.TestCase):
    def test_paired_accepted_cohort_and_release_rows(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            (root / 'run_config.json').write_text(json.dumps({'training_duration': 40,
                                                              'budget_target_error': .30}))
            selective, fixed = [], []
            for k in range(40):
                sid = f's{k:02d}'
                release = f'R{(k // 10) + 1}'
                label = k % 2
                accept = k % 3 != 0
                selective.append(dict(participant_id=sid, group_id=sid, release=release,
                                      label=label, accepted=accept, duration=20 if accept else 40,
                                      prediction=label if accept else -1, model='proposed_guided', policy='margin'))
                fixed.append(dict(participant_id=sid, group_id=sid, release=release, label=label,
                                  duration=40, prediction=0, model='proposed_guided'))
            pd.DataFrame(selective).to_csv(root / 'budget_predictions.csv', index=False)
            pd.DataFrame(fixed).to_csv(root / 'oof_predictions.csv', index=False)
            script = Path(__file__).resolve().parents[1] / 'scripts/audit_existing_budget.py'
            result = json.loads(subprocess.check_output([sys.executable, str(script), str(root),
                                                        '--repeats', '50'], text=True))
            point = result['policies']['margin']['pooled']
            self.assertEqual(point['n'], 40)
            self.assertEqual(point['selective_accepted']['accuracy'], 1.0)
            self.assertEqual(point['fixed40_same_accepted']['n'], point['accepted_n'])
            self.assertEqual(len(result['policies']['margin']['by_release']), 4)
            self.assertAlmostEqual(result['development_target_accuracy'], .7)

    def test_sweep_rejects_mismatched_labels(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            runs = [root / 'first', root / 'second']
            for i, folder in enumerate(runs):
                folder.mkdir()
                (folder / 'run_config.json').write_text(json.dumps({'budget_target_error': .30}))
                (folder / 'environment.json').write_text(json.dumps({'feature_table_sha256': 'shared'}))
                pd.DataFrame([{'participant_id': 's1', 'group_id': 's1', 'release': 'R4',
                               'label': i, 'accepted': True, 'duration': 20, 'prediction': i,
                               'model': 'proposed_guided', 'policy': 'margin'}]).to_csv(
                                   folder / 'budget_predictions.csv', index=False)
            script = Path(__file__).resolve().parents[1] / 'scripts/plot_budget_curves.py'
            result = subprocess.run([sys.executable, str(script), *(str(p) for p in runs),
                                     '--out', str(root / 'curve.png')], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Different participants, labels', result.stderr)


if __name__ == '__main__':
    unittest.main()
