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
            (root / 'run_config.json').write_text(json.dumps({'training_duration': 40}))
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


if __name__ == '__main__':
    unittest.main()
