"""Narrow regressions for Stage 1 tune and material-gate plumbing."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from . import reader_train


class ReaderTrainRegressionTest(unittest.TestCase):
    @staticmethod
    def _data(*, n=4):
        return SimpleNamespace(
            task='full',
            episode_ids=np.arange(n),
            parents=np.array([101, 101, 202, 202]),
            stress=np.ones(n, dtype=bool),
            structural_drop=np.array([False, False, True, True]),
            public={},
        )

    def test_tune_epoch_uses_complete_collect_histories(self):
        n = 2
        data = self._data(n=n)
        visible = np.ones((n, 1, 1), dtype=bool)
        final = dict(
            row_correct=visible.copy(),
            row_nll=np.zeros_like(visible, dtype=float),
            visible=visible,
            cue_eligible=np.ones(n, dtype=bool),
            request=np.zeros((n, 1, 2), dtype=bool),
            correct=np.zeros((n, 1, 2), dtype=bool),
            cue_used=np.zeros(n, dtype=bool),
        )
        calls = []

        def collect(*args, **kwargs):
            calls.append(kwargs)
            return {'active_order': final}

        with patch.object(reader_train, 'collect', side_effect=collect), \
                patch.object(reader_train, 'cue_assignment', return_value=np.zeros(n, dtype=bool)), \
                patch.object(reader_train, 'old_audit', return_value={}), \
                patch.object(reader_train, 'tune_endpoint_metrics', return_value={}):
            report = reader_train.tune_epoch(object(), [data], 2, 'cpu')

        self.assertIn('full', report)
        # ``collect`` owns the complete history list; passing a partial
        # override here would omit repeat_order from endpoint metrics.
        self.assertEqual(calls, [{}])

    def test_json_write_accepts_numpy_scalars(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.json'
            reader_train.json_write(path, {'loss': np.float32(0.25), 'count': np.int64(3)})
            self.assertEqual(reader_train.json_read(path), {'loss': 0.25, 'count': 3})

    def test_material_ablation_pairs_acquired_rows_not_candidate_addresses(self):
        data = self._data()
        n = len(data.episode_ids)
        visible = np.ones((n, 1, 1), dtype=bool)
        offered = np.zeros(n, dtype=bool)
        fitted = dict(
            visible=visible,
            cue_offered=offered,
            cue_eligible=np.ones(n, dtype=bool),
            row_correct=np.ones_like(visible),
            # Deliberately differ from control: chosen witnesses are not the
            # paired identity for this material comparison.
            address=np.zeros((n, 1, 1, 4), dtype=np.int64),
        )
        control = dict(
            visible=visible.copy(),
            cue_offered=offered.copy(),
            cue_eligible=np.ones(n, dtype=bool),
            row_correct=np.zeros_like(visible),
            address=np.ones((n, 1, 1, 4), dtype=np.int64),
        )
        model, baseline = object(), object()
        collect_calls = []
        paired_calls = []

        def collect(which, _data, correlation, *_args, **_kwargs):
            collect_calls.append((which, tuple(correlation)))
            return {'active_order': fitted if which is model else control}

        def paired(before, after, included, parents):
            paired_calls.append((included.copy(), parents.copy()))
            return {'paired_parent_ci95': [0.1, 0.2]}

        with patch.object(reader_train, 'collect', side_effect=collect), \
                patch.object(reader_train, 'cue_assignment', return_value=offered), \
                patch.object(reader_train, 'paired', side_effect=paired):
            result = reader_train.material_ablation(
                model, baseline,
                {'correlation': (.1, .2)}, {'correlation': (.3, .4)},
                [data], 2, 'cpu',
            )

        self.assertEqual(
            collect_calls,
            [(model, (.1, .2)), (baseline, (.3, .4)),
             (model, (.1, .2)), (baseline, (.3, .4))],
        )
        np.testing.assert_array_equal(paired_calls[0][0], visible[:2])
        self.assertEqual(paired_calls[0][1].tolist(), [101, 101])
        cell = result['full:0']['held_deformation']
        self.assertTrue(cell['address_identity']['visible'])
        self.assertFalse(cell['candidate_address_equal'])
        self.assertEqual(cell['correlations'], {'materials': [.1, .2], 'control': [.3, .4]})


if __name__ == '__main__':
    unittest.main()
