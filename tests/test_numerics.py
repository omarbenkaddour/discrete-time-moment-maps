"""Numerical invariants and reproduction against the saved single-series results."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments')]
from momentops.data import load_synthetic
from momentops.models import NVAR, PolyRidge, CommonHistory, Persistence, RidgeVAR, make_lag_pairs, episode_fold, rollout
from momentops.moments import m_to_q, gaussian_raw_moments
from momentops.sdes import SYSTEMS, generate_episodes
from momentops.hierarchy import OUPropagator
from momentops.realizability import realizability, count_realizability, audited_rollout
from exp06_fixed_target import direct_fit_eval


class NumericalChecks(unittest.TestCase):
    def test_quadratic_delay_equivalence_and_size(self):
        g = np.random.default_rng(42)
        seqs = [g.normal(size=(80, 4)), g.normal(size=(70, 4))]
        polynomial = PolyRidge(.1).fit(seqs)
        nvar1 = NVAR(1, .1).fit(seqs)
        buf = g.normal(size=(13, 1, 4))
        np.testing.assert_array_equal(polynomial.step(buf, None)[0], nvar1.step(buf, None)[0])
        self.assertEqual(NVAR(5, .1).fit(seqs).n_params, 924)
        F, Y = make_lag_pairs(seqs, 5)
        self.assertEqual(len(F), (80 - 5) + (70 - 5))
        np.testing.assert_array_equal(F[75, :4], seqs[1][4])
        np.testing.assert_array_equal(Y[75], seqs[1][5])

    def test_episode_seed_stream_and_common_origins(self):
        for system in SYSTEMS:
            episodes = generate_episodes(system, 2, 1., 64, 10000, subensembles=(16,))
            separate = generate_episodes(system, 1, 1., 64, 10000 + 7919, subensembles=None)
            np.testing.assert_array_equal(episodes[1].M, separate[0].M)
            self.assertEqual(episodes[1].phase, separate[0].phase)
            fold = episode_fold(episodes[:1], episodes[1:], 4, 'rooted', (1, 2), SYSTEMS[system].delta)
            p = rollout(CommonHistory(Persistence()), fold, 0)
            var = rollout(CommonHistory(RidgeVAR(5, .1).fit(fold.train_X)), fold, 0)
            np.testing.assert_array_equal(p[0], var[0])
            self.assertEqual(p[0][0], 4)

    def test_ou_population_propagation(self):
        spec = SYSTEMS['OU']; dt = .3; mean = .7; variance = .6
        initial = gaussian_raw_moments(mean, variance, 8)
        final_mean = mean * np.exp(-dt)
        final_variance = variance * np.exp(-2 * dt) + spec.sigma**2 / 2 * (1 - np.exp(-2 * dt))
        expected = gaussian_raw_moments(final_mean, final_variance, 8)
        actual = OUPropagator(spec, 8, dt).step(initial)[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_realizability_boundary(self):
        vectors = np.array([[0., 1., 0., 3.], [0., 1., 0., 1.], [0., -1., 0., 1.], [0., 0., 0., 1.]])
        np.testing.assert_array_equal(realizability(vectors)['realizable'], [True, True, False, False])

    def test_audit_counts_and_rollout_identity(self):
        counts = count_realizability(np.array([[0., 1.], [0., -1.], [np.nan, 1.]]))
        self.assertEqual((counts['n_total'], counts['n_nonfinite'], counts['n_invalid']), (3, 1, 1))
        self.assertEqual(counts['invalid_fraction'], .5)
        episodes = generate_episodes('OU', 2, 1., 64, 10000)
        fold = episode_fold(episodes[:1], episodes[1:], 4, 'rooted', (1, 2), .05)
        model = CommonHistory(RidgeVAR(5, .1).fit(fold.train_X))
        original = rollout(model, fold, 0)
        audited = audited_rollout(model, fold, 0)
        np.testing.assert_array_equal(original[0], audited[0])
        np.testing.assert_array_equal(original[1], audited[1])

    def test_all_168_fixed_target_fits(self):
        archived = pd.read_csv(ROOT / 'results' / 'exp06_fixed_target_skill.csv')
        self.assertEqual(len(archived), 168)
        data = {s: load_synthetic(s) for s in SYSTEMS}
        for row in archived.itertuples():
            d = data[row.system]; M = d['M']; n = len(M)
            x = m_to_q(M) if row.rep == 'rooted' else M
            result = direct_fit_eval(x[:, :row.K], M[:, int(row.target[1:]) - 1],
                int(round(row.h_phys / d['delta'])), int(.6*n)-1, int(.6*n),
                int(.6*n)+int(.2*n)-1, int(.6*n)+int(.2*n), n-1)
            np.testing.assert_allclose(result['mae'], row.mae_raw, rtol=1e-9, atol=1e-10,
                err_msg=f'{row.system}/{row.target}/{row.rep}/K={row.K}/h={row.h_phys}')
            np.testing.assert_allclose(result['mae_persistence'], row.mae_raw_persistence,
                rtol=1e-9, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
