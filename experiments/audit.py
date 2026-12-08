"""Regenerate full-vector audits from frozen experiment configurations.

Writes new forecasts, safeguard counts and archive comparisons under runs/.
Scalar fixed-target fits are excluded: a scalar does not specify a moment law.
Common-origin NVAR forecasts are audited by ``run.py common`` separately.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from momentops.data import load_synthetic
from momentops.hmm import GaussianHMM
from momentops.models import (Persistence, RidgeOperator, RidgeVAR, PolyRidge,
    StaticMoE, HMMSwitchModel, MLPModel, OracleModel, single_series_fold,
    episode_fold, rollout, pairs)
from momentops.realizability import (count_realizability, audited_rollout,
                                     domain_ok, ordering_ok)
from momentops.metrics import run_models, score_runs
from momentops.sdes import SYSTEMS, Episode, generate_episodes
from momentops.util import BASE_SEED
from common import GateCache, ALPHA_GRID
from exp01_hierarchy_closure import build_specs as hierarchy_specs
from exp03_representation import build_specs as coordinate_specs
from exp04_episodes import build_specs as episode_specs, SEED_BASE, PHYS_HORIZONS
from exp05_factorial import PolyLag

KEYS = ['case', 'system', 'K', 'representation', 'model', 'horizon_steps']
PATH_FLAGS = ('pre_safeguard_nonfinite', 'ever_nonfinite', 'ever_clipped',
              'closure_ever_frozen')
CASES = ('episodes', 'hierarchy', 'coordinates', 'factorial', 'recursive', 'controls')


def table(name):
    return pd.read_csv(ROOT / 'results' / (name + '.csv'))


def parse_params(value):
    params = ast.literal_eval(value)
    if not isinstance(params, dict):
        raise ValueError(f'Invalid archived parameters: {value!r}')
    return params


def single_fold(system, K, rep='rooted', horizons=PHYS_HORIZONS, standardize=None):
    d = load_synthetic(system)
    n = len(d['M'])
    return single_series_fold(d['M'], K, rep, int(.6*n)-1,
        int(.6*n)+int(.2*n), n-1,
        tuple(int(round(h/d['delta'])) for h in horizons), delta=d['delta'],
        name='final', standardize=standardize)


def generate_one(job):
    label, index, paths = job
    varied = label == 'OU_sigma_varied'
    system = 'OU' if varied else label
    offset = SEED_BASE['OU_paramvar' if varied else system] + 7919*index
    return generate_episodes(system, 1, 24. if system == 'DW' else 12., paths,
        offset, vary_phase=True, subensembles=None,
        sigma_range=(.2, .4) if varied else None)[0]


def episodes(label, args, out):
    n, paths = (7, 256) if args.smoke else (80, 20_000)
    cache = args.cache or out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f'{label}_{BASE_SEED}_{n}ep_{paths}paths.npz'
    if not path.exists():
        jobs = [(label, i, paths) for i in range(n)]
        if args.workers == 1:
            eps = list(map(generate_one, jobs))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                eps = list(pool.map(generate_one, jobs))
        np.savez_compressed(path, M=np.stack([e.M for e in eps]),
            times=eps[0].times, phase=[e.phase for e in eps],
            sigma=[e.sigma for e in eps])
    with np.load(path) as z:
        system = 'OU' if label == 'OU_sigma_varied' else label
        return [Episode(system, m, z['times'], float(p), None, sigma=float(s))
                for m, p, s in zip(z['M'], z['phase'], z['sigma'])]


class Audit:
    def __init__(self, args, out):
        self.args, self.out = args, out
        self.rows, self.settings, self.controls = [], [], []
        self.reference = table('realizability_audit')

    def wanted(self, name):
        return self.args.models is None or name in self.args.models

    def record(self, case, system, K, rep, fold, name, model, params=None,
               source='archived parameters'):
        if not self.wanted(name):
            return
        context = dict(case=case, system=system, K=K, representation=rep, model=name)
        self.settings.append(dict(**context, params=repr(params or {}), source=source))
        arrays = {}
        for seq in range(len(fold.eval_X)):
            origin, pred, flags = audited_rollout(model, fold, seq)
            for h in fold.horizons:
                idx, target = pairs(fold, seq, origin, h)
                raw = fold.decode(pred[h][idx])
                counts = count_realizability(raw)
                finite = np.isfinite(raw).all(axis=1)
                self.rows.append(dict(**context, seq=seq, horizon_steps=h,
                    horizon_phys=h*SYSTEMS['OU' if system == 'OU_sigma_varied' else system].delta,
                    n=counts['n_total'], finite=int(finite.sum()),
                    nonfinite=counts['n_nonfinite'], violations=counts['n_invalid'],
                    domain_violations=int((~domain_ok(raw[finite])).sum()) if finite.any() else 0,
                    ordering_violations=int((~ordering_ok(raw[finite])).sum()) if finite.any() else 0,
                    **{key:int(flags[key][h, idx].sum()) for key in PATH_FLAGS}))
                if self.args.save_forecasts:
                    key = f'e{seq}_h{h}'
                    arrays[key+'_origins'] = origin[idx]
                    arrays[key+'_targets'] = target
                    arrays[key+'_raw'] = raw
                    for flag in PATH_FLAGS:
                        arrays[key+'_'+flag] = flags[flag][h, idx]
        if self.args.save_forecasts:
            dest = self.out/'forecasts'/case/system/f'K{K}'/rep
            dest.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest/(re.sub(r'[^\w.-]', '_', name)+'.npz'), **arrays)
        print(f'  {case}: {system} K={K} {rep} {name}', flush=True)

    def observed(self, system, data, orders):
        for K in orders:
            counts = count_realizability(data[:, :K])
            self.controls.append(dict(system=system, K=K, **counts))
            if counts['n_invalid'] or counts['n_nonfinite']:
                raise RuntimeError(f'Observed-state control failed: {system}, K={K}')

    def save(self, final=False):
        if not self.rows:
            return
        detailed = pd.DataFrame(self.rows)
        counts = ['n', 'finite', 'nonfinite', 'violations', *PATH_FLAGS,
                  'domain_violations', 'ordering_violations']
        summary = detailed.groupby(KEYS+['horizon_phys'], as_index=False)[counts].sum()
        summary['violation_pct_finite'] = 100*summary.violations/summary.finite.replace(0, np.nan)
        summary['nonfinite_pct'] = 100*summary.nonfinite/summary.n.replace(0, np.nan)
        detailed.to_csv(self.out/'audit_by_sequence.csv', index=False)
        summary.to_csv(self.out/'realizability_audit.csv', index=False)
        pd.DataFrame(self.settings).to_csv(self.out/'settings.csv', index=False)
        pd.DataFrame(self.controls).to_csv(self.out/'observed_controls.csv', index=False)
        # Smoke episodes use fewer paths/episodes and cannot validate paper counts.
        if not self.args.smoke:
            comp = summary.merge(self.reference[KEYS+counts[:4]], on=KEYS, how='left',
                                 suffixes=('_new', '_archive'), validate='one_to_one', indicator=True)
            comp['counts_match'] = np.logical_and.reduce([
                comp[c+'_new'] == comp[c+'_archive'] for c in counts[:4]])
            comp.to_csv(self.out/'archive_comparison.csv', index=False)
            print(f'  Archive counts matched: {int(comp.counts_match.sum())}/{len(comp)}', flush=True)
            if (comp['_merge'] != 'both').any():
                raise RuntimeError('Regenerated audit has unknown keys; see archive_comparison.csv')
            if self.args.strict and not comp.counts_match.all():
                raise RuntimeError('Regenerated counts differ from the archive; see archive_comparison.csv')
            if final:
                case_names = dict(episodes=['original_episodes'],
                    hierarchy=['original_single_exp01', 'original_single_exp01_raw'],
                    coordinates=['original_single_exp03'], factorial=['original_single_exp05'],
                    recursive=['original_single_exp06_recursive'],
                    controls=['original_single_exp07', 'original_single_exp08', 'original_single_mlp_control'])
                cases = [c for name in self.args.cases for c in case_names[name]]
                systems = self.args.systems + (['OU_sigma_varied'] if 'OU' in self.args.systems else [])
                expected = self.reference[self.reference['case'].isin(cases) &
                    self.reference.system.isin(systems) & self.reference.K.isin(self.args.orders)]
                expected = expected[(expected['case'] != 'original_single_exp03') |
                    expected.representation.isin(self.args.representations)]
                if self.args.models is not None:
                    expected = expected[expected.model.isin(self.args.models)]
                actual_keys = set(map(tuple, summary[KEYS].to_numpy()))
                expected_keys = set(map(tuple, expected[KEYS].to_numpy()))
                if actual_keys != expected_keys:
                    raise RuntimeError(f'Incomplete scope: {len(expected_keys-actual_keys)} missing, '
                                       f'{len(actual_keys-expected_keys)} unexpected audit rows')


def recover(spec, fold, expected, metric, keys, cache, context, out):
    """Recover a missing setting only when its full archived fingerprint matches.

    This identifies the historical fit; candidates are never ranked by accuracy.
    No unique match means an error, rather than silently choosing a new setting.
    """
    path = out/'recovered_settings.csv'
    rows, matches = [], []
    base = [rollout(Persistence(), fold, s) for s in range(len(fold.eval_X))]
    expected = expected.sort_values(keys)
    for params in spec['grid']:
        model = spec['build'](params, fold, cache)
        candidate = [rollout(model, fold, s) for s in range(len(fold.eval_X))]
        pt, _, _ = score_runs(fold, {'Persistence':base, 'candidate':candidate})
        got = pt[pt.model == 'candidate'].copy()
        if 'order' not in keys:
            got = got[got.order == 2]
        got = got.sort_values(keys)
        if len(got) != len(expected) or not np.array_equal(
                got[keys].to_numpy(), expected[keys].to_numpy()):
            raise RuntimeError(f'Incompatible fingerprint rows: {context}')
        wanted = expected[metric].to_numpy(dtype=float)
        actual = got[metric].to_numpy(dtype=float)
        match = bool(np.allclose(actual, wanted, rtol=1e-9, atol=1e-10))
        rows.append(dict(**context, params=repr(params), matched=match,
                         max_abs_error=float(np.max(np.abs(actual-wanted)))))
        if match:
            matches.append((params, model))
    pd.DataFrame(rows).to_csv(path, mode='a' if path.exists() else 'w',
                             header=not path.exists(), index=False)
    if len(matches) != 1:
        raise RuntimeError(f'Expected one archived fingerprint match, found {len(matches)}: {context}')
    return matches[0]


def recovered_fit(audit, spec, fold, expected, metric, keys, context):
    """Use frozen recovered settings, or explicitly repeat fingerprint recovery."""
    if audit.args.recover_settings:
        params, model = recover(spec, fold, expected, metric, keys, None,
                                context, audit.out)
        return params, model, 'unique archived fingerprint match'
    saved = table('recovered_parameters')
    rows = saved[(saved.system == context['system']) & (saved.K == context['K']) &
                 (saved.model == context['model'])]
    if len(rows) != 1:
        raise RuntimeError(f'Missing or ambiguous frozen recovery setting: {context}')
    row = rows.iloc[0]
    params = parse_params(row.params)
    return params, spec['build'](params, fold, None), row.source


def audit_episodes(audit, args):
    saved = table('exp04_episode_headline')
    labels = list(args.systems)
    if 'OU' in labels:
        labels.append('OU_sigma_varied')
    for label in labels:
        eps = episodes(label, args, audit.out)
        nt, nv = (3, 2) if args.smoke else (48, 12)
        tr, te = eps[:nt], eps[nt+nv:]
        system = 'OU' if label == 'OU_sigma_varied' else label
        delta = SYSTEMS[system].delta
        orders = [k for k in args.orders if label != 'OU_sigma_varied' or k <= 4]
        audit.observed(label, np.concatenate([e.M for e in eps]), orders)
        for K in orders:
            fold = episode_fold(tr, te, K, 'rooted',
                tuple(round(h/delta) for h in PHYS_HORIZONS), delta, name='final')
            cache = GateCache(seed=42, n_restarts=3)
            specs = {s['name']:s for s in episode_specs(system, K, delta, tr)}
            for row in saved[(saved.system == label) & (saved.K == K)].itertuples():
                if not audit.wanted(row.model):
                    continue
                params = parse_params(row.params)
                model = specs[row.model]['build'](params, fold, cache)
                audit.record('original_episodes', label, K, 'rooted', fold,
                             row.model, model, params)
            audit.save()


def audit_coordinates(audit, args, system, K):
    saved = table('exp03_representation_macro')
    for rep in args.representations:
        fold = single_fold(system, K, rep)
        cache = GateCache(seed=42, n_restarts=3)
        specs = {s['name']:s for s in coordinate_specs(system, K, SYSTEMS[system].delta, rep)}
        selected = saved[(saved.system == system) & (saved.K == K) & (saved.rep == rep)]
        for row in selected.itertuples():
            if audit.wanted(row.model):
                params = parse_params(row.params)
                model = specs[row.model]['build'](params, fold, cache)
                audit.record('original_single_exp03', system, K, rep,
                             fold, row.model, model, params)


def audit_factorial(audit, system, K):
    saved = table('exp05_factorial_macro')
    fold = single_fold(system, K)
    cache = GateCache(seed=42, n_restarts=3)
    factories = {
        'Persistence': lambda p: Persistence(),
        'Affine': lambda p: RidgeOperator(p['alpha']).fit(fold.train_X),
        'Poly2': lambda p: PolyRidge(p['alpha']).fit(fold.train_X),
        'StaticMoE': lambda p: StaticMoE(3, p['alpha'], seed=7).fit(fold.train_X),
        'VAR5': lambda p: RidgeVAR(5, p['alpha']).fit(fold.train_X),
        'Poly2Lag': lambda p: PolyLag(p['alpha']).fit(fold.train_X),
        'HMMSwitch': lambda p: HMMSwitchModel(3, p['alpha']).fit(fold.train_X,
            hmm=cache.hmm((system, K, 'final'), fold.train_X, 3))}
    for row in saved[(saved.system == system) & (saved.K == K)].itertuples():
        if audit.wanted(row.model):
            params = parse_params(row.params)
            audit.record('original_single_exp05', system, K, 'rooted', fold,
                         row.model, factories[row.model](params), params)


def audit_hierarchy(audit, system, K):
    data = load_synthetic(system)
    fold = single_fold(system, K)
    n_train = int(.6*len(data['M']))
    specs = hierarchy_specs(system, K, data['M'], n_train-1, data['delta'])
    coordinates = table('exp03_representation_macro')
    fingerprints = table('exp01_per_target')
    for spec in specs:
        name = spec['name']
        if not audit.wanted(name):
            continue
        source = 'fixed configuration'
        if name == 'Affine|rooted':
            saved = coordinates[(coordinates.system == system) & (coordinates.K == K)
                                & (coordinates.rep == 'rooted') & (coordinates.model == 'Affine')]
            params = parse_params(saved.params.item())
            model = spec['build'](params, fold, None)
            source = 'shared archived coordinate fit'
        elif name.startswith('Closure|learned'):
            expected = fingerprints[(fingerprints.system == system) &
                (fingerprints.K == K) & (fingerprints.model == name)]
            params, model, source = recovered_fit(audit, spec, fold, expected, 'mae_raw',
                ['horizon', 'order'], dict(system=system, K=K, model=name))
        else:
            params = spec['grid'][0]
            model = spec['build'](params, fold, None)
        audit.record('original_single_exp01', system, K, 'rooted', fold,
                     name, model, params, source)
    # Closed-system raw-coordinate controls have their selected penalties saved.
    if SYSTEMS[system].c3 == 0:
        saved = table('exp01_oracle_vs_affine_raw')
        for rep, group in saved[(saved.system == system) & (saved.K == K)].groupby('variant'):
            raw_fold = single_fold(system, K, 'raw', standardize=True if rep == 'raw_std_inc' else None)
            for row in group.itertuples():
                if not audit.wanted(row.model):
                    continue
                params = parse_params(row.selected)
                model = (Persistence() if row.model == 'Persistence' else
                         OracleModel(raw_fold, SYSTEMS[system], data['delta']) if row.model == 'Oracle' else
                         RidgeOperator(params['alpha'], increment=True).fit(raw_fold.train_X))
                audit.record('original_single_exp01_raw', system, K, rep,
                             raw_fold, row.model, model, params)


def audit_recursive(audit, system, K):
    if K not in (2, 8) or not audit.wanted('AffineRecursive'):
        return
    fold = single_fold(system, K, horizons=(.1, .5, 2.))
    saved = table('exp06_direct_vs_recursive')
    saved = saved[(saved.system == system) & (saved.K == K)].copy()
    saved['horizon'] = np.rint(saved.h_phys/SYSTEMS[system].delta).astype(int)
    saved = saved.rename(columns={'skill_recursive':'mae_raw_skill'})
    spec = dict(grid=[dict(alpha=x) for x in ALPHA_GRID],
                build=lambda p,f,g:RidgeOperator(p['alpha']).fit(f.train_X))
    params, model, source = recovered_fit(audit, spec, fold, saved, 'mae_raw_skill', ['horizon'],
                           dict(system=system, K=K, model='AffineRecursive'))
    audit.record('original_single_exp06_recursive', system, K, 'rooted', fold,
                 'AffineRecursive', model, params, source)


def audit_controls(audit, system, K):
    fold = single_fold(system, K)
    if audit.wanted('Affine'):
        audit.record('original_single_exp08', system, K, 'rooted', fold,
            'Affine', RidgeOperator(.01).fit(fold.train_X), {'alpha':.01}, 'fixed configuration')
    if audit.wanted('HMM'):
        hmm = GaussianHMM(3, seed=42, n_restarts=3).fit(fold.train_X)
        audit.record('original_single_exp08', system, K, 'rooted', fold, 'HMM',
            HMMSwitchModel(3, 1.).fit(fold.train_X, hmm=hmm),
            {'alpha':1., 'regimes':3, 'seed':42, 'restarts':3}, 'fixed configuration')
    if system in ('Cubic', 'DW') and K in (2, 4):
        names = [x for x in ('exact','naive') if audit.wanted('HMM|'+x)]
        if names:
            hmm = GaussianHMM(3, seed=42, n_restarts=5).fit(fold.train_X)
            for mode in names:
                audit.record('original_single_exp07', system, K, 'rooted', fold,
                    'HMM|'+mode, HMMSwitchModel(3, 1., rollout=mode).fit(fold.train_X, hmm=hmm),
                    {'alpha':1., 'regimes':3, 'seed':42, 'restarts':5, 'rollout':mode},
                    'fixed configuration')
    if system == 'OU' and K == 2:
        for rep in ('rooted', 'raw'):
            f = single_fold(system, K, rep)
            for name in ('Affine', 'MLP'):
                if audit.wanted(name):
                    model = (RidgeOperator(.001).fit(f.train_X) if name == 'Affine'
                             else MLPModel(seed=1).fit(f.train_X))
                    audit.record('original_single_mlp_control', system, K, rep, f,
                                 name, model, source='fixed configuration')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    p.add_argument('--systems', nargs='+', choices=list(SYSTEMS))
    p.add_argument('--orders', nargs='+', type=int, choices=(2,4,6,8))
    p.add_argument('--representations', nargs='+', choices=('rooted','raw','central','standardized'))
    p.add_argument('--models', nargs='+', help='Exact model names from results/realizability_audit.csv')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--cache', type=Path, help='Reuse a generated episode cache directory')
    p.add_argument('--out', type=Path, default=ROOT/'runs'/'audit')
    p.add_argument('--save-forecasts', action='store_true')
    p.add_argument('--strict', action='store_true', help='Fail on any changed archived audit count')
    p.add_argument('--recover-settings', action='store_true',
                   help='Repeat strict parameter fingerprint matching instead of using frozen settings')
    p.add_argument('--smoke', action='store_true', help='Smaller episodes and single-series subset; not paper results')
    args = p.parse_args()
    if args.workers < 1:
        p.error('--workers must be positive')
    args.systems = list(dict.fromkeys(args.systems or (['OU','Cubic'] if args.smoke else list(SYSTEMS))))
    args.orders = list(dict.fromkeys(args.orders or ([2] if args.smoke else [2,4,6,8])))
    args.representations = args.representations or (['rooted'] if args.smoke else ['rooted','raw','central','standardized'])
    out = args.out / ('smoke' if args.smoke else 'full')
    out.mkdir(parents=True, exist_ok=True)
    audit = Audit(args, out)
    with threadpool_limits(limits=1):
        if 'episodes' in args.cases:
            audit_episodes(audit, args)
        single_cases = set(args.cases) - {'episodes'}
        for system in args.systems if single_cases else []:
            audit.observed(system, load_synthetic(system)['M'], args.orders)
            for K in args.orders:
                if 'coordinates' in single_cases:
                    audit_coordinates(audit, args, system, K)
                if 'factorial' in single_cases:
                    audit_factorial(audit, system, K)
                if 'hierarchy' in single_cases:
                    audit_hierarchy(audit, system, K)
                if 'recursive' in single_cases:
                    audit_recursive(audit, system, K)
                if 'controls' in single_cases:
                    audit_controls(audit, system, K)
                audit.save()
        audit.save(final=True)
    if not audit.rows:
        raise ValueError('No models matched the requested filters')
    print('Smoke audit completed; not scientific results.' if args.smoke else 'Audit regeneration completed.')
    print(out)


if __name__ == '__main__':
    main()
