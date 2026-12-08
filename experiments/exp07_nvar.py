"""Common-origin K=4 comparison of affine, quadratic and lagged predictors."""
import argparse
import ast
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from momentops.models import (Persistence, RidgeOperator, RidgeVAR, PolyRidge, NVAR, CommonHistory,
    KMeansSwitch, HMMSwitchModel, OracleModel, ClosureModel, PhaseRidge, episode_fold, rollout, pairs)
from momentops.sdes import SYSTEMS, Episode, generate_episodes
from momentops.metrics import selection_score, score_runs
from momentops.realizability import realizability, count_realizability, audited_rollout
from momentops.hierarchy import LearnedClosure
from momentops.util import BASE_SEED
from common import ALPHA_GRID, GateCache
from exp04_episodes import PHYS_HORIZONS, SEED_BASE

K, P = 4, 5
SYSTEM_LIST = ('OU', 'ForcedOU', 'Cubic', 'DW')


def run(model, fold):
    return [rollout(CommonHistory(model), fold, e) for e in range(len(fold.eval_X))]

def generate_one(job):
    system, index, n_paths = job
    # Original exp04 uses seed_offset + 7919*index for each episode.
    # No nested ensemble summaries are needed; RNG draws are unchanged.
    T = 24.0 if system == 'DW' else 12.0
    return generate_episodes(system, 1, T, n_paths,
        SEED_BASE[system] + 7919*index, subensembles=None, vary_phase=True)[0]

def get_episodes(system, n_paths, n, workers, cache):
    file = cache / f'{system}_{BASE_SEED}_{n}ep_{n_paths}paths.npz'
    if not file.exists():
        jobs = [(system, e, n_paths) for e in range(n)]
        if workers == 1:
            eps = [generate_one(j) for j in jobs]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                eps = list(pool.map(generate_one, jobs))
        np.savez_compressed(file, M=np.stack([e.M for e in eps]),
            times=eps[0].times, phase=[e.phase for e in eps], sigma=[e.sigma for e in eps])
    with np.load(file) as z:
        times = z['times']
        return [Episode(system, m, times, float(ph), None, sigma=float(s))
                for m, ph, s in zip(z['M'], z['phase'], z['sigma'])]

def ci(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    half = student_t.ppf(.975, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return float(mu), float(mu-half), float(mu+half)

def evaluate(system, eps, split, grid, dest, switching=False):
    nt, nv, ns = split
    delta = SYSTEMS[system].delta
    hs = tuple(int(round(t/delta)) for t in PHYS_HORIZONS)
    tr, va, te = eps[:nt], eps[nt:nt+nv], eps[nt+nv:]
    vf = episode_fold(tr, va, K, 'rooted', hs, delta, name='val')
    tf = episode_fold(tr, te, K, 'rooted', hs, delta, name='test')
    factories = {'Affine': RidgeOperator, 'Poly2': PolyRidge,
                 'VAR5': lambda a: RidgeVAR(P, a), 'NVAR5': lambda a: NVAR(P, a)}
    base_v = run(Persistence(), vf)
    best, grid_rows = {}, []
    for name, make in factories.items():
        candidates = []
        for a in grid:
            score = selection_score(vf, run(make(a).fit(vf.train_X), vf), base_v)
            grid_rows.append(dict(system=system, model=name, alpha=a, cv_score=score))
            candidates.append((score, a))
        score, a = min(candidates)
        if not np.isfinite(score): raise RuntimeError(f'No finite validation score: {system}/{name}')
        best[name] = a
        print(f'  {name}: alpha={a:g}, validation ratio={score:.5g}', flush=True)
    models = {'Persistence': Persistence()}
    models.update({name: make(best[name]).fit(tf.train_X) for name,make in factories.items()})
    # Structural references keep the settings selected in the retained-order study.
    arc = pd.read_csv(ROOT/'results'/'exp04_episode_headline.csv')
    arc = arc[(arc.system == system) & (arc.K == K) & (arc.arm == 'A')]
    spec = SYSTEMS[system]
    def archived_alpha(name):
        return float(ast.literal_eval(arc.loc[arc.model == name, 'params'].iloc[0])['alpha'])
    if spec.c3 == 0.0:
        models['Oracle'] = OracleModel(tf, spec, delta)
    else:
        a = archived_alpha('ClosureLearned_d2')
        full = np.concatenate([e.M[:, :K+2] for e in tr])
        closure = LearnedClosure(alpha=a, degree=2).fit(full, K)
        models['ClosureLearned_d2'] = ClosureModel(tf, spec, delta, closure)
        best['ClosureLearned_d2'] = a
    if spec.famp:
        a = archived_alpha('PhaseOracleRidge')
        models['PhaseOracleRidge'] = PhaseRidge(a, spec.omega).fit(
            tf.train_X, tf.train_times, train_phases=tf.train_phases)
        best['PhaseOracleRidge'] = a
    if switching:
        for name in ('KMeansSwitch','HMMSwitch'):
            a = float(ast.literal_eval(arc.loc[arc.model==name,'params'].iloc[0])['alpha'])
            best[name] = a
            if name == 'KMeansSwitch': models[name] = KMeansSwitch(3,a).fit(tf.train_X)
            else:
                hmm = GateCache(seed=42,n_restarts=3).hmm((system,K,'final'),tf.train_X,3)
                models[name] = HMMSwitchModel(3,a).fit(tf.train_X,hmm=hmm)
    runs, diagnostics = {}, {}
    for name, model in models.items():
        runs[name], diagnostics[name] = [], []
        for e in range(len(tf.eval_X)):
            origins, predictions, flags = audited_rollout(CommonHistory(model), tf, e)
            runs[name].append((origins, predictions, flags['saturation_fraction']))
            diagnostics[name].append(flags)
    for e in range(ns):
        assert all(np.array_equal(v[e][0],runs['Persistence'][e][0]) for v in runs.values())
    pt, macro, _ = score_runs(tf,runs)
    macro.insert(0,'system',system)
    pt.insert(0,'system',system)
    audit, arrays = [], {}
    for name, seqs in runs.items():
        for e,(o,out,sat) in enumerate(seqs):
            for h in hs:
                r,targets = pairs(tf,e,o,h)
                raw = tf.decode(out[h][r])
                counts = count_realizability(raw)
                flags = diagnostics[name][e]
                path_flags = {key: flags[key][h, r] for key in (
                    'pre_safeguard_nonfinite', 'ever_nonfinite',
                    'ever_clipped', 'closure_ever_frozen')}
                audit.append(dict(system=system,model=name,seq=e,horizon_steps=h,
                    horizon_phys=h*delta,n=counts["n_total"],invalid=counts["n_invalid"],nonfinite=counts["n_nonfinite"],
                    rollout_sat_fraction=sat,
                    **{key: int(value.sum()) for key, value in path_flags.items()}))
                key=f'{name}_e{e}_h{h}'
                arrays[key+'_origins']=o[r]
                arrays[key+'_raw']=raw
                arrays[key+'_target_indices']=targets
                for flag_name, values in path_flags.items():
                    arrays[key+'_'+flag_name] = values
    audit = pd.DataFrame(audit)
    assert all(realizability(m)['realizable'].all() for m in tf.eval_M)
    assert audit[audit.model=='Persistence'].invalid.sum()==0
    ep = macro.groupby(['model','seq']).apply(lambda g:np.average(g.raw_macro_skill,weights=g.n),include_groups=False).rename('skill').reset_index()
    pivot = ep.pivot(index='seq',columns='model',values='skill')
    summary, by_h = [], []
    def invalid_fraction(frame):
        finite = frame.n.sum() - frame.nonfinite.sum()
        return frame.invalid.sum()/finite if finite else np.nan
    for name in models:
        a=audit[audit.model==name]
        mu,lo,hi=ci(pivot[name]); dv,dvl,dvh=ci(pivot[name]-pivot['VAR5']); dp,dpl,dph=ci(pivot[name]-pivot['Poly2'])
        summary.append(dict(system=system,K=K,model=name,alpha=best.get(name),
            skill_mean=mu,skill_lo=lo,skill_hi=hi,delta_vs_VAR5=dv,delta_vs_VAR5_lo=dvl,delta_vs_VAR5_hi=dvh,
            delta_vs_Poly2=dp,delta_vs_Poly2_lo=dpl,delta_vs_Poly2_hi=dph,
            invalid=int(a.invalid.sum()),n_scored=int(a.n.sum()),nonfinite=int(a.nonfinite.sum()),invalid_fraction=invalid_fraction(a),
            ever_clipped=int(a.ever_clipped.sum()),closure_ever_frozen=int(a.closure_ever_frozen.sum()),
            mean_rollout_sat_fraction=a.groupby('seq').rollout_sat_fraction.first().mean()))
        for h in hs:
            m=macro[(macro.model==name)&(macro.horizon==h)]; b=a[a.horizon_steps==h]
            mu,lo,hi=ci(m.raw_macro_skill)
            by_h.append(dict(system=system,model=name,horizon_steps=h,horizon_phys=h*delta,
                skill_mean=mu,skill_lo=lo,skill_hi=hi,invalid=int(b.invalid.sum()),n_scored=int(b.n.sum()),nonfinite=int(b.nonfinite.sum()),invalid_fraction=invalid_fraction(b)))
    dest.mkdir(parents=True,exist_ok=True)
    headline=pd.DataFrame(summary); by_h=pd.DataFrame(by_h)
    for fname,df in [('headline',headline),('by_horizon',by_h),('episode_scores',ep),('episode_horizon_scores',macro),('per_target_scores',pt),('validation_grid',pd.DataFrame(grid_rows)),('realizability',audit)]:
        df.to_csv(dest/f'{fname}.csv',index=False)
    np.savez_compressed(dest/'raw_forecasts.npz',**arrays)
    print(headline[['model','skill_mean','invalid_fraction']].to_string(index=False),flush=True)
    return headline, by_h

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--systems',nargs='+',choices=SYSTEM_LIST,default=list(SYSTEM_LIST))
    p.add_argument('--workers',type=int,default=1)
    p.add_argument('--out',type=Path,default=ROOT/'runs'/'nvar')
    p.add_argument('--include-switching',action='store_true')
    p.add_argument('--smoke',action='store_true',help='Software check only; not scientific results.')
    a=p.parse_args()
    if a.workers<1: p.error('--workers must be positive')
    split=(3,2,2) if a.smoke else (48,12,20)
    n_paths=256 if a.smoke else 20_000
    grid=(.01,1.) if a.smoke else ALPHA_GRID
    out=a.out/('smoke' if a.smoke else 'full'); cache=out/'cache'; cache.mkdir(parents=True,exist_ok=True)
    heads,horizons=[],[]
    with threadpool_limits(limits=1):
        for system in dict.fromkeys(a.systems):
            print(f'{system}: {sum(split)} episodes, {n_paths} particles',flush=True)
            eps=get_episodes(system,n_paths,sum(split),a.workers,cache)
            head,by_h=evaluate(system,eps,split,grid,out/system,a.include_switching)
            heads.append(head);horizons.append(by_h)
            pd.concat(heads).to_csv(out/'headline.csv',index=False)
            pd.concat(horizons).to_csv(out/'by_horizon.csv',index=False)
    print('Software check completed (NOT scientific results)' if a.smoke else 'Full benchmark completed',flush=True)
    print(out)

if __name__=='__main__': main()
