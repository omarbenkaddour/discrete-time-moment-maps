"""Rebuild presentation figures and tables from archived CSVs only.

The input CSVs are saved experimental results; this script does not refit models.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
INK = "#222222"
BLUE = "#304C61"
WINE = "#873F3E"
SLATE = "#777B7A"
OLIVE = "#81764A"
COLORS = {
    "VAR": BLUE, "Poly2": WINE, "KMeansSwitch": OLIVE,
    "HMMSwitch": SLATE, "Affine": INK, "Oracle": WINE,
    "ClosureLearned_d2": WINE, "PhaseOracleRidge": SLATE,
}
SYSTEMS = ("OU", "ForcedOU", "Cubic", "DW")
SYSTEM_LABELS = {"OU": "Ornstein-Uhlenbeck", "ForcedOU": "Forced OU",
                 "Cubic": "Cubic drift", "DW": "Double well"}
LABELS = {"Persistence": "Persistence", "Mean": "Constant mean", "Affine": "Affine",
          "VAR5": "VAR(5)", "Poly2": "Polynomial ridge", "KMeansSwitch": "K-means switching",
          "HMMSwitch": "HMM switching", "Oracle": "Known hierarchy",
          "ClosureLearned_d2": "Learned closure", "PhaseOracleRidge": "Additive clock features"}


def theme():
    # STIX ships with Matplotlib; serif labels and matching mathematical glyphs.
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": INK, "axes.linewidth": .65,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": .65, "ytick.major.width": .65,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.titleweight": "normal", "axes.axisbelow": True,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def load(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required archived result table is missing: {path}")
    return pd.read_csv(path)


def one(df, **values):
    selected = df
    for key, value in values.items():
        selected = selected[selected[key] == value]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one archived row for {values}; found {len(selected)}")
    return selected.iloc[0]


def save(fig, stem, output_dir, assets_dir, generated):
    pdf = output_dir / f"{stem}.pdf"
    png = assets_dir / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight", metadata={"Title": stem.replace("_", " "),
                  "Subject": "Reduced-order moment dynamics", "CreationDate": None,
                  "ModDate": None})
    fig.savefig(png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.extend([pdf, png])
    print(f"Wrote {pdf.relative_to(ROOT) if pdf.is_relative_to(ROOT) else pdf}")


def coordinates(df, fig_dir, assets_dir, generated):
    reps = ("raw", "central", "rooted")
    titles = ("Raw moments", "Central moments", "Signed-root moments")
    methods = (("VAR", "skill_var", "VAR"), ("Poly2", "skill_poly2", "Polynomial ridge"),
               ("KMeansSwitch", "skill_kmeans", "K-means switching"),
               ("HMMSwitch", "skill_hmm", "HMM switching"))
    fig, axes = plt.subplots(1,3, figsize=(7.35,2.5), sharey=True)
    for j, (ax, rep, title) in enumerate(zip(axes, reps, titles)):
        row = one(df, system="OU", K=2, rep=rep)
        values = [100*(row[column]-row["skill_affine"]) for _,column,_ in methods]
        color = BLUE if j==2 else SLATE
        ax.axvline(0, color="#A0A0A0", lw=.7, ls=(0,(3,3)), zorder=0)
        for y,value in enumerate(values):
            ax.hlines(y, min(0,value), max(0,value), color=color, lw=1.1)
            ax.plot(value,y, marker="o", ms=4.8, color=color, zorder=3)
            # Put numbers immediately to the right of each positive point,
            # and to the left of negative points. Keep the shared scale fixed.
            ax.annotate(f"{value:+.1f}", (value,y), xytext=(4 if value>=0 else -4,0),
                        textcoords="offset points", ha="left" if value>=0 else "right",
                        va="center", fontsize=9)
        ax.set_title(title, pad=9)
        ax.set_xlim(-7.8,21); ax.set_xticks([-5,0,5,10,15,20])
        ax.set_yticks(range(len(methods)), [label for _,_,label in methods])
        ax.set_ylim(len(methods)-.5,-.5)
        ax.tick_params(axis="y", length=0, labelleft=(j==0))
        ax.spines["left"].set_visible(False)
    fig.supxlabel("Difference from affine skill (percentage points)", y=.025, fontsize=11)
    fig.subplots_adjust(left=.235,right=.985,bottom=.25,top=.86,wspace=.17)
    save(fig,"coordinate_effects",fig_dir,assets_dir,generated)


def fixed_target(df, fig_dir, assets_dir, generated):
    colors = {"OU":INK, "ForcedOU":SLATE, "Cubic":WINE, "DW":BLUE}
    markers = {"OU":"o", "ForcedOU":"s", "Cubic":"^", "DW":"D"}
    styles = {"OU":"-", "ForcedOU":(0,(2,2)), "Cubic":"-", "DW":(0,(5,2))}
    fig, ax = plt.subplots(figsize=(6.5,3.45))
    for system in SYSTEMS:
        g=df[(df.system==system)&(df.target=="m2")&(df.rep=="raw")&np.isclose(df.h_phys,.1)].sort_values("K")
        if list(g.K) != [2,4,6,8]: raise ValueError(f"Incomplete fixed-target archive: {system}")
        ax.plot(g.K,100*g.skill, color=colors[system], marker=markers[system],
                markerfacecolor="white" if system in ("OU","ForcedOU") else colors[system],
                markeredgewidth=1, ms=5, lw=1.25, ls=styles[system], label=SYSTEM_LABELS[system], zorder=3)
    ax.axhline(0,color="#999999",lw=.75,ls=(0,(3,3)))
    ax.axvline(4,color="#BBBBBB",lw=.65,ls=(0,(1,3)))
    ax.text(4.08,-37.7,"$m_4$ enters the input",fontsize=10,color="#555555")
    ax.set_xticks([2,4,6,8]); ax.set_xlim(1.8,8.2); ax.set_ylim(-43,11)
    ax.set_yticks([-40,-30,-20,-10,0,10])
    ax.set_ylabel(r"Skill for $m_2$ (%)")
    ax.set_xlabel(r"Largest retained input order $K$")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.18),ncol=4,frameon=False,
              handlelength=2.25,columnspacing=1.15,handletextpad=.5)
    fig.subplots_adjust(bottom=.16,left=.12,right=.985,top=.84)
    save(fig,"fixed_target",fig_dir,assets_dir,generated)



def realizability_plots(audit, fig_dir, assets_dir, generated):
    methods = ['Affine', 'VAR5', 'Poly2', 'NVAR5']
    styles = [('0.5', 'o', '--'), (BLUE, 's', '-'), (INK, '^', ':'),
              (OLIVE, 'v', '--'), (WINE, 'D', '-'), ('#a07f52', 'x', '-.')]
    for case, xcol, filename, xlabel in [
        ('nvar_common', 'horizon_phys', 'realizability_horizons', 'Physical horizon'),
        ('original_episodes', 'K', 'realizability_orders', 'Retained order $K$')]:
        fig, axes = plt.subplots(2, 2, figsize=(7, 4.8), layout='constrained')
        source = audit[audit.case == case]
        displayed = methods if case == 'nvar_common' else [
            'Affine', 'VAR5', 'Poly2', 'KMeansSwitch', 'HMMSwitch', 'Reference']
        for ax, system in zip(axes.flat, SYSTEMS):
            for model, (color, marker, linestyle) in zip(displayed, styles):
                actual = (('Oracle' if system in ('OU', 'ForcedOU') else
                           'ClosureLearned_d2') if model == 'Reference' else model)
                group = source[(source.system == system) & (source.model == actual)]
                group = group.groupby(xcol)[['violations', 'finite']].sum().sort_index()
                ax.plot(group.index, 100*group.violations/group.finite,
                    label=LABELS.get(model, model), color=color, marker=marker,
                    ls=linestyle, lw=1, markersize=4)
            ax.set_title(SYSTEM_LABELS[system], loc='left')
            ax.set_ylim(bottom=0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel('Invalid vectors (%)')
            ax.grid(axis='y', alpha=.2)
            if xcol == 'K':
                ax.set_xticks([2, 4, 6, 8]); ax.set_ylim(0, 100)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside upper center',
                   ncol=4 if case == 'nvar_common' else 3, frameon=False)
        save(fig, filename, fig_dir, assets_dir, generated)


def paired_plot(df, fig_dir, assets_dir, generated):
    df = df.set_index('system')
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.3), layout='constrained')
    for ax, systems in zip(axes, [('OU', 'Cubic', 'DW'), ('ForcedOU',)]):
        ax.axvline(0, color='0.6', ls='--', lw=.7)
        for i, system in enumerate(systems):
            row = df.loc[system]
            ax.errorbar(row.difference_pp, i,
                xerr=[[row.difference_pp-row.lo_pp], [row.hi_pp-row.difference_pp]],
                fmt='o', color=WINE, capsize=3)
        ax.set_yticks(range(len(systems)), [SYSTEM_LABELS[s] for s in systems])
        ax.set_xlabel('NVAR(5) − VAR(5) (percentage points)')
        ax.set_ylim(-.6, len(systems)-.4)
    save(fig, 'nvar_paired', fig_dir, assets_dir, generated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=ROOT/'runs'/'figures')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    theme(); generated = []
    LABELS.update(NVAR5='NVAR(5)', Poly2='Poly-2', Reference='Hierarchy reference')
    coordinates(load(args.results/'exp03_representation_gains.csv'), args.out, args.out, generated)
    fixed_target(load(args.results/'exp06_fixed_target_skill.csv'), args.out, args.out, generated)
    paired_plot(load(args.results/'nvar_paired.csv'), args.out, args.out, generated)
    realizability_plots(load(args.results/'realizability_audit.csv'), args.out, args.out, generated)


if __name__ == '__main__':
    main()
