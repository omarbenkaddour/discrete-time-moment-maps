# Discrete-Time Moment Maps

Code accompanying [*Discrete-Time Forecasting of Moment Dynamics: State Sufficiency, Functional Form, and Realizability*](paper.pdf).

Learned transition maps forecast finite moment vectors directly from observations. The experiments examine how retained moment order, observation history, and nonlinear approximation affect predictive accuracy and realizability.

- **Systems:** Ornstein–Uhlenbeck, forced Ornstein–Uhlenbeck, cubic, and double-well diffusions.
- **Models:** affine ridge, quadratic ridge, VAR(5), and NVAR(5), with switching models, exact moment propagation, and learned closures as comparisons.
- **Experiments:** fixed-target forecasts, coordinate choice, recursive prediction across initial distributions, and varying diffusion coefficients. Evaluation reports raw-moment errors, persistence-relative skill, and realizability violations.

## Run

Python 3.12.

```bash
python -m pip install numpy scipy scikit-learn pandas matplotlib threadpoolctl
python run.py check
python run.py common --smoke
python run.py audit --smoke
```

The smoke runs exercise the workflow on smaller experiments. Run the full comparisons with `python run.py episodes` and `python run.py common --include-switching`. Use `python run.py audit` for realizability diagnostics and `python run.py figures` for figures. `python run.py --help` lists the remaining experiments.

Original single-trajectory inputs, saved results, and recovered experiment settings are included. New outputs are written to `runs/`; saved tables remain in `results/`.
