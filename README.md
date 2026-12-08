# Discrete-Time Moment Maps

Code accompanying [*Discrete-Time Forecasting of Moment Dynamics: State Sufficiency, Functional Form, and Realizability*](paper.pdf).

O. Ben Kaddour, S. Zaharia, A. Yang, A. Wu, and V.M. Preciado 

We investigate the direct learning of reduced moment dynamics without knowledge of the governing equations. Using four scalar diffusions with known moment hierarchies, we distinguish limitations arising from state insufficiency from those arising from functional approximation. Direct transition maps achieve competitive accuracy against generator-informed learned closures, but do not generally preserve moment realizability.

- **Systems:** Ornstein–Uhlenbeck, forced Ornstein–Uhlenbeck, cubic, and double-well diffusions.
- **Models:** affine ridge, quadratic ridge, VAR(5), and NVAR(5), with switching models, exact moment propagation, and learned closures as comparisons.
- **Experiments:** fixed-target forecasts, coordinate choice, recursive prediction across initial distributions, and varying diffusion coefficients. Evaluation reports raw-moment errors, persistence-relative skill, and realizability violations.

## Reproducibility

The experiments were implemented in Python 3.12.

```bash
python -m pip install numpy scipy scikit-learn pandas matplotlib threadpoolctl
python run.py check
python run.py common --smoke
python run.py audit --smoke
```

The preliminary runs verify the experimental workflow at reduced scale. 
The full experimental comparisons can be reproduced using 
`python run.py episodes` and `python run.py common --include-switching`. 
Realizability diagnostics and manuscript figures are generated using 
`python run.py audit` and `python run.py figures`, respectively. 
