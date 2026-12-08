"""Load the four saved single-series inputs."""
import numpy as np
from .util import DATA_V2
from .sdes import SYSTEMS

MAX_ORDER = 10

def load_synthetic(name):
    M = np.loadtxt(DATA_V2 / f"{name}_raw_moments.csv", delimiter=",")
    delta = SYSTEMS[name].delta
    return dict(M=M, delta=delta, times=np.arange(len(M)) * delta)
