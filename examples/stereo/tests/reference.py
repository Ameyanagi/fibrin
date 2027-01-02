import numpy as np


def gain(x, by):
    with np.errstate(invalid="ignore"):
        x *= by


def gain_into(x, by, *, out=None):
    with np.errstate(invalid="ignore"):
        return np.multiply(x, by, out=out)
