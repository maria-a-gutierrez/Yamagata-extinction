"""What the tests share: the package's two simulators, the settings and the best fit's parameters."""
import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')  # no figure windows
PACKAGE = Path(__file__).resolve().parents[1]


def load(name):
    """A simulator from this package (whatever else is on sys.path)."""
    spec = importlib.util.spec_from_file_location(name, PACKAGE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # simulator_leaky imports simulator to draw its figures
    spec.loader.exec_module(module)
    return module


simulator = load('simulator')
simulator_leaky = load('simulator_leaky')

YEAR = 365.25
# The settings of Fig. 3: to July 2027, lockdown on 1 April 2020 (simulator_leaky's defaults end on 1 October 2026)
FIG3 = dict(tspan=27.75 * YEAR, Tpan=20.25 / 27.75)
NAMES = ('R0V', 'R0Y', 'TV_years', 'TY_years', 'sigmaVY', 'sigmaYV', 'm', 'season_phase', 'c_pandemic',
         'Lockdown_duration')

# The best fit: rank 1 by NH likelihood, sample 128424 of the search (filtered.csv)
BEST_FIT_SAMPLE = 128424
BEST_FIT = dict(zip(NAMES, (2.3189437683189342, 1.707655585879957, 7.223733982639554, 6.624348460662543,
                            0.3108651528504346, 0.0601745125596484, 0.0037653275557292, 3.336869159635911,
                            0.336863303976744, 390.42647145573847)))


def model_kwargs(theta, **changes):
    """model()'s arguments for a parameter set (as in the notebook), with some of them changed."""
    theta = {**theta, **changes}
    return dict(R0V=theta['R0V'], R0Y=theta['R0Y'], omegaV=1 / (YEAR * theta['TV_years']),
                omegaY=1 / (YEAR * theta['TY_years']), sigmaVY=theta['sigmaVY'], sigmaYV=theta['sigmaYV'],
                m=theta['m'], season_phase=theta['season_phase'], c_pandemic=theta['c_pandemic'],
                Lockdown_duration=theta['Lockdown_duration'])


def quiet(fn, **kwargs):
    """fn(**kwargs) without its printed output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(**kwargs)
