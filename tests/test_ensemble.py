"""Tests of the ensemble across all 595 filtered samples (stochastic_ensemble.py): its bundled results come from
its draw and add up to its summary, and a sample run again gives its bundled results exactly."""
import pandas as pd
import pytest

from shared import PACKAGE, load

ensemble = load('stochastic_ensemble')
WHERE = ensemble.folder(PACKAGE, ensemble.NSIMS, ensemble.SEED)  # ensemble_n100000_seed2026/


@pytest.fixture(scope='module')
def samples():
    return pd.read_csv(WHERE / 'samples.csv')


def test_the_draw_gives_the_bundled_runs(samples):
    """10^5 runs over all 595 filtered samples, as many for each sample as the draw gives it."""
    runs = ensemble.draw()
    assert runs.sum() == ensemble.NSIMS == 100_000
    assert len(runs) == len(pd.read_csv(ensemble.FILTERED)) == 595
    assert samples['sample'].tolist() == runs.index.tolist()
    assert samples['runs'].tolist() == runs.tolist()


def test_the_summary_adds_up_the_samples(samples):
    summary = pd.read_csv(WHERE / 'summary.csv')
    pd.testing.assert_frame_equal(ensemble.summarise(samples), summary)
    assert summary['quantity'].tolist() == [ensemble.VICTORIA] + [ensemble.outbreak(iso)
                                                                   for iso in ensemble.DATES.values()]


def test_a_sample_run_again_gives_its_bundled_results(samples):
    """The sample with the fewest runs (about 20 s). Its exact counts depend on numpy's random streams (numpy as
    in requirements.txt)."""
    row = samples.loc[samples['runs'].idxmin()]
    theta = pd.read_csv(ensemble.FILTERED, index_col=0).loc[row['sample']]
    again = ensemble.run_sample((row['sample'], int(row['runs']), ensemble.model_kwargs(theta)))
    assert set(again) == set(samples.columns)
    for key, value in again.items():
        if key == 'seconds':
            continue
        if key.startswith('R_e_') or key == 'min_prevalence_V_deterministic':
            assert value == pytest.approx(row[key], rel=1e-9), key
        else:
            assert str(value) == str(row[key]), key
