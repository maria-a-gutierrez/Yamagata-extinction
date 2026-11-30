"""Parameter recovery: synthetic NH FluNet reports drawn from the best fit, scored like the real data.

The likelihood (Section 4 of the notebook, compute_nll_from_result) treats the weekly NH reports as
Poisson: in a week in which a fraction tau of the reports were typed, Victoria rho tau muV, Yamagata
rho tau muY and lineage not determined rho (1 - tau) (muV + muY), where muV, muY are the model's weekly NH
infections and rho is one reporting rate before 1 July 2020 and one after, both profiled out. Here the best
fit's muV, muY and fitted reporting rates generate synthetic reports from exactly that model, with the
typed fractions of the real data; all 595 filtered samples are scored against them, and the best fit must
come out best again, with its reporting rates, in each of 20 synthetic datasets.

So that the scoring needs no model runs, filtered_nh_expected.npz holds every filtered sample's weekly NH
infections in the weeks of the data (one model run per sample, with the Fig. 3 settings). Remake it after
changing the model or filtered.csv, from the package folder:
    python tests/test_synthetic_data.py --workers 7      (about 20 minutes)
The tests check that it is current, that the scoring here is the notebook's likelihood, and that it gives
the paper's ranking.
"""
import argparse
import datetime
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pytest

from shared import BEST_FIT, BEST_FIT_SAMPLE, FIG3, NAMES, PACKAGE, model_kwargs, quiet, simulator

EXPECTED = PACKAGE / 'filtered_nh_expected.npz'
N_DATASETS = 20  # synthetic datasets, seeds 0 to 19
TOP4 = [128424, 438475, 989547, 282992]  # the four best fits of the paper (Table S1), best first
BYAM, BVIC, BNOTDETERMINED = 'B (Yamagata)', 'B (Victoria)', 'B (lineage not determined)'
TESTING_CUTOFF = pd.to_datetime('2020-07-01')
T_REF_DAYS = 15.75 * 365.25  # model time of 1 October 2015, the start of the data
T_REF_DT = datetime.datetime(2015, 10, 1, tzinfo=datetime.timezone.utc)
EPS = 1e-10

# A synthetic week can have no reports (the real data has none such): the likelihood's typed fraction
# np.where(total > 0, typed / total, 0.5) then still computes 0/0 before discarding it
pytestmark = pytest.mark.filterwarnings('ignore:invalid value encountered in divide:RuntimeWarning')


# The NH likelihood, as in the notebook (test_scoring_is_the_notebooks_likelihood checks that it is)

def load_nh_observations():
    """The weekly NH reports, 1 October 2015 to 30 September 2025, without the weeks with no B reports."""
    df = pd.read_csv(PACKAGE / 'FluNet_NH.csv')
    df['ISO_WEEKSTARTDATE'] = pd.to_datetime(df['Week start date (ISO 8601 calendar)'])
    df = df[(df['ISO_WEEKSTARTDATE'] >= '2015-10-01') & (df['ISO_WEEKSTARTDATE'] < '2025-09-30')].copy()
    cols = [BYAM, BVIC, BNOTDETERMINED]
    df[cols] = df[cols].fillna(0)
    weekly = df.groupby('ISO_WEEKSTARTDATE')[cols].sum().reset_index()
    return weekly[weekly[cols].sum(axis=1) > 0].copy()


def nh_expected(result, obs):
    """The model's weekly NH infections (muV, muY) in the weeks of obs (EPS in weeks the model does not
    reach), matched by ISO week."""
    def iso_week(t_days):
        iso = (T_REF_DT + datetime.timedelta(days=t_days - T_REF_DAYS)).isocalendar()
        return f'{iso[0]}-W{iso[1]:02d}'
    model_weeks = {week: k for k, week in reversed(list(enumerate(map(iso_week, result['weekly_times']))))}
    k = [model_weeks.get(week) for week in obs['ISO_WEEKSTARTDATE'].dt.strftime('%G-W%V')]
    muV = np.array([EPS if j is None else result['weekly_infections_V'][0][j] for j in k])
    muY = np.array([EPS if j is None else result['weekly_infections_Y'][0][j] for j in k])
    return muV, muY


def nh_nll(muV, muY, obs):
    """NH negative log-likelihood and profiled reporting rates (before, from 1 July 2020) of the reports in
    obs, given the weekly infections muV, muY in its weeks."""
    muV, muY = np.maximum(muV, EPS), np.maximum(muY, EPS)
    muT = np.maximum(muV + muY, EPS)
    obsV, obsY, obsN = obs[BVIC].to_numpy(), obs[BYAM].to_numpy(), obs[BNOTDETERMINED].to_numpy()
    typed = obsV + obsY
    total = typed + obsN
    tau = np.clip(np.where(total > 0, typed / total, 0.5), EPS, 1 - EPS)
    dates = obs['ISO_WEEKSTARTDATE'].to_numpy()
    nll, rhos = 0.0, []
    for period in (dates < TESTING_CUTOFF, dates >= TESTING_CUTOFF):
        sum_mu = float(np.sum(muT[period]))
        sum_obs = float(np.sum(obsV[period]) + np.sum(obsY[period]) + np.sum(obsN[period]))
        rhos.append(sum_obs / sum_mu if sum_obs > 0 else EPS)
        ll = (np.sum(obsV[period] * (np.log(tau[period]) + np.log(muV[period])))
              + np.sum(obsY[period] * (np.log(tau[period]) + np.log(muY[period])))
              + np.sum(obsN[period] * (np.log(1 - tau[period]) + np.log(muT[period]))))
        nll += sum_obs * np.log(sum_mu) - ll
    return nll, rhos[0], rhos[1]


def score(expected, reports):
    """NLL and profiled reporting rates of every sample (the rows of expected) for the weekly reports."""
    return np.array([nh_nll(v, y, reports) for v, y in zip(expected['muV'], expected['muY'])])


def synthetic_reports(muV, muY, rho_pre, rho_post, obs, rng):
    """Weekly NH reports drawn from the likelihood's model, in the weeks of obs and with its typed fractions."""
    typed = (obs[BVIC] + obs[BYAM]).to_numpy()
    tau = typed / (typed + obs[BNOTDETERMINED].to_numpy())  # every week of the data has reports
    rho = np.where(obs['ISO_WEEKSTARTDATE'] < TESTING_CUTOFF, rho_pre, rho_post)
    muV, muY = np.maximum(muV, 0), np.maximum(muY, 0)
    reports = obs.copy()
    reports[BVIC] = rng.poisson(rho * tau * muV)
    reports[BYAM] = rng.poisson(rho * tau * muY)
    reports[BNOTDETERMINED] = rng.poisson(rho * (1 - tau) * (muV + muY))
    return reports


def notebook_likelihood():
    """compute_nll_from_result and the observations, from the notebook's own code (Section 4)."""
    nb = json.loads((PACKAGE / 'reproduce_results.ipynb').read_text(encoding='utf-8'))
    code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
    cell = next(c for c in code if 'def compute_nll_from_result' in c)
    namespace = dict(pd=pd, np=np, datetime=datetime, T_REF_DAYS=T_REF_DAYS, T_REF_DT=T_REF_DT,
                     simulator=simulator, model_kwargs=None)
    cwd = os.getcwd()
    os.chdir(PACKAGE)  # it reads the FluNet files from the working directory
    try:
        exec(cell, namespace)
    finally:
        os.chdir(cwd)
    return namespace['compute_nll_from_result'], namespace['obs_dfs_list']


# The weekly infections of every filtered sample (filtered_nh_expected.npz)

def expected_one(item):
    sample, theta = item
    result = simulator.model(plot=False, stochastic=False, **FIG3, **model_kwargs(theta))
    return sample, *nh_expected(result, load_nh_observations())


def build_expected(workers):
    """filtered_nh_expected.npz: muV and muY (rows: the samples of filtered.csv, in `sample`; columns: the
    weeks of the data, in `week`)."""
    filtered = pd.read_csv(PACKAGE / 'filtered.csv', index_col=0)
    items = [(sample, row[list(NAMES)].to_dict()) for sample, row in filtered.iterrows()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out = list(pool.map(expected_one, items, chunksize=4))
    weeks = np.array(load_nh_observations()['ISO_WEEKSTARTDATE'].dt.strftime('%Y-%m-%d'), dtype='U10')
    np.savez_compressed(EXPECTED, sample=np.array([o[0] for o in out]), week=weeks,
                        muV=np.array([o[1] for o in out]), muY=np.array([o[2] for o in out]))


@pytest.fixture(scope='module')
def expected():
    if not EXPECTED.exists():
        pytest.skip(f'{EXPECTED.name} is missing: python tests/test_synthetic_data.py')
    with np.load(EXPECTED) as f:
        return {key: f[key] for key in f.files}


@pytest.fixture(scope='module')
def obs():
    return load_nh_observations()


@pytest.fixture(scope='module')
def best_fit_run():
    """The best fit, deterministic, with the Fig. 3 settings (as the notebook ranks the samples)."""
    return quiet(simulator.model, plot=False, stochastic=False, **FIG3, **model_kwargs(BEST_FIT))


@pytest.fixture(scope='module')
def real_scores(expected, obs):
    return score(expected, obs)


def test_scoring_is_the_notebooks_likelihood(best_fit_run, obs):
    """The scoring here gives the best fit the NH NLL and reporting rates of the notebook's likelihood."""
    compute_nll_from_result, obs_dfs_list = notebook_likelihood()
    pd.testing.assert_frame_equal(obs.reset_index(drop=True), obs_dfs_list[0].reset_index(drop=True))
    _, rho, _, diagnostics = compute_nll_from_result(best_fit_run, obs_dfs_list)
    nll, rho_pre, rho_post = nh_nll(*nh_expected(best_fit_run, obs), obs)
    assert nll == pytest.approx(diagnostics['nll_by_region'][0], rel=1e-12)
    assert (rho_pre, rho_post) == pytest.approx(rho[0], rel=1e-12)


def test_expected_infections_are_current(expected, obs, best_fit_run):
    """filtered_nh_expected.npz has every filtered sample, the weeks of the data, and the best fit's weekly
    infections as the model gives them now."""
    filtered = pd.read_csv(PACKAGE / 'filtered.csv', index_col=0)
    assert list(expected['sample']) == list(filtered.index)
    assert list(expected['week']) == list(obs['ISO_WEEKSTARTDATE'].dt.strftime('%Y-%m-%d'))
    i = list(expected['sample']).index(BEST_FIT_SAMPLE)
    muV, muY = nh_expected(best_fit_run, obs)
    np.testing.assert_allclose(expected['muV'][i], muV, rtol=1e-9)
    np.testing.assert_allclose(expected['muY'][i], muY, rtol=1e-9)


def test_real_data_give_the_papers_ranking(expected, real_scores):
    """With the real data, the four best fits are those of the paper, in its order."""
    order = np.argsort(real_scores[:, 0])
    assert [int(s) for s in expected['sample'][order[:4]]] == TOP4
    assert real_scores[order[0]] == pytest.approx([8929178.783133976, 0.000312609496103, 0.0004586083811608],
                                                  rel=1e-9)


@pytest.mark.parametrize('seed', range(N_DATASETS))
def test_best_fit_is_recovered_from_synthetic_data(expected, obs, real_scores, seed):
    """Reports drawn from the best fit: it has the lowest NLL of the 595 filtered samples, and its profiled
    reporting rates are the ones the reports were drawn with."""
    i = list(expected['sample']).index(BEST_FIT_SAMPLE)
    _, rho_pre, rho_post = real_scores[i]
    reports = synthetic_reports(expected['muV'][i], expected['muY'][i], rho_pre, rho_post, obs,
                                np.random.default_rng(seed))
    nll, rho_pre_hat, rho_post_hat = score(expected, reports).T
    assert expected['sample'][np.argmin(nll)] == BEST_FIT_SAMPLE, (
        f"sample {expected['sample'][np.argmin(nll)]} fits better than the best fit")
    assert (rho_pre_hat[i], rho_post_hat[i]) == pytest.approx((rho_pre, rho_post), rel=0.01)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Remake filtered_nh_expected.npz (one model run per filtered sample).')
    ap.add_argument('--workers', type=int, default=os.cpu_count() - 1)
    build_expected(ap.parse_args().workers)
    print('saved', EXPECTED)
