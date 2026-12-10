"""Stochastic predictions across all 595 filtered samples (Results: Victoria dies out in 70% of the runs; a
single Yamagata reintroduction causes an outbreak in 10%, 19%, 15% and 8% of them).

The paper makes two stochastic predictions: the share of tau-leaping runs, started when Yamagata dies out, in
which Victoria dies out before it re-emerges, and the probability that one Yamagata infection introduced into
the NH on 1 October 2026, 1 January, 1 April or 1 July 2027 causes an outbreak of at least 100 infections.
Section 5 of the notebook makes them for each of the four best fits, from 10^5 runs each. This module makes them
across all 595 filtered samples: 10^5 runs in all, each with one of the samples drawn at random (uniformly, with
replacement), so that the spread of the parameters is carried into the predictions.

Drawing every run's sample first (seed 2026) and then giving each sample as many runs as it was drawn is the
same as drawing a sample for each run. It lets simulator.model() run a sample's runs together: one
deterministic run (Fig. 3's settings), then the Victoria ensemble and the four reintroduction ensembles, each
with that sample's number of runs. A sample's runs are seeded with its index in the search (its row in
search_1M.csv), so that different samples get different random numbers. A drawn sample takes about 20 s
whatever its number of runs, as the deterministic run dominates: with 10^5 runs every sample is drawn, so the
ensemble takes about 3 core-hours.

The files go to ensemble_n<nsims>_seed<seed>/ in this folder: one CSV per chunk of the drawn samples (a chunk
whose file is there already is not run again, so the same command reruns only the missing chunks); samples.csv,
one row per drawn sample (its runs, the runs in which Victoria died out, Yamagata's R_e and the runs with an
outbreak on each date); and summary.csv, the probabilities with their Monte Carlo standard errors. The paper's
samples.csv and summary.csv are bundled in ensemble_n100000_seed2026/.

Usage, from this folder:
    python stochastic_ensemble.py run --workers 8      # every chunk, on 8 processes
    python stochastic_ensemble.py combine              # samples.csv and summary.csv
    python stochastic_ensemble.py run --chunk 7        # one chunk of 30 (one task of a cluster's job array)
or, in the notebook (Section 5): stochastic_ensemble.ensure(workers=N_CORES).
"""
import argparse
import contextlib
import datetime
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')  # the simulator imports pyplot: no figure windows

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import simulator  # noqa: E402

HERE = Path(__file__).resolve().parent
FILTERED = HERE / 'filtered.csv'  # the 595 filtered samples; index: the sample's row in the search
NSIMS, SEED, NCHUNKS = 100_000, 2026, 30  # the paper's ensemble: its runs, its draw's seed, its chunks
YEAR = 365.25
T_REF_DAYS = 15.75 * YEAR  # model time (days from 1 January 2000) of 1 October 2015, the start of the data
T_REF_DT = datetime.datetime(2015, 10, 1)
FIG3 = dict(tspan=27.75 * YEAR, Tpan=20.25 / 27.75)  # the settings of Fig. 3: to July 2027, lockdown on 1 April 2020
DATES = {'Oct 1st 2026': '2026-10-01', 'Jan 1st 2027': '2027-01-01',  # model()'s reintroduction dates
         'Apr 1st 2027': '2027-04-01', 'Jul 1st 2027': '2027-07-01'}
VICTORIA = 'Victoria extinct before its re-emergence'


def outbreak(iso):
    return f'Yamagata outbreak of at least 100 infections after one infection on {iso}'


def model_kwargs(row):
    """model()'s arguments for one parameter sample (a row of filtered.csv), as in the notebook."""
    return dict(R0V=row['R0V'], R0Y=row['R0Y'],
                omegaV=1 / (YEAR * row['TV_years']), omegaY=1 / (YEAR * row['TY_years']),
                sigmaVY=row['sigmaVY'], sigmaYV=row['sigmaYV'], m=row['m'],
                season_phase=row['season_phase'], c_pandemic=row['c_pandemic'],
                Lockdown_duration=row['Lockdown_duration'])


def draw(nsims=NSIMS, seed=SEED):
    """The runs of each filtered sample: nsims draws, uniform with replacement. A Series (index: sample) of the
    samples drawn at least once, in the order of their index."""
    samples = pd.read_csv(FILTERED, index_col=0).index.sort_values()
    picks = np.random.default_rng(seed).integers(len(samples), size=nsims)
    runs = pd.Series(np.bincount(picks, minlength=len(samples)), index=samples, name='runs')
    return runs[runs > 0]


def folder(out, nsims, seed):
    return Path(out) / f'ensemble_n{nsims}_seed{seed}'


def chunk_path(where, chunk, nchunks):
    return where / f'chunk_{chunk:03d}_of_{nchunks:03d}.csv'


def run_sample(item):
    """One sample's runs, for item = (sample, runs, its model() arguments): the runs in which Victoria dies out
    and, for each reintroduction date, Yamagata's R_e and the runs with an outbreak of at least 100 infections."""
    sample, runs, kwargs = item
    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        res = simulator.model(stochastic=True, nsims=runs, stochastic2=True, nsims2=runs, seed=int(sample),
                              plot=False, **FIG3, **kwargs)
    pct = res['stoch_extinction_pct_V']
    if np.isnan(pct) or len(res['reintroductions']) != len(DATES):
        raise RuntimeError(f'sample {sample}: the stochastic runs did not all run ({pct}, {res["reintroductions"]})')
    t_ext = res['t_yamagata_extinction']
    row = {'sample': sample, 'runs': runs, 'seed': int(sample),
           'victoria_extinct': int(round(pct * runs / 100)),
           'yamagata_extinction_date': (T_REF_DT + datetime.timedelta(days=t_ext - T_REF_DAYS)).date(),
           'min_prevalence_V_deterministic': res['min_prevalence_V']}
    for x in res['reintroductions']:
        iso = DATES[x['date']]
        assert x['nsims'] == runs, x
        row[f'R_e_{iso}'] = x['R_e']
        row[f'outbreaks_{iso}'] = runs - x['fadeouts']
    row['seconds'] = round(time.time() - start, 1)
    return row


def run(nsims=NSIMS, seed=SEED, out=HERE, nchunks=NCHUNKS, chunk=None, workers=1):
    """Simulates the drawn samples chunk by chunk (chunk k: every nchunks-th drawn sample, from the k-th), or only
    the given chunk, and writes one CSV per chunk. A chunk whose CSV is there already is not run again."""
    runs = draw(nsims, seed)
    rows = pd.read_csv(FILTERED, index_col=0)
    where = folder(out, nsims, seed)
    where.mkdir(parents=True, exist_ok=True)
    chunks = [chunk] if chunk else range(1, nchunks + 1)
    print(f'{nsims} runs over {len(runs)} of the {len(rows)} filtered samples (draw seed {seed}); '
          f'{nchunks} chunk(s); writing to {where}', flush=True)
    for k in chunks:
        path = chunk_path(where, k, nchunks)
        part = runs.iloc[k - 1::nchunks]
        if path.exists():
            print(f'chunk {k}: kept already, not run again', flush=True)
            continue
        if part.empty:
            print(f'chunk {k}: no samples', flush=True)
            continue
        items = [(s, int(n), model_kwargs(rows.loc[s])) for s, n in part.items()]
        print(f'chunk {k}: {len(items)} samples, {part.sum()} runs', flush=True)
        results = []
        with (ProcessPoolExecutor(max_workers=workers) if workers > 1 else contextlib.nullcontext()) as pool:
            for row in (pool.map(run_sample, items) if pool else map(run_sample, items)):
                results.append(row)
                print(f"  sample {row['sample']}: {row['runs']} runs, Victoria extinct in {row['victoria_extinct']}, "
                      f"{row['seconds']} s", flush=True)
        tmp = path.with_suffix('.tmp')
        pd.DataFrame(results).to_csv(tmp, index=False)
        os.replace(tmp, path)  # whole files only: a run stopped midway leaves no chunk file
        print(f'chunk {k}: wrote {path.name}', flush=True)


def summarise(samples):
    """The probabilities over all the runs, with their Monte Carlo standard errors (each run's sample is an
    independent uniform draw, so the runs are independent)."""
    n = int(samples['runs'].sum())
    counts = {VICTORIA: samples['victoria_extinct'].sum(),
              **{outbreak(iso): samples[f'outbreaks_{iso}'].sum() for iso in DATES.values()}}
    return pd.DataFrame([{'quantity': quantity, 'samples': len(samples), 'runs': n, 'count': int(count),
                          'probability': count / n, 'monte_carlo_se': np.sqrt(count / n * (1 - count / n) / n)}
                         for quantity, count in counts.items()])


def combine(nsims=NSIMS, seed=SEED, out=HERE):
    """Adds up the chunks: writes samples.csv (one row per drawn sample) and summary.csv, and returns the
    summary."""
    runs = draw(nsims, seed)
    where = folder(out, nsims, seed)
    files = sorted(where.glob('chunk_*_of_*.csv'))
    if not files:
        raise FileNotFoundError(f'no chunk files in {where}: run the ensemble first')
    samples = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if samples['sample'].duplicated().any():
        raise ValueError(f'some samples are in two chunk files (chunks of different --nchunks?): {where}')
    missing = runs.index.difference(samples['sample'])
    if len(missing):
        raise ValueError(f'{len(missing)} of the {len(runs)} drawn samples have no results yet ({len(files)} chunk '
                         f'files in {where}): run the missing chunks first')
    samples = samples.set_index('sample').loc[runs.index].rename_axis('sample').reset_index()
    assert (samples['runs'].to_numpy() == runs.to_numpy()).all(), 'runs per sample differ from the draw'
    samples.to_csv(where / 'samples.csv', index=False)
    summary = summarise(samples)
    summary.to_csv(where / 'summary.csv', index=False)
    print(f'{runs.sum()} runs over {len(runs)} samples, {samples["seconds"].sum() / 3600:.1f} core-hours; '
          f'wrote samples.csv and summary.csv in {where}')
    return summary


def ensure(nsims=NSIMS, seed=SEED, out=HERE, workers=1):
    """The ensemble's summary.csv, made first if it is not there (the missing chunks run, then combined)."""
    where = folder(out, nsims, seed)
    if not (where / 'summary.csv').exists():
        run(nsims, seed, out, workers=workers)
        combine(nsims, seed, out)
    return pd.read_csv(where / 'summary.csv')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['run', 'combine'])
    ap.add_argument('--nsims', type=int, default=NSIMS, help='runs in all (default 10^5)')
    ap.add_argument('--seed', type=int, default=SEED, help="the draw's seed (default 2026)")
    ap.add_argument('--out', default=str(HERE), help='where the ensemble_n<nsims>_seed<seed> folder goes '
                                                     '(default: this folder)')
    ap.add_argument('--nchunks', type=int, default=NCHUNKS, help='chunks of the drawn samples (default 30)')
    ap.add_argument('--chunk', type=int, help='run only this chunk (1 to --nchunks); default: every chunk')
    ap.add_argument('--workers', type=int, default=1, help='processes (default 1)')
    args = ap.parse_args()
    if args.chunk is not None and not 1 <= args.chunk <= args.nchunks:
        ap.error('--chunk must be between 1 and --nchunks')
    try:
        if args.step == 'run':
            run(args.nsims, args.seed, args.out, args.nchunks, args.chunk, args.workers)
        else:
            summary = combine(args.nsims, args.seed, args.out)
            print(summary.to_string(index=False))
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))


if __name__ == '__main__':
    main()
