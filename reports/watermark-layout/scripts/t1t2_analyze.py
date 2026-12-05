"""Replay the locked exploratory T1/T2 analysis using saved Step 5 and 7 artifacts only.

Pass --run NAME REGISTRATION_REPO ARTIFACT_DIR for each run with scores. ARTIFACT_DIR
is the run's out/NAME folder; pass --missing NAME for a run with no score shards.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from roadleak import paths, stats
from roadleak.attribution.model_free import coverage
from roadleak.provenance.gitio import show
from roadleak.scoring.collect import actual_labels
from roadleak.steps.step4_models import _shortcut
from roadleak.steps.step5_pairs import (
    method_pairs,
    order_certain_pairs,
    reference_order,
)
from roadleak.steps.step6_run import registered_run
from roadleak.types import erased_region, sha_array, sha_bytes

# The T1/T2 code of the priority runs (reports/priority-t1t2 on run/priority-t1t2), applied to any run: the same
# definitions and bootstrap, so the layout runs and the alpha 0.3 12x12 run (ext-alpha03) are computed alike.
METHODS = ('grad_cam', 'guided_backprop', 'integrated_gradients', 'saliency')
CONTROL = (*METHODS, 'random')
CEILING = ('grad_cam', 'integrated_gradients', 'saliency')
PAPER = (10, 20, 30, 40, 50, 70, 90)
CF = 'counterfactual'
BOOT = {'n_boot': 5000, 'seed': 0}
NOTES = [
    'The Step 7 scale key is numeric, resolved by actual_labels(...).by_scale[1.0].',
    'All registered measurement seeds are used; the Step 5 selection seed is not a measurement seed.',
    'T1 compares correct counts over equal-size k/noise grids to preserve exact accuracy ties.',
    'Matching model/photo axes and RNG settings give the same crossed bootstrap draws for all T1 scores.',
    'T2 baseline compares pair membership, not bitwise equality of confidence interval endpoints.',
]


def committed(run, directory, rel):
    raw = (directory / rel).read_bytes()
    if raw != show(run.repo, 'HEAD', run.rel(rel)):
        raise ValueError(f'{run.name}: {rel} does not match the committed artifact')
    return json.loads(raw)


def read_maps(directory, model):
    with np.load(directory / 'maps' / f'{model}.npz', allow_pickle=False) as archive:
        meta = json.loads(archive['metadata'].item())
        inputs = meta['inputs']
        if inputs['model_id'] != model:
            raise ValueError(f'{model}: wrong map archive')
        maps = {name: archive[name] for name in CONTROL}
    for name, attr in maps.items():
        if sha_array(attr) != meta['sha256'][name] or len(attr) != len(inputs['photo_ids']):
            raise ValueError(f'{model}/{name}: map hash or photo count differs from archive metadata')
    return maps, meta


def load_shard(directory, rel, manifest, tags, meta, ks):
    path = directory / rel
    key = '/'.join(Path(rel).parts[2:])
    if sha_bytes(path.read_bytes()) != manifest['shards'][key]:
        raise ValueError(f'{rel}: score shard hash differs from manifest')
    parquet = pq.ParquetFile(path)
    inputs = json.loads(parquet.metadata.metadata[b'inputs'])
    ranking = tags['ranking']
    photos = meta['inputs']['photo_ids']
    if (inputs['ranking']['maps_sha256'] != meta['sha256'][ranking]
            or inputs['image_pairs_sha256'] != meta['inputs']['image_pairs_sha256']):
        raise ValueError(f'{rel}: wrong maps or image pairs')
    rows = parquet.read(columns=sorted(stats.SCORE_COLUMNS)).to_pandas()
    index = pd.MultiIndex.from_frame(rows[['k', 'pair_id']])
    expected = pd.MultiIndex.from_product([ks, photos], names=['k', 'pair_id'])
    if (not index.is_unique or len(index) != len(expected) or len(expected.difference(index))
            or any(not rows[col].eq(value).fillna(False).all() for col, value in tags.items())
            or not rows['correct'].isin([True, False]).all()):
        raise ValueError(f'{rel}: missing, duplicate, or invalid score rows')
    return rows


def load_inputs(run, directory, models, v1, descriptor, grids, actual, manifests):
    wanted = set().union(*grids.values())
    ks = tuple(v1['ks'])
    seeds = tuple(v1['noise_seeds_measure'])
    if not wanted.issubset(ks) or not seeds or len(seeds) != len(set(seeds)):
        raise ValueError(f'{run.name}: missing registered k or invalid measurement seeds')
    scores, coverages = [], []
    for model in models:
        maps, meta = read_maps(directory, model)
        photos = meta['inputs']['photo_ids']
        columns = {'model_id': model, 'pair_id': photos}
        if len(photos) != len(set(photos)):
            raise ValueError(f'{model}: duplicate photo IDs in maps')
        for ranking, attr in maps.items():
            for kind, label in ((CF, CF), ('actual', actual)):
                for seed in seeds:
                    rel = paths.shard(kind, model, seed, ranking, label)
                    tags = {'model_id': model, 'model_role': 'main', 'noise_seed': seed,
                            'ranking': ranking, 'imputation': label}
                    shard = load_shard(directory, rel, manifests[kind], tags, meta, ks)
                    scores.append(shard.loc[shard['k'].isin(wanted)])
            for k in sorted(wanted):
                values = [coverage(erased_region(a, k, v1['tie_seed'], pid), descriptor)
                          for a, pid in zip(attr, photos, strict=True)]
                coverages.append(pd.DataFrame(dict(columns, k=k, ranking=ranking, coverage=values)))
        print(f'{run.name}: loaded {model}', flush=True)
    return pd.concat(scores, ignore_index=True), pd.concat(coverages, ignore_index=True)


def draws(values, index):
    return stats.bootstrap(np.asarray(values), clusters=index.get_level_values('model_id').to_numpy(),
                           pair_ids=index.get_level_values('pair_id').to_numpy(), **BOOT)


def bootstrap_table(table):
    return {name: draws(table[name], table.index) for name in table.columns}


def score_counts(scores, ks):
    return (scores.loc[scores['k'].isin(ks)]
            .groupby(['model_id', 'pair_id', 'imputation', 'ranking'])['correct'].sum()
            .unstack(['imputation', 'ranking']))


def agreement(values, certain):
    comparisons = [np.sign(values[b] - values[a]) for a, b in certain]
    return (1 + np.mean(comparisons, axis=0)) / 2


def t1(coverage_rows, counts, actual, methods, ks):
    by_photo = (coverage_rows.loc[coverage_rows['k'].isin(ks) & coverage_rows['ranking'].isin(methods)]
                .groupby(['model_id', 'pair_id', 'ranking'])['coverage'].mean().unstack('ranking'))
    if not by_photo.index.equals(counts.index) or by_photo.isna().any().any():
        raise ValueError('Coverage and ROAD scores do not cover the same model/photo grid')
    means = by_photo.mean().to_dict()
    order = reference_order(means, exclude='')
    pair_rows, certain = [], []
    for a, b in method_pairs(methods):
        diff = by_photo[a] - by_photo[b]
        lo, hi = stats.interval(draws(diff, by_photo.index), 0.10)
        pair = (a, b) if means[a] > means[b] else (b, a)
        fixed = lo > 0 or hi < 0
        if fixed:
            if means[a] == means[b]:
                raise ValueError(f'Coverage-certain pair with no point direction: {a}|{b}')
            certain.append(pair)
        pair_rows.append({'a': a, 'b': b, 'estimate': means[a] - means[b], 'ci90': [lo, hi],
                          'certain': fixed, 'higher_coverage': pair[0] if fixed else None})
    result = {'reference_order': order, 'mean_coverage': means, 'pairs': pair_rows, 'n_certain': len(certain),
              'counterfactual_agreement': None, 'actual_agreement': None, 'damage': None, 'damage_ci95': None,
              'verdict': '판정 불가(쌍 없음)'}
    if not certain:
        return result
    points, samples = {}, {}
    for label in (CF, actual):
        table = counts[label][list(methods)]
        points[label] = float(agreement(table.sum(), certain))
        samples[label] = agreement(bootstrap_table(table), certain)
    lo, hi = stats.interval(samples[CF] - samples[actual], 0.05)
    verdict = '지지' if lo > 0 else '반대' if hi < 0 else '판정 불가'
    return dict(result, counterfactual_agreement=points[CF], actual_agreement=points[actual],
                damage=points[CF] - points[actual], damage_ci95=[lo, hi], verdict=verdict)


def t2(scores, actual, ks):
    scores = scores.loc[scores['ranking'].isin(METHODS)]
    cf = stats.road_score_by_photo(scores, summary_ks=ks)
    table = order_certain_pairs(cf, METHODS, **BOOT)
    certain = [(r['a'], r['b']) for r in table.pairs if r['certain']]
    directions = stats.counterfactual_direction(scores, pairs=certain, summary_ks=ks)
    by_pair = stats.order_margin_by_pair(scores, pairs=certain, summary_ks=ks, signs=directions, actual_label=actual)
    estimates, samples = {}, {}
    for name, frame in by_pair.items():
        photo = frame.groupby(['model_id', 'pair_id'])['margin'].mean()
        estimates[name] = float(photo.mean())
        samples[name] = draws(photo, photo.index)
    p = {name: stats.sign_p_value(d) for name, d in samples.items()}
    holm = stats.holm(p, n_tests=6, alpha=0.05)
    reversed_names = stats.reversed_pairs(samples, n_tests=6, alpha=0.05)
    margins = {name: {'estimate': estimates[name], 'ci95': stats.interval(d, 0.05), 'p': p[name], 'holm': name in holm}
               for name, d in samples.items()}
    real = stats.road_score_by_photo(scores, summary_ks=ks, imputation=actual)
    wide = real.pivot(index=['model_id', 'pair_id'], columns='ranking', values='score')
    ceiling = {}
    for a, b in method_pairs(CEILING):
        diff = wide[a] - wide[b]
        lo, hi = stats.interval(draws(diff, wide.index), 0.10)
        ceiling[f'{a}|{b}'] = {'estimate': float(diff.mean()), 'ci90': [lo, hi],
                              'inside_bound': lo >= -0.03 and hi <= 0.03}
    return {'pairs': list(table.pairs), 'directions': directions, 'margins': margins, 'reversed_pairs': reversed_names,
            'ceiling': ceiling, 'indistinguishable': all(row['inside_bound'] for row in ceiling.values())}


def baseline_check(baseline, pairs, summary, verdict):
    flags = {f"{r['a']}|{r['b']}": r['certain'] for r in baseline['pairs']}
    certain = sorted(baseline['directions'])
    reversed_names = baseline['reversed_pairs']
    checks = {
        'pairs.json certain flags': (flags, {f"{r['a']}|{r['b']}": r['certain'] for r in pairs['pairs']}),
        'summary.json certain pairs': (certain, sorted(summary['certain_pairs'])),
        'summary.json reversed pairs': (reversed_names, sorted(summary['verdict_input']['reversed_pairs'])),
        'verdict.json certain pairs': (certain, sorted(verdict['verdict_inputs']['certain_pairs'])),
        'verdict.json reversed pairs': (reversed_names, sorted(verdict['verdict_inputs']['reversed_pairs'])),
    }
    return {name: {'computed': got, 'committed': want} for name, (got, want) in checks.items() if got != want}


def analyze(name, repo, directory):
    run = registered_run(repo, name)
    v1 = run.prereg_at(paths.PREREG_V1_TAG)
    v2 = run.prereg_at(paths.PREREG_V2_TAG)
    if (v1['bootstrap_draws'], v1['bootstrap_seed']) != (BOOT['n_boot'], BOOT['seed']):
        raise ValueError(f'{name}: bootstrap registration differs from locked T1/T2 settings')
    if set(v1['methods']) != set(CONTROL):
        raise ValueError(f'{name}: registered methods do not match the locked set')
    actual_manifest = committed(run, directory, paths.ACTUAL_MANIFEST)
    if json.loads(run.read(paths.ACTUAL_MANIFEST)) != actual_manifest:
        raise ValueError(f'{name}: registration checkout actual manifest differs from artifact manifest')
    actual = actual_labels(run).by_scale[1.0]
    manifests = {CF: committed(run, directory, paths.COUNTERFACTUAL_MANIFEST), 'actual': actual_manifest}
    models = [r['id'] for r in committed(run, directory, paths.LOCK)['gate_passed_models'] if r['role'] == 'main']
    grids = {'A': tuple(v2['summary_range_ks']), 'B': PAPER}
    descriptor = _shortcut(v1, int(v2['watermark_size']), float(v2['alpha']))
    scores, coverages = load_inputs(run, directory, models, v1, descriptor, grids, actual, manifests)
    baselines = [committed(run, directory, rel) for rel in (paths.PAIRS, 'analysis/summary.json', 'analysis/verdict.json')]
    baseline = t2(scores, actual, grids['A'])
    mismatches = baseline_check(baseline, *baselines)
    result = {'status': 'computed', 'actual_label': actual, 'n_models': len(models),
              'n_photos': scores['pair_id'].nunique(), 'noise_seeds': v1['noise_seeds_measure'], 'grids': grids,
              't1': {}, 't2_baseline': baseline, 't2_baseline_mismatches': mismatches,
              't2': None if mismatches else t2(scores, actual, PAPER)}
    for grid, ks in grids.items():
        counts = score_counts(scores, ks)
        result['t1'][grid] = {key: t1(coverages, counts, actual, methods, ks)
                              for key, methods in (('main', METHODS), ('with_random', CONTROL))}
    return result


def write_tables(results, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    with (output / 't1.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['run', 'grid', 'family', 'certain_pairs', 'counterfactual_agreement', 'actual_agreement',
                         'damage', 'ci95_lower', 'ci95_upper', 'verdict'])
        for name, run in results['runs'].items():
            if run['status'] != 'computed':
                writer.writerow([name, *([''] * 8), run['status']])
                continue
            for grid, families in run['t1'].items():
                for family, row in families.items():
                    writer.writerow([name, grid, family, row['n_certain'], row['counterfactual_agreement'],
                                     row['actual_agreement'], row['damage'], *(row['damage_ci95'] or ['', '']),
                                     row['verdict']])
    with (output / 't2.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['run', 'status', 'certain_pairs', 'reversed_pairs', 'indistinguishable'])
        for name, run in results['runs'].items():
            if run['status'] != 'computed':
                writer.writerow([name, run['status'], '', '', ''])
            elif run['t2'] is None:
                writer.writerow([name, 'baseline mismatch: see results.json', '', '', ''])
            else:
                t2_result = run['t2']
                writer.writerow([name, 'computed', len(t2_result['directions']), ';'.join(t2_result['reversed_pairs']),
                                 t2_result['indistinguishable']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', nargs=3, default=[], metavar=('NAME', 'REGISTRATION_REPO', 'ARTIFACT_DIR'))
    parser.add_argument('--missing', action='append', default=[], metavar='NAME')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    names = [item[0] for item in args.run] + args.missing
    if len(names) != len(set(names)):
        parser.error('Supply each run exactly once')
    inputs = {name: (Path(repo), Path(directory)) for name, repo, directory in args.run}
    results = {'analysis': 'exploratory', 'criteria_tag': 'analyses/priority-t1t2/criteria', 'bootstrap': BOOT,
               'implementation_notes': NOTES, 'runs': {}}
    for name in names:
        try:
            results['runs'][name] = analyze(name, *inputs[name]) if name in inputs else {'status': '입력 없음'}
        except (OSError, RuntimeError, ValueError, KeyError) as exc:
            parser.exit(1, f'{name}: analysis stopped: {exc}\n')
    write_tables(results, args.output)


if __name__ == '__main__':
    main()
