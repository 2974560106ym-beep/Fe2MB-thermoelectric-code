#!/usr/bin/env python3
"""Reproduce Supplementary Data 5 without changing its Data 4 scientific inputs.

Run in the project scientific Python environment (NumPy 2.3.5, SciPy 1.18.1).
Default inputs/outputs are ../data relative to this file. The current matrix is
reproduced without --baseline. That optional argument is reserved for replaying
a historical Data 5 whose original rank vectors and permutation values match
the supplied matrix; the script rejects a mismatched baseline. No manuscript,
figure or other data file is edited.

Historical lattice Monte Carlo stream, recovered from review_128_candidates.py:
default_rng(20260916), PCG64; consume 200000 permutation(9) calls, then generate
100000 permutations of the centered, unit-norm N=10 response-rank vector.
Those 200000 calls reproduce the two N=9 cohorts processed before the N=10
primary endpoint in the earlier analysis. The same permutations are shared by
all 128 features. The two-sided tail includes |null rho| >= |observed rho|-1e-12,
and p=(tail_count+1)/(100000+1). Primary electronic p enumerates all 10! label
permutations, including equality. SciPy's asymptotic electronic p/q are retained
as auxiliary columns; zTe_q_BH_128 uses the exact electronic p values.

Near-tie policy: apply the previously used LOO near-constant scale, 1e-12 *
max(1,max(abs(values))), uniformly to every full-sample and LOO rank vector.
Sorted values form a tie cluster only if its entire span is <= that tolerance;
clusters receive average ranks. No decimal rounding or source-value editing is
performed. A constant rank vector yields undefined rho/p, serialized as NA.
LOO extrema use finite coefficients only and record their valid count/omissions.
BH adjustment is response-specific, with the original 128-test family size.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import itertools
import math
from pathlib import Path
import platform

import numpy as np
from scipy.stats import rankdata, spearmanr

TIE_SCALE = 1e-12
SEED = 20260916
N_PERMUTATIONS = 100000
HISTORICAL_N9_PERMUTATION_CALLS = 200000
FAMILY_SIZE = 128
RESPONSE_COLUMNS = ['zTe_mean_300_1500K', 'kL_mean_300_1500K_W_mK']


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def near_tie_ranks(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('The rank input must be finite; no imputation is allowed.')
    order = np.argsort(values, kind='stable')
    tolerance = TIE_SCALE * max(1.0, float(np.max(np.abs(values))))
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] - values[order[start]] <= tolerance:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return ranks


def normalized_ranks(ranks):
    centered = ranks - np.mean(ranks, axis=0)
    norm = np.sqrt(np.sum(centered * centered, axis=0))
    with np.errstate(invalid='ignore', divide='ignore'):
        return centered / norm


def rank_spearman(xr, yr):
    if np.ptp(xr) == 0 or np.ptp(yr) == 0:
        return float('nan'), float('nan')
    result = spearmanr(xr, yr)
    return float(result.statistic), float(result.pvalue)


def bh_adjust(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    result = np.full(len(values), np.nan)
    order = np.flatnonzero(finite)[np.argsort(values[finite])]
    adjusted = values[order] * FAMILY_SIZE / np.arange(1, len(order) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result[order] = np.minimum(1.0, adjusted)
    return result


def permutation_tail_counts(permutations, xnorm, observed):
    hits = np.zeros(xnorm.shape[1], dtype=np.int64)
    valid = np.isfinite(observed)
    for chunk in np.array_split(permutations, 20):
        null = chunk @ xnorm[:, valid]
        hits[valid] += (np.abs(null) >= np.abs(observed[valid])[None, :] - TIE_SCALE).sum(axis=0)
    return hits


def numeric_cell(value):
    return repr(float(value)) if np.isfinite(value) else 'NA'


def exhaustive_electronic_p(ranks_x, ranks_y):
    """Inclusive two-sided tail over all label permutations; ties use average ranks."""
    n = len(ranks_y)
    xc = 2 * (ranks_x - (n + 1) / 2.0)
    yc = 2 * (ranks_y - (n + 1) / 2.0)
    assert np.array_equal(xc, np.round(xc)) and np.array_equal(yc, np.round(yc))
    valid = np.sum(xc * xc, axis=0) > 0
    xv = xc[:, valid]
    observed_dot = yc @ xv
    hits = np.zeros(int(valid.sum()), dtype=np.int64)
    iterator = itertools.permutations(range(n))
    total = 0
    while True:
        batch = list(itertools.islice(iterator, 25000))
        if not batch:
            break
        null_dot = yc[np.asarray(batch, dtype=np.int8)] @ xv
        assert np.array_equal(null_dot, np.round(null_dot))
        hits += np.count_nonzero(np.abs(null_dot) >= np.abs(observed_dot)[None, :], axis=0)
        total += len(batch)
    assert total == math.factorial(n)
    p = np.full(ranks_x.shape[1], np.nan)
    tail_counts = np.full(ranks_x.shape[1], -1, dtype=np.int64)
    p[valid] = hits / total
    tail_counts[valid] = hits
    return p, tail_counts, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parents[1] / 'data')
    parser.add_argument('--baseline', type=Path, help='Optional original Data 5 for legacy replay and string preservation.')
    parser.add_argument('--audit-json', type=Path, help='Optional audit manifest output.')
    parser.add_argument('--dry-run', action='store_true', help='Calculate and report without changing CSV files.')
    args = parser.parse_args()
    matrix_path = args.data_dir / 'Supplementary_Data_4.csv'
    catalogue_path = args.data_dir / 'descriptor_catalogue_128.csv'
    matrix_hash_before = sha(matrix_path)
    matrix, matrix_columns = read_csv(matrix_path)
    catalogue, _ = read_csv(catalogue_path)
    features = [row['feature'] for row in catalogue]
    materials = [row['material'] for row in matrix]
    assert len(matrix) == len(set(materials)) == 10
    assert len(features) == len(set(features)) == FAMILY_SIZE
    assert set(matrix_columns) == set(['material'] + features + RESPONSE_COLUMNS)
    X = np.array([[float(row[feature]) for feature in features] for row in matrix])
    responses = [np.array([float(row[column]) for row in matrix]) for column in RESPONSE_COLUMNS]
    original_ranks = np.stack([rankdata(X[:, j], method='average') for j in range(FAMILY_SIZE)], axis=1)
    revised_ranks = np.stack([near_tie_ranks(X[:, j]) for j in range(FAMILY_SIZE)], axis=1)
    response_ranks = [near_tie_ranks(y) for y in responses]
    assert all(np.array_equal(rankdata(y), yr) for y, yr in zip(responses, response_ranks)), 'Response rank changes require separate review.'
    changed = np.any(original_ranks != revised_ranks, axis=0)

    rng = np.random.default_rng(SEED)
    assert type(rng.bit_generator).__name__ == 'PCG64'
    for _ in range(HISTORICAL_N9_PERMUTATION_CALLS):
        rng.permutation(9)
    ynorm = normalized_ranks(response_ranks[1])
    permutations = np.array([rng.permutation(ynorm) for _ in range(N_PERMUTATIONS)])
    old_xnorm = normalized_ranks(original_ranks)
    legacy_rho = ynorm @ old_xnorm
    legacy_hits = permutation_tail_counts(permutations, old_xnorm, legacy_rho)
    legacy_p = (legacy_hits + 1) / (N_PERMUTATIONS + 1)
    xnorm = normalized_ranks(revised_ranks)
    lattice_rho_vector = ynorm @ xnorm
    lattice_hits = permutation_tail_counts(permutations, xnorm, lattice_rho_vector)
    lattice_p = (lattice_hits + 1) / (N_PERMUTATIONS + 1)
    lattice_p[~np.isfinite(lattice_rho_vector)] = np.nan

    baseline_rows = {}
    baseline_replay_max_abs = None
    if args.baseline:
        source_rows, _ = read_csv(args.baseline)
        baseline_rows = {row['feature']: row for row in source_rows}
        assert set(baseline_rows) == set(features)
        original_saved_p = np.array([float(baseline_rows[f]['kL_p_permutation']) for f in features])
        baseline_replay_max_abs = float(np.max(np.abs(legacy_p - original_saved_p)))
        assert baseline_replay_max_abs <= 1e-15, 'Historical RNG state does not replay the baseline p values.'
        assert np.array_equal(legacy_hits[~changed], lattice_hits[~changed]), 'Unchanged ranks must retain their permutation tail counts.'

    rho_z = np.empty(FAMILY_SIZE); p_z = np.empty(FAMILY_SIZE); rho_k = np.empty(FAMILY_SIZE)
    for j in range(FAMILY_SIZE):
        rho_z[j], p_z[j] = rank_spearman(revised_ranks[:, j], response_ranks[0])
        rho_k[j], _ = rank_spearman(revised_ranks[:, j], response_ranks[1])
    p_exact, exact_hits, exact_total = exhaustive_electronic_p(revised_ranks, response_ranks[0])
    q_z_asymptotic = bh_adjust(p_z)
    q_z = bh_adjust(p_exact); q_k = bh_adjust(lattice_p)

    rows = []; loo_rows = []; core = []; undefined = []
    for j, (feature, entry) in enumerate(zip(features, catalogue)):
        values = [rho_z[j], p_exact[j], q_z[j], p_z[j], q_z_asymptotic[j], rho_k[j], lattice_p[j], q_k[j]]
        fields = ['zTe_spearman_rho', 'zTe_p_exact', 'zTe_q_BH_128', 'zTe_p_asymptotic', 'zTe_q_BH_asymptotic_128', 'kL_spearman_rho', 'kL_p_permutation', 'kL_q_BH_128']
        row = {'descriptor_id': entry['id'], 'feature': feature, 'N': len(materials)}
        row.update({field: numeric_cell(value) for field, value in zip(fields, values)})
        row['zTe_exact_permutations'] = exact_total
        row['zTe_exact_tail_count'] = int(exact_hits[j]) if exact_hits[j] >= 0 else 'NA'
        if baseline_rows and not changed[j]:
            row['kL_p_permutation'] = baseline_rows[feature]['kL_p_permutation']
        loo_by_response = [[], []]
        omitted_by_response = [[], []]
        for omitted, material in enumerate(materials):
            keep = np.arange(len(materials)) != omitted
            xr = near_tie_ranks(X[keep, j])
            detail = {'descriptor_id': entry['id'], 'feature': feature, 'omitted_material': material, 'N_remaining': int(keep.sum())}
            for response_index, response_name in enumerate(['zTe', 'kL']):
                yr = near_tie_ranks(responses[response_index][keep])
                lr, _ = rank_spearman(xr, yr)
                detail[response_name + '_spearman_rho'] = numeric_cell(lr)
                if np.isfinite(lr):
                    loo_by_response[response_index].append(lr)
                else:
                    omitted_by_response[response_index].append(material)
            loo_rows.append(detail)
        for response_index, response_name in enumerate(['zTe', 'kL']):
            valid = loo_by_response[response_index]
            row[response_name + '_loo_rho_min'] = numeric_cell(min(valid)) if valid else 'NA'
            row[response_name + '_loo_rho_max'] = numeric_cell(max(valid)) if valid else 'NA'
            row[response_name + '_loo_valid_count'] = len(valid)
            row[response_name + '_loo_undefined_omissions'] = ';'.join(omitted_by_response[response_index])
        rows.append(row)
        if feature in ['M12_Q6_std', 'voro_M_n6plus_max', 'M24_Qbar6_mean']:
            core.append({'feature': feature, 'old': baseline_rows.get(feature), 'new': row})
        if omitted_by_response[0] or omitted_by_response[1]:
            undefined.append({key: row[key] for key in ['descriptor_id', 'feature', 'zTe_loo_valid_count', 'kL_loo_valid_count', 'zTe_loo_undefined_omissions', 'kL_loo_undefined_omissions']})

    columns = ['descriptor_id', 'feature', 'N', 'zTe_spearman_rho', 'zTe_p_exact', 'zTe_q_BH_128', 'zTe_p_asymptotic', 'zTe_q_BH_asymptotic_128', 'zTe_exact_permutations', 'zTe_exact_tail_count', 'kL_spearman_rho', 'kL_p_permutation', 'kL_q_BH_128', 'zTe_loo_rho_min', 'zTe_loo_rho_max', 'kL_loo_rho_min', 'kL_loo_rho_max', 'zTe_loo_valid_count', 'kL_loo_valid_count', 'zTe_loo_undefined_omissions', 'kL_loo_undefined_omissions']
    summary = {
        'inputs': {'Data4_sha256': matrix_hash_before, 'catalogue_sha256': sha(catalogue_path), 'baseline_path': str(args.baseline) if args.baseline else None, 'baseline_sha256': sha(args.baseline) if args.baseline else None},
        'script_sha256': sha(Path(__file__).resolve()),
        'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': importlib.metadata.version('scipy')},
        'tie_rule': 'Complete-span sorted clusters <= 1e-12*max(1,max(abs(values))); average ranks; no decimal rounding; applied to each full and LOO vector.',
        'rank_changed_features': [{'id': catalogue[j]['id'], 'feature': features[j], 'old_ranks': original_ranks[:, j].tolist(), 'new_ranks': revised_ranks[:, j].tolist()} for j in np.flatnonzero(changed)],
        'material_order': materials,
        'response_ranks_unchanged': True,
        'seed': SEED, 'RNG': 'NumPy default_rng / PCG64',
        'historical_N9_permutation_calls_before_N10': HISTORICAL_N9_PERMUTATION_CALLS,
        'N10_permutations': N_PERMUTATIONS, 'tail_rule': '|null rho| >= |rho|-1e-12; plus-one correction',
        'legacy_lattice_p_replay_max_abs_difference': baseline_replay_max_abs,
        'unchanged_feature_lattice_p_strings_preserved': int((~changed).sum()) if baseline_rows else 0,
        'BH_families': [128, 128],
        'electronic_p_method': 'two-sided exhaustive label permutation; inclusive absolute-dot-product tail; average ranks with near ties',
        'electronic_exact_permutations': exact_total,
        'electronic_exact_tail_counts': {entry['id']: int(exact_hits[j]) for j, entry in enumerate(catalogue)},
        'electronic_primary_BH_uses_exact_p': True,
        'undefined_LOO': undefined,
        'core_statistics': core,
        'minimum_q': {'electronic': float(np.nanmin(q_z)), 'lattice': float(np.nanmin(q_k))},
        'q_below_005_count': {'electronic': int(np.sum(q_z < .05)), 'lattice': int(np.sum(q_k < .05))},
        'lattice_permutation_tail_counts': {entry['id']: int(lattice_hits[j]) for j, entry in enumerate(catalogue)},
        'Data4_unchanged': sha(matrix_path) == matrix_hash_before,
    }
    assert summary['Data4_unchanged']
    if not args.dry_run:
        output = args.data_dir / 'Supplementary_Data_5.csv'
        with output.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
        detail_output = args.data_dir / 'Supplementary_Data_5_LOO.csv'
        with detail_output.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(loo_rows[0])); writer.writeheader(); writer.writerows(loo_rows)
        summary['outputs'] = {'Data5_sha256': sha(output), 'Data5_LOO_sha256': sha(detail_output)}
    if args.audit_json:
        args.audit_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
