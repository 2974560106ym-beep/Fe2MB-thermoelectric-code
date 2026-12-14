#!/usr/bin/env python3
"""Export complete periodic M-only face geometry and descriptive area statistics.

Uses current source structures; preserves all faces and flags the existing
1%-of-maximum-area criterion. No MD, manuscript edit, or association screening.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv, hashlib, itertools, json, math, platform
import numpy as np
import scipy
from scipy.spatial import Voronoi, ConvexHull

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THRESHOLD = 0.01


def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs-dir', type=Path, default=ROOT/'inputs',
                        help='Directory containing structures, Data 7 and its manifest.')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'reproduced/geometry',
                        help='Directory for independently reproduced face geometry.')
    parser.add_argument('--comparison-cache', type=Path, default=None,
                        help='Optional historical wrapped-coordinate geometry cache; not required.')
    return parser.parse_args()


def portable_path(path):
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_poscar(path):
    lines = path.read_text().splitlines()
    scale = float(lines[1]); cell = np.array([[float(x) for x in line.split()[:3]] for line in lines[2:5]])
    if scale < 0:
        scale = (-scale/abs(np.linalg.det(cell)))**(1/3)
    cell *= scale
    elements = lines[5].split(); counts = list(map(int, lines[6].split()))
    symbols = np.repeat(elements, counts)
    k = 7
    if lines[k].lower().startswith('s'):
        k += 1
    direct = lines[k].lower().startswith('d'); k += 1
    xyz = np.array([[float(x) for x in line.split()[:3]] for line in lines[k:k+len(symbols)]])
    frac = xyz if direct else xyz*scale @ np.linalg.inv(cell)
    return cell, frac, symbols


def true_polygon_area(vertices):
    centered = vertices-vertices.mean(axis=0)
    _, _, axes = np.linalg.svd(centered)
    flat = centered @ axes[:2].T
    hull = ConvexHull(flat)
    assert len(hull.vertices) == len(vertices), 'Unexpected duplicate/collinear ridge vertices.'
    return float(hull.volume), list(map(int, hull.vertices))


def main():
    args = parse_args()
    SI = args.inputs_dir.resolve()
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    with (SI/'Supplementary_Data_7.csv').open() as stream:
        reference = list(csv.DictReader(stream))
    by_site = {(r['material'], int(r['atom_index_0based'])+1): r for r in reference}
    source_manifest = json.loads((SI/'Independent_Voronoi_corrected_extraction_manifest.json').read_text())
    sources = {r['material']: r for r in source_manifest['structures']}
    assert len(reference) == len(by_site) == 320 and len(sources) == 10
    all_cells, all_faces, all_geometry, checks = [], [], [], []
    for material in sorted(sources):
        path = SI/sources[material]['structure_file']
        assert sha(path) == sources[material]['sha256']
        cell, frac, symbols = load_poscar(path)
        mids = np.flatnonzero(~np.isin(symbols, ['Fe', 'B']))
        assert len(symbols) == 128 and len(mids) == 32
        shifts = np.array([(0, 0, 0)] + [s for s in itertools.product((-1, 0, 1), repeat=3) if s != (0, 0, 0)])
        positions = frac[mids] @ cell
        points = np.concatenate([positions+s@cell for s in shifts])
        vor = Voronoi(points, qhull_options='Qbb Qc QJ')
        site_faces = [[] for _ in mids]
        for (a, b), ridge in zip(vor.ridge_points, vor.ridge_vertices):
            if (a >= 32 and b >= 32) or -1 in ridge or len(ridge) < 3:
                continue
            assert len(set(ridge)) == len(ridge)
            vertices = vor.vertices[ridge]
            area, order = true_polygon_area(vertices)
            ordered_ids = [int(ridge[k]) for k in order]
            ordered_vertices = vertices[order]
            for center, neighbor in ((int(a), int(b)), (int(b), int(a))):
                if center >= 32:
                    continue
                ni = neighbor % 32; shift = shifts[neighbor//32]
                site_faces[center].append(dict(neighbor_M_index=ni,
                    neighbor_atom_id=int(mids[ni])+1, neighbor_element=str(symbols[mids[ni]]),
                    periodic_shift=list(map(int, shift)), n_edges=len(ridge), area_A2=area,
                    vertex_indices=ordered_ids, vertices_A=ordered_vertices.tolist()))
        material_cells, material_faces, geometries = [], [], []
        volume_errors, hull_surface_errors, weight_errors = [], [], []
        for mi, faces in enumerate(site_faces):
            oid = int(mids[mi])+1; center_element = str(symbols[mids[mi]])
            faces.sort(key=lambda f: (f['neighbor_atom_id'], tuple(f['periodic_shift'])))
            assert faces and len({(f['neighbor_atom_id'], tuple(f['periodic_shift'])) for f in faces}) == len(faces)
            region = vor.regions[vor.point_region[mi]]
            assert region and -1 not in region
            hull = ConvexHull(vor.vertices[region]); volume = float(hull.volume)
            areas = np.array([f['area_A2'] for f in faces]); amax = float(areas.max())
            total = float(areas.sum()); weights = areas/total; kept = areas >= THRESHOLD*amax
            cn = int(kept.sum()); raw_counts = Counter(min(f['n_edges'], 6) for f in faces)
            keep_counts = Counter(min(f['n_edges'], 6) for f, flag in zip(faces, kept) if flag)
            expected = by_site[(material, oid)]
            assert cn == int(expected['voro_nfaces'])
            assert all(keep_counts[k] == int(expected[field]) for k, field in [(3, 'voro_n3'), (4, 'voro_n4'), (5, 'voro_n5'), (6, 'voro_n6plus')])
            verr = abs(volume-float(expected['voro_volume'])); volume_errors.append(verr)
            assert verr <= 1e-6
            serr = abs(total-float(hull.area)); hull_surface_errors.append(serr)
            assert serr <= 1e-6
            weight_errors.append(abs(float(weights.sum())-1))
            removed = float(areas[~kept].sum()); kept_area = float(areas[kept].sum())
            cellrow = dict(material=material, center_atom_id_1based=oid, center_M_index_0based=mi,
                center_element=center_element, volume_A3=volume, Sfull_A2=total, Amax_A2=amax,
                Amax_over_Sfull=amax/total, face_area_mean_A2=float(areas.mean()),
                face_area_SD_A2=float(areas.std()), face_area_CV=float(areas.std()/areas.mean()),
                face_area_effective_count=float(1/np.dot(weights, weights)),
                nfaces_raw=len(faces), nfaces_filtered=cn, area_retained_A2=kept_area,
                area_removed_A2=removed, removed_small_area_fraction=removed/total,
                retained_area_fraction=kept_area/total, face_weight_sum=float(weights.sum()),
                isoperimetric_quotient=36*math.pi*volume*volume/total**3)
            assert 0 < cellrow['isoperimetric_quotient'] <= 1+1e-10
            for n, label in ((3, 'n3'), (4, 'n4'), (5, 'n5'), (6, 'n6plus')):
                types = np.array([min(f['n_edges'], 6) == n for f in faces])
                cellrow[label+'_raw'] = raw_counts[n]
                cellrow[label+'_filtered'] = keep_counts[n]
                cellrow['area_fraction_raw_'+label] = float(weights[types].sum())
                # Same full-cell denominator: these sum to retained_area_fraction, not1.
                cellrow['area_fraction_retained_'+label] = float(weights[types & kept].sum())
            assert abs(sum(cellrow['area_fraction_raw_'+k] for k in ('n3', 'n4', 'n5', 'n6plus'))-1) < 1e-12
            assert abs(sum(cellrow['area_fraction_retained_'+k] for k in ('n3', 'n4', 'n5', 'n6plus'))-kept_area/total) < 1e-12
            for face_no, (face, w, keep) in enumerate(zip(faces, weights, kept), 1):
                shift = face['periodic_shift']
                face_row = dict(material=material, center_atom_id_1based=oid,
                    center_M_index_0based=mi, center_element=center_element,
                    face_id_within_center=face_no, neighbor_atom_id_1based=face['neighbor_atom_id'],
                    neighbor_M_index_0based=face['neighbor_M_index'], neighbor_element=face['neighbor_element'],
                    periodic_shift_a=shift[0], periodic_shift_b=shift[1], periodic_shift_c=shift[2],
                    n_edges=face['n_edges'], area_A2=face['area_A2'], Amax_A2=amax,
                    Sfull_A2=total, area_over_Amax=face['area_A2']/amax, area_weight_full=float(w),
                    kept_1pct_of_max=int(keep), threshold_A2=THRESHOLD*amax)
                material_faces.append(face_row)
                face.update(face_id_within_center=face_no, area_weight_full=float(w),
                            area_over_Amax=face['area_A2']/amax, kept_1pct_of_max=bool(keep))
            material_cells.append(cellrow)
            geometries.append(dict(center_atom_id_1based=oid, center_M_index_0based=mi,
                center_element=center_element, center_cartesian_A=positions[mi].tolist(),
                volume_A3=volume, Sfull_A2=total, Amax_A2=amax, faces=faces))
        # Full periodic reverse incidences: i->j+shift corresponds to j->i-shift.
        def key(r):
            return (r['center_atom_id_1based'], r['neighbor_atom_id_1based'], r['periodic_shift_a'], r['periodic_shift_b'], r['periodic_shift_c'])
        incidence = {key(r): r for r in material_faces}
        assert len(incidence) == len(material_faces)
        reverse_area_errors, asym_filtered = [], 0
        undirected = set()
        for k, face in incidence.items():
            reverse = (k[1], k[0], -k[2], -k[3], -k[4])
            assert reverse in incidence
            other = incidence[reverse]
            assert face['n_edges'] == other['n_edges']
            err = abs(face['area_A2']-other['area_A2']); reverse_area_errors.append(err)
            assert err <= 1e-6
            asym_filtered += face['kept_1pct_of_max'] != other['kept_1pct_of_max']
            undirected.add(min(k, reverse))
        assert len(undirected)*2 == len(incidence)
        partition_error = abs(sum(r['volume_A3'] for r in material_cells)-abs(np.linalg.det(cell)))
        assert partition_error <= 1e-6
        cached = (args.comparison_cache/f'{material}_Voronoi_full_face_geometry.json'
                  if args.comparison_cache is not None else None)
        cached_check = None
        if cached is not None and cached.exists():
            old = json.loads(cached.read_text()); assert old['source_sha256'] == sha(path)
            errors = []
            # The September cache wrapped fractional coordinates into [0,1).
            # Current extraction preserves the source POSCAR gauge. Translate
            # image shifts without changing the physical neighbor displacement.
            wrapping_shifts = np.rint(frac[mids] - (frac[mids] % 1.0)).astype(int)
            for mi, oldfaces in enumerate(old['faces_by_m_site']):
                for f in oldfaces:
                    center = old['M_atom_original_indices_1based'][mi]
                    neighbor = old['M_atom_original_indices_1based'][f['neighbor_m_index']]
                    shift = (np.array(f['neighbor_shift']) + wrapping_shifts[mi]
                             - wrapping_shifts[f['neighbor_m_index']])
                    k = (center, neighbor, *shift)
                    now = incidence[k]
                    assert now['n_edges'] == f['n_edges']
                    errors.append(abs(now['area_A2']-f['planar_hull']))
            assert len(errors) == len(material_faces) and max(errors) <= 1e-6
            cached_check = dict(path=portable_path(cached), sha256=sha(cached), face_incidence_count=len(errors),
                                max_area_difference_A2=max(errors),
                                periodic_shift_gauge='cache wrapped to source POSCAR coordinates')
        check = dict(material=material, source_poscar=portable_path(path), source_sha256=sha(path),
            n_centers=32, directed_face_incidences=len(material_faces), unique_periodic_interfaces=len(undirected),
            filtered_index_CN_matches_latest_Data7=32, max_volume_error_A3=max(volume_errors),
            volume_partition_error_A3=partition_error, max_surface_vs_hull_error_A2=max(hull_surface_errors),
            max_full_areaweight_sum_error=max(weight_errors), max_reverse_face_area_error_A2=max(reverse_area_errors),
            filtered_asymmetric_directed_incidences=asym_filtered,
            filtered_asymmetric_unique_interfaces=asym_filtered//2, cached96_check=cached_check)
        checks.append(check); all_cells.extend(material_cells); all_faces.extend(material_faces)
        all_geometry.append(dict(material=material, source_poscar=portable_path(path), source_sha256=sha(path),
            cell_rows_A=cell.tolist(), sites=geometries))
        print(material, 'centers=32', 'face_incidences='+str(len(material_faces)), 'QA passed', flush=True)
    assert len(all_cells) == 320 and len({(c['material'], c['center_atom_id_1based']) for c in all_cells}) == 320
    write_csv(OUT/'cell_face_area_summary_320.csv', all_cells)
    write_csv(OUT/'face_area_incidence_details.csv', all_faces)
    metrics = ['Sfull_A2', 'Amax_A2', 'Amax_over_Sfull', 'face_area_CV', 'face_area_effective_count',
               'removed_small_area_fraction', 'nfaces_raw', 'nfaces_filtered', 'isoperimetric_quotient']
    metrics += ['area_fraction_raw_'+s for s in ('n3', 'n4', 'n5', 'n6plus')]
    material_summary = []
    for material in sorted(sources):
        cells = [r for r in all_cells if r['material'] == material]
        row = dict(material=material, n_M_centers=32, n_reference_configurations=1)
        for field in metrics:
            values = np.array([c[field] for c in cells])
            row[field+'_site_mean'] = float(values.mean()); row[field+'_site_SD'] = float(values.std())
        material_summary.append(row)
    write_csv(OUT/'composition_face_area_descriptive_summary.csv', material_summary)
    geometry_path = OUT/'raw_face_geometry_all320.json'
    geometry_path.write_text(json.dumps(dict(definition='Full unweighted periodic M-only Voronoi; all raw faces retained with1%-maxface flags.',
        structures=all_geometry), ensure_ascii=False, separators=(',', ':'))+'\n')
    output_names = ['cell_face_area_summary_320.csv', 'face_area_incidence_details.csv',
                    'composition_face_area_descriptive_summary.csv', 'raw_face_geometry_all320.json']
    provenance = dict(date=__import__('datetime').date.today().isoformat(), script_path=portable_path(Path(__file__)), script_sha256=sha(Path(__file__)),
        versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        source_site_table=portable_path(SI/'Supplementary_Data_7.csv'), source_site_sha256=sha(SI/'Supplementary_Data_7.csv'),
        method=dict(point_set='32M per cell, all elements except Fe/B', weighting='none; not radical/power',
            periodic_images=[3, 3, 3], qhull_options='Qbb Qc QJ', face_area='ConvexHull area after projection onto its own face plane',
            area_filter='retain A_face>=0.01*Amax(site)', face_weight_denominator='FULL raw cell surface area, before filtering',
            sharing='directed center-face incidence, both cell endpoints retained', geometry_validation='cell hull surface/volume and reverse periodic face incidences'),
        n_materials=10, n_centers=len(all_cells), n_directed_face_incidences=len(all_faces),
        QA_passed=True, material_QA=checks, output_sha256={name:sha(OUT/name) for name in output_names},
        scope='New descriptive area data only. Not part of locked128 features/FDR. No transport association screening, MD, or manuscript changes.')
    (OUT/'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:provenance[k] for k in ['n_materials', 'n_centers', 'n_directed_face_incidences', 'QA_passed']}, indent=2))


if __name__ == '__main__':
    main()
