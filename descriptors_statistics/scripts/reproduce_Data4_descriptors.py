#!/usr/bin/env python3
"""Extract the fixed 128 M-site descriptors from the supplied ten POSCARs.

Uses only NumPy and SciPy. Default operation verifies the supplied matrix.
--output-dir writes a separate extraction without changing any input file.
All shared Voronoi faces are registered to both central cells; graph arithmetic
uses int64; pair-histogram peak ties use exact integer moving-window sums.
The historical field name Msite_RDF_first_peak_A is retained for compatibility.
Its definition is a smoothed count-histogram maximum in the 1--5 A window.

Core formulas recovered from analyze_full_heusler_mro.py, SHA256
cec64d72368ebea2c1500b052a0c333f2a2eecc9da350624355a3cf7de07ac20,
and grouped motif rules from analyze_mro_ml_importance.py, SHA256
e80ad291df7ba17491fe9729b17bf886ca1277be23ba62509412b39b959e5bc5.
"""
from __future__ import annotations
import argparse, csv, hashlib, itertools, json, math, platform
from collections import Counter
from pathlib import Path
import numpy as np
import scipy
from scipy.spatial import ConvexHull, Voronoi
from scipy.special import sph_harm_y

M_NEIGHBOR_K=(12,24)
MIN_VALID_DISTANCE_A=1.20

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class Cell:
    def __init__(self,array): self.array=np.asarray(array,dtype=float)

class Structure:
    """Minimal POSCAR representation with periodic minimum-image distances."""
    def __init__(self,cell,frac,symbols):
        self.cell=Cell(cell);self.frac=np.asarray(frac);self.symbols=np.asarray(symbols)
        self.pbc=True;self._vectors=None;self._distances=None
    def __len__(self):return len(self.symbols)
    def __getitem__(self,indices):return Structure(self.cell.array,self.frac[indices].copy(),self.symbols[indices].copy())
    def copy(self):return self[np.arange(len(self))]
    def get_positions(self):return self.frac@self.cell.array
    def get_chemical_symbols(self):return self.symbols.tolist()
    def get_volume(self):return float(abs(np.linalg.det(self.cell.array)))
    def _geometry(self):
        if self._vectors is not None:return
        delta=self.frac[None,:,:]-self.frac[:,None,:];delta-=np.round(delta)
        shifts=np.array(list(itertools.product((-1,0,1),repeat=3)))
        vectors=(delta[:,:,None,:]+shifts[None,None,:,:])@self.cell.array
        d=np.linalg.norm(vectors,axis=-1);choice=d.argmin(axis=2)
        self._vectors=np.take_along_axis(vectors,choice[:,:,None,None],axis=2)[:,:,0,:]
        self._distances=d.min(axis=2)
        # Certify that the image search is sufficient for the supplied lattice.
        farshifts=np.array([s for s in itertools.product(range(-2,3),repeat=3) if max(abs(v) for v in s)==2])
        for shift in farshifts:
            farther=np.linalg.norm((delta+shift)@self.cell.array,axis=-1)
            if np.any(farther<self._distances-1e-10):
                raise ValueError('Lattice requires a wider minimum-image search.')
    def get_all_distances(self,mic=True):
        if not mic:raise ValueError('Periodic analysis requires mic=True.')
        self._geometry();return self._distances.copy()
    def get_distance(self,i,j,mic=True,vector=False):
        if not mic:raise ValueError('Periodic analysis requires mic=True.')
        self._geometry();return self._vectors[i,j].copy() if vector else float(self._distances[i,j])

def load_structure(path):
    lines=path.read_text().splitlines();scale=float(lines[1])
    cell=np.array([[float(x) for x in line.split()[:3]] for line in lines[2:5]])
    if scale<0:scale=(-scale/abs(np.linalg.det(cell)))**(1/3)
    cell*=scale;symbols=lines[5].split();counts=[int(x) for x in lines[6].split()]
    if len(symbols)!=len(counts):raise ValueError('POSCAR must contain element symbols.')
    index=7
    if lines[index].lower().startswith('s'):index+=1
    direct=lines[index].lower().startswith('d')
    coords=np.array([[float(x) for x in line.split()[:3]] for line in lines[index+1:index+1+sum(counts)]])
    frac=coords if direct else coords*scale@np.linalg.inv(cell)
    return Structure(cell,frac,np.repeat(symbols,counts))

def finite(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]

def stats(prefix: str, values, target: dict) -> None:
    arr = finite(values)
    if arr.size == 0:
        for name in ("mean", "std", "min", "max"):
            target[f"{prefix}_{name}"] = np.nan
        return
    target[f"{prefix}_mean"] = float(arr.mean())
    target[f"{prefix}_std"] = float(arr.std())
    target[f"{prefix}_min"] = float(arr.min())
    target[f"{prefix}_max"] = float(arr.max())

def normalized_entropy(counts) -> float:
    arr = np.asarray([x for x in counts if x > 0], dtype=float)
    if arr.size <= 1:
        return 0.0
    p = arr / arr.sum()
    return float(-np.sum(p * np.log(p)) / np.log(arr.size))

def qlm(vectors: list[np.ndarray], ell: int) -> np.ndarray:
    out = np.zeros(2 * ell + 1, dtype=np.complex128)
    used = 0
    for vec in vectors:
        radius = float(np.linalg.norm(vec))
        if radius <= 1e-12:
            continue
        theta = math.acos(np.clip(float(vec[2] / radius), -1.0, 1.0))
        phi = math.atan2(float(vec[1]), float(vec[0]))
        for index, m in enumerate(range(-ell, ell + 1)):
            out[index] += sph_harm_y(ell, m, theta, phi)
        used += 1
    return out / max(used, 1)

def q_from_qlm(values: np.ndarray, ell: int) -> float:
    return float(
        math.sqrt(4.0 * math.pi / (2 * ell + 1) * np.sum(np.abs(values) ** 2).real)
    )

def periodic_vectors(atoms, center: int, neighbors: np.ndarray) -> list[np.ndarray]:
    return [
        np.asarray(atoms.get_distance(center, int(j), mic=True, vector=True), dtype=float)
        for j in neighbors
    ]

def angle_values(vectors: list[np.ndarray]) -> np.ndarray:
    output = []
    for i in range(len(vectors)):
        vi = vectors[i]
        ni = float(np.linalg.norm(vi))
        if ni <= 1e-12:
            continue
        for j in range(i + 1, len(vectors)):
            vj = vectors[j]
            nj = float(np.linalg.norm(vj))
            if nj <= 1e-12:
                continue
            cosine = np.clip(float(np.dot(vi, vj) / (ni * nj)), -1.0, 1.0)
            output.append(math.degrees(math.acos(cosine)))
    return np.asarray(output, dtype=float)

def angle_entropy(angles: np.ndarray, width: float = 5.0) -> float:
    if angles.size == 0:
        return np.nan
    bins = np.arange(0.0, 180.0 + width, width)
    counts, _ = np.histogram(angles, bins=bins)
    return normalized_entropy(counts)

def polygon_area(vertices: np.ndarray) -> float:
    if len(vertices) < 3:
        return 0.0
    center = vertices.mean(axis=0)
    normal = np.zeros(3, dtype=float)
    for i in range(len(vertices)):
        normal += np.cross(vertices[i] - center, vertices[(i + 1) % len(vertices)] - center)
    return float(0.5 * np.linalg.norm(normal))

def periodic_voronoi_msite(atoms, m_indices: np.ndarray) -> list[dict]:
    """Periodic M-sublattice Voronoi catalog using a 3x3x3 image cloud."""
    sub = atoms[m_indices].copy()
    positions = np.asarray(sub.get_positions(), dtype=float)
    cell = np.asarray(sub.cell.array, dtype=float)
    n = len(sub)
    points = []
    original = []
    shifts = [(0, 0, 0)] + [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) != (0, 0, 0)
    ]
    for shift in shifts:
        delta = shift[0] * cell[0] + shift[1] * cell[1] + shift[2] * cell[2]
        for local_index, pos in enumerate(positions):
            points.append(pos + delta)
            original.append(local_index)
    points = np.asarray(points, dtype=float)
    vor = Voronoi(points, qhull_options="Qbb Qc QJ")

    by_site: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for (a, b), ridge in zip(vor.ridge_points, vor.ridge_vertices):
        if a >= n and b >= n:
            continue
        if not ridge or -1 in ridge:
            continue
        verts = vor.vertices[np.asarray(ridge, dtype=int)]
        face = (len(set(ridge)), polygon_area(verts))
        for center in (a, b):
            if center < n:
                by_site[center].append(face)

    rows = []
    for i in range(n):
        region = vor.regions[vor.point_region[i]]
        volume = np.nan
        n_vertices = np.nan
        if region and -1 not in region and len(region) >= 4:
            verts = vor.vertices[np.asarray(region, dtype=int)]
            try:
                volume = float(ConvexHull(verts).volume)
                n_vertices = int(len(region))
            except Exception:
                pass
        faces = by_site[i]
        max_area = max((area for _, area in faces), default=0.0)
        kept = [(nv, area) for nv, area in faces if max_area <= 0 or area / max_area >= 0.01]
        face_counts = Counter(6 if nv >= 6 else nv for nv, _ in kept)
        rows.append({
            "voro_volume": volume,
            "voro_nvertices": n_vertices,
            "voro_nfaces": len(kept),
            "voro_n3": face_counts.get(3, 0),
            "voro_n4": face_counts.get(4, 0),
            "voro_n5": face_counts.get(5, 0),
            "voro_n6plus": face_counts.get(6, 0),
            "voro_signature": (
                f"<{face_counts.get(3, 0)},{face_counts.get(4, 0)},"
                f"{face_counts.get(5, 0)},{face_counts.get(6, 0)}>"
            ),
        })
    return rows

def graph_descriptors(neighbor_local: list[np.ndarray]) -> dict:
    n = len(neighbor_local)
    adjacency = np.zeros((n, n), dtype=np.int64)
    for i, neigh in enumerate(neighbor_local):
        for j in neigh:
            adjacency[i, int(j)] = 1
            adjacency[int(j), i] = 1
    np.fill_diagonal(adjacency, 0)
    degree = adjacency.sum(axis=1).astype(float)
    triangles = int(round(float(np.trace(adjacency @ adjacency @ adjacency)) / 6.0))
    local_c = []
    for i in range(n):
        neigh = np.where(adjacency[i] > 0)[0]
        if len(neigh) < 2:
            local_c.append(0.0)
        else:
            links = float(adjacency[np.ix_(neigh, neigh)].sum()) / 2.0
            local_c.append(links / (len(neigh) * (len(neigh) - 1) / 2.0))
    edges = int(adjacency.sum() // 2)
    seen = set()
    components = 0
    for start in range(n):
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            for j in np.where(adjacency[i] > 0)[0]:
                j = int(j)
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
    return {
        "graph_degree_mean": float(degree.mean()),
        "graph_degree_std": float(degree.std()),
        "graph_clustering_mean": float(np.mean(local_c)),
        "graph_triangles": triangles,
        "graph_cycle_rank": edges - n + components,
    }

def alpha_summary(symbols: np.ndarray, neighbor_local: list[np.ndarray]) -> dict:
    counts = Counter(symbols)
    n = len(symbols)
    values = []
    offdiag = []
    for a in counts:
        centers = np.where(symbols == a)[0]
        for b in counts:
            observed = sum(np.sum(symbols[neighbor_local[i]] == b) for i in centers)
            denom = sum(len(neighbor_local[i]) for i in centers)
            probability = observed / denom if denom else np.nan
            concentration = counts[b] / n
            alpha = 1.0 - probability / concentration if concentration > 0 else np.nan
            if np.isfinite(alpha):
                values.append(alpha)
                if a != b:
                    offdiag.append(alpha)
    return {
        "alpha_absmean": float(np.mean(np.abs(values))) if values else np.nan,
        "alpha_offdiag_absmean": float(np.mean(np.abs(offdiag))) if offdiag else np.nan,
        "alpha_span": float(max(values) - min(values)) if values else np.nan,
    }

def rdf_first_minimum(distances: np.ndarray) -> tuple[float, float]:
    data = finite(distances)
    data = data[(data > 0.5) & (data < 8.0)]
    if data.size < 10:
        return np.nan, np.nan
    edges = np.arange(0.0, 8.02, 0.02)
    counts, _ = np.histogram(data, bins=edges)
    radius = (edges[:-1] + edges[1:]) / 2.0
    kernel = np.ones(7, dtype=np.int64)
    # The common 1/7 factor cancels; integer sums make equal maxima exact.
    smooth = np.convolve(counts.astype(np.int64), kernel, mode="same")
    candidate = np.where((radius >= 1.0) & (radius <= 5.0))[0]
    peak = candidate[np.argmax(smooth[candidate])]
    minima = np.where((smooth[1:-1] <= smooth[:-2]) & (smooth[1:-1] < smooth[2:]))[0] + 1
    minima = minima[(minima > peak) & (radius[minima] <= 6.0)]
    if minima.size == 0:
        return float(radius[peak]), np.nan
    return float(radius[peak]), float(radius[minima[0]])

def analyze_structure(material: str, state: str, path: Path) -> tuple[dict, list[dict]]:
    atoms = load_structure(path)
    atoms.pbc = True
    symbols_all = np.asarray(atoms.get_chemical_symbols(), dtype=object)
    m_indices = np.where((symbols_all != "Fe") & (symbols_all != "B"))[0]
    m_symbols = symbols_all[m_indices]
    counts = Counter(symbols_all)
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    min_pair = np.unravel_index(np.argmin(distances), distances.shape)
    min_distance = float(distances[min_pair])
    valid = (
        len(atoms) == 128 and len(m_indices) == 32 and counts.get("Fe", 0) == 64
        and counts.get("B", 0) == 32 and min_distance >= MIN_VALID_DISTANCE_A
    )
    row = {
        "material": material,
        "state": state,
        "source_poscar": str(path),
        "geometry_valid": int(valid),
        "n_atoms": len(atoms),
        "n_Msite": len(m_indices),
        "n_Fe": counts.get("Fe", 0),
        "n_B": counts.get("B", 0),
        "M_elements": "|".join(dict.fromkeys(m_symbols.tolist())),
        "M_counts": "|".join(f"{x}:{Counter(m_symbols)[x]}" for x in dict.fromkeys(m_symbols.tolist())),
        "min_distance_A": min_distance,
        "min_distance_pair": f"{symbols_all[min_pair[0]]}-{symbols_all[min_pair[1]]}",
        "cell_volume_A3": float(atoms.get_volume()),
        "Msite_config_entropy": normalized_entropy(Counter(m_symbols).values()),
    }
    if not valid:
        return row, []

    d_m = distances[np.ix_(m_indices, m_indices)]
    np.fill_diagonal(d_m, np.inf)
    all_shell_distances = []
    per_atom = [{
        "material": material,
        "state": state,
        "source_poscar": str(path),
        "atom_index_0based": int(global_index),
        "M_local_index": int(local_index),
        "element": str(m_symbols[local_index]),
    } for local_index, global_index in enumerate(m_indices)]

    for k in M_NEIGHBOR_K:
        neighbor_local = [np.argsort(d_m[i])[:k] for i in range(len(m_indices))]
        neighbor_global = [m_indices[idx] for idx in neighbor_local]
        vectors = [periodic_vectors(atoms, int(m_indices[i]), neighbor_global[i]) for i in range(len(m_indices))]
        q_values = {}
        for ell in (4, 6):
            qlm_values = np.asarray([qlm(vecs, ell) for vecs in vectors])
            q = np.asarray([q_from_qlm(x, ell) for x in qlm_values])
            qbar_lm = np.asarray([
                np.mean(qlm_values[np.concatenate(([i], neighbor_local[i]))], axis=0)
                for i in range(len(m_indices))
            ])
            qbar = np.asarray([q_from_qlm(x, ell) for x in qbar_lm])
            q_values[(ell, "Q")] = q
            q_values[(ell, "Qbar")] = qbar
            stats(f"M{k}_Q{ell}", q, row)
            stats(f"M{k}_Qbar{ell}", qbar, row)

        shell_mean = []
        shell_std = []
        entropy = []
        angle_mean = []
        angle_std = []
        angle_ent = []
        for i in range(len(m_indices)):
            dvals = d_m[i, neighbor_local[i]]
            all_shell_distances.extend(dvals.tolist())
            shell_mean.append(float(dvals.mean()))
            shell_std.append(float(dvals.std()))
            local_counts = Counter(m_symbols[neighbor_local[i]])
            entropy.append(normalized_entropy(local_counts.values()))
            angles = angle_values(vectors[i])
            angle_mean.append(float(angles.mean()))
            angle_std.append(float(angles.std()))
            angle_ent.append(angle_entropy(angles))
            target = per_atom[i]
            target.update({
                f"M{k}_neighbor_distance_mean_A": shell_mean[-1],
                f"M{k}_neighbor_distance_std_A": shell_std[-1],
                f"M{k}_neighbor_entropy": entropy[-1],
                f"M{k}_angle_mean_deg": angle_mean[-1],
                f"M{k}_angle_std_deg": angle_std[-1],
                f"M{k}_angle_entropy": angle_ent[-1],
                f"M{k}_Q4": q_values[(4, 'Q')][i],
                f"M{k}_Q6": q_values[(6, 'Q')][i],
                f"M{k}_Qbar4": q_values[(4, 'Qbar')][i],
                f"M{k}_Qbar6": q_values[(6, 'Qbar')][i],
            })
        stats(f"M{k}_neighbor_distance_site_mean", shell_mean, row)
        stats(f"M{k}_neighbor_distance_site_std", shell_std, row)
        stats(f"M{k}_neighbor_entropy", entropy, row)
        stats(f"M{k}_angle_mean", angle_mean, row)
        stats(f"M{k}_angle_std", angle_std, row)
        stats(f"M{k}_angle_entropy", angle_ent, row)
        alpha = alpha_summary(m_symbols, neighbor_local)
        row.update({f"M{k}_{name}": value for name, value in alpha.items()})
        row.update({f"M{k}_{name}": value for name, value in graph_descriptors(neighbor_local).items()})

    upper = d_m[np.triu_indices(len(m_indices), k=1)]
    rdf_peak, rdf_min = rdf_first_minimum(upper)
    row["Msite_RDF_first_peak_A"] = rdf_peak
    row["Msite_RDF_first_min_A"] = rdf_min

    vor_rows = periodic_voronoi_msite(atoms, m_indices)
    for i, values in enumerate(vor_rows):
        per_atom[i].update(values)
    for name in ("voro_volume", "voro_nvertices", "voro_nfaces", "voro_n3", "voro_n4", "voro_n5", "voro_n6plus"):
        stats(f"voro_M_{name.removeprefix('voro_')}", [x[name] for x in vor_rows], row)
    signatures = Counter(x["voro_signature"] for x in vor_rows)
    row["voro_M_motif_entropy"] = normalized_entropy(signatures.values())
    row["voro_M_unique_motifs"] = len(signatures)
    row["voro_M_dominant_motif"] = signatures.most_common(1)[0][0]
    row["voro_M_dominant_motif_fraction"] = signatures.most_common(1)[0][1] / len(vor_rows)
    row["voro_M_motif_catalog"] = ";".join(f"{key}:{value}" for key, value in signatures.most_common())
    volume_mean = row.get("voro_M_volume_mean", np.nan)
    volume_std = row.get("voro_M_volume_std", np.nan)
    row["voro_M_volume_cv"] = volume_std / volume_mean if np.isfinite(volume_mean) and volume_mean else np.nan
    return row, per_atom

def grouped_motifs(sites):
    result={};counts=Counter(x['voro_signature'] for x in sites)
    groups=Counter()
    for site in sites:
        n3,n4,n5,n6=[int(x) for x in site['voro_signature'].strip('<>').split(',')]
        if n5>=4 and n5>=max(n4,n6):groups['pentagonal_rich']+=1
        elif n4>=4 and n4>max(n5,n6):groups['fourfold_rich']+=1
        elif n6>=4 and n6>max(n4,n5):groups['sixfold_rich']+=1
        else:groups['mixed']+=1
        cn=n3+n4+n5+n6
        groups['cn_le10' if cn<=10 else 'cn_11_13' if cn<=13 else 'cn_ge14']+=1
    for name in ('pentagonal_rich','fourfold_rich','sixfold_rich','mixed','cn_le10','cn_11_13','cn_ge14'):
        result['catalog_motif_'+name+'_fraction']=groups[name]/len(sites)
    return result

def read_rows(path):
    with path.open(newline='') as handle:
        reader=csv.DictReader(handle);return list(reader),reader.fieldnames

def write_rows(path,rows,fields):
    with path.open('w',newline='') as handle:
        w=csv.DictWriter(handle,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-dir',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();root=args.project_dir
    baseline,fields=read_rows(root/'data/Supplementary_Data_4.csv')
    catalogue,_=read_rows(root/'data/descriptor_catalogue_128.csv')
    assert len(catalogue)==128 and len(baseline)==10
    features=[x['feature'] for x in catalogue];matrix=[];all_sites=[];catalogue_rows=[];checks=[];geometries=[]
    for old in baseline:
        material=old['material'];path=root/'structures'/f'{material}.vasp'
        row,sites=analyze_structure(material,'disordered',path)
        if row['geometry_valid']!=1 or len(sites)!=32:raise ValueError(f'Invalid geometry: {material}')
        row.update(grouped_motifs(sites))
        out={field:old[field] for field in fields}
        for feature in features:
            value=row[feature];out[feature]=repr(float(value))
            oldval=float(old[feature]);tol=1e-6 if feature.startswith('voro_M_volume_') else 1e-10
            checks.append(dict(material=material,feature=feature,extracted=float(value),supplied=oldval,absolute_difference=abs(value-oldval),matches=bool(abs(value-oldval)<=tol)))
        matrix.append(out)
        for site in sites:
            site.pop('source_poscar',None);site.pop('state',None)
        all_sites.extend(sites)
        signatures=Counter(x['voro_signature'] for x in sites)
        for signature,count in sorted(signatures.items(),key=lambda x:(-x[1],x[0])):
            n3,n4,n5,n6=[int(x) for x in signature.strip('<>').split(',')]
            catalogue_rows.append(dict(material=material,n3=n3,n4=n4,n5=n5,n6plus=n6,site_count=count,site_fraction=count/32))
        geometries.append(dict(material=material,structure_file=str(path.relative_to(root)),sha256=sha(path),n_atoms=row['n_atoms'],n_Msite=row['n_Msite'],counts=dict(Counter(load_structure(path).get_chemical_symbols())),minimum_distance_A=row['min_distance_A'],cell_volume_A3=row['cell_volume_A3']))
    manifest={'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},'script_sha256':sha(Path(__file__)),'structures':geometries,'parameters':{'M_definition':'all elements except Fe and B','M_neighbor_counts':[12,24],'SD_ddof':0,'minimum_image_search':'nearest image in 27 candidates; certified against outer shell of 125 candidates','angle_bins_degrees':list(range(0,181,5)),'entropy_normalization':'natural logarithm; occupied species/bins/signatures','pair_histogram_bin_width_A':.02,'pair_histogram_range_A':[0,8],'pair_distance_inclusion_A':[.5,8],'peak_window_A':[1,5],'smoothing_bins':7,'peak_ties':'smallest midpoint; exact integer window counts','Voronoi_periodic_images':[3,3,3],'qhull_options':'Qbb Qc QJ','face_area_fraction_of_site_maximum':.01,'shared_face_assignment':'both central generating sites','graph_integer_dtype':'int64'},'matrix_shape':[10,128],'site_rows':len(all_sites),'signature_rows':len(catalogue_rows),'verification':{'comparison_count':len(checks),'mismatches':[x for x in checks if not x['matches']],'volume_tolerance_A3':1e-6,'other_absolute_tolerance':1e-10}}
    if args.output_dir:
        dest=args.output_dir;dest.mkdir(parents=True,exist_ok=True)
        names=['Supplementary_Data_4.csv','Supplementary_Data_6.csv','Supplementary_Data_7.csv','descriptor_extraction_manifest.json']
        if any((dest/name).exists() for name in names):raise FileExistsError('Use an empty extraction output directory.')
        write_rows(dest/names[0],matrix,fields)
        write_rows(dest/names[1],catalogue_rows,list(catalogue_rows[0]))
        write_rows(dest/names[2],all_sites,list(all_sites[0]))
        (dest/names[3]).write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(manifest,indent=2,ensure_ascii=False))
    if manifest['verification']['mismatches'] and not args.output_dir:raise SystemExit(1)

if __name__=='__main__':main()
