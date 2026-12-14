#!/usr/bin/env python3
"""Verify F118 at five fixed face-area cutoffs and two Qhull settings.

Reads the supplied structures and fixed electronic response; writes no input.
The primary 128-descriptor definition remains a 1% relative face-area cutoff.
"""
from pathlib import Path
import argparse, csv, importlib.util, itertools, json
import numpy as np
from scipy.spatial import Voronoi
from scipy.stats import spearmanr

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args(); root=args.project_dir
    spec=importlib.util.spec_from_file_location('extractor',root/'scripts/reproduce_Data4_descriptors.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    with (root/'data/Supplementary_Data_4.csv').open(newline='') as f: matrix=list(csv.DictReader(f))
    with (root/'data/zTe_candidate_sensitivity.csv').open(newline='') as f: saved=list(csv.DictReader(f))
    expected={(r['material'],r['qhull_options'],float(r['relative_face_area_cutoff'])):r for r in saved}
    thresholds=[0,.005,.01,.02,.05]; settings=['Qbb Qc QJ','Qbb Qc Qz']; records=[]
    for r in matrix:
        name=r['material']; structure=m.load_structure(root/'structures'/(name+'.vasp'))
        symbols=np.array(structure.get_chemical_symbols());indices=np.flatnonzero((symbols!='Fe')&(symbols!='B'))
        a=structure[indices]; n=len(a);assert n==32
        shifts=[(0,0,0)]+[s for s in itertools.product((-1,0,1),repeat=3) if s!=(0,0,0)]
        points=np.concatenate([a.get_positions()+np.array(s)@a.cell.array for s in shifts])
        for opts in settings:
            vor=Voronoi(points,qhull_options=opts);faces=[[] for _ in range(n)]
            for (i,j),ridge in zip(vor.ridge_points,vor.ridge_vertices):
                if (i>=n and j>=n) or not ridge or -1 in ridge: continue
                area=m.polygon_area(vor.vertices[ridge]); edges=len(set(ridge))
                for center in (i,j):
                    if center<n: faces[center].append((edges,area))
            for t in thresholds:
                counts=[sum(edges>=6 for edges,area in cell if area/max(a for _,a in cell)>=t) for cell in faces]
                value=max(counts); ref=expected[(name,opts,t)]
                assert value==int(ref['voro_M_n6plus_max']), (name,opts,t,value,ref)
                assert float(r['zTe_mean_300_1500K'])==float(ref['zTe_mean_300_1500K'])
                records.append((name,opts,t,value,float(r['zTe_mean_300_1500K'])))
    for opts in settings:
        for t in thresholds:
            group=[r for r in records if r[1]==opts and r[2]==t]
            rho=float(spearmanr([r[3] for r in group],[r[4] for r in group]).statistic)
            assert all(abs(rho-float(expected[(r[0],opts,t)]['spearman_rho']))<1e-12 for r in group)
    print(json.dumps({'verified_material_setting_records':len(records),'primary_relative_cutoff':.01,'all_values_and_coefficients_match':True}))

if __name__=='__main__': main()
