#!/usr/bin/env python3
"""Four fixed complete-cell surface predictors vs one N=10 transport response."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import linregress, pearsonr, t

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'inputs'
PREVIOUS = ROOT/'inputs'
OUT = ROOT/'reproduced'
TIE_SCALE = 1e-12
TEMPERATURES = [300,600,900,1200,1500]
RESPONSE = 'kL_mean_300_1500K_W_mK'
FAMILY = [
    ('S01','S_mean_A2','完整胞总表面积的位点均值','Å²','mean_i(S_i)'),
    ('S02','S_SD_A2','完整胞总表面积的位点人口SD','Å²','sqrt(mean_i((S_i-mean(S))^2))'),
    ('S03','S_CV','完整胞总表面积CV','dimensionless','SD_population(S_i)/mean_i(S_i)'),
    ('S04','shape_S_over_V23_mean','面积体积归一化形状的位点均值','dimensionless','mean_i(S_i/V_i^(2/3))'),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def ranks(values):
    x = np.asarray(values,float)
    assert np.isfinite(x).all()
    order = np.argsort(x,kind='stable')
    tolerance = TIE_SCALE*max(1.0,float(np.max(np.abs(x))))
    result = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i+1
        while j < len(x) and x[order[j]]-x[order[i]] <= tolerance:
            j += 1
        result[order[i:j]] = (i+1+j)/2
        i = j
    return result


def norm(values):
    x = np.asarray(values,float)
    centered = x-np.mean(x,axis=0)
    with np.errstate(divide='ignore',invalid='ignore'):
        return centered/np.sqrt(np.sum(centered**2,axis=0))


def spearman(x,y):
    return float(norm(ranks(x))@norm(ranks(y)))


def bh(pvalues):
    p = np.asarray(pvalues,float)
    assert np.isfinite(p).all()
    order = np.argsort(p,kind='stable')
    q = p[order]*len(p)/np.arange(1,len(p)+1)
    result = np.empty(len(p))
    result[order] = np.minimum(1,np.minimum.accumulate(q[::-1])[::-1])
    return result


def exact_p(X,y):
    n = len(y)
    xr = np.stack([ranks(X[:,j]) for j in range(X.shape[1])],axis=1)
    xc = 2*(xr-(n+1)/2)
    yc = 2*(ranks(y)-(n+1)/2)
    assert np.array_equal(xc,np.round(xc)) and np.array_equal(yc,np.round(yc))
    assert np.all(np.sum(xc**2,axis=0)>0)
    observed = yc@xc
    hits = np.zeros(X.shape[1],np.int64)
    iterator = itertools.permutations(range(n))
    total = 0
    while True:
        batch = list(itertools.islice(iterator,25000))
        if not batch:
            break
        null = yc[np.asarray(batch,dtype=np.int8)]@xc
        hits += np.count_nonzero(np.abs(null)>=np.abs(observed)[None,:],axis=0)
        total += len(batch)
    assert total == math.factorial(n)
    return hits/total,hits,total


def sign_status(values):
    v = np.asarray(values,float)
    assert np.isfinite(v).all()
    if np.all(v>0):
        return 'all_positive'
    if np.all(v<0):
        return 'all_negative'
    return 'zero_or_sign_change'


def fit(x,y):
    n = len(x)
    model = linregress(x,y)
    predicted = model.intercept+model.slope*x
    residual = y-predicted
    SSE = float(np.sum(residual**2))
    SST = float(np.sum((y-y.mean())**2))
    Sxx = float(np.sum((x-x.mean())**2))
    slope_se = math.sqrt(SSE/(n-2)/Sxx)
    critical = float(t.ppf(.975,n-2))
    assert abs(slope_se-model.stderr) < 1e-11*max(1,slope_se)
    R2 = 1-SSE/SST
    assert abs(R2-model.rvalue**2) < 2e-14
    return {
        'OLS_intercept':float(model.intercept),'OLS_slope':float(model.slope),
        'OLS_R_squared':R2,'OLS_SSE':SSE,'OLS_df_residual':n-2,
        'OLS_slope_SE':slope_se,'OLS_slope_CI95_lower':float(model.slope-critical*slope_se),
        'OLS_slope_CI95_upper':float(model.slope+critical*slope_se),
        'Pearson_r':float(model.rvalue),'Pearson_p_two_sided':float(model.pvalue),
    }


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs = {
        'combined_sites':PREVIOUS/'site_records_combined.csv',
        'kappa50':DATA/'kappa_L_50.csv',
        'geometry10':DATA/'geometry_10.csv',
        'area320_reference':ROOT/'inputs/cell_face_area_summary_320.csv',
        'material_structural_summary':PREVIOUS/'material_structural_summary.csv',
        'previous_correlations_13x2':PREVIOUS/'transport_correlations.csv',
        'previous_predictor_response_matrix':PREVIOUS/'transport_material_predictors_response.csv',
        'previous_family_lock':PREVIOUS/'transport_family_lock.json',
        'descriptor_catalogue128':DATA/'descriptor_catalogue_128.csv',
    }
    input_hashes = {name:sha(path) for name,path in inputs.items()}
    # Write the fixed scientific/statistical plan before association calculations.
    fixed_plan = {
        'date':'2026-10-07','N_materials':10,'M_sites_per_material':32,'n_reference_configurations_per_material':1,
        'point_set':'M-only: Fe and B excluded; unweighted periodic complete Voronoi cells',
        'surface':'S_i=Sfull_A2=sum of every RAW face area of complete cell i; no area filter',
        'volume':'V_i=volume_A3 from the same complete cell',
        'response':RESPONSE,'temperatures_K':TEMPERATURES,
        'response_aggregation':'Cartesian direction mean at each temperature, followed by arithmetic mean over five temperatures',
        'predictors':[{'id':i,'column':c,'label_zh':l,'units':u,'definition':d} for i,c,l,u,d in FAMILY],
        'primary_tests':'4 predictors x 2 correlation methods = 8; one BH8 family',
        'cumulative_tests':'prior fixed 13 x 2 = 26 tests plus these 8, BH34 exploratory cumulative family; no prior files changed',
        'old128':'original manuscript BH128 family remains separate; none of these four total-surface predictors is an identical old128 feature',
        'Pearson_p':'standard two-sided zero-correlation test, same test as simple OLS slope=0 under conventional linear-model assumptions; slope is not counted again',
        'Spearman_p':'inclusive exact two-sided response-label permutation over 10!, ranks use 1e-12*max(1,max(abs(values))) span-based near ties',
        'OLS':'kappa=a+bX, ordinary least squares with intercept; 95% slope CI uses t_(0.975,N-2)*SE(b), independent Gaussian homoscedastic residual assumptions',
        'LOO':'delete each material, refit OLS and recompute Pearson/Spearman; no extra LOO significance tests',
        'LOOCV_R2_global_mean':'1-PRESS_model/SST_full, SST_full=sum_i(y_i-mean_full(y))^2; full mean is evaluation reference, not the fold training mean',
        'LOOCV_baseline':'intercept-only fold baseline predicts omitted y with mean of the other 9; PRESS_baseline=sum_i(y_i-mean_training_fold)^2',
        'PRESS_ratios':'PRESS_model/SST_full and PRESS_model/PRESS_intercept_only_LOO; smaller is better; 1-second ratio measures gain over fold mean baseline',
        'limits':'across-composition exploratory fit and internal validation; no causal or external predictive claim; CV_surface is between-cell variation of total surface, not within-cell face-area CV',
        'sources':{name:{'path':str(path),'sha256':input_hashes[name]} for name,path in inputs.items()},
    }
    (OUT/'surface_family_lock.json').write_text(json.dumps(fixed_plan,ensure_ascii=False,indent=2)+'\n')
    sites = read(inputs['combined_sites'])
    ref = read(inputs['area320_reference'])
    kg = read(inputs['kappa50'])
    geometry = read(inputs['geometry10'])
    prior_matrix = read(inputs['previous_predictor_response_matrix'])
    prior = read(inputs['previous_correlations_13x2'])
    old_summary = read(inputs['material_structural_summary']).set_index('material')
    materials = prior_matrix.material.tolist()
    assert len(materials) == len(set(materials)) == 10
    assert len(sites) == len(ref) == 320
    assert set(materials)==set(sites.material)==set(ref.material)==set(kg.material)==set(geometry.material)
    assert not sites.duplicated(['material','center_atom_id_1based']).any()
    joined = sites.merge(ref[['material','center_atom_id_1based','Sfull_A2','volume_A3']],
                         on=['material','center_atom_id_1based'],suffixes=('','_reference'),validate='one_to_one')
    surface_error = float(np.max(abs(joined.Sfull_A2-joined.Sfull_A2_reference)))
    volume_error = float(np.max(abs(joined.volume_A3-joined.volume_A3_reference)))
    assert surface_error < 2e-12 and volume_error < 2e-12
    assert np.all(sites.Sfull_A2>0) and np.all(sites.volume_A3>0)
    exported_sites = sites[['material','center_atom_id_1based','center_M_index_0based','center_element','Sfull_A2','volume_A3','nfaces_raw']].copy()
    exported_sites = exported_sites.rename(columns={'Sfull_A2':'S_i_A2','volume_A3':'V_i_A3'})
    exported_sites['shape_S_over_V23'] = exported_sites.S_i_A2/exported_sites.V_i_A3**(2/3)
    exported_sites['S_i_over_material_mean_S'] = exported_sites.S_i_A2/exported_sites.groupby('material').S_i_A2.transform('mean')
    exported_sites['point_set'] = 'M-only_excludes_Fe_B'
    exported_sites['cell_geometry'] = 'complete_raw_unfiltered'
    exported_sites.to_csv(OUT/'total_surface_sites.csv',index=False,float_format='%.17g')
    response_errors = []; volume_partition_errors = []; summary_errors = []
    structure_metadata = []
    rows = []
    for material in materials:
        s = sites[sites.material==material]
        assert len(s) == 32
        k = kg[kg.material==material].sort_values('temperature_K')
        assert k.temperature_K.tolist()==TEMPERATURES
        kappa = float(k.kappa_L_mean_W_per_mK.mean())
        old_kappa = float(prior_matrix.set_index('material').loc[material,RESPONSE])
        response_errors.append(abs(kappa-old_kappa))
        assert abs(kappa-old_kappa)<2e-15
        geom = geometry[geometry.material==material].iloc[0]
        assert geom.n_atoms==128
        partition_error = abs(float(s.volume_A3.sum())-float(geom.volume_A3))
        volume_partition_errors.append(partition_error)
        assert partition_error<1e-6
        Smean = float(s.Sfull_A2.mean())
        SSD = float(s.Sfull_A2.std(ddof=0))
        oldmean = float(old_summary.loc[material,'Sfull_A2_mean'])
        oldsd = float(old_summary.loc[material,'Sfull_A2_SD'])
        summary_errors += [abs(Smean-oldmean),abs(SSD-oldsd)]
        assert max(abs(Smean-oldmean),abs(SSD-oldsd))<2e-12
        rows.append({'material':material,'N_M_sites':32,'N_reference_configurations':1,
                     'S_mean_A2':Smean,'S_SD_A2':SSD,'S_CV':SSD/Smean,
                     'shape_S_over_V23_mean':float(np.mean(s.Sfull_A2/s.volume_A3**(2/3))),
                     'shape_S_over_V23_SD':float(np.std(s.Sfull_A2/s.volume_A3**(2/3),ddof=0)),
                     'Vcell_A3':float(geom.volume_A3),'V_i_mean_A3':float(s.volume_A3.mean()),
                     RESPONSE:kappa})
        # Keep the archived source location as provenance; validate the packaged
        # structure instead so reproduction does not depend on that location.
        declared_path = Path(str(geom.path))
        path = DATA/'structures'/f'{material}.vasp'
        metadata = {'material':material,'geometry_declared_source_path':str(declared_path),
                    'geometry_declared_source_sha256':str(geom.sha256),
                    'packaged_source_file':str(path.relative_to(ROOT))}
        if path.is_file():
            actual_hash=sha(path)
            metadata['source_file_present']=True
            metadata['actual_sha256']=actual_hash
            metadata['hash_matches_geometry_metadata']=actual_hash==str(geom.sha256)
            assert metadata['hash_matches_geometry_metadata']
        else:
            metadata['source_file_present']=False
        structure_metadata.append(metadata)
    material_frame = pd.DataFrame(rows)
    material_frame.to_csv(OUT/'total_surface_materials.csv',index=False,float_format='%.17g')
    columns = [f[1] for f in FAMILY]
    X = material_frame[columns].to_numpy(float)
    y = material_frame[RESPONSE].to_numpy(float)
    exact,counts,total = exact_p(X,y)
    fits = [fit(X[:,j],y) for j in range(4)]
    pp = np.array([f['Pearson_p_two_sided'] for f in fits])
    q8 = bh(np.r_[pp,exact])
    lock_previous=json.loads(inputs['previous_family_lock'].read_text())
    assert lock_previous['n_primary_new_BH_tests']==26
    assert len(prior)==13 and prior.predictor_id.tolist()==[f'T{i:02d}' for i in range(1,14)]
    prior26=np.r_[prior.pearson_p_two_sided.to_numpy(),prior.spearman_p_exact_two_sided.to_numpy()]
    q34=bh(np.r_[prior26,pp,exact])
    old_q26=bh(prior26)
    assert np.max(abs(old_q26[:13]-prior.pearson_q_BH26_new_family))<2e-14
    assert np.max(abs(old_q26[13:]-prior.spearman_q_BH26_new_family))<2e-14
    combined_rows=[]
    for method,offset in [('Pearson',0),('Spearman',13)]:
        for j,r in prior.iterrows():
            combined_rows.append({'source_family':'previous_13x2','predictor_id':r.predictor_id,'predictor':r.predictor,
                                  'method':method,'p_two_sided':float(prior26[offset+j]),
                                  'q_original_family':float(old_q26[offset+j]),'original_family_size':26,
                                  'q_BH34_cumulative_exploratory':float(q34[offset+j])})
    summary=[]; folds=[]
    ymean=float(y.mean()); SST=float(np.sum((y-ymean)**2))
    loo_baselines=np.array([(y.sum()-y[i])/9 for i in range(10)])
    baseline_press=float(np.sum((y-loo_baselines)**2))
    assert abs(baseline_press-(10/9)**2*SST)<2e-14
    for j,(sid,col,label,units,definition) in enumerate(FAMILY):
        x=X[:,j]
        fs=fits[j]
        sp=spearman(x,y)
        assert abs(pearsonr(x,y).statistic-fs['Pearson_r'])<2e-14
        preds=[]; rp=[]; rs=[]; slopes=[]
        for i,material in enumerate(materials):
            keep=np.arange(10)!=i
            foldfit=fit(x[keep],y[keep])
            prediction=foldfit['OLS_intercept']+foldfit['OLS_slope']*x[i]
            sr=spearman(x[keep],y[keep])
            preds.append(prediction);rp.append(foldfit['Pearson_r']);rs.append(sr);slopes.append(foldfit['OLS_slope'])
            folds.append({'predictor_id':sid,'predictor':col,'omitted_material':material,'N_training':9,
                          'x_omitted':x[i],'y_observed':y[i],
                          'OLS_training_slope':foldfit['OLS_slope'],'OLS_training_intercept':foldfit['OLS_intercept'],
                          'Pearson_r_training':foldfit['Pearson_r'],'Spearman_rho_training':sr,
                          'LOOCV_y_predicted':prediction,'LOOCV_residual':y[i]-prediction,
                          'LOOCV_squared_error':(y[i]-prediction)**2,
                          'intercept_only_LOO_mean_prediction':loo_baselines[i],
                          'intercept_only_LOO_squared_error':(y[i]-loo_baselines[i])**2,
                          'full_sample_mean_evaluation_reference':ymean})
        PRESS=float(np.sum((y-np.asarray(preds))**2))
        r={'predictor_id':sid,'predictor':col,'label_zh':label,'predictor_units':units,'definition':definition,
           'response':RESPONSE,'N_materials':10,**fs,
           'Pearson_q_BH8_new_family':float(q8[j]),'Pearson_q_BH34_cumulative_exploratory':float(q34[26+j]),
           'Spearman_rho':sp,'Spearman_p_exact_two_sided':float(exact[j]),
           'Spearman_exact_tail_count':int(counts[j]),'Spearman_exact_permutations':total,
           'Spearman_q_BH8_new_family':float(q8[4+j]),'Spearman_q_BH34_cumulative_exploratory':float(q34[30+j]),
           'Pearson_LOO_r_min':min(rp),'Pearson_LOO_r_max':max(rp),'Pearson_LOO_sign':sign_status(rp),
           'Spearman_LOO_rho_min':min(rs),'Spearman_LOO_rho_max':max(rs),'Spearman_LOO_sign':sign_status(rs),
           'OLS_LOO_slope_min':min(slopes),'OLS_LOO_slope_max':max(slopes),'OLS_LOO_slope_sign':sign_status(slopes),
           'OLS_LOO_valid_count':10,'PRESS_model':PRESS,'SST_full_sample_mean':SST,
           'LOOCV_R_squared_global_mean_reference':1-PRESS/SST,
           'PRESS_model_over_SST_full_mean':PRESS/SST,
           'PRESS_intercept_only_LOO_baseline':baseline_press,
           'PRESS_model_over_LOO_baseline':PRESS/baseline_press,
           'LOOCV_gain_R_squared_over_LOO_mean_baseline':1-PRESS/baseline_press,
           'old128_identical_feature':False}
        summary.append(r)
        for method,idx,pvalue in [('Pearson',j,pp[j]),('Spearman',4+j,exact[j])]:
            cumul_idx=26+idx
            combined_rows.append({'source_family':'total_surface_4x2','predictor_id':sid,'predictor':col,'method':method,
                                  'p_two_sided':float(pvalue),'q_original_family':float(q8[idx]),'original_family_size':8,
                                  'q_BH34_cumulative_exploratory':float(q34[cumul_idx])})
    corr=pd.DataFrame(summary)
    corr.to_csv(OUT/'total_surface_correlations.csv',index=False,float_format='%.17g')
    pd.DataFrame(folds).to_csv(OUT/'total_surface_LOO.csv',index=False,float_format='%.17g')
    pd.DataFrame(combined_rows).to_csv(OUT/'cumulative_34_tests.csv',index=False,float_format='%.17g')
    assert all(input_hashes[name]==sha(path) for name,path in inputs.items())
    brief=[
        '完整Voronoi胞总表面积—κL线性关系（2026-10-07）',
        'S_i为每个M-only完整胞所有raw面的真实面积之和；Fe/B排除。四个预测量在计算前固定，唯一响应是五温等权meanκL，材料N=10。',
        'SD(S_i)和CV_surface反映32个完整胞之间的总表面积离散，不是每胞内部单面面积的SD/CV。shape=mean_i[S_i/V_i^(2/3)]，不是mean(S)/mean(V)^(2/3)。',
        'OLS有截距，95%斜率CI及Pearson双侧p依赖常规线性模型/抽样假设；Spearman p遍历10!并包括相等尾部。斜率检验与Pearson是同一线性检验，不再次计入family。',
        f'新4×2=8项BH：最小q={float(q8.min()):.9g}，q<0.05项数={int(np.sum(q8<.05))}。',
        f'累计前26+本次8=34项探索性BH：最小q={float(q34.min()):.9g}，q<0.05项数={int(np.sum(q34<.05))}。前26和原文128家族保持原值；累计34表单独输出。',
        'LOOCV PRESS_model按10个删一材料OLS预测误差平方求和。预测R²=1−PRESS/SST_full，其中SST_full以全样本mean为评价参考；它不是每折训练预测。',
        f'SST_full={SST:.10g}；intercept-only LOOCV baseline每折用剩余9材料均值，PRESS_baseline={baseline_press:.10g}。另报PRESS_model/PRESS_baseline及1−该比值，以比较同样删一训练的均值基线。',
    ]
    for r in summary:
        brief.append(f'{r["predictor_id"]} {r["label_zh"]}: slope={r["OLS_slope"]:.8g}, intercept={r["OLS_intercept"]:.8g}, fit R²={r["OLS_R_squared"]:.6f}, slope95%CI=[{r["OLS_slope_CI95_lower"]:.8g},{r["OLS_slope_CI95_upper"]:.8g}]; Pearson r={r["Pearson_r"]:.6f}, p={r["Pearson_p_two_sided"]:.6g}, q8={r["Pearson_q_BH8_new_family"]:.6g}, q34={r["Pearson_q_BH34_cumulative_exploratory"]:.6g}; Spearman rho={r["Spearman_rho"]:.6f}, p_exact={r["Spearman_p_exact_two_sided"]:.6g}, q8={r["Spearman_q_BH8_new_family"]:.6g}, q34={r["Spearman_q_BH34_cumulative_exploratory"]:.6g}; LOO slope=[{r["OLS_LOO_slope_min"]:.8g},{r["OLS_LOO_slope_max"]:.8g}], {r["OLS_LOO_slope_sign"]}; LOOCV R²(full mean)={r["LOOCV_R_squared_global_mean_reference"]:.6f}, PRESS/LOO_mean_baseline={r["PRESS_model_over_LOO_baseline"]:.6f}.')
    brief+=['这些是跨成分的探索性几何关联。总面积有长度平方尺度，可能伴随晶胞体积/密度与组成共同变化；归一化shape只消除均匀缩放，不能消除化学混杂。面积不是键强度、散射率或热流测量。',
            '每成分仅一个代表构型，内部32位点空间相关。拟合R²、LOO同号和内部LOOCV不构成机制证据或外部预测验证。未修改原稿、原统计表、源数据；未运行MD或访问服务器。']
    (OUT/'stats_brief.txt').write_text('\n'.join(brief)+'\n')
    manifest={
        'date':'2026-10-07','script_sha256':sha(Path(__file__)),
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__},
        'plan':fixed_plan,'all_input_hashes_unchanged':True,
        'QA':{'sites':320,'materials':10,'each_material_has_32_sites':True,
              'site_surface_vs_original_area_table_max_abs_error_A2':surface_error,
              'site_volume_vs_original_area_table_max_abs_error_A3':volume_error,
              'mean_SD_surface_vs_previous_summary_max_abs_error':max(summary_errors),
              'five_temperature_response_vs_previous_matrix_max_abs_error':max(response_errors),
              'volume_partition_vs_geometry_max_abs_error_A3':max(volume_partition_errors)},
        'structure_metadata':structure_metadata,
        'new_family':{'predictors':4,'tests':8,'exact_permutations':total,'min_q_BH8':float(q8.min()),'q_lt_0_05_count':int(np.sum(q8<.05))},
        'cumulative_family':{'previous_tests':26,'new_tests':8,'total':34,'min_q_BH34':float(q34.min()),'q_lt_0_05_count':int(np.sum(q34<.05))},
        'baseline':{'SST_full_mean':SST,'PRESS_intercept_only_LOO_mean':baseline_press,'full_sample_y_mean':ymean},
    }
    owned_outputs=['surface_family_lock.json','total_surface_sites.csv',
                   'total_surface_materials.csv','total_surface_correlations.csv','total_surface_LOO.csv',
                   'cumulative_34_tests.csv','stats_brief.txt']
    manifest['output_sha256']={name:sha(OUT/name) for name in owned_outputs}
    (OUT/'surface_analysis_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'QA':manifest['QA'],'new_family':manifest['new_family'],'cumulative_family':manifest['cumulative_family']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
