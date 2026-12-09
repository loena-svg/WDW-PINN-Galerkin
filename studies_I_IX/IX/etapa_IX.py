"""Etapa IX: diagnóstico nodal residual-geométrico, experimental, SEM certificado.
Os atributos não utilizam Airy/Galerkin. Airy só atribui rótulos na avaliação
retrospectiva e calibração supervisionada em OUTROS modelos.
"""
import argparse, csv, json, math, warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, precision_score, recall_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from etapa_VIII import ROOT, L, C, B, reference, airy_f, weights, netload, build_transform, neural_values, root_refined

CUT=1e-5
ROOT_TOL=.02
GRID_COARSE=2500
GRID_FINE=5000

def rows_write(path,rows):
    if not rows: return
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def dense_candidates(x,y,relcut=CUT):
    peak=max(np.max(np.abs(y)),1e-14)
    ids=np.flatnonzero((y[:-1]*y[1:]<0) & (x[:-1]>1e-5) & (x[1:]<L-1e-5))

    roots=[]
    for k in ids:
        z=x[k]-y[k]*(x[k+1]-x[k])/(y[k+1]-y[k])
        if 1e-5 < z < L-1e-5: roots.append(float(z))
    return sorted(roots)

def derive_features(x,y, roots, coarse_roots, energy, width=.025):
    h=x[1]-x[0]; dy=np.gradient(y,h,edge_order=2); d2y=np.gradient(dy,h,edge_order=2)
    potential=C+B*x
    residual=-d2y+(potential-energy)*y
    norm_y=max(np.max(np.abs(y)),1e-12)
    medres=np.sqrt(np.trapezoid(residual**2,x)/L)
    out=[]
    for z in roots:
        k=np.searchsorted(x,z);k=np.clip(k,1,len(x)-2)
        lo=max(1,np.searchsorted(x,z-width));hi=min(len(x)-1,np.searchsorted(x,z+width))
        if hi-lo<3: continue
        localpeak=np.max(np.abs(y[lo:hi]))/norm_y
        slope=np.interp(z,x,dy)/norm_y
        localr=np.sqrt(np.mean(residual[lo:hi]**2)) / (medres+1e-12)
        near=min((abs(z-r) for r in coarse_roots),default=L)
        persistence=float(near < max(.003, 3*h))

        indicator=(width**2*np.max(np.abs(residual[lo:hi])))/ (width*abs(np.interp(z,x,dy))+1e-10)
        out.append(dict(root=z,abs_slope=abs(slope),local_peak=localpeak,
                        local_residual_ratio=localr,indicator=indicator,
                        stable_multigrid=persistence,nearest_coarse_dist=near,
                        log_abs_slope=np.log10(abs(slope)+1e-12),
                        log_peak=np.log10(localpeak+1e-12),
                        log_resid=np.log10(localr+1e-12),
                        log_indicator=np.log10(indicator+1e-12)))
    return out

def reference_roots(energies):
    xx=np.linspace(0,L,12001)
    res={}
    for st,e in enumerate(energies):
        y=airy_f(xx,e)
        ii=np.flatnonzero(y[:-1]*y[1:]<0)
        brackets=[(xx[j],xx[j+1]) for j in ii if xx[j]>1e-5 and xx[j+1]<L-1e-5]
        roots=root_refined(lambda z:float(airy_f(z,e)),brackets)
        if len(roots)!=st:raise RuntimeError(f'Airy ref state {st+1}: {len(roots)} != {st}')
        res[st]=roots
    return res

def labels_for(roots, ref):

    labels=np.zeros(len(roots),dtype=int); distances=np.full(len(roots),np.nan)
    if roots and ref:
        d=np.abs(np.subtract.outer(ref,roots))
        ir,ip=linear_sum_assignment(d)
        for i,j in zip(ir,ip):
            if d[i,j] <= ROOT_TOL: labels[j]=1; distances[j]=d[i,j]
    return labels,distances

def extract(models,grid, nfit, out):
    energies,_=reference();refroots=reference_roots(energies)
    output=[]; stats=[]
    for filename in models:
        forward,_=netload(ROOT/'entrada'/filename)
        evals,T,cond=build_transform(forward,nfit=nfit)
        x=np.linspace(0,L,grid);xc=np.linspace(0,L,GRID_COARSE)
        Y=neural_values(forward,T,x);Yc=neural_values(forward,T,xc)
        for state in range(10):
            roots=dense_candidates(x,Y[:,state]);coarse=dense_candidates(xc,Yc[:,state])
            feats=derive_features(x,Y[:,state],roots,coarse,evals[state])
            lbl,dist=labels_for([f['root'] for f in feats],refroots[state])
            for j,f in enumerate(feats):
                output.append(dict(model=filename.replace('.pt',''),state=state+1,index=j+1,
                    **f,reference_match=int(lbl[j]),reference_distance=float(dist[j]) if np.isfinite(dist[j]) else '',
                    true_airy_nodes=len(refroots[state]),basis_condition=cond))
            stats.append(dict(model=filename.replace('.pt',''),state=state+1,
                expected_nodes=len(refroots[state]),candidates=len(feats),matched=int(lbl.sum()),
                missed=len(refroots[state])-int(lbl.sum()),extra=len(feats)-int(lbl.sum())))
        print('Extraído:',filename,flush=True)
    rows_write(out/'IX_caracteristicas_candidatos.csv',output)
    rows_write(out/'IX_resumo_por_estado.csv',stats)
    return output,stats


METHODS={
 'amplitude':['log_peak'],
 'inclinacao':['log_abs_slope'],
 'persistencia':['stable_multigrid'],
 'residuo_local':['log_resid'],
 'residual_geometrico':['log_indicator','log_abs_slope','log_peak','log_resid','stable_multigrid']
}

def evaluate(rows,out):
    groups=sorted(set(r['model'] for r in rows))
    if len(groups)<3: return [],{'status':'insufficient_groups','reason':'Need >=3 models for leave-one-model-out.'}
    labels=np.array([r['reference_match'] for r in rows],dtype=int)
    groups_arr=np.array([r['model'] for r in rows])
    predictions=[];folds=[]
    for held in groups:
        tr=groups_arr!=held;te=~tr
        if len(set(labels[tr]))<2 or len(set(labels[te]))<2:continue
        for name,cols in METHODS.items():
            X=np.array([[float(r[c]) for c in cols] for r in rows],dtype=float)
            X=np.clip(np.nan_to_num(X,nan=0,posinf=12,neginf=-12),-12,12)
            scaler=StandardScaler().fit(X[tr]); a=scaler.transform(X[tr]);b=scaler.transform(X[te])
            classifier=LogisticRegression(max_iter=2000,class_weight='balanced',C=1.,random_state=0).fit(a,labels[tr])
            score=classifier.predict_proba(b)[:,1]
            y=labels[te]; pred=score>=.5
            folds.append(dict(held_out_model=held,method=name,n=int(te.sum()),true_zeros=int(y.sum()),
                auroc=roc_auc_score(y,score),auprc=average_precision_score(y,score),
                balanced_accuracy=balanced_accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
                recall=recall_score(y,pred,zero_division=0)))
            idx=np.flatnonzero(te)
            for j,p,s in zip(idx,pred,score):
                predictions.append(dict(model=rows[j]['model'],state=rows[j]['state'],index=rows[j]['index'],
                    method=name,true_label=int(labels[j]),score=float(s),predicted=int(p)))
    rows_write(out/'IX_validacao_por_modelo.csv',folds)
    rows_write(out/'IX_predicoes_fora_modelo.csv',predictions)
    aggregate=[]
    for name in METHODS:
        rr=[r for r in predictions if r['method']==name]
        if not rr:continue
        y=np.array([r['true_label'] for r in rr]);s=np.array([r['score'] for r in rr]);p=s>=.5
        aggregate.append(dict(method=name,n=len(y),positives=int(sum(y)),auroc=roc_auc_score(y,s),
            auprc=average_precision_score(y,s),balanced_accuracy=balanced_accuracy_score(y,p),
            precision=precision_score(y,p,zero_division=0),recall=recall_score(y,p,zero_division=0)))
    rows_write(out/'IX_comparacao_global.csv',aggregate)
    if aggregate:
        fig,ax=plt.subplots(figsize=(10,4))
        ax.bar([a['method'] for a in aggregate],[a['auprc'] for a in aggregate]);ax.set_ylim(0,1)
        ax.set_ylabel('AUPRC (leave-one-model-out)');ax.tick_params(axis='x',rotation=22)
        fig.tight_layout();fig.savefig(out/'IX_comparacao_AUPRC.png',dpi=180);plt.close(fig)
    return aggregate,{'status':'ok','models':groups,'n_predictions':len(predictions)}

def run(preset):
    models=sorted(p.name for p in (ROOT/'entrada').glob('*.pt'))
    if preset=='smoke':models=models[:2];grid=1200;nfit=1200
    else:grid=GRID_FINE;nfit=2500
    out=ROOT/'resultados_IX';out.mkdir(exist_ok=True)
    rows,states=extract(models,grid,nfit,out)
    if preset=='full':metrics,status=evaluate(rows,out)
    else:metrics=[];status={'status':'smoke_only','note':'No cross-validation or scientific inferences from smoke.'}
    report=dict(preset=preset,models=models,grid=grid,states=len(states),candidates=len(rows),
      label_definition=f'one-to-one nearest Airy root within {ROOT_TOL}; evaluation and held-out labeling only',
      cutoff_note='No amplitude cutoff applied when extracting candidates; sampled sign changes may miss narrow crossings.',
      feature_policy='No Airy/Galerkin info in features. Reference labels USED during supervised calibration on other models; reference-independent INFERENCE only, not reference-free development.',
      caveats=['No interval-certified roots or error bounds.','Same physical configuration across all 8 models; between-model generalization does not establish transfer to a new potential.',
               'Finite-difference second derivative makes residual proxy mesh-dependent.',
               'Labels depend on root-matching tolerance; positive correspondence is not proof the candidate is physically valid.',
               'Linear root location from sampled neural outputs; no interpolation substituted for neural function values.',
               'AUPRC sensitive to prevalence; check held-out model folds and state dependence.',
               'Do not claim novelty or superiority without literature comparator and external validation.'],
      metrics=metrics,validation=status)
    (out/'IX_relatorio.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Concluído:',out,'candidatos:',len(rows),'modelos:',len(models),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preset',choices=['smoke','full'],default='full')
    args=ap.parse_args();run(args.preset)
