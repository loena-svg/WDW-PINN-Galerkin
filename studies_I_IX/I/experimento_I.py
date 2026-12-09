"""Experimento I: validação modal e sensibilidade nodal; sem treinamento.
Dados: NPZ originais dos experimentos B e C, incluídos em entrada/.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import trapezoid
from scipy.optimize import linear_sum_assignment
from scipy.interpolate import CubicSpline

HERE=Path(__file__).resolve().parent

def normalize(P,x):
    return P/np.sqrt(np.maximum(trapezoid(P*P,x,axis=0),1e-30))[None,:]

def nodal_diagnostics(y, tol):

    lim=tol*np.max(np.abs(y)); z=y[np.abs(y)>lim]
    return int(np.sum(np.diff(np.sign(z))!=0)) if len(z)>1 else 0

def evaluate(path, out, label, thresholds, grids):
    out.mkdir(parents=True,exist_ok=True)
    with np.load(path,allow_pickle=False) as d:
        needed={'x','P_pinn','P_galerkin'}
        if not needed.issubset(d.files):raise ValueError(f'{path} requires {needed}; found {d.files}')
        x=np.asarray(d['x'],float); N=np.asarray(d['P_pinn'],float); G=np.asarray(d['P_galerkin'],float)
        if x.ndim!=1 or not np.all(np.diff(x)>0):raise ValueError('x must be strictly increasing')
        if N.shape!=G.shape or N.shape[0]!=len(x):raise ValueError('incompatible array sizes')
        energies={k:np.asarray(d[k],float) for k in ['E_pinn','E_galerkin'] if k in d.files}
        published=np.asarray(d['nodes_pinn'] if 'nodes_pinn' in d.files else d['nodes'],int) if ('nodes_pinn' in d.files or 'nodes' in d.files) else None
    N=normalize(N,x);G=normalize(G,x);m=N.shape[1]
    signed=trapezoid(N[:,:,None]*G[:,None,:],x,axis=0)
    similarity=np.abs(signed)**2
    cost=np.maximum(0,1-similarity)
    ri,ci=linear_sum_assignment(cost)
    best=np.argmax(similarity,axis=1)
    records=[]
    for n in range(m):
        s=1 if signed[n,n]>=0 else -1
        error=float(np.sqrt(max(0,trapezoid((N[:,n]-s*G[:,n])**2,x))))
        record={'state':n+1,'reference_index':n+1,'overlap_matched':float(similarity[n,n]),
                'L2_sign_aligned':error,'best_reference_state':int(best[n]+1),
                'best_overlap':float(similarity[n,best[n]]),'nodes_default_tol1e-4':nodal_diagnostics(N[:,n],1e-4),
                'expected_nodes':n}
        if published is not None:record['nodes_original_saved']=int(published[n])
        if len(energies)==2:
            a,b=energies['E_pinn'][n],energies['E_galerkin'][n]
            record.update(energy_abs_error=float(abs(a-b)),energy_relative_error=float(abs(a-b)/max(abs(b),1e-12)))
        records.append(record)
    pd.DataFrame(records).to_csv(out/'I_metricas_modais.csv',index=False)
    pd.DataFrame(similarity,index=np.arange(1,m+1),columns=np.arange(1,m+1)).to_csv(out/'I_matriz_sobreposicao.csv')
    pd.DataFrame({'pinn_state':ri+1,'reference_assigned':ci+1,'squared_overlap':similarity[ri,ci]}).to_csv(out/'I_matching_otimo.csv',index=False)
    rows=[]
    for step in grids:
        xx=np.linspace(float(x[0]),float(x[-1]),int(step))
        for i in range(m):
            cs=CubicSpline(x,N[:,i],bc_type='natural')
            yy=cs(xx)
            for tol in thresholds:
                rows.append({'state':i+1,'grid_original':len(x),'grid_interpolation':int(step),
                             'relative_cutoff':tol,'nodes':nodal_diagnostics(yy,tol),
                             'expected_nodes':i,'correct':int(nodal_diagnostics(yy,tol)==i)})
    pd.DataFrame(rows).to_csv(out/'I_sensibilidade_nodal.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(similarity,vmin=0,vmax=1,cmap='viridis',origin='upper')
    ax.set(xlabel='Modo Galerkin',ylabel='Modo PINN',title=f'Sobreposicao modal | {label}')
    ax.set_xticks(np.arange(m),labels=np.arange(1,m+1));ax.set_yticks(np.arange(m),labels=np.arange(1,m+1));fig.colorbar(im,ax=ax,label=r'$|\langle\psi_i^{NN},\psi_j^{GAL}\rangle|^2$')
    fig.tight_layout();fig.savefig(out/'I_sobreposicao.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));ax.semilogy(np.arange(1,m+1),[max(v['L2_sign_aligned'],1e-15) for v in records],marker='o');ax.set(xlabel='Estado',ylabel='Erro L2',title=f'Erro de autofuncoes | {label}');ax.grid(True,alpha=.3);fig.tight_layout();fig.savefig(out/'I_erro_modal.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));df=pd.DataFrame(rows);sub=df[df.grid_interpolation==max(grids)];
    for t in thresholds:ax.plot(sub[sub.relative_cutoff==t].state,sub[sub.relative_cutoff==t].nodes,marker='o',label=f'tol={t:g}')
    ax.plot(np.arange(1,m+1),np.arange(m),'k--',label='esperado');ax.set(xlabel='Estado',ylabel='Nos detectados',title=f'Sensibilidade dos nos | {label}');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/'I_nos_por_limiar.png',dpi=180);plt.close(fig)
    return {'label':label,'file':path.name,'states':m,'mean_L2':float(np.mean([r['L2_sign_aligned'] for r in records])),
            'max_L2':float(max(r['L2_sign_aligned'] for r in records)),
            'min_diagonal_overlap':float(min(np.diag(similarity))),
            'correct_original_saved':int(np.sum(published==np.arange(m))) if published is not None else None,
            'note':'Refining by spline interpolation is NOT equivalent to reevaluation of the trained NN; for independent off-grid validity, evaluate the .pt checkpoint with the original model code.'}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--input-B',default=str(HERE/'entrada'/'B_L4_original.npz'));ap.add_argument('--input-C',default=str(HERE/'entrada'/'C_L4_recuperado.npz'));ap.add_argument('--output',default=str(HERE/'resultados_experimento_I'));args=ap.parse_args()
    import json
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    thresholds=[1e-2,1e-3,1e-4,1e-5,1e-6,1e-7]; grids=[900,1200,2500,5000,10000]
    results=[]
    for key,path in [('B_original',Path(args.input_B)),('C_recuperado',Path(args.input_C))]:
        if not path.is_file():raise FileNotFoundError(f'Could not find {key}: {path}')
        results.append(evaluate(path,output/key,key,thresholds,grids))
    (output/'I_resumo.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\nExperimento I concluiu a analise original, sem treinamento.')
    for r in results:print(f"{r['label']}: L2 medio={r['mean_L2']:.6g}; sobreposicao minima={r['min_diagonal_overlap']:.8f}; nos originais corretos={r['correct_original_saved']}/{r['states']}")
    print('Saidas:',output)

if __name__=='__main__':main()
