"""Etapa VI: auditoria direta de resíduos, derivadas e nodalidade.
NÃO produz certificado a posteriori rigoroso; compare as ressalvas no README.
"""
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from modelos_BC import load_checkpoint, M, K, LAM
from modelos_III import Model

HERE=Path(__file__).resolve().parent
L=4.0
U0=M*M*(2*K/(0.27+2))

def trapw(x):
    w=np.full(x.size,x[1]-x[0]);w[0]*=.5;w[-1]*=.5
    return w

def d1(a,h): return np.gradient(a,h,axis=0,edge_order=2)
def d2(a,h): return np.gradient(np.gradient(a,h,axis=0,edge_order=2),h,axis=0,edge_order=2)
def norm2(a,w):return np.sqrt(np.sum(w[:,None]*a*a,axis=0))

def reference(x,ng=250):
    j=np.arange(1,ng+1,dtype=np.float64)
    phi=np.sqrt(2/L)*np.sin(np.outer(x,j*np.pi/L))

    jj=j[:,None]; kk=j[None,:]
    X=np.full((ng,ng),L/2,dtype=np.float64)
    unequal=jj!=kk

    jmk=jj-kk; jpk=jj+kk
    t1=np.zeros_like(X)
    np.divide(((-1.)**jmk-1),jmk*jmk,out=t1,where=unequal)
    t2=((-1.)**jpk-1)/(jpk*jpk)
    X[unequal]=(L/np.pi**2*(t1-t2))[unequal]
    H=np.diag((j*np.pi/L)**2+U0)-4*M*LAM*X
    vals,vec=eigh(H,subset_by_index=(0,9))
    return vals,phi@vec

def model_from_checkpoint(path):
    name=path.name
    if name in ('B_L4.pt','C_L4.pt'):
        label='B' if name.startswith('B_') else 'C'
        model,_=load_checkpoint(path,label)
        return name[:-3],lambda x:model(x),model
    obj=torch.load(path,map_location='cpu',weights_only=True)
    mode=str(obj['mode']);args=obj['args']
    model=Model(mode,int(args['hidden']),int(args['layers']),int(args['fourier']),10).double().eval()
    model.load_state_dict(obj['model_state'],strict=True)
    return name[:-3],lambda x:model(x,L),model

def zeros(x,y,cutoff):
    norm=max(np.max(np.abs(y)),1e-300)
    keep=np.abs(y)>cutoff*norm
    ids=np.flatnonzero(keep)
    z=[]
    for i,k in enumerate(ids[:-1]):
        q=ids[i+1]
        if y[k]*y[q]<0:

            xx=x[k]+(x[q]-x[k])*abs(y[k])/(abs(y[k])+abs(y[q]))
            z.append((float(xx),float(x[q]-x[k]),float(max(abs(y[k]),abs(y[q]))/norm)))
    return z

def eval_model(name,forward,ngrid,basis):
    x=np.linspace(0,L,ngrid);h=x[1]-x[0];w=trapw(x)
    with torch.no_grad(): raw=forward(torch.from_numpy(x[:,None])).numpy()
    qw,_=np.linalg.qr(np.sqrt(w)[:,None]*raw,mode='reduced')
    Q=qw/np.sqrt(w)[:,None]
    D=d1(Q,h)
    U=U0-4*M*LAM*x
    hmat=D.T@(w[:,None]*D)+Q.T@((w*U)[:,None]*Q)
    vals,rot=eigh(.5*(hmat+hmat.T));P=Q@rot
    refvals,ref=reference(x,basis)
    for j in range(10):
        if np.sum(w*P[:,j]*ref[:,j])<0:P[:,j]*=-1
    dp=d1(P,h); dpr=d1(ref,h)
    d2p=d2(P,h)


    r=-d2p+U[:,None]*P-vals[None,:]*P
    interior=slice(2,-2)
    wi=w[interior]
    rL2=np.sqrt(np.sum(wi[:,None]*r[interior]**2,axis=0))
    L2=norm2(P-ref,w);H1=norm2(dp-dpr,w)
    overlap=np.abs(P.T@(w[:,None]*ref))**2
    rows=[];rootrows=[]
    for i in range(10):
        gap=min(abs(refvals[i]-refvals[i-1]) if i else np.inf,abs(refvals[i+1]-refvals[i]) if i<9 else np.inf)
        for cutoff in [1e-2,1e-3,1e-4,1e-5]:
            roots=zeros(x,P[:,i],cutoff)
            for k,(pos,width,edgeamp) in enumerate(roots,1):rootrows.append(dict(run=name,grid=ngrid,state=i+1,cutoff=cutoff,root_id=k,root_x=pos,bracket_width_sampling=width,edge_amplitude_ratio=edgeamp))
            if cutoff==1e-4: node_count=len(roots)

        rows.append(dict(run=name,grid=ngrid,state=i+1,energy=vals[i]/(2*M),galerkin_energy=refvals[i]/(2*M),
            energy_abs_error=abs(vals[i]-refvals[i])/(2*M),L2_error=float(L2[i]),H1_seminorm_error=float(H1[i]),
            overlap_squared=float(overlap[i,i]),residual_L2_interior=float(rL2[i]),
            approximate_gap_operator=float(gap),residual_over_gap_indicator=float(rL2[i]/gap),
            nodes_cutoff_1e4=node_count,expected_nodes=i,correct_nodes=int(node_count==i),
            abs_err_max_vs_Galerkin=float(np.max(np.abs(P[:,i]-ref[:,i]))),
            derivative_error_max_vs_Galerkin=float(np.max(np.abs(dp[:,i]-dpr[:,i])))))
    return rows,rootrows,(x,P,ref,r)

def csvwrite(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

def main():
    a=argparse.ArgumentParser();a.add_argument('--preset',choices=['smoke','full'],default='smoke');a.add_argument('--models',choices=['BC','III','all'],default='all');a.add_argument('--output',default=str(HERE/'resultados_VI'));args=a.parse_args()
    grids=[900] if args.preset=='smoke' else [1200,2500,5000]
    basis=100 if args.preset=='smoke' else 250
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    paths=sorted((HERE/'entrada').glob('*.pt'))
    if args.models=='BC':paths=[p for p in paths if p.name in ['B_L4.pt','C_L4.pt']]
    if args.models=='III':paths=[p for p in paths if p.name not in ['B_L4.pt','C_L4.pt']]
    allrows=[];allroots=[];failed=[]
    for p in paths:
        print('Modelo:',p.name,flush=True)
        try:
            name,forward,model=model_from_checkpoint(p)
            for n in grids:
                print('  malha',n,flush=True)
                rows,roots,curves=eval_model(name,forward,n,basis)
                allrows+=rows;allroots+=roots
                if n==max(grids) and name in ['B_L4','C_L4']:
                    x,P,G,r=curves
                    fig,axs=plt.subplots(3,1,figsize=(8,9))
                    for ax,i in zip(axs,[3,5,6]):
                        ax.plot(x,P[:,i],label='Neural');ax.plot(x,G[:,i],'--',label='Galerkin')
                        ax.set_title(f'{name}: estado {i+1}');ax.set_xlabel('x');ax.legend()
                    fig.tight_layout();fig.savefig(out/f'VI_perfis_{name}.png',dpi=170);plt.close(fig)
        except Exception as exc:
            failed.append({'checkpoint':p.name,'error':str(exc)})
            print('  ERRO:',exc,flush=True)
    csvwrite(out/'VI_metricas.csv',allrows);csvwrite(out/'VI_raizes.csv',allroots)

    summary=[]
    for name in sorted(set(r['run'] for r in allrows)):
        for n in grids:
            group=[r for r in allrows if r['run']==name and r['grid']==n]
            if group:summary.append(dict(run=name,grid=n,mean_L2=float(np.mean([r['L2_error'] for r in group])),
                mean_H1=float(np.mean([r['H1_seminorm_error'] for r in group])),
                mean_absolute_residual=float(np.mean([r['residual_L2_interior'] for r in group])),
                correct_nodes=sum(r['correct_nodes'] for r in group)))
    csvwrite(out/'VI_convergencia.csv',summary)
    report={'preset':args.preset,'grids':grids,'basis':basis,'models_requested':len(paths),
      'evaluated_rows':len(allrows),'failed':failed,
      'theoretical_status':'DIAGNOSTIC ONLY; no certified L∞ or W1∞ bound. Finite-difference residual and Galerkin reference are approximations.',
      'assumptions_not_verified':['certified spectral enclosure','full residual H^{-1} or L2 enclosure','uniform eigenfunction error bound','uniform derivative error bound','rigorous uniqueness of zero on each interval'],
      'physical_domain':'finite Dirichlet interval [0,4]; not half-line Airy problem',
      'root_status':'linear crossing estimates; threshold and evaluation mesh dependent',
      'finite_difference_note':'Second derivative of Ritz-rotated sampled functions uses finite differences; refinement is essential.'}
    (out/'VI_relatorio.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('CONCLUÍDO:',out,'estados-malha=',len(allrows),'falhas=',len(failed),flush=True)
    if failed:raise SystemExit('Alguns checkpoints falharam; examine VI_relatorio.json')

if __name__=='__main__':main()
