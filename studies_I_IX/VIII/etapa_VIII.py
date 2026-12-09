"""Etapa VIII: Airy reference on finite interval and direct neural roots.
Scientific diagnostic, NOT an interval-arithmetic proof or mathematically certified roots.
"""
import argparse, json, math, csv
from pathlib import Path
import numpy as np
from scipy.special import airy
from scipy.optimize import brentq, linear_sum_assignment
from scipy.linalg import eigh
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from modelos_BC import load_checkpoint, M, K, LAM
from modelos_III import Model

ROOT=Path(__file__).resolve().parent
L=4.; BETA=.27
C=M*M*(2*K/(BETA+2)); B=-4*M*LAM
assert B>0, 'This Airy parametrization assumes positive slope B.'
S=B**(1/3)

def weights(x):
    w=np.full(len(x),x[1]-x[0]);w[[0,-1]]*=.5;return w

def gal_eigs(nbasis=250,states=10):
    j=np.arange(1,nbasis+1,dtype=float)
    jj=j[:,None];kk=j[None,:]
    diff=jj-kk; su=jj+kk; off=diff!=0
    X=np.full((nbasis,nbasis),L/2,dtype=float)
    t=np.zeros_like(X)
    np.divide(np.cos(np.pi*diff)-1,diff*diff,out=t,where=off)
    v=(np.cos(np.pi*su)-1)/(su*su)
    X[off]=(L/np.pi**2*(t-v))[off]
    H=np.diag((j*np.pi/L)**2+C)+B*X
    eigen,V=eigh(H,subset_by_index=(0,states-1),check_finite=True)
    return eigen,V

def tcoord(x,lam):return S*np.asarray(x)+(C-lam)/(S*S)

def airy_f(x,lam):

    tl=float(tcoord(L,lam)); aiL,_,biL,_=airy(tl)
    if biL==0 or not np.isfinite(biL):raise ValueError('Airy Bi(L) unstable')
    tx=tcoord(x,lam);ax,_,bx,_=airy(tx)
    return ax-(aiL/biL)*bx

def reference(states=10):
    eg,_=gal_eigs(states=states)
    gap=np.diff(eg)
    roots=[]
    for i,e in enumerate(eg):
        radius=.4*min(gap[max(i-1,0)] if i>0 else gap[0],gap[i] if i<len(gap) else gap[-1])
        lo=e-radius;hi=e+radius

        for rep in range(8):
            if airy_f(0,lo)*airy_f(0,hi)<0:break
            radius*=1.4
            lo=max(e-radius, (eg[i-1]+e)/2 if i>0 else -np.inf)
            hi=min(e+radius, (eg[i+1]+e)/2 if i<states-1 else np.inf)
        if airy_f(0,lo)*airy_f(0,hi)>=0:raise RuntimeError(f'Could not bracket Airy level {i+1}')
        roots.append(brentq(lambda en:float(airy_f(0,en)),lo,hi,xtol=1e-12))
    return np.array(roots),eg

def netload(p):
    if p.name in ('B_L4.pt','C_L4.pt'):
        model,_=load_checkpoint(p,'B' if p.name.startswith('B') else 'C')
        return lambda x:model(x),model
    obj=torch.load(p,map_location='cpu',weights_only=True)
    args=obj['args']; mode=obj['mode']
    model=Model(mode,int(args['hidden']),int(args['layers']),int(args['fourier']),10).double().eval()
    model.load_state_dict(obj['model_state'],strict=True)
    return lambda x:model(x,L),model

def raw_evaluate(forward,x,batch=4096):
    out=[]
    with torch.no_grad():
        for st in range(0,len(x),batch):
            out.append(forward(torch.as_tensor(x[st:st+batch,None],dtype=torch.float64)).numpy())
    return np.vstack(out)

def build_transform(forward,nfit=2500):
    x=np.linspace(0,L,nfit); w=weights(x);raw=raw_evaluate(forward,x)
    _,R=np.linalg.qr(np.sqrt(w)[:,None]*raw,mode='reduced')

    cond=float(np.linalg.cond(R))
    if cond>1e10:raise RuntimeError(f'Ill-conditioned neural basis: {cond:.3g}')
    Q=raw@np.linalg.inv(R)
    h=x[1]-x[0];dQ=np.gradient(Q,h,axis=0,edge_order=2)
    U=C+B*x
    H=dQ.T@(w[:,None]*dQ)+Q.T@((w*U)[:,None]*Q)
    vals,rot=eigh(.5*(H+H.T))
    T=np.linalg.solve(R,rot)
    return vals,T,cond

def neural_values(forward,T,x):return raw_evaluate(forward,np.asarray(x))@T

def zero_scan(x,y,tol):

    keep=np.abs(y)>tol*max(np.max(np.abs(y)),1e-300)
    ix=np.flatnonzero(keep)
    return [(float(x[a]),float(x[b])) for a,b in zip(ix[:-1],ix[1:]) if y[a]*y[b]<0]

def root_refined(fun,brackets):
    out=[]
    for a,b in brackets:
        try:out.append(float(brentq(fun,a,b,xtol=1e-11,maxiter=80)))
        except ValueError:pass

    return sorted({round(v,10) for v in out})

def root_matching(ref,pred,maxdist=.12):
    if not ref or not pred:return [],list(range(len(ref))),list(range(len(pred)))
    dist=np.abs(np.array(ref)[:,None]-np.array(pred)[None,:])
    ir,ip=linear_sum_assignment(dist)
    matched=[(int(i),int(j),float(dist[i,j])) for i,j in zip(ir,ip) if dist[i,j]<=maxdist]
    return matched,sorted(set(range(len(ref)))-{i for i,j,d in matched}),sorted(set(range(len(pred)))-{j for i,j,d in matched})

def run(preset):
    if preset=='smoke':models=['B_L4.pt','C_L4.pt']; grids=[1200];nfit=1200
    else:models=[x.name for x in sorted((ROOT/'entrada').glob('*.pt'))];grids=[2500,5000];nfit=2500
    out=ROOT/'resultados_VIII';out.mkdir(exist_ok=True)
    energies,gal=reference()
    xx=np.linspace(0,L,5001); ww=weights(xx)
    refwaves=np.column_stack([airy_f(xx,e) for e in energies])
    refwaves/=np.sqrt((ww[:,None]*refwaves**2).sum(axis=0))
    airy_nodes={}
    for i,e in enumerate(energies):
        y=refwaves[:,i]
        br=[(xx[k],xx[k+1]) for k in np.flatnonzero(y[:-1]*y[1:]<0)]

        airy_nodes[i]=[r for r in root_refined(lambda z:float(airy_f(z,e)),br) if 1e-6 < r < L-1e-6]
        if len(airy_nodes[i]) != i: raise RuntimeError(f"Airy interior nodes for state {i+1}: expected {i}, got {len(airy_nodes[i])}")
    rows=[]; rootrows=[];plots={}
    for name in models:
        forward,_=netload(ROOT/'entrada'/name)
        vals,T,cond=build_transform(forward,nfit)

        for grid in grids:
            x=np.linspace(0,L,grid);w=weights(x);yp=neural_values(forward,T,x)
            yr=np.column_stack([airy_f(x,e) for e in energies]);yr/=np.sqrt((w[:,None]*yr**2).sum(axis=0))
            for st in range(10):
                sign=np.sign(np.sum(w*yp[:,st]*yr[:,st])) or 1.
                yp[:,st]*=sign
            overlap=np.abs(yp.T@(w[:,None]*yr))**2
            for st in range(10):
                y=yp[:,st]; yref=yr[:,st]
                l2=float(np.sqrt(np.sum(w*(y-yref)**2)))
                eerr=float(abs(vals[st]-energies[st]))
                for cutoff in (1e-3,1e-4,1e-5):
                    br=zero_scan(x,y,cutoff)
                    fun=lambda z,st=st,sign=np.sign(np.sum(w*yp[:,st]*yr[:,st])) or 1.: float((neural_values(forward,T,np.array([z]))[0,st])*sign)

                    roots=root_refined(fun,br)
                    mt,missing,extras=root_matching(airy_nodes[st],roots)
                    rows.append(dict(model=name.removesuffix('.pt'),grid=grid,state=st+1,cutoff=cutoff,
                        E_airy=energies[st],E_galerkin=gal[st],E_neural=vals[st],
                        energy_abs_error=eerr,L2_to_Airy=l2,overlap_squared=float(overlap[st,st]),
                        airy_nodes=len(airy_nodes[st]),pinn_nodes=len(roots),matched=len(mt),
                        unmatched_airy=len(missing),unmatched_pinn=len(extras),
                        max_matched_root_error=max([a[2] for a in mt],default=float('nan')),basis_condition=cond))
                    for i,r in enumerate(roots):
                        k=int(np.argmin(np.abs(x-r)))
                        nearest=min([abs(r-t) for t in airy_nodes[st]],default=float('nan'))
                        rootrows.append(dict(model=name.removesuffix('.pt'),grid=grid,state=st+1,cutoff=cutoff,
                            neural_root=r,nearest_Airy_distance=nearest,sampled_relative_amplitude=float(abs(y[k])/max(abs(y)))))
                if grid==grids[-1] and name in ('B_L4.pt','C_L4.pt') and st in (3,5,6):
                    plots[(name,st)]=(x.copy(),y.copy(),yref.copy())
        print('Concluído:',name,'condição base:',f'{cond:.2g}',flush=True)
    for fn,data in [('VIII_metricas.csv',rows),('VIII_raizes_Pinn.csv',rootrows)]:
        with open(out/fn,'w',newline='',encoding='utf-8') as f:
            wr=csv.DictWriter(f,fieldnames=list(data[0]));wr.writeheader();wr.writerows(data)
    with open(out/'VIII_referencia_Airy.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['state','E_airy_operator','E_airy_physical','E_galerkin_operator','Airy_interior_nodes','Airy_boundary_error_at_0','Airy_boundary_error_at_L'])
        for i,e in enumerate(energies):w.writerow([i+1,e,e/(2*M),gal[i],';'.join(map(str,airy_nodes[i])),float(abs(airy_f(0,e))),float(abs(airy_f(L,e)))])
    if plots:
        fig,ax=plt.subplots(3,2,figsize=(12,10))
        for j,st in enumerate((3,5,6)):
            for k,name in enumerate(('B_L4.pt','C_L4.pt')):
                a=ax[j,k]
                if (name,st) in plots:
                    x,y,z=plots[(name,st)];a.plot(x,z,label='Airy');a.plot(x,y,label='PINN',ls='--');a.set_title(f'{name} / state {st+1}');a.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/'VIII_perfis_B_C.png',dpi=170);plt.close(fig)
    report={'preset':preset,'models':models,'grids':grids,'states_per_model':10,
            'physics':{'L':L,'k':K,'Lambda':LAM,'m':M,'operator_constant':C,'operator_slope':B},
            'reference':'Airy solution of finite-interval Dirichlet eigenproblem, eigenvalue parameter for H= -d2+V; physical E=operator eigenvalue/(2m)',
            'airy_galerkin_max_eig_discrepancy':float(max(abs(energies-gal))),
            'claim':'Numerical comparison only; no interval arithmetic, no validated global derivative bounds and no rigorous certificates of PINN root completeness.',
            'notes':['Direct neural function reevaluation with a fixed QR/Ritz transformation determined on the fit grid.',
                     'Root isolation starts from a sampled sign-change scan, followed by brentq on the neural function; it may miss tangent or narrow sign changes.',
                     'Airy normalization and energy comparison are on finite [0,4], NOT half-line Airy spectrum.',
                     'Sensitivity to cutoff is descriptive, not physical proof of nodal identity.']}
    (out/'VIII_relatorio.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Resultados salvos em:',out,'; estados/avaliações:',len(rows),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--preset',choices=['smoke','full'],default='full');args=parser.parse_args()
    run(args.preset)
