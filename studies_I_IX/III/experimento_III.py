"""Experimento III: ablação controlada da parametrização B versus C.
NÃO reexecuta A-H. Não afirma que isola todas as mudanças históricas entre B e C.
"""
import argparse,copy,csv,json,math,random,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nucleo_C_original as core

ROOT=Path(__file__).resolve().parent
L=4.0
SEEDS=[20260905,20260906,20260907]

class Model(nn.Module):
    def __init__(self,mode,hidden=128,layers=4,fourier=12,nstates=10):
        super().__init__();self.mode=mode;self.fourier=fourier;self.nstates=nstates
        nin=1+2*fourier
        blocks=[nn.Linear(nin,hidden),nn.Tanh()]
        for _ in range(layers-1):blocks += [nn.Linear(hidden,hidden),nn.Tanh()]
        blocks += [nn.Linear(hidden,nstates)]
        self.net=nn.Sequential(*blocks)
        for p in self.modules():
            if isinstance(p,nn.Linear):nn.init.xavier_normal_(p.weight);nn.init.zeros_(p.bias)

    def forward(self,x,L):
        z=x/L
        j=torch.arange(1,self.fourier+1,dtype=x.dtype,device=x.device)[None,:]
        features=torch.cat([z,torch.sin(math.pi*z*j),torch.cos(math.pi*z*j)],dim=1)
        correction=self.net(features)
        if self.mode=='direct':return z*(1-z)*correction
        if self.mode=='seeded':
            k=torch.arange(1,self.nstates+1,dtype=x.dtype,device=x.device)[None,:]
            return torch.sin(math.pi*z*k)+z*(1-z)*correction
        raise ValueError(self.mode)

def nodal(y,cutoff=1e-4):
    a=np.abs(y);keep=a>cutoff*max(a.max(),1e-30)
    signs=np.sign(y[keep]);return int(np.count_nonzero(signs[1:]*signs[:-1]<0))

def grid(n,device):
    x=torch.linspace(0,L,n,dtype=torch.float64,device=device)
    w=torch.ones_like(x)*(x[1]-x[0]);w[[0,-1]]*=0.5
    return x,w

def evaluate(model,n,device):
    x,w=grid(n,device)
    with torch.no_grad():
        energy,P=core.ritz(model,x,w,L)
        rho=core.residual_metrics(energy,P,x,w)
        gram=P.T@(w[:,None]*P)
    xn=x.cpu().numpy();ps=P.cpu().numpy();en=energy.cpu().numpy()
    eg,pg=core.galerkin_solution(xn,L,400,10)

    for j in range(10):
        if np.trapezoid(ps[:,j]*pg[:,j],xn)<0:ps[:,j]*=-1
    overlap=ps.T@(w.cpu().numpy()[:,None]*pg)
    err=np.sqrt(np.sum(w.cpu().numpy()[:,None]*(ps-pg)**2,axis=0))
    return {'E':en,'EG':eg,'rho':rho.cpu().numpy(), 'L2':err,
            'overlap':np.abs(np.diag(overlap))**2,
            'nodes':[nodal(ps[:,j]) for j in range(10)],
            'gram':float(np.max(np.abs(gram.cpu().numpy()-np.eye(10))))}

def train(mode,seed,args,device,folder):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if device.type=='cuda':torch.cuda.manual_seed_all(seed)
    model=Model(mode,args.hidden,args.layers,args.fourier).double().to(device)
    x,w=grid(args.grid,device)
    start=time.perf_counter(); history=[]
    optim=torch.optim.Adam(model.parameters(),lr=args.lr_var)
    for phase,steps in [('variational',args.variational),('residual',args.residual)]:
        if phase=='residual':optim=torch.optim.Adam(model.parameters(),lr=args.lr_res)
        for it in range(1,steps+1):
            optim.zero_grad(set_to_none=True)
            E,P=core.ritz(model,x,w,L)
            if phase=='variational':loss=E.sum()
            else:
                rho=core.residual_metrics(E,P,x,w)
                loss=(rho**2).mean()+1e-4*E.sum()
            if not torch.isfinite(loss): raise RuntimeError('Loss não finita '+mode+' '+str(seed))
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.)
            optim.step()
            if it==1 or it%args.log_every==0 or it==steps:
                record={'method':mode,'seed':seed,'phase':phase,'step':it,'loss':float(loss.detach().cpu())}
                history.append(record)
                print(f'{mode} seed={seed} {phase} {it}/{steps}: {record["loss"]:.6g}',flush=True)

    ckpt=folder/f'{mode}_seed{seed}.pt'
    torch.save({'model_state':{k:v.detach().cpu() for k,v in model.state_dict().items()},
        'mode':mode,'seed':seed,'args':vars(args),'source':'Experimento III, fresh matched training'},ckpt)
    metrics=evaluate(model,args.eval_grid,device)
    np.savez_compressed(folder/f'{mode}_seed{seed}_metrics.npz',**metrics)
    with (folder/f'{mode}_seed{seed}_history.csv').open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=['method','seed','phase','step','loss']);wr.writeheader();wr.writerows(history)
    result={'method':mode,'seed':seed,'train_seconds':time.perf_counter()-start,
        'mean_L2':float(metrics['L2'].mean()),'max_L2':float(metrics['L2'].max()),
        'min_overlap_squared':float(metrics['overlap'].min()),
        'mean_relative_energy_error':float(np.mean(np.abs(metrics['E']-metrics['EG'])/np.maximum(np.abs(metrics['EG']),1e-8))),
        'max_rho':float(metrics['rho'].max()),'correct_modes':int(sum(v==i for i,v in enumerate(metrics['nodes']))),
        'max_gram_error':metrics['gram']}
    return result

def main():
    parser=argparse.ArgumentParser(description='Ablação matched seeded vs direct; sem dados-alvo no treinamento')
    parser.add_argument('--preset',choices=['smoke','pilot','full'],default='smoke')
    parser.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--only',choices=['both','direct','seeded'],default='both')
    parser.add_argument('--out',default='resultados_experimento_III')
    args=parser.parse_args()
    presets={'smoke':(80,1,1,128,4,12,1,250),'pilot':(400,300,2,128,4,12,3,900),
             'full':(5000,4000,3,128,4,12,3,1200)}
    var,res,nseeds,hidden,layers,fourier,_,ngrid=presets[args.preset]
    args.variational=var;args.residual=res;args.hidden=hidden;args.layers=layers;args.fourier=fourier
    args.grid=ngrid;args.eval_grid=250 if args.preset=='smoke' else 5000
    args.lr_var=2e-4;args.lr_res=1e-4;args.log_every=max(1,(var+res)//8)
    device=torch.device('cuda' if (args.device=='auto' and torch.cuda.is_available()) or args.device=='cuda' else 'cpu')
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA indisponível')
    torch.set_default_dtype(torch.float64)
    dest=ROOT/args.out;dest.mkdir(exist_ok=True)
    methods=['seeded','direct'] if args.only=='both' else [args.only]
    (dest/'config.json').write_text(json.dumps({**vars(args),'device':str(device),'seeds':SEEDS[:nseeds]},indent=2),encoding='utf8')
    rows=[]
    for seed in SEEDS[:nseeds]:
        for mode in methods:
            row=train(mode,seed,args,device,dest);rows.append(row)
            with (dest/'III_resumo_por_execucao.csv').open('w',newline='',encoding='utf8') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    if len(methods)==2:
        paired=[]
        for seed in SEEDS[:nseeds]:
            a=next(r for r in rows if r['method']=='seeded' and r['seed']==seed)
            b=next(r for r in rows if r['method']=='direct' and r['seed']==seed)
            paired.append({'seed':seed,**{f'delta_direct_minus_seeded_{k}':b[k]-a[k] for k in ['mean_L2','max_L2','max_rho','correct_modes','train_seconds','mean_relative_energy_error']}})
        with (dest/'III_diferencas_pareadas.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
        fig,ax=plt.subplots(figsize=(6,4))
        ax.scatter([r['mean_L2'] for r in rows if r['method']=='seeded'],[r['mean_L2'] for r in rows if r['method']=='direct'])
        ax.set(xlabel='Erro L2 — com sementes senoidais',ylabel='Erro L2 — direto',title='Comparação pareada por semente')
        fig.tight_layout();fig.savefig(dest/'III_comparacao_pareada.png',dpi=180);plt.close(fig)
    print('\nFINALIZADO:',dest)
    if args.preset!='full':print('ATENÇÃO: preset',args.preset,'é exploratório, não para inferências de publicação.')

if __name__=='__main__':main()
