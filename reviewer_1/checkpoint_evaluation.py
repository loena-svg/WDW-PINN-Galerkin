import sys,pathlib
import torch,numpy as np,pandas as pd
from scipy.linalg import eigh
sys.path.insert(0,sys.argv[1]);import experimento_H_residual_independente as h
p=pathlib.Path(sys.argv[1]);out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True, exist_ok=True);torch.set_num_threads(2)
from scipy.special import roots_legendre
m=h.MASS; L=4.; U=lambda x:m*m*h.OMEGA2-4*m*h.LAMBDA*x

n=np.arange(1,401);i=n[:,None];j=n[None,:]; X=np.zeros((400,400));mask=(i+j)%2==1;X[mask]=(-8*L*i*j/np.where(mask,(i*i-j*j)**2,1)/np.pi**2)[mask];np.fill_diagonal(X,L/2);H=np.diag((n*np.pi/L)**2+m*m*h.OMEGA2)-4*m*h.LAMBDA*X; ev,vec=eigh(H,subset_by_index=[0,9]);ref=ev/(2*m)
def grid(N):
 x=torch.linspace(0,L,N);return x,h.trap_weights_torch(x)
def transform(model,x,w):
 Y=model(x[:,None],L);Q,R=h.weighted_qr(Y,w);D=h.d1(Q,x[1]-x[0]);A=D.T@(w[:,None]*D)+Q.T@((w*U(x))[:,None]*Q);e,V=torch.linalg.eigh((A+A.T)/2);return e/(2*m),torch.linalg.solve(R,V),Q@V
rows=[]
for path in sorted(p.glob('F_seed*.pt')):
 model,cfg,_,seed=h.load_model(path);x,w=grid(1200);xx,ww=grid(5000)
 with torch.no_grad():
  e,T,P=transform(model,x,w);ee,TT,PP=transform(model,xx,ww);Gref=torch.tensor(np.sqrt(2/L)*np.sin(np.outer(xx.numpy(),n*np.pi/L))@vec)
  for mode,E,Q in [('fixed',e,model(xx[:,None],L)@T),('recomputed',ee,PP)]:
   rho,_=h.residual_metrics(E,Q,xx,ww);gram=Q.T@(ww[:,None]*Q);norm=torch.diag(gram);ov=(torch.sum(ww[:,None]*Q*Gref,dim=0)**2/norm/torch.sum(ww[:,None]*Gref**2,dim=0));

   back=model(x[:,None],L)@(T if mode=='fixed' else TT);sign=torch.sign(torch.sum(w[:,None]*back*P,dim=0));dis=torch.sqrt(torch.sum(w[:,None]*(back*sign-P)**2,dim=0));nodes=[h.count_nodes(Q[:,j].numpy()) for j in range(10)]
   for j in range(10):rows.append([seed,mode,j+1,float(rho[j]),float(ov[j]),nodes[j],float(dis[j]),float(torch.max(abs(gram-torch.eye(10))))])
df=pd.DataFrame(rows,columns=['seed','mode','state','rho','overlap2','nodes','L2_original_grid','gram_defect']);df.to_csv(out/'H_fixed_recomputed.csv',index=False);print(df.groupby('mode').agg({'rho':['mean','max'],'overlap2':'min','L2_original_grid':'max','gram_defect':'max'}),flush=True)
rows=[]
for path in sorted(p.glob('E*R1.pt')):
 ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config'];print(path.name,cfg,flush=True);model=h.MultiStateNet(int(cfg['hidden']),int(cfg['layers']),int(cfg['fourier']),10);model.load_state_dict(ck['state_dict']);model.eval();x,w=grid(int(cfg['n_grid']));
 with torch.no_grad():ef,T,_=transform(model,x,w)
 for order in [256,512,1024]:
  xx,ww=roots_legendre(order);xx=torch.tensor((xx+1)*L/2,requires_grad=True);ww=torch.tensor(ww*L/2);Q=model(xx[:,None],L)@T;D=torch.stack([torch.autograd.grad(Q[:,j].sum(),xx,retain_graph=True)[0] for j in range(10)],1);en=torch.sum(ww[:,None]*(D**2+U(xx)[:,None]*Q**2),0)/torch.sum(ww[:,None]*Q**2,0)/(2*m);err=abs((en.detach().numpy()-ref)/ref);rows.append([path.name,order,np.mean(abs((ef.numpy()-ref)/ref)),err.mean(),err.max()]);
pd.DataFrame(rows,columns=['case','quadrature_order','FD_mean_relative','AD_mean_relative','AD_max_relative']).to_csv(out/'E_AD.csv',index=False);print(pd.DataFrame(rows),flush=True)
