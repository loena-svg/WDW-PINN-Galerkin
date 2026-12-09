import sys,zipfile,io,pathlib
import numpy as np,pandas as pd
from scipy.integrate import trapezoid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
source=pathlib.Path(sys.argv[1]); z=zipfile.ZipFile(source) if source.is_file() else None; out=pathlib.Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
def read(name):
 if z is not None:
  return io.BytesIO(z.read(next(p for p in z.namelist() if p.endswith('/'+name))))
 matches=list(source.rglob(name))
 if len(matches)!=1: raise ValueError(f'Expected one {name}, found {len(matches)}')
 return io.BytesIO(matches[0].read_bytes())
def csv(name):return pd.read_csv(read(name))
def npz(name):return np.load(read(name))
def save(fig,name):
 fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=600);fig.savefig(out/(name+'.pdf'));plt.close(fig)
a=npz('eigenfunctions_L1p25_Lambda_m15.0_k0.npz');x=a['x']; t=np.linspace(0,2,2001); e=csv('Table_energies_Experiment_A.csv').query('k==-1 and Lambda==-15').sort_values('level'); times=[.6,.7,.9,1.]; fig,axs=plt.subplots(2,2,figsize=(8,5));f2,ax2=plt.subplots(2,1,figsize=(7,5)); rows=[]; obs=[]; grams=[]
ref=a['psi_airy'][:,:3]
for label,key,ek in [('Airy','psi_airy','Analytical'),('Galerkin','psi_galerkin','Galerkin'),('RN','psi_supervised_nn','RN'),('PINN','psi_pinn','PINN')]:
 p=a[key][:,:3].copy();p/=np.sqrt(trapezoid(p*p,x,axis=0));p*=np.where(trapezoid(p*ref,x,axis=0)<0,-1,1);g=trapezoid(p[:,:,None]*p[:,None,:],x,axis=0);c=np.exp(-1j*e[ek].to_numpy()[:3,None]*t)/np.sqrt(3);d=abs(p@c)**2;n=trapezoid(d,x,axis=0);d/=n;mean=trapezoid(x[:,None]*d,x,axis=0);sd=np.sqrt(np.maximum(0,trapezoid(x[:,None]**2*d,x,axis=0)-mean**2));rows.append([label,n.min(),n.max(),np.max(abs(g-np.eye(3)))]);obs.extend(zip([label]*len(t),t,n,mean,sd));grams.extend((label,i+1,j+1,g[i,j]) for i in range(3) for j in range(3));
 for ax,tt in zip(axs.flat,times):ax.plot(x,d[:,np.argmin(abs(t-tt))],label=label);ax.set(title=f'tau = {tt}',xlabel='x',ylabel='Normalized density')
 ax2[0].plot(t,mean,label=label);ax2[1].plot(t,sd,label=label)
axs[0,0].legend(fontsize=7);ax2[0].legend(fontsize=7);ax2[0].set(ylabel='Mean x');ax2[1].set(xlabel='tau',ylabel='Standard deviation');save(fig,'figWP_packet_density');save(f2,'figWP_expectation_uncertainty');pd.DataFrame(rows,columns=['method','min_norm2','max_norm2','max_gram_defect']).to_csv(out/'packet_summary.csv',index=False);pd.DataFrame(obs,columns=['method','tau','raw_norm2','mean','sd']).to_csv(out/'packet_observables.csv',index=False);pd.DataFrame(grams,columns=['method','i','j','G']).to_csv(out/'packet_gram.csv',index=False)

rows=[]
for exp,df,groups in [('A',csv('Table_energies_Experiment_A.csv'),['k','Lambda','L']),('B',csv('Table_energies_Experiment_B.csv'),['L']),('C',csv('C1_energies_medium.csv').assign(L=4),['L'])]:
 for refname in ['Analytical','Galerkin']:
  vals=[]
  for _,g in df.groupby(groups):
   g=g.sort_values('level');r=g[refname].to_numpy();p=g.PINN.to_numpy();err=p-r;i,j=np.triu_indices(len(r),1);vals.append([np.mean(abs(err)),np.mean(abs(err[j]-err[i]))])
  a,b=np.mean(vals,axis=0);rows.append([exp,refname,a,b,b/a])
df=pd.DataFrame(rows,columns=['experiment','reference','MAE_energy','MAE_gap','ratio']);df.to_csv(out/'gap_absolute.csv',index=False);f,ax=plt.subplots(figsize=(7,3));ax.bar(np.arange(len(df)),df.ratio);ax.axhline(1,color='black',ls='--');ax.set_xticks(np.arange(len(df)),[f'{a}\n{b}' for a,b in zip(df.experiment,df.reference)]);ax.set_ylabel('Absolute gap / energy MAE');save(f,'figD_ratio')

m=6*2.27/.9999;C=m*m*(-2/2.27);B=4*m; r=csv('VIII_reference_Airy.csv');r['turning']=(r.E_airy_operator-C)/B;v=csv('IX_candidate_features.csv').merge(r[['state','turning']],on='state');v['beyond']=v.root>v.turning;v.to_csv(out/'IX_turning.csv',index=False);print(v.groupby('reference_match').beyond.agg(['sum','count']))
b=npz('eigenfunctions_L_4p0.npz');x=b['x']; f,axs=plt.subplots(3,2,figsize=(8,7));probs=[]
for row,n in enumerate([4,6,7]):
 xt=r.loc[r.state==n,'turning'].iloc[0];xx=np.r_[xt,x[x>xt]]; 
 for method in ['pinn','galerkin','airy']:
  y=b['psi_'+method][:,n-1].copy();y/=np.sqrt(trapezoid(y*y,x));y*=np.sign(trapezoid(y*b['psi_galerkin'][:,n-1],x)); yy=np.interp(xx,x,y);probs.append([n,method,xt,trapezoid(yy*yy,xx)]);axs[row,0].plot(x,y,label=method);axs[row,1].plot(xx,yy,label=method)
 for ax in axs[row]:ax.axvline(xt,color='black',ls='--');ax.set(xlabel='x',ylabel=f'state {n}')
 axs[row,1].set_xlim(xt,4)
axs[0,0].legend(fontsize=7);save(f,'fig_revision_tail');pd.DataFrame(probs,columns=['state','method','turning','tail_probability']).to_csv(out/'tail_probability.csv',index=False)
print(pd.DataFrame(rows));print(pd.read_csv(out/'packet_summary.csv'));print(pd.read_csv(out/'tail_probability.csv'))

b=npz('eigenfunctions_L_4p0.npz');x=b['x'];f,axs=plt.subplots(3,2,figsize=(8,7));rr=[]
for row,n in enumerate([4,6,7]):
 xt=r.loc[r.state==n,'turning'].iloc[0];root=v[(v.model=='B_L4')&(v.state==n)&(v.reference_match==0)].root.min();xx=np.r_[root,x[x>root]];lo=max(xt,root-.15);xz=np.r_[lo,x[x>lo]]
 for method in ['pinn','galerkin','airy']:
  y=b['psi_'+method][:,n-1].copy();y/=np.sqrt(trapezoid(y*y,x));y*=np.sign(trapezoid(y*b['psi_galerkin'][:,n-1],x));rr.append([n,method,root,trapezoid(np.interp(xx,x,y)**2,xx)]);axs[row,0].plot(x,y,label=method);axs[row,1].plot(xz,np.interp(xz,x,y),label=method)
 axs[row,0].axvline(xt,color='black',ls='--',label='Turning point');axs[row,1].axvline(root,color='black',ls=':',label='First unmatched root');axs[row,1].axhline(0,color='grey',lw=.6);axs[row,1].ticklabel_format(axis='y',style='sci',scilimits=(0,0))
 for ax in axs[row]:ax.set(xlabel='x',ylabel=f'State {n}')
axs[0,0].legend(fontsize=7);axs[0,1].legend(fontsize=7);save(f,'fig_revision_tail');pd.DataFrame(rr,columns=['state','method','first_unmatched_root','probability_after_root']).to_csv(out/'tail_after_root.csv',index=False)

f,axs=plt.subplots(1,3,figsize=(10,3.4))
for ax,L,bn in zip(axs[:2],[3,4],['eigenfunctions_L_3p0.npz','eigenfunctions_L_4p0.npz']):
 a=npz(bn);x=a['x'];xt=(2*m*a['energy_galerkin'][3]-C)/B
 for method in ['pinn','galerkin']:
  y=a['psi_'+method][:,3];y=y*np.sign(trapezoid(y*a['psi_galerkin'][:,3],x));ax.plot(x,y,label=method)
 ax.axvline(xt,color='black',ls='--',label='Turning point');ax.set(title=f'L = {L}',xlabel='x',ylabel='State 4');ax.legend(fontsize=7)
a=npz('eigenfunctions_L_4p0.npz');x=a['x'];root=v[(v.model=='B_L4')&(v.state==4)&(v.reference_match==0)].root.min();mask=x>=root-.15
for method in ['pinn','galerkin']:
 y=a['psi_'+method][:,3];y=y*np.sign(trapezoid(y*a['psi_galerkin'][:,3],x));axs[2].plot(x[mask],y[mask],label=method)
axs[2].axvline(root,color='black',ls=':');axs[2].axhline(0,color='grey',lw=.5);axs[2].set(title='L = 4: tail detail',xlabel='x');axs[2].ticklabel_format(axis='y',style='sci',scilimits=(0,0));save(f,'figB_modal_state4')
