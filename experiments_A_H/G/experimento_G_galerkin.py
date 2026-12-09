# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.special import ai_zeros

BETA=0.27; SIGMA=0.9999; K=-1; LAMBDA=-1.0; N_STATES=10
MASS=6.0*(BETA+2.0)/SIGMA
OMEGA2=2.0*K/(BETA+2.0)
L_VALUES=[3.0,4.0]
BASIS_STANDARD=[50,100,200,400,600]
BASIS_EXTENDED=[50,100,200,400,600,800]
BASE_DIR=Path(__file__).resolve().parent
OUT=BASE_DIR/'resultados_experimento_G'; FIG=OUT/'figuras'
OUT.mkdir(parents=True,exist_ok=True); FIG.mkdir(parents=True,exist_ok=True)

def analytical_energies(n_states=N_STATES):
    roots=ai_zeros(n_states)[0]
    return 0.5*MASS*OMEGA2-(2.0*LAMBDA**2/MASS)**(1.0/3.0)*roots

def x_matrix_sine(N,L):
    X=np.zeros((N,N),float)
    for i in range(1,N+1):
        X[i-1,i-1]=L/2.0
        for j in range(i+1,N+1):
            a=(((-1)**(i-j))-1.0)/(i-j)**2
            b=(((-1)**(i+j))-1.0)/(i+j)**2
            v=L/(math.pi**2)*(a-b)
            X[i-1,j-1]=v; X[j-1,i-1]=v
    return X

def galerkin_energies(N_G,L,n_states=N_STATES):
    t0=time.perf_counter()
    n=np.arange(1,N_G+1,dtype=float)
    X=x_matrix_sine(N_G,L)
    H=np.diag((n*math.pi/L)**2+MASS*MASS*OMEGA2)-4.0*MASS*LAMBDA*X
    vals=eigh(H,subset_by_index=[0,n_states-1],eigvals_only=True,check_finite=False,overwrite_a=True)
    return vals/(2.0*MASS), time.perf_counter()-t0

def run_domain(L,basis):
    print('\n'+'='*92); print(f'EXPERIMENTO G | L={L}'); print('='*92)
    data={}
    for N in basis:
        E,t=galerkin_energies(N,L)
        data[N]=(E,t)
        print(f'N_G={N:4d} | tempo={t:.4f}s | E1={E[0]: .12f} | E10={E[-1]: .12f}')
    Nref=max(basis); Eref=data[Nref][0]; Eana=analytical_energies()
    rows=[]
    for N in basis:
        E,t=data[N]
        ae=np.abs(E-Eref); re=ae/np.maximum(np.abs(Eref),1e-14)
        aa=np.abs(E-Eana); ra=aa/np.maximum(np.abs(Eana),1e-14)
        for j in range(N_STATES):
            rows.append(dict(L=L,N_G=N,nivel=j+1,E_Galerkin=E[j],E_ref=Eref[j],N_G_ref=Nref,
                             ErroAbs_vs_ref=ae[j],ErroRel_vs_ref=re[j],E_Analitico_semieixo=Eana[j],
                             ErroAbs_vs_Analitico=aa[j],ErroRel_vs_Analitico=ra[j],tempo_s=t))
    df=pd.DataFrame(rows); safe=str(L).replace('.','p')
    df.to_csv(OUT/f'G_convergencia_por_nivel_L{safe}.csv',index=False)
    sums=[]
    for N in basis:
        s=df[df.N_G==N]
        sums.append(dict(L=L,N_G=N,N_G_ref=Nref,
                         erro_abs_medio_vs_ref=float(s.ErroAbs_vs_ref.mean()),
                         erro_abs_max_vs_ref=float(s.ErroAbs_vs_ref.max()),
                         erro_rel_medio_vs_ref=float(s.ErroRel_vs_ref.mean()),
                         erro_rel_max_vs_ref=float(s.ErroRel_vs_ref.max()),
                         erro_rel_medio_vs_analitico=float(s.ErroRel_vs_Analitico.mean()),
                         erro_rel_max_vs_analitico=float(s.ErroRel_vs_Analitico.max()),
                         tempo_s=float(data[N][1])))
    ds=pd.DataFrame(sums); ds.to_csv(OUT/f'G_resumo_L{safe}.csv',index=False)
    succ=[]
    for N1,N2 in zip(basis[:-1],basis[1:]):
        E1=data[N1][0]; E2=data[N2][0]; da=np.abs(E2-E1); dr=da/np.maximum(np.abs(E2),1e-14)
        succ.append(dict(L=L,N_G_1=N1,N_G_2=N2,delta_abs_mean=float(da.mean()),delta_abs_max=float(da.max()),delta_rel_mean=float(dr.mean()),delta_rel_max=float(dr.max())))
    dsu=pd.DataFrame(succ); dsu.to_csv(OUT/f'G_variacao_sucessiva_L{safe}.csv',index=False)
    diag=None
    if 400 in data:
        E400=data[400][0]; ae=np.abs(E400-Eref); re=ae/np.maximum(np.abs(Eref),1e-14)
        diag=dict(L=L,N_G_testado=400,N_G_ref=Nref,erro_abs_medio=float(ae.mean()),erro_abs_max=float(ae.max()),erro_rel_medio=float(re.mean()),erro_rel_max=float(re.max()),todos_10_rel_lt_1e_6=bool(np.all(re<1e-6)),todos_10_rel_lt_1e_8=bool(np.all(re<1e-8)),todos_10_rel_lt_1e_10=bool(np.all(re<1e-10)))
    p=ds[ds.N_G!=Nref]
    plt.figure(figsize=(8,5)); plt.plot(p.N_G,p.erro_rel_max_vs_ref,marker='o'); plt.yscale('log'); plt.xlabel(r'$N_G$'); plt.ylabel('Erro relativo máximo vs maior base'); plt.title(f'Convergência de Galerkin em L={L}'); plt.grid(which='both',alpha=.3); plt.tight_layout(); plt.savefig(FIG/f'FigG01_Convergencia_MaxRel_L{safe}.png',dpi=300); plt.savefig(FIG/f'FigG01_Convergencia_MaxRel_L{safe}.pdf'); plt.close()
    plt.figure(figsize=(9,5.5))
    for N in basis[:-1]:
        s=df[df.N_G==N]; plt.plot(s.nivel,s.ErroRel_vs_ref,marker='o',label=f'N_G={N}')
    plt.yscale('log'); plt.xlabel('Nível'); plt.ylabel('Erro relativo vs maior base'); plt.xticks(range(1,N_STATES+1)); plt.title(f'Convergência por nível em L={L}'); plt.grid(which='both',alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(FIG/f'FigG02_Convergencia_por_Nivel_L{safe}.png',dpi=300); plt.savefig(FIG/f'FigG02_Convergencia_por_Nivel_L{safe}.pdf'); plt.close()
    return df,ds,dsu,diag

def integrate(res,basis):
    all_df=pd.concat([r[0] for r in res],ignore_index=True); all_sum=pd.concat([r[1] for r in res],ignore_index=True); all_succ=pd.concat([r[2] for r in res],ignore_index=True)
    diags=[r[3] for r in res if r[3] is not None]
    all_df.to_csv(OUT/'G_Tabela_Completa_por_Nivel.csv',index=False); all_sum.to_csv(OUT/'G_Tabela_Resumo_Convergencia.csv',index=False); all_succ.to_csv(OUT/'G_Tabela_Variacoes_Sucessivas.csv',index=False); pd.DataFrame(diags).to_csv(OUT/'G_Diagnostico_NG400.csv',index=False)
    plt.figure(figsize=(8,5)); Nref=max(basis)
    for L in L_VALUES:
        s=all_sum[(all_sum.L==L)&(all_sum.N_G!=Nref)]; plt.plot(s.N_G,s.erro_rel_max_vs_ref,marker='o',label=f'L={L}')
    plt.yscale('log'); plt.xlabel(r'$N_G$'); plt.ylabel('Erro relativo máximo vs maior base'); plt.title('Experimento G — convergência da base de Galerkin'); plt.grid(which='both',alpha=.3); plt.legend(); plt.tight_layout(); plt.savefig(FIG/'FigG03_Comparacao_L3_L4.png',dpi=300); plt.savefig(FIG/'FigG03_Comparacao_L3_L4.pdf'); plt.close()
    summary={'experiment':'G_Galerkin_convergence','physical_parameters':{'beta':BETA,'sigma':SIGMA,'k':K,'Lambda':LAMBDA,'n_states':N_STATES},'domains':L_VALUES,'basis_sizes':basis,'N_G_reference':Nref,'diagnostic_NG400':diags,'note':'Convergência em N_G testa o problema finito [0,L]; erro vs Airy também contém truncamento de domínio.'}
    (OUT/'G_Resumo_Final.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['EXPERIMENTO G — CONVERGÊNCIA DO GALERKIN EM N_G','='*70,f'Bases: {basis}',f'Referência interna: N_G={Nref}','']
    for d in diags: lines.append(f"L={d['L']}: erro rel médio={d['erro_rel_medio']:.3e}; erro rel máximo={d['erro_rel_max']:.3e}; erro abs máximo={d['erro_abs_max']:.3e}")
    lines += ['','Interpretação: se N_G=400 muda negligivelmente ao ampliar a base, então N_G=400 está convergido para os 10 primeiros estados.','Não confundir convergência de base com convergência de domínio.']
    (OUT/'LEIA_ME_RESULTADOS_G.txt').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'+'='*92); print('EXPERIMENTO G CONCLUÍDO'); print('='*92); print(pd.DataFrame(diags).to_string(index=False)); print('\nResultados:',OUT)

def smoke_test():
    print('SMOKE TEST — NÃO USAR NO ARTIGO')
    for L in [3.0,4.0]:
        for N in [20,30,40]:
            E,t=galerkin_energies(N,L,n_states=3); print(f'L={L} | N_G={N} | E1={E[0]:.8f} | E3={E[-1]:.8f} | t={t:.4f}s')

def main():
    ap=argparse.ArgumentParser(description='Experimento G — convergência de Galerkin em N_G.')
    ap.add_argument('--extended',action='store_true',help='Usa N_G até 800; recomendado para o artigo.')
    ap.add_argument('--smoke',action='store_true',help='Teste rápido.')
    args=ap.parse_args()
    if args.smoke: smoke_test(); return
    basis=BASIS_EXTENDED if args.extended else BASIS_STANDARD
    print('EXPERIMENTO G — CONVERGÊNCIA DO GALERKIN'); print('Domínios:',L_VALUES,'| Bases:',basis,'| Referência:',max(basis))
    res=[run_domain(L,basis) for L in L_VALUES]; integrate(res,basis)

if __name__=='__main__': main()
