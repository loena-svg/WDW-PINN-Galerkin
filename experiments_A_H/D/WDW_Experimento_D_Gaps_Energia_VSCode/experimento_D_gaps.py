from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def norm_name(s: str) -> str:
    s = str(s).strip().lower()
    repl = {
        'á':'a','à':'a','ã':'a','â':'a','é':'e','ê':'e','í':'i','ó':'o','ô':'o','õ':'o','ú':'u','ç':'c','λ':'lambda'
    }
    for a,b in repl.items(): s=s.replace(a,b)
    return re.sub(r'[^a-z0-9]+','_',s).strip('_')


def choose_col(df, candidates):
    mapping={norm_name(c):c for c in df.columns}
    for cand in candidates:
        if cand in mapping: return mapping[cand]
    for cand in candidates:
        for n,orig in mapping.items():
            if cand in n: return orig
    return None


def relerr(a,b):
    a=np.asarray(a,float); b=np.asarray(b,float)
    out=np.full_like(a,np.nan,float)
    m=np.abs(b)>1e-14
    out[m]=np.abs(a[m]-b[m])/np.abs(b[m])
    return out

LEVEL_CANDS=['nivel','estado','level','n']
K_CANDS=['k']
LAMBDA_CANDS=['lambda','lam']
LDOM_CANDS=['l','ldom','dominio','domain','domain_size']
METHOD_CANDS={
    'Analitico':['e_analitico','energia_analitica','energia_analitico','analitico','analytical','eanalitico','energy_analytical'],
    'Galerkin':['e_galerkin','energia_galerkin','galerkin','egalerkin','energy_galerkin'],
    'RN':['e_rn','energia_rn','rn','rede_neural','supervisionada','ern','energy_rn'],
    'PINN':['e_pinn','energia_pinn','pinn','epinn','energy_pinn']
}

LIKELY_NAMES={
 'A':['A_Tabela_energias.csv','Tabela_completa_120_energias.csv','Tabela_completa_energias.csv'],
 'B':['B_Tabela_energias.csv','Tabela_completa_energias.csv','Energias_Experimento_B.csv','Tabela_energias_Experimento_B.csv'],
 'C':['C1_Tabela_energias_medium.csv','C1_Tabela_energias_high.csv','C1_Tabela_energias.csv']
}


def inspect_csv(path: Path):
    try: df=pd.read_csv(path,nrows=8)
    except Exception: return None
    nn={norm_name(c) for c in df.columns}
    has_level=any(x in nn for x in LEVEL_CANDS)
    has_energy=any(('energia' in x or x in ['analitico','galerkin','pinn','rn','e_analitico','e_galerkin','e_pinn','e_rn']) for x in nn)
    return df if has_level and has_energy else None


def score_file(path: Path, exp: str):
    name=path.name.lower(); full=str(path).lower(); s=0
    for i,w in enumerate(LIKELY_NAMES[exp]):
        if path.name==w: s += 100-5*i
    if 'energia' in name or 'energ' in name: s+=20
    if f'experimento_{exp.lower()}' in full or f'resultados_experimento_{exp.lower()}' in full: s+=30
    if exp=='A' and '120' in name: s+=15
    if exp=='B' and 'converg' in full: s+=10
    if exp=='C' and 'c1' in name: s+=25
    return s


def discover_energy_csv(root: Path, exp: str, explicit=None):
    if explicit:
        p=Path(explicit).expanduser().resolve()
        if not p.exists(): raise FileNotFoundError(p)
        return p
    cand=[]
    for p in root.rglob('*.csv'):
        if 'resultados_experimento_D' in str(p): continue
        if inspect_csv(p) is not None: cand.append((score_file(p,exp),p))
    cand.sort(key=lambda x:x[0],reverse=True)
    return cand[0][1] if cand and cand[0][0]>0 else None


def standardize(path: Path, exp: str):
    df=pd.read_csv(path)
    c_level=choose_col(df,LEVEL_CANDS)
    if c_level is None: raise ValueError('coluna de nível não encontrada')
    out=pd.DataFrame(index=df.index)
    out['Experimento']=exp
    out['Fonte']=path.name
    out['nivel']=pd.to_numeric(df[c_level],errors='coerce').astype('Int64')
    ck=choose_col(df,K_CANDS); clam=choose_col(df,LAMBDA_CANDS); cL=choose_col(df,LDOM_CANDS)
    out['k']=pd.to_numeric(df[ck],errors='coerce') if ck else np.nan
    out['Lambda']=pd.to_numeric(df[clam],errors='coerce') if clam else np.nan
    out['L']=pd.to_numeric(df[cL],errors='coerce') if cL else np.nan
    for m,cands in METHOD_CANDS.items():
        c=choose_col(df,cands)
        if c is not None: out[m]=pd.to_numeric(df[c],errors='coerce')
    if exp in ['B','C']:
        out['k']=out['k'].fillna(-1)
        out['Lambda']=out['Lambda'].fillna(-1.0)
    if exp=='C': out['L']=out['L'].fillna(4.0)
    out=out.dropna(subset=['nivel']).copy(); out['nivel']=out['nivel'].astype(int)
    if len([m for m in METHOD_CANDS if m in out.columns])<2: raise ValueError('menos de 2 métodos reconhecidos')
    return out


def calculate_gaps(df):
    methods=[m for m in METHOD_CANDS if m in df.columns]
    group_cols=['Experimento']+[c for c in ['k','Lambda','L'] if c in df.columns and df[c].notna().any()]
    allrows=[]; adj=[]
    for keys,g in df.groupby(group_cols,dropna=False):
        if not isinstance(keys,tuple): keys=(keys,)
        meta=dict(zip(group_cols,keys))
        g=g.sort_values('nivel').drop_duplicates('nivel')
        levels=g['nivel'].to_numpy(int)
        em={m:dict(zip(g['nivel'].astype(int),g[m].astype(float))) for m in methods}
        for i,j in combinations(levels,2):
            row={**meta,'i':int(i),'j':int(j),'gap':f'E{j}-E{i}','adjacente':bool(j==i+1)}
            for m in methods:
                ei,ej=em[m].get(int(i),np.nan),em[m].get(int(j),np.nan)
                row[f'Delta_{m}']=ej-ei if np.isfinite(ei) and np.isfinite(ej) else np.nan
            if 'Analitico' in methods:
                ref=row['Delta_Analitico']
                for m in methods:
                    if m=='Analitico': continue
                    val=row.get(f'Delta_{m}',np.nan)
                    if np.isfinite(val) and np.isfinite(ref):
                        row[f'ErroAbs_{m}_Analitico']=abs(val-ref)
                        row[f'ErroRel_{m}_Analitico']=abs(val-ref)/abs(ref) if abs(ref)>1e-14 else np.nan
            if 'Galerkin' in methods:
                ref=row['Delta_Galerkin']
                for m in methods:
                    if m=='Galerkin': continue
                    val=row.get(f'Delta_{m}',np.nan)
                    if np.isfinite(val) and np.isfinite(ref):
                        row[f'ErroAbs_{m}_Galerkin']=abs(val-ref)
                        row[f'ErroRel_{m}_Galerkin']=abs(val-ref)/abs(ref) if abs(ref)>1e-14 else np.nan
            allrows.append(row)
            if j==i+1: adj.append(row.copy())
    return pd.DataFrame(allrows),pd.DataFrame(adj)


def energy_summary(df):
    rows=[]
    for exp,sub in df.groupby('Experimento'):
        for m in [x for x in METHOD_CANDS if x in sub.columns]:
            if m!='Analitico' and 'Analitico' in sub.columns:
                mask=sub[m].notna() & sub['Analitico'].notna() & (sub['Analitico'].abs()>1e-14)
                if mask.any():
                    er=((sub.loc[mask,m]-sub.loc[mask,'Analitico']).abs()/sub.loc[mask,'Analitico'].abs())
                    rows.append([exp,'Energia_absoluta',f'{m}_vs_Analitico',len(er),er.mean(),er.median(),er.max()])
            if m!='Galerkin' and 'Galerkin' in sub.columns:
                mask=sub[m].notna() & sub['Galerkin'].notna() & (sub['Galerkin'].abs()>1e-14)
                if mask.any():
                    er=((sub.loc[mask,m]-sub.loc[mask,'Galerkin']).abs()/sub.loc[mask,'Galerkin'].abs())
                    rows.append([exp,'Energia_absoluta',f'{m}_vs_Galerkin',len(er),er.mean(),er.median(),er.max()])
    return pd.DataFrame(rows,columns=['Experimento','Quantidade','Comparacao','N','ErroRel_medio','ErroRel_mediano','ErroRel_max'])


def gap_summary(gaps,name):
    rows=[]
    for exp,sub in gaps.groupby('Experimento'):
        for c in [x for x in sub.columns if x.startswith('ErroRel_')]:
            v=pd.to_numeric(sub[c],errors='coerce').dropna()
            if len(v):
                comp=c.replace('ErroRel_','').replace('_Analitico','_vs_Analitico').replace('_Galerkin','_vs_Galerkin')
                rows.append([exp,name,comp,len(v),v.mean(),v.median(),v.max()])
    return pd.DataFrame(rows,columns=['Experimento','Quantidade','Comparacao','N','ErroRel_medio','ErroRel_mediano','ErroRel_max'])


def hypothesis(abs_s,adj_s,all_s):
    allsum=pd.concat([abs_s,adj_s,all_s],ignore_index=True)
    rows=[]
    for (exp,comp),g in allsum.groupby(['Experimento','Comparacao']):
        d={r['Quantidade']:r for _,r in g.iterrows()}
        if 'Energia_absoluta' not in d: continue
        ea=d['Energia_absoluta']['ErroRel_medio']
        for q in ['Gap_adjacente','Todos_os_gaps']:
            if q in d:
                eg=d[q]['ErroRel_medio']
                rows.append([exp,comp,q,ea,eg,eg/ea if ea>0 else np.nan,eg<ea])
    return pd.DataFrame(rows,columns=['Experimento','Comparacao','Tipo_gap','ErroRel_medio_energia','ErroRel_medio_gap','Razao_gap_sobre_energia','Gap_mais_preciso'])


def k_invariance(gaps):
    if 'k' not in gaps.columns or gaps['k'].nunique(dropna=True)<2: return pd.DataFrame()
    rows=[]; dcols=[c for c in gaps.columns if c.startswith('Delta_')]
    gcols=['Experimento','Lambda','i','j','gap']+(['L'] if 'L' in gaps.columns else [])
    for keys,g in gaps.groupby(gcols,dropna=False):
        if g['k'].nunique(dropna=True)<2: continue
        if not isinstance(keys,tuple): keys=(keys,)
        meta=dict(zip(gcols,keys))
        for c in dcols:
            vals=pd.to_numeric(g[c],errors='coerce').dropna()
            if len(vals)<2: continue
            mu=vals.mean(); rr=(vals.max()-vals.min())/abs(mu) if abs(mu)>1e-14 else np.nan
            rows.append({**meta,'Metodo':c.replace('Delta_',''),'n_k':len(vals),'Delta_medio':mu,'Delta_std':vals.std(ddof=0),'Delta_range':vals.max()-vals.min(),'Delta_rel_range':rr})
    return pd.DataFrame(rows)


def figures(out,all_g,adj_g,hyp,kinv):
    f=out/'figuras'; f.mkdir(exist_ok=True)
    a=adj_g[(adj_g.get('Experimento')=='A')]
    if len(a) and 'k' in a and 'Lambda' in a:
        a=a[(a['k']==-1)&(a['Lambda']==-15)].sort_values('i')
    if len(a):
        plt.figure(figsize=(9,5.5)); x=np.arange(len(a))
        for c in ['Delta_Analitico','Delta_Galerkin','Delta_RN','Delta_PINN']:
            if c in a and a[c].notna().any(): plt.plot(x,a[c],marker='o',label=c.replace('Delta_',''))
        plt.xticks(x,a['gap'],rotation=45); plt.ylabel('Delta E'); plt.xlabel('Transição adjacente'); plt.grid(True); plt.legend(); plt.tight_layout()
        plt.savefig(f/'FigD01_Gaps_Adjacentes_A_caso_principal.png',dpi=250); plt.close()
    if len(hyp):
        h=hyp[hyp['Comparacao'].str.startswith('PINN_')]
        if len(h):
            labels=h['Experimento']+' | '+h['Comparacao']+' | '+h['Tipo_gap']
            plt.figure(figsize=(11,5.8)); x=np.arange(len(h)); plt.bar(x,h['Razao_gap_sobre_energia']); plt.axhline(1,ls='--')
            plt.xticks(x,labels,rotation=70,ha='right'); plt.ylabel('erro médio gap / erro médio energia'); plt.tight_layout()
            plt.savefig(f/'FigD02_Razao_ErroGap_ErroEnergia.png',dpi=250); plt.close()
    if len(kinv):
        h=kinv[(kinv['Experimento']=='A') & kinv['Metodo'].isin(['Analitico','Galerkin','PINN'])]
        if len(h):
            s=h.groupby('Metodo')['Delta_rel_range'].mean().sort_values()
            plt.figure(figsize=(8,5)); plt.bar(s.index,np.maximum(s.values,1e-18)); plt.yscale('log'); plt.ylabel('média do range relativo entre k'); plt.tight_layout()
            plt.savefig(f/'FigD03_Invariancia_k.png',dpi=250); plt.close()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default='..')
    ap.add_argument('--a-csv'); ap.add_argument('--b-csv'); ap.add_argument('--c-csv')
    ap.add_argument('--output',default='resultados_experimento_D')
    args=ap.parse_args()
    root=Path(args.root).expanduser().resolve(); out=Path(args.output).expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    paths={e:discover_energy_csv(root,e,explicit) for e,explicit in [('A',args.a_csv),('B',args.b_csv),('C',args.c_csv)]}
    print('Fontes:',paths)
    tabs=[]
    for e,p in paths.items():
        if p:
            try: tabs.append(standardize(p,e))
            except Exception as exc: print(f'[AVISO] {e}: {exc}')
    if not tabs: raise RuntimeError('Nenhum CSV de energias reconhecido. Use --a-csv/--b-csv/--c-csv.')
    E=pd.concat(tabs,ignore_index=True,sort=False); E.to_csv(out/'D_Energias_padronizadas.csv',index=False)
    G,A=calculate_gaps(E); G.to_csv(out/'D_Todos_os_gaps.csv',index=False); A.to_csv(out/'D_Gaps_adjacentes.csv',index=False)
    sE=energy_summary(E); sA=gap_summary(A,'Gap_adjacente'); sG=gap_summary(G,'Todos_os_gaps')
    S=pd.concat([sE,sA,sG],ignore_index=True); S.to_csv(out/'D_Resumo_erros_energia_e_gaps.csv',index=False)
    H=hypothesis(sE,sA,sG); H.to_csv(out/'D_Teste_hipotese_gaps_mais_precisos.csv',index=False)
    K=k_invariance(G); K.to_csv(out/'D_Invariancia_dos_gaps_em_k.csv',index=False)
    maincase=G[(G['Experimento']=='A') & (G['k']==-1) & (G['Lambda']==-15)] if {'k','Lambda'}.issubset(G.columns) else pd.DataFrame()
    if len(maincase): maincase.to_csv(out/'D_Caso_principal_A_km1_Lambdam15.csv',index=False)
    if set(['B','C']).issubset(set(G['Experimento'].unique())) and 'L' in G.columns:
        bc=G[G['Experimento'].isin(['B','C']) & (G['L']==4.0)]
        if len(bc): bc.to_csv(out/'D_Comparacao_B_vs_C_L4.csv',index=False)
    figures(out,G,A,H,K)
    (out/'D_Resumo.json').write_text(json.dumps({'fontes':{k:v.name if v else None for k,v in paths.items()},'n_energias':len(E),'n_gaps_total':len(G),'n_gaps_adjacentes':len(A),'experimentos':sorted(E['Experimento'].unique())},indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['EXPERIMENTO D — GAPS DE ENERGIA','']
    for _,r in H.iterrows():
        lines.append(f"{r['Experimento']} | {r['Comparacao']} | {r['Tipo_gap']} | energia={r['ErroRel_medio_energia']:.6e} | gap={r['ErroRel_medio_gap']:.6e} | razão={r['Razao_gap_sobre_energia']:.6f} | gap_mais_preciso={r['Gap_mais_preciso']}")
    (out/'LEIA_ME_RESULTADOS_D.txt').write_text('\n'.join(lines),encoding='utf-8')
    print('Concluído. Saída:',out)

if __name__=='__main__':
    main()
