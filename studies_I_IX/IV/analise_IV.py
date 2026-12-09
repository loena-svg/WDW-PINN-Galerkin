"""WDW IV: auditing empirical modal residual-gap relationships; NO TRAINING."""
import argparse, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent

def read_csv(z, suffix):
    paths=[n for n in z.namelist() if n.endswith(suffix)]
    if len(paths)!=1: raise ValueError(f'Esperado um arquivo {suffix}, encontrados {paths}')
    return pd.read_csv(io.BytesIO(z.read(paths[0])))

def check_relation(df, label):

    if not {'L2','overlap_squared'}.issubset(df): return None
    overlap=np.clip(pd.to_numeric(df['overlap_squared']),0,1)
    expected=np.sqrt(np.maximum(0, 2*(1-np.sqrt(overlap))))
    actual=pd.to_numeric(df['L2'])
    return dict(source=label, n=len(df), max_abs_difference=float(np.max(np.abs(expected-actual))),
                mean_abs_difference=float(np.mean(np.abs(expected-actual))))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default=str(BASE/'entrada'))
    p.add_argument('--output',default=str(BASE/'resultados_IV'))
    args=p.parse_args(); src=Path(args.input); out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    paths={k:src/v for k,v in [('I','resultados_experimento_I.zip'),('II','saida.zip'),('III','resultados_experimento_III.zip')]}
    for k,path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f'Arquivo do experimento {k} nao encontrado: {path}')
    quality=[]
    with zipfile.ZipFile(paths['III']) as z:
        summary=read_csv(z,'III_resumo_por_execucao.csv')
        config_names=[n for n in z.namelist() if n.endswith('config.json')]
        if not config_names:raise ValueError('config.json ausente')
        cfg=json.loads(z.read(config_names[0]))
        if 'full' not in json.dumps(cfg).lower(): raise ValueError('O experimento III não parece ser o full. Verifique config.json')
        rows=[]
        for name in z.namelist():
            if not name.endswith('_metrics.npz'):continue
            stem=Path(name).stem.replace('_metrics','')
            method,seed=stem.split('_seed');seed=int(seed)
            a=np.load(io.BytesIO(z.read(name)),allow_pickle=False)
            e=np.asarray(a['E'],float);eg=np.asarray(a['EG'],float);rho=np.asarray(a['rho'],float)
            l2=np.asarray(a['L2'],float);ov=np.asarray(a['overlap'],float);nodes=np.asarray(a['nodes'],int)
            if not (len(e)==len(eg)==len(rho)==len(l2)==len(ov)==len(nodes)==10): raise ValueError(f'10 estados obrigatorios: {name}')
            if not np.all(np.isfinite(np.r_[e,eg,rho,l2,ov])): raise ValueError(f'NaN/inf: {name}')
            order=np.argsort(eg)
            if not np.array_equal(order,np.arange(len(eg))):raise ValueError(f'Galerkin fora de ordem: {name}')
            gaps=np.diff(eg);gmin=np.empty_like(eg)
            for i in range(len(eg)):
                candidates=[]
                if i: candidates.append(abs(eg[i]-eg[i-1]))
                if i<len(eg)-1: candidates.append(abs(eg[i+1]-eg[i]))
                gmin[i]=min(candidates)
            for i in range(10):
                rows.append(dict(method=method,seed=seed,state=i+1,energy=e[i],E_galerkin=eg[i],
                energy_abs_error=abs(e[i]-eg[i]), gap_galerkin=gmin[i],rho_saved=rho[i],
                rho_over_gap=(rho[i]/gmin[i]) if gmin[i] else np.nan,
                L2=l2[i],overlap_squared=ov[i],overlap_deficit=1-ov[i],nodes=nodes[i],expected_nodes=i,
                nodal_correct=int(nodes[i]==i),normalized_rho_warning='NOT_CERTIFIED'))
        III=pd.DataFrame(rows)
        quality.append(check_relation(III,'III'))
        if III.groupby(['method','seed']).size().shape[0]!=6:raise ValueError('Esperados 6 pares metodo/semente')
        summary.to_csv(out/'IV_resumo_III_original.csv',index=False)
    III.to_csv(out/'IV_III_por_estado.csv',index=False)
    pairs=[]
    for seed, group in III.groupby('seed'):
        d=group[group.method=='direct'].set_index('state');s=group[group.method=='seeded'].set_index('state')
        if len(d)!=10 or len(s)!=10: raise ValueError(f'Dados incompletos para seed {seed}')
        for state in d.index:
            pairs.append(dict(seed=seed,state=state,delta_L2_direct_minus_seeded=d.loc[state,'L2']-s.loc[state,'L2'],
                delta_rho_direct_minus_seeded=d.loc[state,'rho_saved']-s.loc[state,'rho_saved'],
                delta_nodes_correct_direct_minus_seeded=d.loc[state,'nodal_correct']-s.loc[state,'nodal_correct']))
    pd.DataFrame(pairs).to_csv(out/'IV_diferencas_pareadas_por_estado.csv',index=False)
    with zipfile.ZipFile(paths['I']) as z:
        items=[]
        for case in ['B_original','C_recuperado']:
            data=read_csv(z,case+'/I_metricas_modais.csv')
            data.insert(0,'case',case);items.append(data)
        I=pd.concat(items,ignore_index=True)
        I.to_csv(out/'IV_I_metricas_reunidas.csv',index=False)
    with zipfile.ZipFile(paths['II']) as z:
        II=read_csv(z,'II_metricas.csv'); nodal=read_csv(z,'II_sensibilidade_nodal.csv')
        roots=read_csv(z,'II_raizes_localizadas.csv')
    quality.append(check_relation(II,'II'))
    II.to_csv(out/'IV_II_metricas_reunidas.csv',index=False)
    roots.to_csv(out/'IV_II_raizes_originais.csv',index=False)
    nodal_counts=nodal.groupby(['case','grid','cutoff'],as_index=False).agg(n_correct=('correct','sum'))
    nodal_counts.to_csv(out/'IV_II_contagem_nodal_agrupada.csv',index=False)

    fine=II.loc[II['grid']==II['grid'].max(),['case','state','L2','energy']].rename(columns={'L2':'L2_fine','energy':'energy_fine'})
    resolution=II.merge(fine,on=['case','state'],validate='many_to_one')
    resolution['L2_minus_fine']=resolution['L2']-resolution['L2_fine']
    resolution['energy_minus_fine']=resolution['energy']-resolution['energy_fine']
    resolution.to_csv(out/'IV_sensibilidade_malha_II.csv',index=False)
    quality=[x for x in quality if x]
    pd.DataFrame(quality).to_csv(out/'IV_auditoria_identidade_L2_overlap.csv',index=False)

    fig,axs=plt.subplots(1,2,figsize=(11,4.5))
    for method,g in III.groupby('method'):
        axs[0].scatter(g['rho_over_gap'],g['L2'],label=method,alpha=.7)
        axs[1].scatter(g['rho_over_gap'],g['overlap_deficit'].clip(lower=1e-15),label=method,alpha=.7)
    for a in axs: a.set_xscale('log');a.set_yscale('log');a.set_xlabel('rho salvo / gap Galerkin (proxy, NAO certificado)');a.grid(True,alpha=.2);a.legend()
    axs[0].set_ylabel('Erro L2');axs[1].set_ylabel('1 - overlap²')
    fig.tight_layout();fig.savefig(out/'IV_residuo_gap_vs_erro.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5))
    for case,g in nodal_counts.groupby('case'):
        q=g[g['grid']==g['grid'].max()].sort_values('cutoff')
        ax.plot(q['cutoff'],q['n_correct'],'o-',label=case)
    ax.set_xscale('log');ax.set_ylim(0,10.5);ax.set_xlabel('Limiar relativo nodal');ax.set_ylabel('Numero de estados com nos esperados');ax.legend();ax.grid(True,alpha=.2)
    fig.tight_layout();fig.savefig(out/'IV_sensibilidade_nodal_II.png',dpi=200);plt.close(fig)

    corr={}
    for method,g in III.groupby('method'):
        valid=g[['rho_over_gap','L2']].replace([np.inf,-np.inf],np.nan).dropna()
        corr[method]={'n':len(valid),'spearman_rho_over_gap_vs_L2':float(valid.corr(method='spearman').iloc[0,1]),
         'mean_L2':float(g.L2.mean()),'mean_rho':float(g.rho_saved.mean()),'correct_nodes':int(g.nodal_correct.sum())}
    note={'input_files':{k:v.name for k,v in paths.items()},'runs_III':int(III[['method','seed']].drop_duplicates().shape[0]),
          'total_states_III':len(III),'correlations':corr,'audit_L2_overlap':quality,
          'not_certified_reasons':['rho_saved nao foi recalculado independentemente com norma do operador e condicoes de contorno',
          'o gap e aproximado por autovalores de Galerkin no dominio finito',
          'relação residual/gap é um indicador empírico e não uma cota rigorosa',
          'ausencia de comparador com metodo alternativo de certificacao'],
          'conclusion':'Estudo exploratorio de diagnosticos; por si so nao estabelece metodo original.'}
    (out/'IV_relatorio.json').write_text(json.dumps(note,indent=2,ensure_ascii=False),encoding='utf-8')
    txt=f'''ANALISE IV - AUDITORIA RESIDUAL-ESPECTRAL E NODAL\n\nEntradas: I, II, III; nenhum novo treinamento.\nTotal experimento III: {len(III)} estados em {note['runs_III']} corridas.\n\nCORRELACAO DE SPEARMAN (indicador empirico):\n'''
    for method,x in corr.items():txt+=f"{method}: rho/gap vs L2 = {x['spearman_rho_over_gap_vs_L2']:.5f}; total correto em 30 estados={x['correct_nodes']}\n"
    txt+='''\nINTERPRETACAO OBRIGATORIA:\n- O quociente rho/gap NAO e um certificado matematico.\n- A matriz de overlap e o erro L2 sao metricas matematicamente relacionadas.\n- O criterio nodal muda com o limiar; nao otimizar limiar para obter 10/10.\n- Comparacao B vs C altera varios fatores; experimento III isola apenas parametrizacao num protocolo comum.\n'''
    (out/'LEIA_PRIMEIRO_resultados.txt').write_text(txt,encoding='utf-8')
    print(txt);print('Saida em:',out.resolve())

if __name__=='__main__': main()
