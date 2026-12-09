"""Etapa VII: auditoria retrospectiva e viabilidade de certificação nodal.
Não certifica autofunções contínuas. Sem PyTorch, sem treinamento.
"""
from __future__ import annotations
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent

def load_input(path):
    with zipfile.ZipFile(path) as z:
        def read(name):
            opts=[f for f in z.namelist() if f.endswith('/'+name) or f==name]
            if len(opts)!=1:raise ValueError(f'Esperado exatamente um {name}; encontrado {opts}')
            with z.open(opts[0]) as f:return pd.read_csv(f)
        metrics=read('VI_metricas.csv'); roots=read('VI_raizes.csv')
        report_path=[x for x in z.namelist() if x.endswith('VI_relatorio.json')]
        report=json.loads(z.read(report_path[0])) if report_path else {}
    return metrics,roots,report

def assert_unique(df,keys,label):
    if df.duplicated(keys).any():raise ValueError(f'Duplicatas em {label}: {keys}')

def greedy_match(a,b,dist):
    """Correspondência unívoca aproximada sem alegação de raiz exata."""
    a=np.sort(np.asarray(a,float));b=np.sort(np.asarray(b,float));pairs=[];used=set()
    for v in a:
        options=[(abs(v-w),j) for j,w in enumerate(b) if j not in used and abs(v-w)<=dist]
        if options:
            d,j=min(options);used.add(j);pairs.append(d)
    return len(pairs),len(a),len(b),max(pairs) if pairs else np.nan

def compute(metrics,roots,selected_grid, threshold, domain, step_factor):
    m=metrics[metrics.grid==selected_grid].copy()
    if m.empty:raise ValueError('Malha escolhida ausente: '+str(selected_grid))
    rows=[];stability=[]
    grids=sorted(metrics.grid.unique())
    reference=grids[-1]
    cutoff_values=sorted(roots.cutoff.unique())
    for _,r in m.iterrows():
        run=str(r.run);state=int(r.state)
        e0=float(r.abs_err_max_vs_Galerkin);e1=float(r.derivative_error_max_vs_Galerkin)

        nref=int(r.expected_nodes)
        actual=int(r.nodes_cutoff_1e4)
        local=roots[(roots.run==run)&(roots.grid==selected_grid)&(roots.state==state)]
        ref=local[np.isclose(local.cutoff,threshold)]
        normpos=np.sort(ref.root_x.to_numpy(float))
        counts={f'count_{x:.0e}':int(np.isclose(local.cutoff,x).sum()) for x in cutoff_values}


        rows.append(dict(run=run,state=state,grid=selected_grid,
            expected_nodes=nref,nodes_saved_1e4=actual,threshold=threshold,
            roots_at_threshold=len(normpos),retrospective_max_error_sample=e0,
            retrospective_max_derivative_error_sample=e1,
            relative_scale_e0_vs_L2=e0/max(float(r.L2_error),1e-15),
            rho_over_gap_empirical=float(r.residual_over_gap_indicator),
            **counts,rigorous_e0_available=False,rigorous_e1_available=False,
            certified_zero_count=0,certification_status='NOT_CERTIFIED'))
        for g in grids:
            y=roots[(roots.run==run)&(roots.grid==g)&(roots.state==state)]
            if y.empty and len(normpos)==0: continue
            comp=y[np.isclose(y.cutoff,threshold)]
            xx=comp.root_x.to_numpy(float)
            dist=step_factor*domain/(min(g,reference)-1)
            matched,na,nb,maxdev=greedy_match(normpos,xx,dist)
            stability.append(dict(run=run,state=state,baseline_grid=selected_grid,comparison_grid=int(g),
              cutoff=threshold,matching_distance=dist,n_roots_baseline=na,n_roots_comparison=nb,
              matched_roots=matched,fraction_baseline_matched=matched/na if na else (1. if nb==0 else 0.),
              count_agrees=bool(na==nb),max_matched_distance=maxdev,
              interpretation='EMPIRICAL_GRID_STABILITY_ONLY'))
    return pd.DataFrame(rows),pd.DataFrame(stability)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',default=str(ROOT/'entrada'/'resultados_VI.zip'))
    p.add_argument('--output',default=str(ROOT/'resultados_VII'))
    p.add_argument('--preset',choices=['smoke','full'],default='full')
    args=p.parse_args()
    metrics,roots,rvi=load_input(args.input)
    keys=['run','grid','state'];assert_unique(metrics,keys,'VI_metricas')
    required={'run','grid','state','abs_err_max_vs_Galerkin','derivative_error_max_vs_Galerkin','L2_error','nodes_cutoff_1e4','expected_nodes','residual_over_gap_indicator'}
    if required-set(metrics.columns):raise ValueError('Colunas ausentes: '+str(required-set(metrics.columns)))
    if (metrics[['L2_error','abs_err_max_vs_Galerkin','derivative_error_max_vs_Galerkin']]<0).any().any():raise ValueError('Erros negativos')
    if not {'run','grid','state','cutoff','root_x'}.issubset(roots.columns):raise ValueError('VI_raizes colunas incompatíveis')
    if not roots.root_x.between(0,4).all():raise ValueError('Raízes fora de [0,4]')
    grid=int(metrics.grid.max());cutoff=1e-4
    m,s=compute(metrics,roots,grid,cutoff,4.,2.)
    if args.preset=='smoke':
       selected=sorted(m.run.unique())[:2]
       m=m[m.run.isin(selected)];s=s[s.run.isin(selected)]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    m.to_csv(out/'VII_viabilidade_por_estado.csv',index=False)
    s.to_csv(out/'VII_persistencia_entre_malhas.csv',index=False)

    ccols=[x for x in m.columns if x.startswith('count_')]
    summary=[]
    for run,grp in m.groupby('run'):
       nodal_consistent=(grp[ccols].nunique(axis=1)==1)
       summary.append(dict(run=run,states=len(grp),states_same_count_all_thresholds=int(nodal_consistent.sum()),
        states_count_expected_1e4=int((grp.nodes_saved_1e4==grp.expected_nodes).sum()),
        max_sampled_e0=float(grp.retrospective_max_error_sample.max()),
        max_sampled_e1=float(grp.retrospective_max_derivative_error_sample.max()),
        rigorous_certificates=0))
    pd.DataFrame(summary).to_csv(out/'VII_resumo_por_modelo.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for run,grp in m.groupby('run'):
       axs[0].scatter(grp.state,grp.retrospective_max_error_sample,label=run,s=15,alpha=.75)
    axs[0].set_yscale('log');axs[0].set_xlabel('Estado');axs[0].set_ylabel('Max erro discreto contra Galerkin');axs[0].set_title('Envelope retrospectivo (NÃO certificado)')
    axs[1].bar([i for i in range(len(summary))],[x['states_same_count_all_thresholds'] for x in summary])
    axs[1].set_xticks(range(len(summary)),[x['run'] for x in summary],rotation=75,ha='right',fontsize=7)
    axs[1].set_ylabel('Estados estáveis entre limiares');axs[1].set_title('Robustez empírica à regra de contagem')
    fig.tight_layout();fig.savefig(out/'VII_diagnosticos.png',dpi=180);plt.close(fig)
    notes={
      'execution':args.preset,'states_analyzed':int(len(m)),'input':Path(args.input).name,
      'selected_grid':grid,'selected_threshold':cutoff,
      'reference':'Galerkin truncado de VI no domínio [0,4], sem fechamento rigoroso do erro de referência',
      'certification_result':'NO_MATHEMATICAL_CERTIFICATES_PRODUCED',
      'reason':'CSV de VI fornece máximos amostrados contra referência aproximada, sem controle entre nós, nem enclausuramento espectral ou de residual; não contém perfis e derivadas pontuais para localizar intervalos certificados.',
      'theorem_conditions':['Um limite verdadeiro epsilon0 >= sup_x |u_neural-u_exact| (com fase/sinal fixados)',
        'Um limite verdadeiro epsilon1 >= sup_x |u_neural_prime-u_exact_prime|',
        'Existência: valores neurais nas extremidades de sinais opostos e módulo > epsilon0',
        'Unicidade: derivada neural mantém sinal e |u_neural_prime|>epsilon1 em todo intervalo',
        'Exclusão: |u_neural|>epsilon0 em todo subintervalo sem raízes'],
      'not_theorems':['rho/gap discreto não é cota de erro','resíduos por diferenças finitas não são enclausuramentos rigorosos',
          'estabilidade entre malhas não prova existência nem unicidade de zero','max de erro em malha não é norma L-infinito contínua'],
      'next_requirements':['reconstruir perfis e derivadas nas regiões críticas',
       'obter limites validados para autovalores e autofunções ou representar rigorosamente erro da referência',
       'usar interval arithmetic ou cotas analíticas que cubram o domínio contínuo',
       'comparar com um baseline reconhecido de localização de zeros'],
      'source_report_status':rvi.get('theoretical_status','unknown')}
    (out/'VII_relatorio.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Etapa VII concluída:',out, 'estados:',len(m),'modelos:',m.run.nunique())
    print('Status: NÃO foram emitidos certificados matemáticos; veja VII_relatorio.json')
if __name__=='__main__':main()
