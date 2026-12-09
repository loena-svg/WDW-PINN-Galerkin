#!/usr/bin/env python3
"""WDW Etapa V: validacao diagnostica externa por semente. Sem treinamento de PINNs."""
from pathlib import Path
import argparse, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

HERE=Path(__file__).resolve().parent
FEATURES={
    "A_energia":["log_energy"],
    "B_residuo_gap":["log_rho_gap"],
    "C_combinado_sem_nos":["log_energy","log_rho_gap"],
    "D_combinado_com_nos":["log_energy","log_rho_gap","nodal_discordance"]
}
def collect(input_dir):
    path=input_dir/"IV_III_por_estado.csv"
    if not path.exists():
        raise FileNotFoundError(f"Ausente: {path}. Use o ZIP com os dados fornecidos ou --input DIRETORIO")
    d=pd.read_csv(path)
    required=["method","seed","state","L2","energy_abs_error","rho_over_gap","nodes","expected_nodes"]
    missing=[k for k in required if k not in d.columns]
    if missing: raise ValueError("Colunas ausentes: "+str(missing))
    d=d.copy()
    for c in ("L2","energy_abs_error","rho_over_gap","nodes","expected_nodes"):
        d[c]=pd.to_numeric(d[c],errors="coerce")
    d["log_energy"]=np.log10(d["energy_abs_error"].clip(lower=1e-14))
    d["log_rho_gap"]=np.log10(d["rho_over_gap"].clip(lower=1e-14))
    d["nodal_discordance"]=(d["nodes"]!=d["expected_nodes"]).astype(int)
    d["seed"]=d["seed"].astype(str)
    d["run"]=d["method"].astype(str)+"_"+d["seed"]
    d=d.replace([np.inf,-np.inf],np.nan)
    assert len(d)==60, f"Esperados 60 estados, obtidos {len(d)}"
    assert len(d["run"].unique())==6, "Esperados 6 treinamentos"
    assert len(d["seed"].unique())==3, "Esperadas 3 sementes pareadas"
    assert d["L2"].notna().all() and (d["L2"]>=0).all()
    return d

def model_fit(train, test, features, target):
    Xtr=train[features].to_numpy(dtype=float)
    Xte=test[features].to_numpy(dtype=float)
    y=train[target].to_numpy(dtype=int)
    if len(np.unique(y))<2:
        return np.full(len(test),float(y[0])), "train_single_class"
    clf=make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=0.5,max_iter=3000,class_weight="balanced"))
    clf.fit(Xtr,y)
    return clf.predict_proba(Xte)[:,1],"ok"

def metrics(y,score):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    predicted=(score>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    return dict(n=len(y), positives=int(y.sum()),roc_auc=float(roc_auc_score(y,score)) if len(np.unique(y))==2 else None,
      average_precision=float(average_precision_score(y,score)) if y.sum()>0 else None,
      balanced_accuracy=float(balanced_accuracy_score(y,predicted)) if len(np.unique(y))==2 else None,
      brier=float(brier_score_loss(y,score)),
      TP=int(tp),FP=int(fp),TN=int(tn),FN=int(fn))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,default=HERE/"entrada"/"resultados_IV")
    parser.add_argument("--output",type=Path,default=HERE/"resultados_V")
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    d=collect(args.input.resolve())
    d.to_csv(out/"V_dados_e_criterios.csv",index=False)
    allpred=[]
    for threshold in (0.0005,0.001,0.002,0.003):
        d["reference_bad"]=(d["L2"]>threshold).astype(int)
        for seed in sorted(d.seed.unique()):
            train=d[d.seed!=seed];test=d[d.seed==seed]
            for name,features in FEATURES.items():
                scores,status=model_fit(train,test,features,"reference_bad")
                for (_,r),score in zip(test.iterrows(),scores):
                    allpred.append(dict(threshold_L2=threshold,fold_test_seed=seed,method=r["method"],
                       state=int(r["state"]),run=r["run"],L2=float(r["L2"]),reference_bad=int(r["reference_bad"]),
                       diagnostic=name, score=float(score), fit_status=status))
    pred=pd.DataFrame(allpred)
    pred.to_csv(out/"V_predicoes_fora_da_semente.csv",index=False)
    reports=[]
    for (thr,name),g in pred.groupby(["threshold_L2","diagnostic"]):
        reports.append(dict(threshold_L2=thr,diagnostic=name,split="pooled_3_seeds",**metrics(g.reference_bad,g.score)))
        for seed,gs in g.groupby("fold_test_seed"):
            reports.append(dict(threshold_L2=thr,diagnostic=name,split=f"heldout_{seed}",**metrics(gs.reference_bad,gs.score)))
    rep=pd.DataFrame(reports)
    rep.to_csv(out/"V_metricas_por_metodo_e_fold.csv",index=False)
    piv=rep[rep.split=="pooled_3_seeds"].pivot(index="threshold_L2",columns="diagnostic",values="roc_auc")
    piv.to_csv(out/"V_comparativo_auc.csv")
    fig,ax=plt.subplots(figsize=(9,5))
    for col in piv:
        ax.plot(piv.index,piv[col],marker="o",label=col)
    ax.set(xlabel="Limiar externo de erro L2",ylabel="AUROC em predicoes leave-one-seed-out",ylim=(0,1.03))
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(out/"V_comparacao_AUROC.png",dpi=200);plt.close(fig)

    tab=d.groupby(["method","nodal_discordance"])["L2"].agg(["size","median","mean","max"]).reset_index()
    tab.to_csv(out/"V_nos_vs_erro_L2.csv",index=False)

    summaries=[]
    for thr in sorted(pred.threshold_L2.unique()):
        block=rep[(rep.threshold_L2==thr)&(rep.split=="pooled_3_seeds")].set_index("diagnostic")
        a=block.loc["B_residuo_gap","roc_auc"];b=block.loc["D_combinado_com_nos","roc_auc"]

        per_seed=[]
        for seed in sorted(d.seed.unique()):
            rr=rep[(rep.threshold_L2==thr)&(rep.split==f"heldout_{seed}")].set_index("diagnostic")
            try: per_seed.append(float(rr.loc["D_combinado_com_nos","roc_auc"]-rr.loc["B_residuo_gap","roc_auc"]))
            except: per_seed.append(None)
        summaries.append(dict(threshold_L2=thr,delta_auc_combined_vs_residual=(float(b-a) if pd.notna(a) and pd.notna(b) else None),
                              delta_auc_fold_by_seed=per_seed,
                              consistent_positive_on_all_three_seeds=all(v is not None and np.isfinite(v) and v>0 for v in per_seed)))
    limitations=[
       "A classificacao externa é baseada no erro L2 contra Galerkin; é independente da contagem nodal, mas usa Galerkin como referencia e nao é referencia experimental.",
       "Rho/gap é um indicador empirico normalizado, nao certificado de erro em autofuncoes.",
       "Tres sementes apenas: avaliacao exploratoria, sem afirmacao de significancia estatistica.",
       "Os dez estados dentro de uma execucao compartilham treinamento; nao considerar 60 observacoes independentes.",
       "Os limiares L2 sao analises de sensibilidade predefinidas; nenhuma certificacao fisica de 'falha modal'.",
       "Contagem nodal depende do limiar utilizado no Experimento III e pode ser instavel a pequenas oscilacoes.",
       "Comparacao de classificadores nao demonstra por si so originalidade matematica nem generalizacao a outras equacoes."
    ]
    report={"title":"WDW Etapa V - validacao de diagnosticos",
            "reference":"L2 em relacao a Galerkin (nao contagem nodal)",
            "cross_validation":"leave-one-seed-out: cada fold retira ambas as parametrizacoes da mesma semente",
            "models":FEATURES,"comparisons":summaries,"limitations":limitations,
            "dataset":{"states":len(d),"runs":int(d.run.nunique()),"seeds":int(d.seed.nunique())}}
    (out/"V_relatorio.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
    readme="""RESULTADOS DA ETAPA V

V_predicoes_fora_da_semente.csv: probabilidades previstas apenas na semente não utilizada no ajuste.
V_metricas_por_metodo_e_fold.csv: AUROC, Average Precision, acuracia balanceada, Brier e matriz de confusão.
V_comparativo_auc.csv: AUROC agregado de previsões fora da semente.
V_nos_vs_erro_L2.csv: descritiva, sem tratar nós como alvo de verdade.
V_relatorio.json: limitações obrigatórias de interpretação.

IMPORTANTE: Não afirmar superioridade ou método novo somente porque AUROC aumenta.
Não usar resultados de treino (in-sample) como avaliação externa.
"""
    (out/"LEIA_PRIMEIRO.txt").write_text(readme,encoding="utf8")
    print("Etapa V concluida:",out)
    print("Amostras:",len(d),"execucoes:",d.run.nunique())
    print(rep[rep.split=="pooled_3_seeds"][["threshold_L2","diagnostic","roc_auc","average_precision","balanced_accuracy"]].to_string(index=False))
    print("Aviso: empirico, 3 sementes, sem certificacao matematica.")
if __name__=="__main__":
    main()
