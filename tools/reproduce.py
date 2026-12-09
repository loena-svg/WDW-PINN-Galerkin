"""Evaluate archived models in a separate copy; no neural training."""
import argparse, csv, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]


def compare(actual, expected):
    a, b = pd.read_csv(actual), pd.read_csv(expected)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False, 'shape or column mismatch'
    max_diff = 0.0
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = a[c].to_numpy(float), b[c].to_numpy(float)
            valid = np.isfinite(x) & np.isfinite(y)
            if valid.any():
                max_diff = max(max_diff, float(np.max(np.abs(x[valid] - y[valid]))))
            if not np.allclose(x, y, rtol=1e-7, atol=1e-10, equal_nan=True):
                return False, f'numeric mismatch: {c}; max difference so far {max_diff:.3e}'
        elif not a[c].fillna('').astype(str).equals(b[c].fillna('').astype(str)):
            return False, f'text mismatch: {c}'
    return True, f'max absolute difference {max_diff:.3e}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scope', choices=['review', 'additional', 'all'], default='review')
    ap.add_argument('--output', type=Path, default=ROOT/'runs'/'reproduction')
    args = ap.parse_args()
    out = args.output.resolve()
    if out.exists():
        ap.error('Choose a new output directory; existing results are never overwritten.')
    out.mkdir(parents=True)
    work = out/'workspace'
    work.mkdir()
    for d in ['experiments_A_H','studies_I_IX','reviewer_1']:
        shutil.copytree(ROOT/d, work/d)
    env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    status = []
    def record(name, ok, detail):
        status.append([name, 'PASS' if ok else 'FAIL', detail])
        with (out/'validation.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(['test','status','detail']);w.writerows(status)
        print(*status[-1],flush=True)
    def run(name, subdir, script, *argv):
        print('Running',name,flush=True)
        with (out/(name+'.log')).open('w',encoding='utf-8') as f:
            p=subprocess.run([sys.executable,script,*map(str,argv)],cwd=work/subdir,env=env,stdout=f,stderr=subprocess.STDOUT)
        record(name,p.returncode==0,'execution')
        return p.returncode==0
    def check(name,a,b):
        try: ok,msg=compare(a,b)
        except Exception as exc: ok,msg=False,str(exc)
        record(name,ok,msg)
    data=ROOT/'numerical_data'/'Data'; revision=data/'Revision_R1'
    if args.scope in ('review','all'):
        if run('revision_postprocess','reviewer_1','revision_postprocess.py',data,out/'postprocess'):
            for n in ['gap_absolute','packet_gram','packet_observables','packet_summary','IX_turning','tail_probability','tail_after_root']:
                check(n,out/'postprocess'/(n+'.csv'),revision/(n+'.csv'))
        if run('checkpoint_evaluation','reviewer_1','checkpoint_evaluation.py','EH',out/'EH'):
            for n in ['E_AD','H_fixed_recomputed']:
                check(n,out/'EH'/(n+'.csv'),revision/(n+'.csv'))
        if run('VIII','reviewer_1/IX','etapa_VIII.py','--preset','full'):
            for a,b in [('VIII_metricas.csv','VIII_Metrics.csv'),('VIII_raizes_Pinn.csv','VIII_PINN_roots.csv'),('VIII_referencia_Airy.csv','VIII_reference_Airy.csv')]:
                check('VIII_'+a,work/'reviewer_1/IX/resultados_VIII'/a,data/'VIII_Airy_root_matching'/b)
        if run('IX','reviewer_1/IX','etapa_IX.py','--preset','full'):
            p=work/'reviewer_1/IX/resultados_IX';a=pd.read_csv(p/'IX_caracteristicas_candidatos.csv');b=pd.read_csv(ROOT/'reviewer_1/IX/originais/resultados_IX/IX_caracteristicas_candidatos.csv');keys=['model','state','index','reference_match'];counts=(len(a),int(a.reference_match.sum()),int((a.reference_match==0).sum()))
            record('IX_candidate_labels',counts==(754,360,394) and a[keys].equals(b[keys]),str(counts))
            for n in ['IX_comparacao_global.csv','IX_predicoes_fora_modelo.csv','IX_resumo_por_estado.csv','IX_validacao_por_modelo.csv']:
                check(n,p/n,ROOT/'reviewer_1/IX/originais/resultados_IX'/n)
    if args.scope in ('additional','all'):
        ab=work/'experiments_A_H/AB';c=work/'experiments_A_H/C/resultados_experimento_C/C1_energias_medium.csv'
        run('D','experiments_A_H/D/WDW_Experimento_D_Gaps_Energia_VSCode','experimento_D_gaps.py','--a-csv',ab/'resultados_mestre_AB/A_Tabela_energias.csv','--b-csv',ab/'resultados_experimento_B_final/Tabela_energias_Experimento_B.csv','--c-csv',c,'--output',out/'D')
        run('G','experiments_A_H/G','experimento_G_galerkin.py','--extended')
        run('H','experiments_A_H/H','experimento_H_residual_independente.py','--checkpoint-dir','input_checkpoints')
        for stage,script,argv in [('I','experimento_I.py',[]),('II','experimento_II.py',[]),('IV','analise_IV.py',[]),('V','analise_V.py',[]),('VI','etapa_VI.py',['--preset','full']),('VII','etapa_VII.py',['--preset','full'])]:
            run(stage,'studies_I_IX/'+stage,script,*argv)
    return int(any(r[1]=='FAIL' for r in status))

if __name__=='__main__':
    sys.exit(main())
