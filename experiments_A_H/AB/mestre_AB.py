from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
A_DIR = BASE / "resultados_experimento_A_L1p25_otimizado"
B_DIR = BASE / "resultados_experimento_B_final"
OUT = BASE / "resultados_mestre_AB"
FIGS = OUT / "figuras"
OUT.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)


def run_script(filename: str, label: str) -> None:
    print("\n" + "=" * 100)
    print(f"INICIANDO {label}")
    print("=" * 100)
    proc = subprocess.run([sys.executable, "-u", str(BASE / filename)], cwd=BASE)
    if proc.returncode != 0:
        raise SystemExit(f"{label} terminou com código de erro {proc.returncode}.")
    print(f"{label} concluído com sucesso.")


def need(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo necessário não encontrado: {path}\n"
            "Execute A e B antes de usar --integrate-only, ou rode o mestre sem esse argumento."
        )


def integrate() -> None:
    print("\n" + "=" * 100)
    print("INTEGRAÇÃO FINAL A+B")
    print("=" * 100)

    a_energy = A_DIR / "Tabela_energias_Experimento_A.csv"
    a_level = A_DIR / "Resumo_por_nivel_Experimento_A.csv"
    a_global = A_DIR / "Resumo_global_Experimento_A.csv"
    a_time = A_DIR / "Tempos_Experimento_A.csv"
    a_val = A_DIR / "Validacao_Galerkin_Antonio_L1p25.csv"
    b_energy = B_DIR / "Tabela_energias_Experimento_B.csv"
    b_conv = B_DIR / "Resumo_convergencia_por_L.csv"
    b_time = B_DIR / "Tempos_Experimento_B.csv"

    for p in [a_energy, a_level, a_global, a_time, a_val, b_energy, b_conv, b_time]:
        need(p)

    A = pd.read_csv(a_energy)
    AL = pd.read_csv(a_level)
    AG = pd.read_csv(a_global)
    AT = pd.read_csv(a_time)
    AV = pd.read_csv(a_val)
    B = pd.read_csv(b_energy)
    BC = pd.read_csv(b_conv)
    BT = pd.read_csv(b_time)


    A.to_csv(OUT / "A_Tabela_energias.csv", index=False)
    AL.to_csv(OUT / "A_Resumo_por_nivel.csv", index=False)
    AG.to_csv(OUT / "A_Resumo_global.csv", index=False)
    AV.to_csv(OUT / "A_Validacao_Antonio.csv", index=False)
    BC.to_csv(OUT / "B_Convergencia_por_L.csv", index=False)
    B.to_csv(OUT / "B_Tabela_energias.csv", index=False)


    desenho = pd.DataFrame([
        {
            "Experimento": "A",
            "Pergunta": "A PINN conjunta escala de 3 para 10 autoestados mantendo o domínio do estudo-base?",
            "L": "1.25 fixo",
            "k": "-1, 0, 1",
            "Lambda": "-15, -10, -5, -1",
            "Estados": 10,
            "Comparacoes": "Analítico, Galerkin, RN supervisionada, PINN; validação com Antônio nos 3 primeiros níveis",
        },
        {
            "Experimento": "B",
            "Pergunta": "Como o truncamento do domínio afeta energias e robustez modal?",
            "L": "1.25, 1.5, 2, 2.5, 3, 4",
            "k": "-1",
            "Lambda": "-1",
            "Estados": 10,
            "Comparacoes": "Analítico, Galerkin, PINN; erro de domínio, residual, Gram e nós",
        },
    ])
    desenho.to_csv(OUT / "Desenho_experimental_AB.csv", index=False)


    a_summary = {
        "n_linhas_energia": int(len(A)),
        "n_niveis": int(A["nivel"].nunique()) if "nivel" in A else None,
        "k_values": sorted(A["k"].unique().tolist()) if "k" in A else None,
        "lambda_values": sorted(A["Lambda"].unique().tolist()) if "Lambda" in A else None,
    }
    for c in ["ErroRel_PINN_Galerkin", "ErroRel_PINN_Analitico", "ErroRel_Galerkin_Analitico"]:
        if c in A:
            a_summary[f"{c}_medio"] = float(A[c].mean())
            a_summary[f"{c}_max"] = float(A[c].max())



    lcol = "L"
    node_col = next((c for c in ["Node_mismatch_count", "Mismatches_nodais", "Mismatches"] if c in BC.columns), None)
    rho_col = next((c for c in ["ResidualMax_PINN", "rho_max", "RhoMax"] if c in BC.columns), None)
    gram_col = next((c for c in ["Gram_error", "Gram_err", "GramError"] if c in BC.columns), None)
    valid_mask = np.ones(len(BC), dtype=bool)
    if node_col:
        valid_mask &= BC[node_col].to_numpy() == 0
    if rho_col:
        valid_mask &= BC[rho_col].to_numpy() <= 1e-3
    if gram_col:
        valid_mask &= BC[gram_col].to_numpy() <= 1e-10
    L_rec = float(BC.loc[valid_mask, lcol].max()) if valid_mask.any() else None

    b_summary = {
        "L_values": BC[lcol].tolist(),
        "L_recomendado_pelo_criterio": L_rec,
        "criterio": "maior L com nós corretos, residual máximo <= 1e-3 e Gram <= 1e-10 (quando as colunas estão disponíveis)",
    }


    gal_col = next((c for c in ["ErroMedio_Galerkin_Analitico", "ErroRelMedio_Galerkin_Analitico"] if c in BC.columns), None)
    pinn_col = next((c for c in ["ErroMedio_PINN_Analitico", "ErroRelMedio_PINN_Analitico"] if c in BC.columns), None)
    if gal_col and pinn_col:
        plt.figure(figsize=(9, 5.5))
        plt.semilogy(BC[lcol], np.maximum(BC[gal_col], 1e-16), marker="o", label="Galerkin vs analytical")
        plt.semilogy(BC[lcol], np.maximum(BC[pinn_col], 1e-16), marker="s", label="PINN vs analytical")
        plt.xlabel("Domain size L")
        plt.ylabel("Mean relative error")
        plt.title("Master A+B — domain convergence (Experiment B)")
        plt.grid(True, which="both")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGS / "FigAB01_Convergencia_Dominio.png", dpi=250)
        plt.close()


    if {"nivel", "ErroMedio_PINN_Galerkin", "ErroMax_PINN_Galerkin"}.issubset(AL.columns):
        plt.figure(figsize=(9, 5.5))
        plt.semilogy(AL["nivel"], np.maximum(AL["ErroMedio_PINN_Galerkin"], 1e-16), marker="o", label="Mean")
        plt.semilogy(AL["nivel"], np.maximum(AL["ErroMax_PINN_Galerkin"], 1e-16), marker="s", label="Maximum")
        plt.xlabel("Energy level")
        plt.ylabel("Relative error: PINN vs Galerkin")
        plt.title("Master A+B — 10-state scalability at L=1.25 (Experiment A)")
        plt.grid(True, which="both")
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIGS / "FigAB02_Escala_10_Estados.png", dpi=250)
        plt.close()


    if node_col:
        plt.figure(figsize=(9, 5.5))
        plt.plot(BC[lcol], BC[node_col], marker="o")
        plt.xlabel("Domain size L")
        plt.ylabel("Node-count mismatches")
        plt.title("Master A+B — modal robustness versus domain size")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(FIGS / "FigAB03_Robustez_Modal.png", dpi=250)
        plt.close()


    AT2 = AT.copy(); AT2.insert(0, "Experimento", "A")
    BT2 = BT.copy(); BT2.insert(0, "Experimento", "B")
    pd.concat([AT2, BT2], ignore_index=True, sort=False).to_csv(OUT / "Tempos_AB.csv", index=False)

    resumo = {
        "Experimento_A": a_summary,
        "Experimento_B": b_summary,
        "mensagem_cientifica": {
            "A": "Mantém L=1.25 para reprodução direta do estudo-base e testa escalabilidade até 10 modos.",
            "B": "Varia L para separar erro de truncamento do domínio de erro do eigensolver neural.",
            "conclusao_integrada": "A PINN conjunta pode reproduzir o espectro finito de Galerkin com alta concordância; o estudo em L mostra quando a discrepância com Airy é dominada pelo truncamento e quando surgem limitações de robustez modal.",
        },
    }
    (OUT / "Resumo_mestre_AB.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")


    lines = [
        "MESTRE A+B — RESUMO FINAL",
        "=" * 80,
        "Experimento A: L=1.25 fixo, 10 estados, k=-1/0/1, Lambda=-15/-10/-5/-1.",
        "Experimento B: k=-1, Lambda=-1, 10 estados, L variando de 1.25 a 4.",
        f"L recomendado automaticamente pelo critério do B: {L_rec}",
        "",
        "Arquivos consolidados e figuras estão em resultados_mestre_AB/.",
    ]
    (OUT / "LEIA_ME_RESULTADOS.txt").write_text("\n".join(lines), encoding="utf-8")

    print("Integração concluída.")
    print("Resultados integrados:", OUT)
    print("L recomendado pelo critério:", L_rec)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Código mestre A+B para Wheeler–DeWitt.")
    p.add_argument("--skip-a", action="store_true", help="Não executa o Experimento A; usa resultados já existentes nesta pasta.")
    p.add_argument("--skip-b", action="store_true", help="Não executa o Experimento B; usa resultados já existentes nesta pasta.")
    p.add_argument("--integrate-only", action="store_true", help="Não executa treinamento; apenas integra resultados já existentes.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.integrate_only:
        if not args.skip_a:
            run_script("experimento_A.py", "EXPERIMENTO A — L=1.25")
        if not args.skip_b:
            run_script("experimento_B.py", "EXPERIMENTO B — CONVERGÊNCIA EM L")
    integrate()
