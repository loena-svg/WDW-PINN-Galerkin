from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wdw_core import (
    WDWConfig, WDWSystem, DomainProblem, align, count_nodes, relerr, rmse,
    cosine, rayleigh_np, smoke_test, train_adaptive,
)



















L_VALUES = [1.25, 1.50, 2.00, 2.50, 3.00, 4.00]
K = -1
LAMBDA = -1.0

CFG = WDWConfig(
    seed=1234,
    n_states=10,
    n_grid=900,
    n_base_galerkin=400,
    hidden=128,
    layers=4,
    n_fourier=12,
    var_epochs=4000,
    res_epochs=3500,
    var_lr=2.0e-4,
    res_lr=2.0e-4,
    lbfgs_max_iter=300,
    print_every=250,
    save_every=250,
    rho_max_target=5.0e-4,
    min_restarts=1,
    max_restarts=3,
    resume=True,
)

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "resultados_experimento_B_final"
FIGS = RESULTS / "figuras"
CKPTS = RESULTS / "checkpoints"
for p in [RESULTS, FIGS, CKPTS]:
    p.mkdir(parents=True, exist_ok=True)

SYSTEM = WDWSystem(CFG)
E_ANALYTIC = SYSTEM.analytic_energies(K, LAMBDA)

print("=" * 96)
print("EXPERIMENTO B FINAL — CONVERGÊNCIA COM O DOMÍNIO L")
print("Airy analítico x Galerkin x PINN ortovariacional conjunta V4-QR")
print("=" * 96)
print("Device :", SYSTEM.device)
print("dtype  :", SYSTEM.dtype)
print("k      :", K)
print("Lambda :", LAMBDA)
print("Estados:", CFG.n_states)
print("L      :", L_VALUES)
print("Restarts adaptativos: 1 -> 3")
print("Saída  :", RESULTS)
print("=" * 96)

smoke_test(SYSTEM, L_VALUES[0], LAMBDA)

energy_rows = []
shape_rows = []
time_rows = []
restart_frames = []
cache = {}
start_total = time.perf_counter()

for L in L_VALUES:
    print("\n" + "#" * 96)
    print(f"DOMÍNIO L = {L:g}")
    print("#" * 96)

    prob = DomainProblem(SYSTEM, L)
    Pana = prob.analytic_shapes(LAMBDA)


    t0 = time.perf_counter()
    eps_g, Pgal = prob.galerkin(LAMBDA)
    t_g = time.perf_counter() - t0
    EG = eps_g + SYSTEM.shift_k(K)
    for n in range(CFG.n_states):
        Pgal[:, n] = align(Pgal[:, n], Pana[:, n], prob.x_np)


    t0 = time.perf_counter()
    net_p, met_p, best_restart, train_time, df_rr = train_adaptive(
        SYSTEM, prob, LAMBDA, CKPTS, f"ExpB_L{str(L).replace('.', 'p')}"
    )
    t_p = time.perf_counter() - t0
    df_rr.insert(0, "L", L)
    restart_frames.append(df_rr)

    Ppinn = met_p["P"].copy()
    for n in range(CFG.n_states):
        Ppinn[:, n] = align(Ppinn[:, n], Pana[:, n], prob.x_np)

    EP = met_p["eps"] + SYSTEM.shift_k(K)
    eps_grid = np.array([rayleigh_np(Ppinn[:, n], prob, LAMBDA) for n in range(CFG.n_states)])
    EP_grid = eps_grid + SYSTEM.shift_k(K)

    cache[L] = {
        "x": prob.x_np.copy(), "Pana": Pana, "Pgal": Pgal, "Ppinn": Ppinn,
        "EA": E_ANALYTIC.copy(), "EG": EG.copy(), "EP": EP.copy(),
        "rho": met_p["rho"].copy(), "nodes": met_p["nodes"].copy(),
        "Gram": met_p["Gram"].copy(), "modal_valid": met_p["modal_valid"],
    }

    np.savez_compressed(
        RESULTS / f"autofuncoes_L_{str(L).replace('.', 'p')}.npz",
        x=prob.x_np, P_analitico=Pana, P_galerkin=Pgal, P_pinn=Ppinn,
        E_analitico=E_ANALYTIC, E_galerkin=EG, E_pinn=EP,
        E_pinn_rayleigh_grid=EP_grid, rho=met_p["rho"], nodes=met_p["nodes"],
        Gram=met_p["Gram"], modal_valid=met_p["modal_valid"],
    )

    for n in range(CFG.n_states):
        energy_rows.append({
            "L": L, "nivel": n + 1,
            "Analitico": E_ANALYTIC[n], "Galerkin": EG[n], "PINN": EP[n],
            "PINN_Rayleigh_grid": EP_grid[n],
            "ErroRel_Galerkin_Analitico": relerr(EG[n], E_ANALYTIC[n]),
            "ErroRel_PINN_Analitico": relerr(EP[n], E_ANALYTIC[n]),
            "ErroRel_PINN_Galerkin": relerr(EP[n], EG[n]),
            "Consistencia_PINN_Rayleigh_grid": abs(EP[n] - EP_grid[n]),
            "ResidualRel_PINN": met_p["rho"][n],
            "Nos_PINN": int(met_p["nodes"][n]), "Nos_esperado": n,
            "Modal_valida_L": met_p["modal_valid"],
            "Node_mismatch_count_L": met_p["node_mismatch_count"],
            "Restart_escolhido": best_restart,
        })

    for method, P in [("Galerkin", Pgal), ("PINN", Ppinn)]:
        for n in range(CFG.n_states):
            shape_rows.append({
                "L": L, "Metodo": method, "nivel": n + 1,
                "RMSE_vs_Airy_truncada": rmse(P[:, n], Pana[:, n]),
                "Cosine_vs_Airy_truncada": cosine(P[:, n], Pana[:, n], prob.x_np),
                "Nos": count_nodes(P[:, n]), "Nos_esperado": n,
            })

    time_rows.append({
        "L": L, "Tempo_Galerkin_s": t_g, "Tempo_PINN_s": t_p,
        "Restart_escolhido": best_restart,
        "Modal_valida": met_p["modal_valid"],
        "Node_mismatch_count": met_p["node_mismatch_count"],
        "rho_medio": met_p["mean_rho"], "rho_max": met_p["max_rho"],
        "Gram_error": met_p["gram_error"],
    })


    pd.DataFrame(energy_rows).to_csv(RESULTS / "Tabela_energias_Experimento_B.csv", index=False)
    pd.DataFrame(shape_rows).to_csv(RESULTS / "Metricas_autofuncoes_Experimento_B.csv", index=False)
    pd.DataFrame(time_rows).to_csv(RESULTS / "Tempos_Experimento_B.csv", index=False)
    pd.concat(restart_frames, ignore_index=True).to_csv(RESULTS / "Diagnostico_restarts_Experimento_B.csv", index=False)




dfE = pd.DataFrame(energy_rows)
dfM = pd.DataFrame(shape_rows)
dfT = pd.DataFrame(time_rows)
dfR = pd.concat(restart_frames, ignore_index=True)

summary_L = dfE.groupby("L").agg(
    ErroMedio_Galerkin_Analitico=("ErroRel_Galerkin_Analitico", "mean"),
    ErroMax_Galerkin_Analitico=("ErroRel_Galerkin_Analitico", "max"),
    ErroMedio_PINN_Analitico=("ErroRel_PINN_Analitico", "mean"),
    ErroMax_PINN_Analitico=("ErroRel_PINN_Analitico", "max"),
    ErroMedio_PINN_Galerkin=("ErroRel_PINN_Galerkin", "mean"),
    ErroMax_PINN_Galerkin=("ErroRel_PINN_Galerkin", "max"),
    ResidualMedio_PINN=("ResidualRel_PINN", "mean"),
    ResidualMax_PINN=("ResidualRel_PINN", "max"),
    Modal_valida=("Modal_valida_L", "first"),
    Node_mismatch_count=("Node_mismatch_count_L", "first"),
    Restart_escolhido=("Restart_escolhido", "first"),
).reset_index()
summary_L.to_csv(RESULTS / "Resumo_convergencia_por_L.csv", index=False)



merge_diag = summary_L.merge(dfT[["L", "Gram_error"]], on="L", how="left")
valid_ref = merge_diag[
    (merge_diag["Modal_valida"] == True)
    & (merge_diag["ResidualMax_PINN"] <= 1.0e-3)
    & (merge_diag["Gram_error"] <= 1.0e-10)
]
L_recommended = float(valid_ref["L"].max()) if len(valid_ref) else None




for col, ylabel, filename, title in [
    ("ErroRel_Galerkin_Analitico", "Relative error: Galerkin vs analytical", "FigB01_Galerkin_vs_Analitico_por_L.png", "Galerkin domain convergence"),
    ("ErroRel_PINN_Analitico", "Relative error: PINN vs analytical", "FigB02_PINN_vs_Analitico_por_L.png", "PINN domain convergence"),
    ("ErroRel_PINN_Galerkin", "Relative error: PINN vs Galerkin", "FigB03_PINN_vs_Galerkin_por_L.png", "PINN/Galerkin agreement"),
]:
    plt.figure(figsize=(11, 7))
    for n in range(1, CFG.n_states + 1):
        sub = dfE[dfE["nivel"] == n].sort_values("L")
        plt.semilogy(sub["L"], np.maximum(sub[col], 1e-16), marker="o", label=f"n={n}")
    plt.xlabel("Domain size L"); plt.ylabel(ylabel); plt.title(f"Experiment B — {title}")
    plt.grid(True, which="both"); plt.legend(ncol=2, fontsize=8); plt.tight_layout()
    plt.savefig(FIGS / filename, dpi=250); plt.close()


for n in [1, 3, 5, 10]:
    sub = dfE[dfE["nivel"] == n].sort_values("L")
    plt.figure(figsize=(9, 5.5))
    plt.plot(sub["L"], sub["Galerkin"], marker="o", label="Galerkin")
    plt.plot(sub["L"], sub["PINN"], marker="s", label="PINN")
    plt.axhline(E_ANALYTIC[n-1], linestyle="--", label="Analytical Airy")
    plt.xlabel("Domain size L"); plt.ylabel(f"Energy E_{n}")
    plt.title(f"Experiment B — convergence of energy level {n}")
    plt.grid(True); plt.legend(); plt.tight_layout()
    plt.savefig(FIGS / f"FigB_Energia_n{n}_por_L.png", dpi=250); plt.close()


plot_Ls = [L_VALUES[0]]
if L_recommended is not None and L_recommended not in plot_Ls:
    plot_Ls.append(L_recommended)
if L_VALUES[-1] not in plot_Ls:
    plot_Ls.append(L_VALUES[-1])
for L in plot_Ls:
    D = cache[L]
    for n in [1, 5, 10]:
        plt.figure(figsize=(9, 5.5))
        plt.plot(D["x"], D["Pana"][:, n-1], label="Analytical Airy")
        plt.plot(D["x"], D["Pgal"][:, n-1], linestyle="--", label="Galerkin")
        plt.plot(D["x"], D["Ppinn"][:, n-1], linestyle="-.", label="PINN")
        plt.xlabel("x"); plt.ylabel(rf"$\psi_{n}(x)$")
        plt.title(f"Experiment B — eigenstate {n}, L={L:g}, modal_valid={D['modal_valid']}")
        plt.grid(True); plt.legend(); plt.tight_layout()
        plt.savefig(FIGS / f"FigB_Autofuncao_L{str(L).replace('.', 'p')}_n{n}.png", dpi=250)
        plt.close()


plt.figure(figsize=(10, 6))
plt.plot(summary_L["L"], summary_L["Node_mismatch_count"], marker="o")
plt.xlabel("Domain size L"); plt.ylabel("Number of modal node mismatches")
plt.title("Experiment B — modal robustness versus domain size")
plt.grid(True); plt.tight_layout()
plt.savefig(FIGS / "FigB04_Mismatches_nodais_por_L.png", dpi=250); plt.close()




total_h = (time.perf_counter() - start_total) / 3600.0
info = {
    "L_values": L_VALUES,
    "k": K,
    "Lambda": LAMBDA,
    "n_estados": CFG.n_states,
    "L_recomendado_automatico": L_recommended,
    "criterio_L_recomendado": "maior L com nós corretos, rho_max<=1e-3 e Gram_error<=1e-10",
    "tempo_total_h": total_h,
}
(RESULTS / "Resumo_execucao.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n" + "=" * 96)
print("RESUMO DE CONVERGÊNCIA POR L")
print("=" * 96)
print(summary_L.to_string(index=False))
print("\nL recomendado automaticamente:", L_recommended)
print("Tempo total:", f"{total_h:.3f} h")
print("Resultados:", RESULTS)
print("=" * 96)
