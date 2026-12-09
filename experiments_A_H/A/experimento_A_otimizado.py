from __future__ import annotations

import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
import torch
import torch.nn as nn

from wdw_core import (
    WDWConfig, WDWSystem, DomainProblem, align, count_nodes, relerr, rmse,
    cosine, rayleigh_np, smoke_test, train_adaptive,
)


















SEED = 1234
K_VALUES = [-1, 0, 1]
LAMBDA_VALUES = [-15.0, -10.0, -5.0, -1.0]
L_REFERENCE = 1.25
RUN_RN = True

CFG = WDWConfig(
    seed=SEED,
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
RESULTS = BASE / "resultados_experimento_A_L1p25_otimizado"
FIGS = RESULTS / "figuras"
CKPTS = RESULTS / "checkpoints"
for p in [RESULTS, FIGS, CKPTS]:
    p.mkdir(parents=True, exist_ok=True)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
SYSTEM = WDWSystem(CFG)

print("=" * 96)
print("EXPERIMENTO A OTIMIZADO — 10 NÍVEIS | L=1.25")
print("Analítico x Galerkin x RN supervisionada x PINN ortovariacional conjunta V4-QR")
print("=" * 96)
print("Device      :", SYSTEM.device)
print("dtype       :", SYSTEM.dtype)
print("k           :", K_VALUES)
print("Lambda      :", LAMBDA_VALUES)
print("Estados     :", CFG.n_states)
print("L referência:", L_REFERENCE)
print("Restarts    : adaptativos 1 -> 3")
print("Saída       :", RESULTS)
print("=" * 96)




ANTONIO_MAIN = np.array([1.501711859, 7.116449952, 11.713283234])
prob_a = DomainProblem(SYSTEM, 1.25)
eps_a, _ = prob_a.galerkin(-15.0)
E_a = eps_a[:3] + SYSTEM.shift_k(-1)
val_rows = []
for n in range(3):
    val_rows.append({
        "nivel": n + 1,
        "Galerkin_atual": E_a[n],
        "Antonio_PySpectral": ANTONIO_MAIN[n],
        "ErroAbsoluto": abs(E_a[n] - ANTONIO_MAIN[n]),
    })
pd.DataFrame(val_rows).to_csv(RESULTS / "Validacao_Galerkin_Antonio_L1p25.csv", index=False)
print("\nValidação Galerkin x Antônio (L=1.25, k=-1, Lambda=-15):")
print(pd.DataFrame(val_rows).to_string(index=False))




class SupervisedRN(nn.Module):
    def __init__(self):
        super().__init__()
        mods = [nn.Linear(1, 128), nn.Tanh()]
        for _ in range(3):
            mods += [nn.Linear(128, 128), nn.Tanh()]
        mods += [nn.Linear(128, CFG.n_states)]
        self.net = nn.Sequential(*mods)

    def forward(self, x, L):
        z = 2.0 * x / L - 1.0

        return x * (L - x) * self.net(z)


def train_rn(prob: DomainProblem, lam: float, target_np: np.ndarray):
    tag = str(lam).replace("-", "m").replace(".", "p")
    ck = CKPTS / f"RN_L1p25_Lam{tag}.pt"
    net = SupervisedRN().to(SYSTEM.device).to(SYSTEM.dtype)
    target = torch.tensor(target_np, dtype=SYSTEM.dtype, device=SYSTEM.device)
    if CFG.resume and ck.exists():
        net.load_state_dict(torch.load(ck, map_location=SYSTEM.device))
    else:
        opt = torch.optim.Adam(net.parameters(), lr=1.0e-3)
        best = np.inf
        stale = 0
        for ep in range(1, 2501):
            opt.zero_grad(set_to_none=True)
            pred = net(prob.x_const, prob.L)
            loss = torch.mean((pred - target) ** 2)
            loss.backward(); opt.step()
            lv = float(loss.detach().cpu())
            if lv < best * (1 - 2e-5):
                best = lv; stale = 0
            else:
                stale += 1
            if ep == 1 or ep % 250 == 0:
                print(f" RN Lambda={lam:g} ep={ep:4d} loss={lv:.3e}")
            if ep >= 1200 and stale >= 400:
                print(f" RN early stopping em {ep} épocas.")
                break
        torch.save(net.state_dict(), ck)

    with torch.no_grad():
        P = net(prob.x_const, prob.L).cpu().numpy()
    for n in range(CFG.n_states):
        norm = np.sqrt(trapezoid(P[:, n] ** 2, prob.x_np))
        P[:, n] /= max(norm, 1e-15)
        P[:, n] = align(P[:, n], target_np[:, n], prob.x_np)
    return P




smoke_test(SYSTEM, L_REFERENCE, -15.0)




prob = DomainProblem(SYSTEM, L_REFERENCE)
energy_rows = []
shape_rows = []
restart_rows = []
time_rows = []
cache = {}
start_total = time.perf_counter()

for lam in LAMBDA_VALUES:
    print("\n" + "#" * 96)
    print(f"Lambda = {lam:g} | L = {L_REFERENCE:g}")
    print("#" * 96)

    Pana = prob.analytic_shapes(lam)

    t0 = time.perf_counter()
    eps_g, Pgal = prob.galerkin(lam)
    t_gal = time.perf_counter() - t0
    for n in range(CFG.n_states):
        Pgal[:, n] = align(Pgal[:, n], Pana[:, n], prob.x_np)

    P_rn = None
    t_rn = 0.0
    if RUN_RN:
        t0 = time.perf_counter()
        P_rn = train_rn(prob, lam, Pana)
        t_rn = time.perf_counter() - t0

    t0 = time.perf_counter()
    net_p, met_p, best_restart, train_time, df_rr = train_adaptive(
        SYSTEM, prob, lam, CKPTS, "ExpA_L1p25"
    )
    t_pinn = time.perf_counter() - t0

    df_rr.insert(0, "Lambda", lam)
    restart_rows.append(df_rr)

    Ppinn = met_p["P"].copy()
    for n in range(CFG.n_states):
        Ppinn[:, n] = align(Ppinn[:, n], Pana[:, n], prob.x_np)

    eps_rn = None
    if RUN_RN:
        eps_rn = np.array([rayleigh_np(P_rn[:, n], prob, lam) for n in range(CFG.n_states)])

    eps_p_grid = np.array([rayleigh_np(Ppinn[:, n], prob, lam) for n in range(CFG.n_states)])

    cache[lam] = {
        "Pana": Pana, "Pgal": Pgal, "Prn": P_rn, "Ppinn": Ppinn,
        "eps_g": eps_g, "eps_p": met_p["eps"], "eps_p_grid": eps_p_grid,
        "rho": met_p["rho"], "nodes": met_p["nodes"], "Gram": met_p["Gram"],
        "modal_valid": met_p["modal_valid"],
    }

    np.savez_compressed(
        RESULTS / f"autofuncoes_L1p25_Lambda_{str(lam).replace('-', 'm')}.npz",
        x=prob.x_np, P_analitico=Pana, P_galerkin=Pgal,
        P_rn=P_rn if P_rn is not None else np.empty((0, 0)), P_pinn=Ppinn,
        eps_galerkin=eps_g, eps_pinn=met_p["eps"], eps_pinn_grid=eps_p_grid,
        rho=met_p["rho"], nodes=met_p["nodes"], Gram=met_p["Gram"],
    )


    for method, P in [("Galerkin", Pgal), ("PINN", Ppinn)] + ([("RN", P_rn)] if RUN_RN else []):
        for n in range(CFG.n_states):
            shape_rows.append({
                "Lambda": lam, "Metodo": method, "nivel": n + 1,
                "RMSE_vs_Airy": rmse(P[:, n], Pana[:, n]),
                "Cosine_vs_Airy": cosine(P[:, n], Pana[:, n], prob.x_np),
                "Nos": count_nodes(P[:, n]), "Nos_esperado": n,
            })


    for k in K_VALUES:
        EA = SYSTEM.analytic_energies(k, lam)
        EG = eps_g + SYSTEM.shift_k(k)
        EP = met_p["eps"] + SYSTEM.shift_k(k)
        EP_grid = eps_p_grid + SYSTEM.shift_k(k)
        ERN = eps_rn + SYSTEM.shift_k(k) if eps_rn is not None else None
        for n in range(CFG.n_states):
            row = {
                "k": k, "Lambda": lam, "L": L_REFERENCE, "nivel": n + 1,
                "Analitico": EA[n], "Galerkin": EG[n], "PINN": EP[n],
                "PINN_Rayleigh_grid": EP_grid[n],
                "ErroRel_Galerkin_Analitico": relerr(EG[n], EA[n]),
                "ErroRel_PINN_Analitico": relerr(EP[n], EA[n]),
                "ErroRel_PINN_Galerkin": relerr(EP[n], EG[n]),
                "ResidualRel_PINN": met_p["rho"][n],
                "Nos_PINN": int(met_p["nodes"][n]), "Nos_esperado": n,
                "Modal_valida_PINN": met_p["modal_valid"],
                "Restart_escolhido": best_restart,
            }
            if ERN is not None:
                row["RN"] = ERN[n]
                row["ErroRel_RN_Analitico"] = relerr(ERN[n], EA[n])
            energy_rows.append(row)

    time_rows.append({
        "Lambda": lam, "Tempo_Galerkin_s": t_gal, "Tempo_RN_s": t_rn,
        "Tempo_PINN_s": t_pinn, "Restart_escolhido": best_restart,
        "Modal_valida": met_p["modal_valid"],
        "Node_mismatches": met_p["node_mismatch_count"],
        "rho_medio": met_p["mean_rho"], "rho_max": met_p["max_rho"],
        "Gram_error": met_p["gram_error"],
    })

    pd.DataFrame(energy_rows).to_csv(RESULTS / "Tabela_energias_Experimento_A.csv", index=False)
    pd.DataFrame(shape_rows).to_csv(RESULTS / "Metricas_autofuncoes_Experimento_A.csv", index=False)
    pd.DataFrame(time_rows).to_csv(RESULTS / "Tempos_Experimento_A.csv", index=False)
    pd.concat(restart_rows, ignore_index=True).to_csv(RESULTS / "Diagnostico_restarts_Experimento_A.csv", index=False)




dfE = pd.DataFrame(energy_rows)
dfM = pd.DataFrame(shape_rows)
dfT = pd.DataFrame(time_rows)
dfR = pd.concat(restart_rows, ignore_index=True)

agg_spec = {
    "ErroRel_Galerkin_Analitico": ["mean", "max"],
    "ErroRel_PINN_Analitico": ["mean", "max"],
    "ErroRel_PINN_Galerkin": ["mean", "max"],
    "ResidualRel_PINN": ["mean", "max"],
}
if RUN_RN:
    agg_spec["ErroRel_RN_Analitico"] = ["mean", "max"]
summary = dfE.agg(agg_spec)
summary.to_csv(RESULTS / "Resumo_global_Experimento_A.csv")

by_level = dfE.groupby("nivel").agg(
    ErroMedio_PINN_Galerkin=("ErroRel_PINN_Galerkin", "mean"),
    ErroMax_PINN_Galerkin=("ErroRel_PINN_Galerkin", "max"),
    ErroMedio_PINN_Analitico=("ErroRel_PINN_Analitico", "mean"),
    ErroMax_PINN_Analitico=("ErroRel_PINN_Analitico", "max"),
    ResidualRelMedio=("ResidualRel_PINN", "mean"),
    ResidualRelMax=("ResidualRel_PINN", "max"),
).reset_index()
by_level.to_csv(RESULTS / "Resumo_por_nivel_Experimento_A.csv", index=False)





plt.figure(figsize=(10, 6))
plt.semilogy(by_level["nivel"], np.maximum(by_level["ErroMedio_PINN_Galerkin"], 1e-16), marker="o", label="Mean")
plt.semilogy(by_level["nivel"], np.maximum(by_level["ErroMax_PINN_Galerkin"], 1e-16), marker="s", label="Maximum")
plt.xlabel("Energy level")
plt.ylabel("Relative error: PINN vs Galerkin")
plt.title("Experiment A — scalability to 10 eigenstates at L=1.25")
plt.grid(True, which="both"); plt.legend(); plt.tight_layout()
plt.savefig(FIGS / "FigA01_Erro_PINN_Galerkin_por_nivel.png", dpi=250); plt.close()


for method_col, label, fn in [
    ("ErroRel_Galerkin_Analitico", "Galerkin vs analytical", "FigA02_Galerkin_Analitico_por_nivel.png"),
    ("ErroRel_PINN_Analitico", "PINN vs analytical", "FigA03_PINN_Analitico_por_nivel.png"),
]:
    temp = dfE.groupby("nivel")[method_col].agg(["mean", "max"]).reset_index()
    plt.figure(figsize=(10, 6))
    plt.semilogy(temp["nivel"], np.maximum(temp["mean"], 1e-16), marker="o", label="Mean")
    plt.semilogy(temp["nivel"], np.maximum(temp["max"], 1e-16), marker="s", label="Maximum")
    plt.xlabel("Energy level"); plt.ylabel("Relative error")
    plt.title(f"Experiment A — {label}")
    plt.grid(True, which="both"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGS / fn, dpi=250); plt.close()


for lam in [-15.0, -1.0]:
    D = cache[lam]
    for n in [1, 5, 10]:
        plt.figure(figsize=(9, 5.5))
        plt.plot(prob.x_np, D["Pana"][:, n-1], label="Analytical Airy")
        plt.plot(prob.x_np, D["Pgal"][:, n-1], linestyle="--", label="Galerkin")
        plt.plot(prob.x_np, D["Ppinn"][:, n-1], linestyle="-.", label="PINN")
        if RUN_RN:
            plt.plot(prob.x_np, D["Prn"][:, n-1], linestyle=":", label="Supervised RN")
        plt.xlabel("x"); plt.ylabel(rf"$\psi_{n}(x)$")
        plt.title(f"Experiment A — eigenstate {n}, Lambda={lam:g}, L=1.25")
        plt.grid(True); plt.legend(); plt.tight_layout()
        plt.savefig(FIGS / f"FigA_Autofuncao_Lam{str(lam).replace('-', 'm')}_n{n}.png", dpi=250)
        plt.close()




modal_ok = bool(dfT["Modal_valida"].all())
total_h = (time.perf_counter() - start_total) / 3600.0
info = {
    "L_referencia": L_REFERENCE,
    "n_estados": CFG.n_states,
    "k_values": K_VALUES,
    "lambda_values": LAMBDA_VALUES,
    "modalmente_valido_todos_lambda": modal_ok,
    "tempo_total_h": total_h,
    "observacao": "PINN/Galerkin/RN treinados por Lambda e reutilizados para k, pois k entra como deslocamento constante de energia.",
}
(RESULTS / "Resumo_execucao.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

print("\n" + "=" * 96)
print("EXPERIMENTO A CONCLUÍDO")
print("=" * 96)
print("Modalmente válido em todos os Lambda:", modal_ok)
print("Tempo total:", f"{total_h:.3f} h")
print("Resultados:", RESULTS)
print("=" * 96)
