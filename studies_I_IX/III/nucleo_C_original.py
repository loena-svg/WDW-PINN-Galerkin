# -*- coding: utf-8 -*-
"""
EXPERIMENTO C V2 — DOMÍNIO ÓTIMO + CAPACIDADE DA PINN
======================================================

Objetivos científicos
---------------------
C1) Testar se a perda modal observada em L=4 no Experimento B desaparece
    quando a resolução/capacidade da PINN é aumentada.
C2) Estudar E1(L), com capacidade fixa, inspirado na ideia de domínio ótimo
    do Refined Spectral Method. O mínimo de E1 é registrado como diagnóstico,
    mas NÃO é usado isoladamente para escolher L.
C3) Impor critérios explícitos de:
    - normalização;
    - ortogonalidade;
    - residual;
    - sequência nodal dos 10 estados.

Problema:
    -psi''(x) + (m^2 omega_k^2 - 4 m Lambda x) psi(x) = 2 m E psi(x)
    x em [0,L], psi(0)=psi(L)=0.

A PINN não recebe autovalores/autofunções analíticos como alvos de treino.
A solução analítica é usada somente para validação posterior.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import eigh
from scipy.special import ai_zeros, airy
import torch
import torch.nn as nn




BETA = 0.27
SIGMA = 0.9999
K = -1
LAMBDA = -1.0
N_STATES = 10
MASS = 6.0 * (BETA + 2.0) / SIGMA
OMEGA2 = 2.0 * K / (BETA + 2.0)

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(DTYPE)

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "resultados_experimento_C"
FIG = OUT / "figuras"
CKPT = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)


TOL_NORM = 1e-10
TOL_ORTHO = 1e-10
TOL_RHO = 1e-3
EXPECTED_NODES = np.arange(N_STATES, dtype=int)




@dataclass(frozen=True)
class Config:
    name: str
    L: float
    n_grid: int
    hidden: int
    layers: int
    fourier: int
    var_steps: int
    res_steps: int
    lr_var: float
    lr_res: float
    restarts: int
    lbfgs_steps: int
    seed: int
    print_every: int = 250

    def validate(self) -> None:
        int_fields = {
            "n_grid": self.n_grid,
            "hidden": self.hidden,
            "layers": self.layers,
            "fourier": self.fourier,
            "var_steps": self.var_steps,
            "res_steps": self.res_steps,
            "restarts": self.restarts,
            "lbfgs_steps": self.lbfgs_steps,
            "seed": self.seed,
            "print_every": self.print_every,
        }
        for name, value in int_fields.items():
            if not isinstance(value, int):
                raise TypeError(f"Config.{name} deve ser int; recebido {value!r} ({type(value).__name__}).")
            if value < 0:
                raise ValueError(f"Config.{name} deve ser >= 0; recebido {value}.")
        if self.n_grid < 50:
            raise ValueError("n_grid muito pequeno para o experimento científico.")
        if self.restarts < 1:
            raise ValueError("restarts deve ser pelo menos 1.")
        if self.L <= 0:
            raise ValueError("L deve ser positivo.")
        if self.lr_var <= 0 or self.lr_res <= 0:
            raise ValueError("As taxas de aprendizado devem ser positivas.")

PRESETS_C1 = {
    "medium": Config(
        name="medium",
        L=4.0,
        n_grid=1200,
        hidden=192,
        layers=5,
        fourier=16,
        var_steps=5000,
        res_steps=4000,
        lr_var=2.0e-4,
        lr_res=1.0e-4,
        restarts=2,
        lbfgs_steps=250,
        seed=20260905,
        print_every=250,
    ),
    "high": Config(
        name="high",
        L=4.0,
        n_grid=1500,
        hidden=256,
        layers=6,
        fourier=24,
        var_steps=6500,
        res_steps=5000,
        lr_var=1.5e-4,
        lr_res=8.0e-5,
        restarts=2,
        lbfgs_steps=300,
        seed=20261905,
        print_every=250,
    ),
}


L_SCAN = [2.50, 2.75, 3.00, 3.25, 3.50, 3.75, 4.00, 4.25, 4.50]


BASELINE_B_L4 = {
    "n_grid": 900,
    "hidden": 128,
    "layers": 4,
    "fourier": 12,
    "nodes": [0, 1, 2, 4, 4, 6, 7, 7, 8, 9],
    "rho_mean": 9.85e-4,
    "rho_max": 2.08e-3,
    "erro_medio_pinn_gal": 4.673346e-6,
    "erro_max_pinn_gal": 1.631216e-5,
}




def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trap_weights_np(x: np.ndarray) -> np.ndarray:
    w = np.ones_like(x, dtype=float)
    w[0] = w[-1] = 0.5
    return w * (x[1] - x[0])


def trap_weights_torch(x: torch.Tensor) -> torch.Tensor:
    w = torch.ones_like(x)
    w[0] = w[-1] = 0.5
    return w * (x[1] - x[0])


def normalize_cols(P: np.ndarray, x: np.ndarray) -> np.ndarray:
    w = trap_weights_np(x)
    Q = np.asarray(P, dtype=float).copy()
    for j in range(Q.shape[1]):
        norm2 = float(np.sum(w * Q[:, j] ** 2))
        Q[:, j] /= math.sqrt(max(norm2, 1e-300))
    return Q


def align_sign(reference: np.ndarray, candidate: np.ndarray, x: np.ndarray) -> np.ndarray:
    w = trap_weights_np(x)
    Q = candidate.copy()
    for j in range(Q.shape[1]):
        if float(np.sum(w * reference[:, j] * Q[:, j])) < 0.0:
            Q[:, j] *= -1.0
    return Q


def count_nodes(y: np.ndarray, tol_frac: float = 2e-3) -> int:
    y = np.asarray(y, dtype=float).copy()
    amp = float(np.max(np.abs(y)))
    if amp == 0.0:
        return 0
    y[np.abs(y) < tol_frac * amp] = 0.0
    z = y[1:-1]
    z = z[z != 0.0]
    if len(z) < 2:
        return 0
    return int(np.sum(z[:-1] * z[1:] < 0.0))




def analytical_solution(x: np.ndarray, n_states: int = N_STATES):
    roots = ai_zeros(n_states)[0]
    alpha = (4.0 * MASS * abs(LAMBDA)) ** (1.0 / 3.0)
    energies = 0.5 * MASS * OMEGA2 - (2.0 * LAMBDA**2 / MASS) ** (1.0 / 3.0) * roots
    P = np.column_stack([airy(r + alpha * x)[0] for r in roots])
    return energies, normalize_cols(P, x)


def x_matrix_sine(N: int, L: float) -> np.ndarray:
    X = np.zeros((N, N), dtype=float)
    for i in range(1, N + 1):
        X[i - 1, i - 1] = L / 2.0
        for j in range(i + 1, N + 1):
            a = (((-1) ** (i - j)) - 1.0) / ((i - j) ** 2)
            b = (((-1) ** (i + j)) - 1.0) / ((i + j) ** 2)
            val = L / (math.pi**2) * (a - b)
            X[i - 1, j - 1] = val
            X[j - 1, i - 1] = val
    return X


def galerkin_solution(x: np.ndarray, L: float, n_basis: int = 400, n_states: int = N_STATES):
    n = np.arange(1, n_basis + 1, dtype=float)
    X = x_matrix_sine(n_basis, L)
    H = np.diag((n * math.pi / L) ** 2 + MASS * MASS * OMEGA2) - 4.0 * MASS * LAMBDA * X
    vals, vecs = eigh(H, subset_by_index=[0, n_states - 1])
    energies = vals / (2.0 * MASS)
    Phi = np.sqrt(2.0 / L) * np.sin(np.outer(x, n * math.pi / L))
    P = Phi @ vecs
    return energies, normalize_cols(P, x)




class MultiStateNet(nn.Module):
    def __init__(self, hidden: int, layers: int, fourier: int, n_states: int):
        super().__init__()
        self.fourier = fourier
        nin = 1 + 2 * fourier
        blocks = [nn.Linear(nin, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            blocks.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        blocks.append(nn.Linear(hidden, n_states))
        self.net = nn.Sequential(*blocks)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, xcol: torch.Tensor, L: float) -> torch.Tensor:
        z = xcol / L
        ks = torch.arange(1, self.fourier + 1, dtype=xcol.dtype, device=xcol.device)[None, :]
        angle = math.pi * z * ks
        feat = torch.cat([z, torch.sin(angle), torch.cos(angle)], dim=1)
        return z * (1.0 - z) * self.net(feat)


def weighted_qr(Y: torch.Tensor, w: torch.Tensor):
    sw = torch.sqrt(w).unsqueeze(1)
    Qw, R = torch.linalg.qr(sw * Y, mode="reduced")
    Q = Qw / sw
    return Q, R


def d1(P: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    D = torch.empty_like(P)
    D[1:-1] = (P[2:] - P[:-2]) / (2.0 * dx)
    D[0] = (-3.0 * P[0] + 4.0 * P[1] - P[2]) / (2.0 * dx)
    D[-1] = (3.0 * P[-1] - 4.0 * P[-2] + P[-3]) / (2.0 * dx)
    return D


def d2(P: torch.Tensor, dx: torch.Tensor) -> torch.Tensor:
    D = torch.zeros_like(P)
    D[1:-1] = (P[2:] - 2.0 * P[1:-1] + P[:-2]) / (dx * dx)
    return D


def ritz(model: nn.Module, x: torch.Tensor, w: torch.Tensor, L: float):
    Y = model(x.unsqueeze(1), L)
    Q, _ = weighted_qr(Y, w)
    dx = x[1] - x[0]
    D = d1(Q, dx)
    U = MASS * MASS * OMEGA2 - 4.0 * MASS * LAMBDA * x
    H = D.T @ (w[:, None] * D) + Q.T @ ((w * U)[:, None] * Q)
    H = 0.5 * (H + H.T)
    lam, V = torch.linalg.eigh(H)
    P = Q @ V
    return lam / (2.0 * MASS), P


def residual_metrics(E: torch.Tensor, P: torch.Tensor, x: torch.Tensor, w: torch.Tensor):
    dx = x[1] - x[0]
    D2 = d2(P, dx)
    U = MASS * MASS * OMEGA2 - 4.0 * MASS * LAMBDA * x
    R = -D2 + U[:, None] * P - (2.0 * MASS * E)[None, :] * P
    wi = w[2:-2].unsqueeze(1)
    Ri = R[2:-2]
    Pi = P[2:-2]
    D2i = D2[2:-2]
    Ui = U[2:-2].unsqueeze(1)
    nr = torch.sqrt(torch.sum(wi * Ri**2, dim=0) + 1e-30)
    scale = torch.abs(D2i) + torch.abs(Ui * Pi) + torch.abs((2.0 * MASS * E)[None, :] * Pi)
    ns = torch.sqrt(torch.sum(wi * scale**2, dim=0) + 1e-30)
    return nr / (ns + 1e-30)


def norm_ortho_errors(P: torch.Tensor, w: torch.Tensor):
    G = P.T @ (w[:, None] * P)
    diag = torch.diag(G)
    norm_err = torch.max(torch.abs(diag - 1.0))
    off = G - torch.diag(diag)
    ortho_err = torch.max(torch.abs(off))
    return G, norm_err, ortho_err




def train_multistate(cfg: Config, restart: int):
    cfg.validate()
    if not isinstance(restart, int) or restart < 1:
        raise ValueError("restart deve ser inteiro >= 1.")

    seed_all(cfg.seed + restart)
    x = torch.linspace(0.0, cfg.L, cfg.n_grid, device=DEVICE, dtype=DTYPE)
    w = trap_weights_torch(x)
    model = MultiStateNet(cfg.hidden, cfg.layers, cfg.fourier, N_STATES).to(DEVICE)
    t0 = time.perf_counter()

    print("\n" + "=" * 92)
    print(f"C1 | preset={cfg.name} | restart={restart}/{cfg.restarts}")
    print(f"L={cfg.L} grid={cfg.n_grid} hidden={cfg.hidden} layers={cfg.layers} fourier={cfg.fourier}")
    print("=" * 92)


    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_var)
    best_state = None
    best_loss = float("inf")
    stale = 0
    patience = 1000

    for step in range(1, cfg.var_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        E, P = ritz(model, x, w, cfg.L)
        gaps = E[1:] - E[:-1]
        loss = E.sum() + 5.0 * torch.mean(torch.relu(1e-6 - gaps) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        lv = float(loss.detach().cpu())
        if lv < best_loss - 1e-11:
            best_loss = lv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if step == 1 or step % cfg.print_every == 0:
            print(f" VAR {step:5d} | meanE={float(E.mean()):.9f} E1={float(E[0]):.9f} E10={float(E[-1]):.9f}")
        if step >= 2000 and stale >= patience:
            print(f" Early stopping variacional em {step}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)


    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_res)
    best_state = None
    best_rho = float("inf")
    stale = 0
    patience = 1000

    for step in range(1, cfg.res_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        E, P = ritz(model, x, w, cfg.L)
        rho = residual_metrics(E, P, x, w)
        loss = torch.mean(rho**2) + 1e-4 * E.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        rv = float(rho.max().detach().cpu())
        if rv < best_rho - 1e-8:
            best_rho = rv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1

        if step == 1 or step % cfg.print_every == 0:
            print(f" RES {step:5d} | rho_mean={float(rho.mean()):.3e} rho_max={rv:.3e}")
        if step >= 2000 and stale >= patience:
            print(f" Early stopping residual em {step}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)


    if cfg.lbfgs_steps > 0:
        print(" L-BFGS...")
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=0.5,
            max_iter=cfg.lbfgs_steps,
            tolerance_grad=1e-10,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            E, P = ritz(model, x, w, cfg.L)
            rho = residual_metrics(E, P, x, w)
            loss = torch.mean(rho**2) + 1e-4 * E.sum()
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
        except Exception as exc:
            print(" Aviso: L-BFGS interrompido:", exc)

    with torch.no_grad():
        E, P = ritz(model, x, w, cfg.L)
        rho = residual_metrics(E, P, x, w)
        G, norm_err_t, ortho_err_t = norm_ortho_errors(P, w)

    E_np = E.detach().cpu().numpy()
    P_np = P.detach().cpu().numpy()
    x_np = x.detach().cpu().numpy()
    rho_np = rho.detach().cpu().numpy()
    G_np = G.detach().cpu().numpy()
    P_np = normalize_cols(P_np, x_np)
    nodes = np.array([count_nodes(P_np[:, j]) for j in range(N_STATES)], dtype=int)

    norm_err = float(norm_err_t.detach().cpu())
    ortho_err = float(ortho_err_t.detach().cpu())
    modal_ok = bool(np.array_equal(nodes, EXPECTED_NODES))
    criteria_ok = bool(
        modal_ok
        and float(np.max(rho_np)) <= TOL_RHO
        and norm_err <= TOL_NORM
        and ortho_err <= TOL_ORTHO
    )
    mismatches = int(np.sum(nodes != EXPECTED_NODES))
    score = 1000.0 * mismatches + 10.0 * float(np.max(rho_np)) + norm_err + ortho_err
    elapsed = time.perf_counter() - t0

    torch.save(
        {
            "config": asdict(cfg),
            "restart": restart,
            "state_dict": model.state_dict(),
            "E": E_np.tolist(),
            "rho": rho_np.tolist(),
            "nodes": nodes.tolist(),
        },
        CKPT / f"C1_{cfg.name}_R{restart}.pt",
    )

    print(
        f" FINAL | nodes={nodes.tolist()} | rho_max={np.max(rho_np):.3e} "
        f"| norm={norm_err:.3e} | ortho={ortho_err:.3e} | criteria_ok={criteria_ok}"
    )

    return {
        "cfg": cfg,
        "restart": restart,
        "x": x_np,
        "E": E_np,
        "P": P_np,
        "rho": rho_np,
        "G": G_np,
        "nodes": nodes,
        "norm_err": norm_err,
        "ortho_err": ortho_err,
        "modal_ok": modal_ok,
        "criteria_ok": criteria_ok,
        "score": float(score),
        "time_s": float(elapsed),
    }


def summarize_c1(cfg: Config, best: dict):
    x = best["x"]
    E_p = best["E"]
    P_p = best["P"]
    rho = best["rho"]

    E_a, P_a = analytical_solution(x)
    E_g, P_g = galerkin_solution(x, cfg.L, n_basis=400, n_states=N_STATES)
    P_g = align_sign(P_a, P_g, x)
    P_p = align_sign(P_a, P_p, x)

    rel_pg = np.abs(E_p - E_g) / np.maximum(np.abs(E_g), 1e-12)
    rel_ga = np.abs(E_g - E_a) / np.maximum(np.abs(E_a), 1e-12)
    rel_pa = np.abs(E_p - E_a) / np.maximum(np.abs(E_a), 1e-12)

    df = pd.DataFrame({
        "nivel": np.arange(1, N_STATES + 1),
        "Analitico": E_a,
        "Galerkin": E_g,
        "PINN": E_p,
        "ErroRel_PINN_Galerkin": rel_pg,
        "ErroRel_Galerkin_Analitico": rel_ga,
        "ErroRel_PINN_Analitico": rel_pa,
        "Residual_PINN": rho,
        "Nos_PINN": best["nodes"],
        "Nos_esperado": EXPECTED_NODES,
    })
    df.to_csv(OUT / f"C1_energias_{cfg.name}.csv", index=False)

    np.savez_compressed(
        OUT / f"C1_autofuncoes_{cfg.name}_L4.npz",
        x=x,
        P_analitico=P_a,
        P_galerkin=P_g,
        P_pinn=P_p,
        E_analitico=E_a,
        E_galerkin=E_g,
        E_pinn=E_p,
        rho=rho,
        nodes=best["nodes"],
        Gram=best["G"],
    )

    summary = {
        "preset": cfg.name,
        "config": asdict(cfg),
        "restart_escolhido": int(best["restart"]),
        "tempo_h": best["time_s"] / 3600.0,
        "modal_ok": bool(best["modal_ok"]),
        "criterios_ok": bool(best["criteria_ok"]),
        "nodes": best["nodes"].tolist(),
        "rho_mean": float(np.mean(rho)),
        "rho_max": float(np.max(rho)),
        "norm_err": float(best["norm_err"]),
        "ortho_err": float(best["ortho_err"]),
        "erro_medio_PINN_Galerkin": float(np.mean(rel_pg)),
        "erro_max_PINN_Galerkin": float(np.max(rel_pg)),
        "erro_medio_Galerkin_Analitico": float(np.mean(rel_ga)),
        "erro_max_Galerkin_Analitico": float(np.max(rel_ga)),
        "baseline_B_L4": BASELINE_B_L4,
    }
    (OUT / f"C1_resumo_{cfg.name}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    levels = np.arange(1, N_STATES + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(levels, E_a, "o-", label="Analítico")
    plt.plot(levels, E_g, "s--", label="Galerkin")
    plt.plot(levels, E_p, "d:", label=f"PINN {cfg.name}")
    plt.xlabel("Nível")
    plt.ylabel("Energia")
    plt.xticks(levels)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / f"C1_energias_{cfg.name}.png", dpi=300)
    plt.close()

    for idx in [3, 5, 6, 9]:
        plt.figure(figsize=(8, 5))
        plt.axhline(0.0, color="0.7", linestyle="--", linewidth=0.8)
        plt.plot(x, P_a[:, idx], label="Analítico")
        plt.plot(x, P_g[:, idx], "--", label="Galerkin")
        plt.plot(x, P_p[:, idx], ":", label=f"PINN {cfg.name}")
        plt.xlabel("x")
        plt.ylabel(fr"$\psi_{{{idx+1}}}(x)$")
        plt.title(f"Estado {idx+1}: nós PINN={best['nodes'][idx]}, esperado={idx}")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / f"C1_estado_{idx+1:02d}_{cfg.name}.png", dpi=300)
        plt.close()

    return summary


def run_c1(name: str):
    cfg = PRESETS_C1[name]
    cfg.validate()
    print("\nCONFIGURAÇÃO C1 VALIDADA:")
    print(asdict(cfg))
    print(f"restarts={cfg.restarts} ({type(cfg.restarts).__name__})")

    results = []
    for restart in range(1, cfg.restarts + 1):
        results.append(train_multistate(cfg, restart))

    if len(results) == 0:
        raise RuntimeError("Nenhum restart foi executado; isto não deveria ocorrer após validate().")

    valid = [r for r in results if r["criteria_ok"]]
    if valid:
        best = min(valid, key=lambda r: float(np.max(r["rho"])))
    else:
        best = min(results, key=lambda r: r["score"])

    pd.DataFrame([
        {
            "preset": name,
            "restart": r["restart"],
            "tempo_h": r["time_s"] / 3600.0,
            "rho_mean": float(np.mean(r["rho"])),
            "rho_max": float(np.max(r["rho"])),
            "norm_err": r["norm_err"],
            "ortho_err": r["ortho_err"],
            "modos_corretos": int(np.sum(r["nodes"] == EXPECTED_NODES)),
            "nodes": str(r["nodes"].tolist()),
            "criterios_ok": r["criteria_ok"],
        }
        for r in results
    ]).to_csv(OUT / f"C1_restarts_{name}.csv", index=False)

    return summarize_c1(cfg, best)




class GroundNet(nn.Module):
    def __init__(self, hidden: int = 128, layers: int = 4, fourier: int = 16):
        super().__init__()
        self.fourier = fourier
        nin = 1 + 2 * fourier
        seq = [nn.Linear(nin, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            seq.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        seq.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*seq)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, xcol: torch.Tensor, L: float):
        z = xcol / L
        ks = torch.arange(1, self.fourier + 1, dtype=xcol.dtype, device=xcol.device)[None, :]
        feat = torch.cat([z, torch.sin(math.pi * z * ks), torch.cos(math.pi * z * ks)], dim=1)
        return z * (1.0 - z) * self.net(feat)


def train_ground(Lval: float, seed: int = 12345, steps: int = 2200, n_grid: int = 900):
    seed_all(seed + int(round(100 * Lval)))
    x = torch.linspace(0.0, Lval, n_grid, device=DEVICE, dtype=DTYPE)
    w = trap_weights_torch(x)
    model = GroundNet(hidden=128, layers=4, fourier=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        y = model(x.unsqueeze(1), Lval)[:, 0]
        norm = torch.sqrt(torch.sum(w * y * y) + 1e-30)
        p = y / norm
        dp = d1(p[:, None], x[1] - x[0])[:, 0]
        U = MASS * MASS * OMEGA2 - 4.0 * MASS * LAMBDA * x
        E = torch.sum(w * (dp * dp + U * p * p)) / (2.0 * MASS)
        E.backward()
        optimizer.step()
        if step == 1 or step % 500 == 0:
            print(f" C2 L={Lval:.2f} step={step:4d} E1={float(E.detach().cpu()):.9f}")

    with torch.no_grad():
        y = model(x.unsqueeze(1), Lval)[:, 0]
        norm = torch.sqrt(torch.sum(w * y * y) + 1e-30)
        p = y / norm
        dp = d1(p[:, None], x[1] - x[0])[:, 0]
        U = MASS * MASS * OMEGA2 - 4.0 * MASS * LAMBDA * x
        E = torch.sum(w * (dp * dp + U * p * p)) / (2.0 * MASS)
        D2 = d2(p[:, None], x[1] - x[0])[:, 0]
        R = -D2 + U * p - 2.0 * MASS * E * p
        wi = w[2:-2]
        numer = torch.sqrt(torch.sum(wi * R[2:-2] ** 2) + 1e-30)
        scale = (
            torch.abs(D2[2:-2])
            + torch.abs(U[2:-2] * p[2:-2])
            + torch.abs(2.0 * MASS * E * p[2:-2])
        )
        denom = torch.sqrt(torch.sum(wi * scale**2) + 1e-30)
        rho = numer / (denom + 1e-30)
        norm_err = torch.abs(torch.sum(w * p * p) - 1.0)

    return float(E.cpu()), float(rho.cpu()), float(norm_err.cpu())


def run_c2(smoke: bool = False):
    values = [3.0, 4.0] if smoke else L_SCAN
    rows = []
    for Lval in values:
        print(f"\nC2 | L={Lval:.2f}")
        if smoke:
            n_grid = 120
            steps = 2
            n_basis = 40
        else:

            n_grid = max(750, int(round(300 * Lval)))
            steps = 2200
            n_basis = 240

        E1_pinn, rho, norm_err = train_ground(Lval, steps=steps, n_grid=n_grid)
        x_np = np.linspace(0.0, Lval, n_grid)
        E1_gal = float(galerkin_solution(x_np, Lval, n_basis=n_basis, n_states=1)[0][0])
        rows.append({
            "L": Lval,
            "E1_PINN": E1_pinn,
            "E1_Galerkin": E1_gal,
            "Residual_E1_PINN": rho,
            "ErroNorm_E1_PINN": norm_err,
            "N_GRID": n_grid,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("SMOKE_C2.csv" if smoke else "C2_E1_vs_L.csv"), index=False)

    if smoke:
        return {"smoke": True, "rows": len(df)}

    idx_p = df["E1_PINN"].idxmin()
    idx_g = df["E1_Galerkin"].idxmin()
    Lmin_p = float(df.loc[idx_p, "L"])
    Lmin_g = float(df.loc[idx_g, "L"])


    dE_gal = np.abs(np.diff(df["E1_Galerkin"].to_numpy()))
    stabilization_L = None
    if len(dE_gal) > 0:

        threshold = max(1e-8, 1e-4 * abs(float(df["E1_Galerkin"].iloc[-1])))
        candidates = np.where(dE_gal <= threshold)[0]
        if len(candidates):
            stabilization_L = float(df["L"].iloc[candidates[0] + 1])

    summary = {
        "L_min_E1_PINN_na_grade": Lmin_p,
        "L_min_E1_Galerkin_na_grade": Lmin_g,
        "L_inicio_estabilizacao_Galerkin_diagnostico": stabilization_L,
        "observacao": (
            "O mínimo é apenas o mínimo dentro da grade testada. Não selecionar L exclusivamente por E1; "
            "interpretar junto com residual, normalização, ortogonalidade e validade modal do C1."
        ),
    }
    (OUT / "C2_resumo_L_otimo.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    plt.figure(figsize=(8, 5))
    plt.plot(df["L"], df["E1_PINN"], "o-", label="PINN E1")
    plt.plot(df["L"], df["E1_Galerkin"], "s--", label="Galerkin E1")
    plt.xlabel("L")
    plt.ylabel("E1")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "C2_E1_vs_L.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(df["L"], df["Residual_E1_PINN"], "o-")
    plt.yscale("log")
    plt.axhline(TOL_RHO, color="0.6", linestyle="--", linewidth=0.8)
    plt.xlabel("L")
    plt.ylabel("Residual relativo de E1")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "C2_residual_E1_vs_L.png", dpi=300)
    plt.close()

    return summary




def integrate(c1: dict, c2: dict):
    final = {
        "C1": c1,
        "C2": c2,
        "criterios": {
            "normalizacao": TOL_NORM,
            "ortogonalidade": TOL_ORTHO,
            "rho_max": TOL_RHO,
            "nodes_esperados": EXPECTED_NODES.tolist(),
        },
    }
    if c1["criterios_ok"]:
        final["interpretacao_automatica"] = (
            "L=4 tornou-se modalmente válido com capacidade ampliada. Isto apoia a hipótese de que "
            "a falha anterior estava associada à resolução/capacidade fixa, e não ao domínio isoladamente."
        )
    else:
        final["interpretacao_automatica"] = (
            "A capacidade ampliada testada não foi suficiente para tornar L=4 modalmente válido. "
            "Não concluir que L=4 é inadequado sem novos testes."
        )
    (OUT / "RESUMO_FINAL_EXPERIMENTO_C.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + final["interpretacao_automatica"])




def smoke_test():
    print("\nSMOKE TEST — validação estrutural")
    for name, cfg in PRESETS_C1.items():
        cfg.validate()
        assert isinstance(cfg.restarts, int) and cfg.restarts >= 1
        print(f" {name}: OK | restarts={cfg.restarts} ({type(cfg.restarts).__name__})")


    x = np.linspace(0.0, 4.0, 120)
    Ea, _ = analytical_solution(x, n_states=3)
    Eg, _ = galerkin_solution(x, 4.0, n_basis=40, n_states=3)
    if not (np.all(np.isfinite(Ea)) and np.all(np.isfinite(Eg))):
        raise RuntimeError("Valores não finitos no teste Analítico/Galerkin.")


    cfg = Config(
        name="smoke",
        L=4.0,
        n_grid=80,
        hidden=24,
        layers=2,
        fourier=4,
        var_steps=1,
        res_steps=1,
        lr_var=2e-4,
        lr_res=1e-4,
        restarts=1,
        lbfgs_steps=0,
        seed=1234,
        print_every=1,
    )
    cfg.validate()
    seed_all(cfg.seed)
    xt = torch.linspace(0.0, cfg.L, cfg.n_grid, device=DEVICE, dtype=DTYPE)
    wt = trap_weights_torch(xt)
    model = MultiStateNet(cfg.hidden, cfg.layers, cfg.fourier, N_STATES).to(DEVICE)
    E, P = ritz(model, xt, wt, cfg.L)
    rho = residual_metrics(E, P, xt, wt)
    G, nerr, oerr = norm_ortho_errors(P, wt)
    assert E.shape == (N_STATES,)
    assert P.shape == (cfg.n_grid, N_STATES)
    assert rho.shape == (N_STATES,)
    assert torch.isfinite(E).all() and torch.isfinite(rho).all()
    print(" Pipeline neural: OK")
    print(f" max|G-I|={float(torch.max(torch.abs(G-torch.eye(N_STATES,device=DEVICE,dtype=DTYPE)))):.3e}")
    print(" E1 inicial=", float(E[0]))
    print(" E10 inicial=", float(E[-1]))


    run_c2(smoke=True)
    print("\nSMOKE TEST: APROVADO")




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Teste rápido; não gera resultado científico.")
    parser.add_argument("--c1", action="store_true", help="Executa apenas C1.")
    parser.add_argument("--c2", action="store_true", help="Executa apenas C2.")
    parser.add_argument("--auto", action="store_true", help="Executa C1 medium, high se necessário, depois C2.")
    parser.add_argument("--preset", choices=["medium", "high"], default="medium")
    args = parser.parse_args()

    print("=" * 92)
    print("EXPERIMENTO C V2 — DOMÍNIO ÓTIMO + CAPACIDADE PINN")
    print("=" * 92)
    print(f"Device: {DEVICE} | dtype: {DTYPE}")
    print(f"beta={BETA} sigma={SIGMA} k={K} Lambda={LAMBDA} states={N_STATES}")
    print(f"Tolerâncias: norm={TOL_NORM} ortho={TOL_ORTHO} rho={TOL_RHO}")
    print(f"Saída: {OUT}")

    if args.smoke:
        smoke_test()
        return

    if args.c2:
        print(run_c2(smoke=False))
        return

    if args.c1:
        print(run_c1(args.preset))
        return


    c1 = run_c1("medium")
    if not c1["criterios_ok"]:
        print("\nMEDIUM não satisfez todos os critérios; iniciando HIGH...")
        c1 = run_c1("high")
    else:
        print("\nMEDIUM satisfez todos os critérios; HIGH dispensado.")

    c2 = run_c2(smoke=False)
    integrate(c1, c2)


if __name__ == "__main__":
    main()
