# -*- coding: utf-8 -*-
"""
EXPERIMENTO F — ROBUSTEZ A SEMENTES ALEATÓRIAS
===============================================

Objetivo científico
-------------------
Avaliar se a configuração final de maior capacidade usada em L=4 é robusta
à inicialização aleatória da rede.

Configuração fixa:
    L          = 4.0
    k          = -1
    Lambda     = -1
    n_states   = 10
    n_grid     = 1200
    hidden     = 192
    layers     = 5
    Fourier    = 16
    var_steps  = 5000
    res_steps  = 4000
    lr_var     = 2e-4
    lr_res     = 1e-4
    L-BFGS     = 250
    float64

A única variável entre as execuções científicas é a SEMENTE.

Por padrão são executadas 5 sementes independentes:
    20260905, 20260906, 20260907, 20260908, 20260909

Também é possível executar 10 sementes:
    python -u experimento_F_seeds.py --n-seeds 10

Critérios por semente:
    nodes == [0,1,2,3,4,5,6,7,8,9]
    rho_max <= 1e-3
    norm_err <= 1e-10
    ortho_err <= 1e-10

A solução analítica e Galerkin NÃO participam do treinamento.
São usadas apenas para avaliação posterior.

Execução:
    python -u experimento_F_seeds.py --smoke
    python -u experimento_F_seeds.py
    python -u experimento_F_seeds.py --n-seeds 10
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, asdict, replace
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
L_DOMAIN = 4.0
N_STATES = 10

MASS = 6.0 * (BETA + 2.0) / SIGMA
OMEGA2 = 2.0 * K / (BETA + 2.0)

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(DTYPE)

BASE_DIR = Path(__file__).resolve().parent
OUT = BASE_DIR / "resultados_experimento_F"
FIG = OUT / "figuras"
CKPT = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

TOL_NORM = 1e-10
TOL_ORTHO = 1e-10
TOL_RHO = 1e-3
EXPECTED_NODES = np.arange(N_STATES, dtype=int)

DEFAULT_SEEDS = [
    20260905,
    20260906,
    20260907,
    20260908,
    20260909,
]

EXTRA_SEEDS = [
    20260910,
    20260911,
    20260912,
    20260913,
    20260914,
]


@dataclass(frozen=True)
class Config:
    name: str = "F_seed_robustness"
    L: float = 4.0
    n_grid: int = 1200
    hidden: int = 192
    layers: int = 5
    fourier: int = 16
    var_steps: int = 5000
    res_steps: int = 4000
    lr_var: float = 2.0e-4
    lr_res: float = 1.0e-4
    lbfgs_steps: int = 250
    print_every: int = 250

    def validate(self):
        for name in (
            "n_grid", "hidden", "layers", "fourier",
            "var_steps", "res_steps", "lbfgs_steps", "print_every"
        ):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} deve ser int; recebido {value!r}.")
            if value < 0:
                raise ValueError(f"{name} deve ser >= 0.")
        if self.n_grid < 50:
            raise ValueError("n_grid muito pequeno.")
        if self.L <= 0:
            raise ValueError("L deve ser positivo.")
        if self.lr_var <= 0 or self.lr_res <= 0:
            raise ValueError("Learning rates devem ser positivos.")


CFG = Config()






def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trap_weights_np(x: np.ndarray) -> np.ndarray:
    dx = float(x[1] - x[0])
    w = np.full_like(x, dx, dtype=float)
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def trap_weights_torch(x: torch.Tensor) -> torch.Tensor:
    dx = x[1] - x[0]
    w = torch.ones_like(x) * dx
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def normalize_cols(P: np.ndarray, x: np.ndarray) -> np.ndarray:
    w = trap_weights_np(x)
    out = np.array(P, dtype=float, copy=True)
    for j in range(out.shape[1]):
        nrm = np.sqrt(np.sum(w * out[:, j] ** 2))
        if nrm > 0:
            out[:, j] /= nrm
    return out


def align_sign(reference: np.ndarray, candidate: np.ndarray, x: np.ndarray) -> np.ndarray:
    w = trap_weights_np(x)
    out = candidate.copy()
    for j in range(min(reference.shape[1], candidate.shape[1])):
        ov = np.sum(w * reference[:, j] * out[:, j])
        if ov < 0:
            out[:, j] *= -1.0
    return out


def count_nodes(y: np.ndarray, tol_frac: float = 2e-3) -> int:
    yy = np.asarray(y, dtype=float)
    scale = max(float(np.max(np.abs(yy))), 1e-30)
    tol = tol_frac * scale
    vals = yy[1:-1][np.abs(yy[1:-1]) > tol]
    if len(vals) < 2:
        return 0
    signs = np.sign(vals)
    return int(np.sum(signs[1:] * signs[:-1] < 0))






def analytical_solution(x: np.ndarray, n_states: int = N_STATES):
    roots = ai_zeros(n_states)[0]
    alpha = (4.0 * MASS * abs(LAMBDA)) ** (1.0 / 3.0)
    energies = (
        0.5 * MASS * OMEGA2
        - (2.0 * LAMBDA**2 / MASS) ** (1.0 / 3.0) * roots
    )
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


def galerkin_solution(
    x: np.ndarray, L: float, n_basis: int = 400, n_states: int = N_STATES
):
    n = np.arange(1, n_basis + 1, dtype=float)
    X = x_matrix_sine(n_basis, L)
    H = (
        np.diag((n * math.pi / L) ** 2 + MASS * MASS * OMEGA2)
        - 4.0 * MASS * LAMBDA * X
    )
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
        ks = torch.arange(
            1, self.fourier + 1, dtype=xcol.dtype, device=xcol.device
        )[None, :]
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

    H = (
        D.T @ (w[:, None] * D)
        + Q.T @ ((w * U)[:, None] * Q)
    )
    H = 0.5 * (H + H.T)

    lam, V = torch.linalg.eigh(H)
    P = Q @ V

    return lam / (2.0 * MASS), P


def residual_metrics(
    E: torch.Tensor, P: torch.Tensor, x: torch.Tensor, w: torch.Tensor
):
    dx = x[1] - x[0]
    D2 = d2(P, dx)

    U = MASS * MASS * OMEGA2 - 4.0 * MASS * LAMBDA * x

    R = (
        -D2
        + U[:, None] * P
        - (2.0 * MASS * E)[None, :] * P
    )

    wi = w[2:-2].unsqueeze(1)
    Ri = R[2:-2]
    Pi = P[2:-2]
    D2i = D2[2:-2]
    Ui = U[2:-2].unsqueeze(1)

    nr = torch.sqrt(torch.sum(wi * Ri**2, dim=0) + 1e-30)

    scale = (
        torch.abs(D2i)
        + torch.abs(Ui * Pi)
        + torch.abs((2.0 * MASS * E)[None, :] * Pi)
    )
    ns = torch.sqrt(torch.sum(wi * scale**2, dim=0) + 1e-30)

    return nr / (ns + 1e-30)


def norm_ortho_errors(P: torch.Tensor, w: torch.Tensor):
    G = P.T @ (w[:, None] * P)
    diag = torch.diag(G)
    norm_err = torch.max(torch.abs(diag - 1.0))
    off = G - torch.diag(diag)
    ortho_err = torch.max(torch.abs(off))
    return G, norm_err, ortho_err






def train_seed(cfg: Config, seed: int):
    cfg.validate()
    seed_all(seed)

    x = torch.linspace(
        0.0, cfg.L, cfg.n_grid, device=DEVICE, dtype=DTYPE
    )
    w = trap_weights_torch(x)

    model = MultiStateNet(
        cfg.hidden, cfg.layers, cfg.fourier, N_STATES
    ).to(DEVICE)

    t0 = time.perf_counter()

    print("\n" + "=" * 96)
    print(
        f"EXPERIMENTO F | seed={seed} | L={cfg.L} | grid={cfg.n_grid} | "
        f"hidden={cfg.hidden} | layers={cfg.layers} | Fourier={cfg.fourier}"
    )
    print("=" * 96)




    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_var)

    best_state = None
    best_loss = float("inf")
    stale = 0
    patience = 1000

    for step in range(1, cfg.var_steps + 1):
        optimizer.zero_grad(set_to_none=True)

        E, P = ritz(model, x, w, cfg.L)
        gaps = E[1:] - E[:-1]

        loss = E.sum() + 5.0 * torch.mean(
            torch.relu(1e-6 - gaps) ** 2
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        lv = float(loss.detach().cpu())
        if lv < best_loss - 1e-11:
            best_loss = lv
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1

        if step == 1 or step % cfg.print_every == 0:
            print(
                f" VAR {step:5d} | "
                f"meanE={float(E.mean().detach().cpu()):.9f} | "
                f"E1={float(E[0].detach().cpu()):.9f} | "
                f"E10={float(E[-1].detach().cpu()):.9f}"
            )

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
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1

        if step == 1 or step % cfg.print_every == 0:
            print(
                f" RES {step:5d} | "
                f"rho_mean={float(rho.mean().detach().cpu()):.3e} | "
                f"rho_max={rv:.3e}"
            )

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

    x_np = x.detach().cpu().numpy()
    E_np = E.detach().cpu().numpy()
    P_np = P.detach().cpu().numpy()
    rho_np = rho.detach().cpu().numpy()
    G_np = G.detach().cpu().numpy()

    P_np = normalize_cols(P_np, x_np)

    nodes = np.array(
        [count_nodes(P_np[:, j]) for j in range(N_STATES)],
        dtype=int,
    )

    norm_err = float(norm_err_t.detach().cpu())
    ortho_err = float(ortho_err_t.detach().cpu())

    modal_ok = bool(np.array_equal(nodes, EXPECTED_NODES))
    modes_correct = int(np.sum(nodes == EXPECTED_NODES))

    criteria_ok = bool(
        modal_ok
        and float(np.max(rho_np)) <= TOL_RHO
        and norm_err <= TOL_NORM
        and ortho_err <= TOL_ORTHO
    )

    elapsed = time.perf_counter() - t0


    E_a, P_a = analytical_solution(x_np)
    E_g, P_g = galerkin_solution(
        x_np, cfg.L, n_basis=400, n_states=N_STATES
    )

    P_g = align_sign(P_a, P_g, x_np)
    P_np = align_sign(P_a, P_np, x_np)

    rel_pg = np.abs(E_np - E_g) / np.maximum(np.abs(E_g), 1e-12)
    rel_pa = np.abs(E_np - E_a) / np.maximum(np.abs(E_a), 1e-12)
    abs_pg = np.abs(E_np - E_g)
    abs_pa = np.abs(E_np - E_a)


    gap_p = np.diff(E_np)
    gap_g = np.diff(E_g)
    gap_a = np.diff(E_a)
    gap_rel_pg = np.abs(gap_p - gap_g) / np.maximum(np.abs(gap_g), 1e-12)
    gap_rel_pa = np.abs(gap_p - gap_a) / np.maximum(np.abs(gap_a), 1e-12)

    torch.save(
        {
            "config": asdict(cfg),
            "seed": seed,
            "state_dict": model.state_dict(),
            "E": E_np.tolist(),
            "rho": rho_np.tolist(),
            "nodes": nodes.tolist(),
            "norm_err": norm_err,
            "ortho_err": ortho_err,
            "criteria_ok": criteria_ok,
        },
        CKPT / f"F_seed_{seed}.pt",
    )

    np.savez_compressed(
        OUT / f"F_seed_{seed}.npz",
        x=x_np,
        P_analitico=P_a,
        P_galerkin=P_g,
        P_pinn=P_np,
        E_analitico=E_a,
        E_galerkin=E_g,
        E_pinn=E_np,
        rho=rho_np,
        nodes=nodes,
        Gram=G_np,
        gaps_pinn=gap_p,
        gaps_galerkin=gap_g,
        gaps_analitico=gap_a,
    )

    pd.DataFrame({
        "nivel": np.arange(1, N_STATES + 1),
        "Analitico": E_a,
        "Galerkin": E_g,
        "PINN": E_np,
        "ErroRel_PINN_Galerkin": rel_pg,
        "ErroAbs_PINN_Galerkin": abs_pg,
        "ErroRel_PINN_Analitico": rel_pa,
        "ErroAbs_PINN_Analitico": abs_pa,
        "Residual": rho_np,
        "Nos_PINN": nodes,
        "Nos_esperado": EXPECTED_NODES,
    }).to_csv(
        OUT / f"F_energias_seed_{seed}.csv",
        index=False,
    )

    pd.DataFrame({
        "gap": [f"E{j+2}-E{j+1}" for j in range(N_STATES - 1)],
        "Analitico": gap_a,
        "Galerkin": gap_g,
        "PINN": gap_p,
        "ErroRel_PINN_Galerkin": gap_rel_pg,
        "ErroRel_PINN_Analitico": gap_rel_pa,
    }).to_csv(
        OUT / f"F_gaps_seed_{seed}.csv",
        index=False,
    )

    print(
        f" FINAL seed={seed} | modos={modes_correct}/10 | "
        f"nodes={nodes.tolist()} | rho_max={np.max(rho_np):.3e} | "
        f"norm={norm_err:.3e} | ortho={ortho_err:.3e} | "
        f"erro médio PINN-Gal={np.mean(rel_pg):.3e} | "
        f"criteria_ok={criteria_ok}"
    )

    return {
        "seed": seed,
        "x": x_np,
        "E": E_np,
        "P": P_np,
        "E_a": E_a,
        "E_g": E_g,
        "P_a": P_a,
        "P_g": P_g,
        "rho": rho_np,
        "G": G_np,
        "nodes": nodes,
        "norm_err": norm_err,
        "ortho_err": ortho_err,
        "modal_ok": modal_ok,
        "modes_correct": modes_correct,
        "criteria_ok": criteria_ok,
        "time_s": elapsed,
        "rel_pg": rel_pg,
        "rel_pa": rel_pa,
        "abs_pg": abs_pg,
        "abs_pa": abs_pa,
        "gap_rel_pg": gap_rel_pg,
        "gap_rel_pa": gap_rel_pa,
    }






def integrate(results: list[dict], cfg: Config):
    if not results:
        raise ValueError("Nenhum resultado para integrar.")

    rows = []
    for r in results:
        rows.append({
            "seed": r["seed"],
            "tempo_h": r["time_s"] / 3600.0,
            "modos_corretos": r["modes_correct"],
            "modal_ok": r["modal_ok"],
            "rho_mean": float(np.mean(r["rho"])),
            "rho_max": float(np.max(r["rho"])),
            "norm_err": r["norm_err"],
            "ortho_err": r["ortho_err"],
            "erro_medio_PINN_Galerkin": float(np.mean(r["rel_pg"])),
            "erro_max_PINN_Galerkin": float(np.max(r["rel_pg"])),
            "erro_abs_medio_PINN_Galerkin": float(np.mean(r["abs_pg"])),
            "erro_medio_PINN_Analitico": float(np.mean(r["rel_pa"])),
            "erro_max_PINN_Analitico": float(np.max(r["rel_pa"])),
            "erro_gap_medio_PINN_Galerkin": float(np.mean(r["gap_rel_pg"])),
            "erro_gap_medio_PINN_Analitico": float(np.mean(r["gap_rel_pa"])),
            "criteria_ok": r["criteria_ok"],
            "nodes": str(r["nodes"].tolist()),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "F_Tabela_Sementes.csv", index=False)

    success_count = int(df["criteria_ok"].sum())
    n_runs = len(df)
    success_rate = success_count / n_runs


    numeric_cols = [
        "tempo_h",
        "modos_corretos",
        "rho_mean",
        "rho_max",
        "norm_err",
        "ortho_err",
        "erro_medio_PINN_Galerkin",
        "erro_max_PINN_Galerkin",
        "erro_abs_medio_PINN_Galerkin",
        "erro_medio_PINN_Analitico",
        "erro_max_PINN_Analitico",
        "erro_gap_medio_PINN_Galerkin",
        "erro_gap_medio_PINN_Analitico",
    ]

    stat_rows = []
    for col in numeric_cols:
        values = df[col].astype(float).to_numpy()
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        cv = float(std / abs(mean)) if abs(mean) > 1e-30 else np.nan
        stat_rows.append({
            "metrica": col,
            "media": mean,
            "desvio_padrao": std,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "coef_variacao": cv,
        })

    pd.DataFrame(stat_rows).to_csv(
        OUT / "F_Estatisticas_Globais.csv",
        index=False,
    )


    E_stack = np.vstack([r["E"] for r in results])
    rel_pg_stack = np.vstack([r["rel_pg"] for r in results])
    rel_pa_stack = np.vstack([r["rel_pa"] for r in results])
    rho_stack = np.vstack([r["rho"] for r in results])

    E_a = results[0]["E_a"]
    E_g = results[0]["E_g"]

    energy_stats = pd.DataFrame({
        "nivel": np.arange(1, N_STATES + 1),
        "Analitico": E_a,
        "Galerkin": E_g,
        "PINN_media": np.mean(E_stack, axis=0),
        "PINN_std": np.std(E_stack, axis=0, ddof=1) if n_runs > 1 else 0.0,
        "PINN_min": np.min(E_stack, axis=0),
        "PINN_max": np.max(E_stack, axis=0),
        "ErroRel_PINN_Galerkin_media": np.mean(rel_pg_stack, axis=0),
        "ErroRel_PINN_Galerkin_std": (
            np.std(rel_pg_stack, axis=0, ddof=1) if n_runs > 1 else 0.0
        ),
        "ErroRel_PINN_Analitico_media": np.mean(rel_pa_stack, axis=0),
        "Residual_media": np.mean(rho_stack, axis=0),
        "Residual_std": np.std(rho_stack, axis=0, ddof=1) if n_runs > 1 else 0.0,
    })
    energy_stats.to_csv(
        OUT / "F_Estatisticas_por_Nivel.csv",
        index=False,
    )


    nodes_stack = np.vstack([r["nodes"] for r in results])
    modal_level_success = np.mean(
        nodes_stack == EXPECTED_NODES[None, :],
        axis=0
    )

    pd.DataFrame({
        "nivel": np.arange(1, N_STATES + 1),
        "nos_esperado": EXPECTED_NODES,
        "taxa_acerto_nodal": modal_level_success,
    }).to_csv(
        OUT / "F_Taxa_Acerto_Nodal_por_Nivel.csv",
        index=False,
    )





    seeds = [str(r["seed"]) for r in results]

    plt.figure(figsize=(9, 5))
    plt.bar(seeds, df["rho_max"].to_numpy())
    plt.axhline(TOL_RHO, linestyle="--", linewidth=1.0, label=r"$\rho_{\max}=10^{-3}$")
    plt.yscale("log")
    plt.xlabel("Semente")
    plt.ylabel(r"$\rho_{\max}$")
    plt.title("Experimento F — residual máximo por semente")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigF01_RhoMax_por_Semente.png", dpi=300)
    plt.savefig(FIG / "FigF01_RhoMax_por_Semente.pdf")
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.bar(seeds, df["erro_medio_PINN_Galerkin"].to_numpy())
    plt.yscale("log")
    plt.xlabel("Semente")
    plt.ylabel("Erro relativo médio PINN–Galerkin")
    plt.title("Experimento F — erro espectral por semente")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigF02_Erro_PINN_Galerkin_por_Semente.png", dpi=300)
    plt.savefig(FIG / "FigF02_Erro_PINN_Galerkin_por_Semente.pdf")
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.bar(seeds, df["modos_corretos"].to_numpy())
    plt.axhline(10, linestyle="--", linewidth=1.0)
    plt.ylim(0, 10.5)
    plt.xlabel("Semente")
    plt.ylabel("Modos com contagem nodal correta")
    plt.title("Experimento F — robustez modal")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigF03_Modos_Corretos_por_Semente.png", dpi=300)
    plt.savefig(FIG / "FigF03_Modos_Corretos_por_Semente.pdf")
    plt.close()

    levels = np.arange(1, N_STATES + 1)

    plt.figure(figsize=(9, 5.5))
    plt.errorbar(
        levels,
        np.mean(E_stack, axis=0),
        yerr=(np.std(E_stack, axis=0, ddof=1) if n_runs > 1 else None),
        marker="o",
        capsize=4,
        label="PINN: média ± desvio-padrão",
    )
    plt.plot(levels, E_g, "s--", label="Galerkin")
    plt.plot(levels, E_a, "d:", label="Analítico")
    plt.xlabel("Nível")
    plt.ylabel("Energia")
    plt.xticks(levels)
    plt.title("Experimento F — estabilidade das energias entre sementes")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigF04_Energias_Media_STD.png", dpi=300)
    plt.savefig(FIG / "FigF04_Energias_Media_STD.pdf")
    plt.close()


    abs_pg_stack = np.vstack([r["abs_pg"] for r in results])

    plt.figure(figsize=(10, 5.5))
    plt.boxplot(
        [abs_pg_stack[:, j] for j in range(N_STATES)],
        tick_labels=[str(i) for i in levels],
    )
    plt.yscale("log")
    plt.xlabel("Nível")
    plt.ylabel(r"$|E_n^{PINN}-E_n^{Gal}|$")
    plt.title("Experimento F — dispersão do erro absoluto entre sementes")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigF05_Boxplot_Erro_Absoluto.png", dpi=300)
    plt.savefig(FIG / "FigF05_Boxplot_Erro_Absoluto.pdf")
    plt.close()


    idx = 9
    xref = results[0]["x"]
    Pa = results[0]["P_a"]

    plt.figure(figsize=(9, 5.5))
    plt.axhline(0.0, linestyle="--", linewidth=0.8)
    plt.plot(xref, Pa[:, idx], linewidth=2.0, label="Analítico")

    for r in results:
        y = r["P"][:, idx]
        plt.plot(
            r["x"],
            y,
            label=f"seed {r['seed']} (nós={int(r['nodes'][idx])})"
        )

    plt.xlabel("x")
    plt.ylabel(r"$\psi_{10}(x)$")
    plt.title("Experimento F — estado 10 entre sementes")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigF06_Estado10_Sementes.png", dpi=300)
    plt.savefig(FIG / "FigF06_Estado10_Sementes.pdf")
    plt.close()

    final_summary = {
        "experiment": "F_seed_robustness",
        "config": asdict(cfg),
        "seeds": [int(r["seed"]) for r in results],
        "n_runs": n_runs,
        "success_count": success_count,
        "success_rate": success_rate,
        "all_modal_ok": bool(np.all(df["modal_ok"].to_numpy(dtype=bool))),
        "all_criteria_ok": bool(np.all(df["criteria_ok"].to_numpy(dtype=bool))),
        "rho_max_mean": float(df["rho_max"].mean()),
        "rho_max_std": float(df["rho_max"].std(ddof=1)) if n_runs > 1 else 0.0,
        "error_PG_mean_of_means": float(df["erro_medio_PINN_Galerkin"].mean()),
        "error_PG_std_of_means": (
            float(df["erro_medio_PINN_Galerkin"].std(ddof=1))
            if n_runs > 1 else 0.0
        ),
        "modes_correct_mean": float(df["modos_corretos"].mean()),
        "interpretation_rule": (
            "Robustez forte: todas ou quase todas as sementes satisfazem "
            "simultaneamente sequência nodal, rho_max, normalização e "
            "ortogonalidade. A dispersão das energias deve ser reportada "
            "como média ± desvio-padrão."
        ),
    }

    (OUT / "F_Resumo_Final.json").write_text(
        json.dumps(final_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lines = [
        "EXPERIMENTO F — ROBUSTEZ A SEMENTES",
        "=" * 72,
        "",
        f"Número de execuções: {n_runs}",
        f"Sucessos completos: {success_count}/{n_runs}",
        f"Taxa de sucesso: {100.0*success_rate:.1f}%",
        f"rho_max: média={final_summary['rho_max_mean']:.3e}, "
        f"std={final_summary['rho_max_std']:.3e}",
        f"Erro médio PINN-Galerkin entre execuções: "
        f"média={final_summary['error_PG_mean_of_means']:.3e}, "
        f"std={final_summary['error_PG_std_of_means']:.3e}",
        "",
        "Arquivos principais:",
        "F_Tabela_Sementes.csv",
        "F_Estatisticas_Globais.csv",
        "F_Estatisticas_por_Nivel.csv",
        "F_Taxa_Acerto_Nodal_por_Nivel.csv",
        "F_Resumo_Final.json",
        "",
        "INTERPRETAÇÃO:",
        "- Não validar robustez apenas pela energia.",
        "- Exigir conjuntamente nós, residual, normalização e ortogonalidade.",
        "- Reportar média ± desvio-padrão entre sementes.",
        "- Para energias próximas de zero, complementar erro relativo com erro absoluto.",
    ]

    (OUT / "LEIA_ME_RESULTADOS_F.txt").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n" + "=" * 96)
    print("EXPERIMENTO F CONCLUÍDO")
    print("=" * 96)
    print(
        df[[
            "seed", "modos_corretos", "rho_max",
            "erro_medio_PINN_Galerkin", "criteria_ok"
        ]].to_string(index=False)
    )
    print(
        f"\nTaxa de sucesso: {success_count}/{n_runs} "
        f"({100.0*success_rate:.1f}%)"
    )
    print("Resultados:", OUT)






def smoke_test():
    print("=" * 96)
    print("SMOKE TEST — NÃO USAR ESTES NÚMEROS NO ARTIGO")
    print("=" * 96)

    cfg = replace(
        CFG,
        n_grid=160,
        hidden=48,
        layers=3,
        fourier=6,
        var_steps=10,
        res_steps=10,
        lbfgs_steps=0,
        print_every=5,
    )

    for seed in [101, 202]:
        r = train_seed(cfg, seed)
        print(
            f"[SMOKE OK] seed={seed}: "
            f"E1={r['E'][0]:.6f}, rho_max={np.max(r['rho']):.3e}"
        )

    print("\nSMOKE TEST concluído.")






def select_seeds(n_seeds: int) -> list[int]:
    if n_seeds < 1:
        raise ValueError("n_seeds deve ser >= 1.")

    pool = DEFAULT_SEEDS + EXTRA_SEEDS

    if n_seeds <= len(pool):
        return pool[:n_seeds]


    extra = []
    start = pool[-1] + 1
    while len(pool) + len(extra) < n_seeds:
        extra.append(start + len(extra))

    return pool + extra


def main():
    parser = argparse.ArgumentParser(
        description="Experimento F — robustez a sementes aleatórias."
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=5,
        help="Número de sementes independentes (padrão: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Executa uma única semente específica.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Teste rápido de pipeline; não é resultado científico.",
    )
    args = parser.parse_args()

    print("=" * 96)
    print("EXPERIMENTO F — SEED ROBUSTNESS")
    print("=" * 96)
    print(f"Device: {DEVICE}")
    print(f"Dtype : {DTYPE}")
    print(
        f"beta={BETA} sigma={SIGMA} k={K} Lambda={LAMBDA} "
        f"L={L_DOMAIN} states={N_STATES}"
    )
    print("Configuração fixa:", asdict(CFG))
    print(
        f"Tolerâncias: norm={TOL_NORM:g} "
        f"ortho={TOL_ORTHO:g} rho={TOL_RHO:g}"
    )

    if args.smoke:
        smoke_test()
        return

    if args.seed is not None:
        seeds = [int(args.seed)]
    else:
        seeds = select_seeds(args.n_seeds)

    print("Sementes:", seeds)

    results = []
    for seed in seeds:
        results.append(train_seed(CFG, seed))

    integrate(results, CFG)


if __name__ == "__main__":
    main()
