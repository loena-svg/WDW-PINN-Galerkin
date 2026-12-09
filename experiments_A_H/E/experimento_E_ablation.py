# -*- coding: utf-8 -*-
"""
EXPERIMENTO E — ABLATION STUDY CONTROLADO EM L=4
=================================================

Objetivo científico
-------------------
Separar, em um desenho fatorial 2x2, o efeito de:

(1) resolução espacial / número de pontos da malha:
        LOW  = 900
        HIGH = 1200

(2) capacidade da rede:
        SMALL = hidden=128, layers=4, Fourier=12
        LARGE = hidden=192, layers=5, Fourier=16

Todos os quatro casos usam EXATAMENTE o mesmo protocolo de otimização:
    var_steps  = 5000
    res_steps  = 4000
    lr_var     = 2e-4
    lr_res     = 1e-4
    lbfgs      = 250
    restarts   = 2

Isso é deliberado: no Experimento E queremos modificar somente os dois
fatores da ablação (grid e capacidade neural), evitando confundir esses
efeitos com mudanças simultâneas no treinamento.

Casos:
    E00 = grid  900 + rede SMALL  (B-like, sob protocolo controlado)
    E10 = grid 1200 + rede SMALL  (somente resolução aumenta)
    E01 = grid  900 + rede LARGE  (somente capacidade neural aumenta)
    E11 = grid 1200 + rede LARGE  (C-medium-like)

Problema físico:
    -psi''(x) + (m^2 omega_k^2 - 4 m Lambda x) psi(x) = 2 m E psi(x)
    x em [0,L], psi(0)=psi(L)=0

Parâmetros:
    beta=0.27, sigma=0.9999, k=-1, Lambda=-1, L=4, 10 estados.

A solução analítica é usada APENAS para validação posterior.
A PINN não recebe energias/autofunções analíticas como alvos.

Critérios:
    - nós esperados = [0,1,2,3,4,5,6,7,8,9]
    - rho_max <= 1e-3
    - erro de normalização <= 1e-10
    - erro de ortogonalidade <= 1e-10

Execução:
    python -u experimento_E_ablation.py --all
    python -u experimento_E_ablation.py --case E10
    python -u experimento_E_ablation.py --smoke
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
OUT = BASE_DIR / "resultados_experimento_E"
FIG = OUT / "figuras"
CKPT = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CKPT.mkdir(parents=True, exist_ok=True)

TOL_NORM = 1e-10
TOL_ORTHO = 1e-10
TOL_RHO = 1e-3
EXPECTED_NODES = np.arange(N_STATES, dtype=int)



HISTORICAL_B = {
    "label": "B original",
    "n_grid": 900,
    "hidden": 128,
    "layers": 4,
    "fourier": 12,
    "nodes": [0, 1, 2, 4, 4, 6, 7, 7, 8, 9],
    "modos_corretos": 7,
    "rho_mean": 9.85e-4,
    "rho_max": 2.08e-3,
    "erro_medio_PINN_Galerkin": 4.673346e-6,
    "erro_max_PINN_Galerkin": 1.631216e-5,
}
HISTORICAL_C = {
    "label": "C1 medium R1",
    "n_grid": 1200,
    "hidden": 192,
    "layers": 5,
    "fourier": 16,
    "nodes": list(range(10)),
    "modos_corretos": 10,
    "rho_max": 4.865e-4,
    "norm_err": 1.776e-15,
    "ortho_err": 6.586e-16,
}






@dataclass(frozen=True)
class Config:
    name: str
    grid_level: str
    net_level: str
    n_grid: int
    hidden: int
    layers: int
    fourier: int
    var_steps: int = 5000
    res_steps: int = 4000
    lr_var: float = 2.0e-4
    lr_res: float = 1.0e-4
    restarts: int = 2
    lbfgs_steps: int = 250
    seed: int = 20260905
    print_every: int = 250
    L: float = L_DOMAIN

    def validate(self):
        for name in ("n_grid", "hidden", "layers", "fourier", "var_steps",
                     "res_steps", "restarts", "lbfgs_steps", "seed", "print_every"):
            value = getattr(self, name)
            if not isinstance(value, int):
                raise TypeError(f"{name} deve ser int; recebido {value!r}.")
            if value < 0:
                raise ValueError(f"{name} deve ser >= 0; recebido {value}.")
        if self.n_grid < 50:
            raise ValueError("n_grid muito pequeno.")
        if self.restarts < 1:
            raise ValueError("restarts deve ser >= 1.")
        if self.L <= 0:
            raise ValueError("L deve ser positivo.")
        if self.lr_var <= 0 or self.lr_res <= 0:
            raise ValueError("Learning rates devem ser positivos.")


COMMON = dict(
    var_steps=5000,
    res_steps=4000,
    lr_var=2.0e-4,
    lr_res=1.0e-4,
    restarts=2,
    lbfgs_steps=250,
    seed=20260905,
    print_every=250,
    L=4.0,
)

CASES = {

    "E00": Config(
        name="E00_grid900_small",
        grid_level="LOW",
        net_level="SMALL",
        n_grid=900, hidden=128, layers=4, fourier=12, **COMMON
    ),

    "E10": Config(
        name="E10_grid1200_small",
        grid_level="HIGH",
        net_level="SMALL",
        n_grid=1200, hidden=128, layers=4, fourier=12, **COMMON
    ),

    "E01": Config(
        name="E01_grid900_large",
        grid_level="LOW",
        net_level="LARGE",
        n_grid=900, hidden=192, layers=5, fourier=16, **COMMON
    ),

    "E11": Config(
        name="E11_grid1200_large",
        grid_level="HIGH",
        net_level="LARGE",
        n_grid=1200, hidden=192, layers=5, fourier=16, **COMMON
    ),
}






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
    """
    Conta mudanças de sinal internas ignorando valores muito próximos de zero.
    Endpoints não são contados.
    """
    yy = np.asarray(y, dtype=float).copy()
    scale = max(np.max(np.abs(yy)), 1e-30)
    tol = tol_frac * scale
    interior = yy[1:-1]
    mask = np.abs(interior) > tol
    vals = interior[mask]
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


def galerkin_solution(x: np.ndarray, L: float, n_basis: int = 400,
                      n_states: int = N_STATES):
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
    """
    Produto interno contínuo: w(x)=1.
    O vetor w abaixo contém SOMENTE os pesos de quadratura trapezoidal.
    """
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


def residual_metrics(E: torch.Tensor, P: torch.Tensor,
                     x: torch.Tensor, w: torch.Tensor):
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






def train_case(cfg: Config, restart: int):
    cfg.validate()
    seed_all(cfg.seed + restart)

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
        f"{cfg.name} | restart={restart}/{cfg.restarts} | "
        f"grid={cfg.n_grid} | hidden={cfg.hidden} | "
        f"layers={cfg.layers} | Fourier={cfg.fourier}"
    )
    print(
        f"grid_level={cfg.grid_level} | net_level={cfg.net_level} | "
        f"L={cfg.L} | device={DEVICE} | dtype={DTYPE}"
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
                f" VAR {step:5d} | meanE={float(E.mean().detach().cpu()):.9f} | "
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
                f" RES {step:5d} | rho_mean={float(rho.mean()):.3e} | "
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

    E_np = E.detach().cpu().numpy()
    P_np = P.detach().cpu().numpy()
    x_np = x.detach().cpu().numpy()
    rho_np = rho.detach().cpu().numpy()
    G_np = G.detach().cpu().numpy()

    P_np = normalize_cols(P_np, x_np)
    nodes = np.array(
        [count_nodes(P_np[:, j]) for j in range(N_STATES)],
        dtype=int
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

    mismatches = N_STATES - modes_correct
    score = (
        1000.0 * mismatches
        + 10.0 * float(np.max(rho_np))
        + norm_err
        + ortho_err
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
    rel_ga = np.abs(E_g - E_a) / np.maximum(np.abs(E_a), 1e-12)

    checkpoint_path = CKPT / f"{cfg.name}_R{restart}.pt"
    torch.save(
        {
            "config": asdict(cfg),
            "restart": restart,
            "state_dict": model.state_dict(),
            "E": E_np.tolist(),
            "rho": rho_np.tolist(),
            "nodes": nodes.tolist(),
            "norm_err": norm_err,
            "ortho_err": ortho_err,
            "criteria_ok": criteria_ok,
        },
        checkpoint_path,
    )

    np.savez_compressed(
        OUT / f"{cfg.name}_R{restart}.npz",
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
    )

    print(
        f" FINAL | modes={modes_correct}/10 | nodes={nodes.tolist()} | "
        f"rho_max={np.max(rho_np):.3e} | norm={norm_err:.3e} | "
        f"ortho={ortho_err:.3e} | mean PINN-Gal={np.mean(rel_pg):.3e} | "
        f"criteria_ok={criteria_ok}"
    )

    return {
        "cfg": cfg,
        "restart": restart,
        "x": x_np,
        "E": E_np,
        "P": P_np,
        "P_a": P_a,
        "P_g": P_g,
        "E_a": E_a,
        "E_g": E_g,
        "rho": rho_np,
        "G": G_np,
        "nodes": nodes,
        "norm_err": norm_err,
        "ortho_err": ortho_err,
        "modal_ok": modal_ok,
        "modes_correct": modes_correct,
        "criteria_ok": criteria_ok,
        "score": float(score),
        "time_s": float(elapsed),
        "rel_pg": rel_pg,
        "rel_pa": rel_pa,
        "rel_ga": rel_ga,
    }






def choose_best(results):
    valid = [r for r in results if r["criteria_ok"]]
    if valid:
        return min(valid, key=lambda r: float(np.max(r["rho"])))
    return min(results, key=lambda r: r["score"])


def run_case(case_id: str, cfg: Config):
    cfg.validate()

    print("\nCONFIGURAÇÃO:")
    print(case_id, asdict(cfg))

    results = []
    for restart in range(1, cfg.restarts + 1):
        results.append(train_case(cfg, restart))

    best = choose_best(results)

    rows_restart = []
    for r in results:
        rows_restart.append({
            "case": case_id,
            "name": cfg.name,
            "grid_level": cfg.grid_level,
            "net_level": cfg.net_level,
            "n_grid": cfg.n_grid,
            "hidden": cfg.hidden,
            "layers": cfg.layers,
            "fourier": cfg.fourier,
            "restart": r["restart"],
            "tempo_h": r["time_s"] / 3600.0,
            "rho_mean": float(np.mean(r["rho"])),
            "rho_max": float(np.max(r["rho"])),
            "norm_err": r["norm_err"],
            "ortho_err": r["ortho_err"],
            "modos_corretos": r["modes_correct"],
            "nodes": str(r["nodes"].tolist()),
            "erro_medio_PINN_Galerkin": float(np.mean(r["rel_pg"])),
            "erro_max_PINN_Galerkin": float(np.max(r["rel_pg"])),
            "erro_medio_PINN_Analitico": float(np.mean(r["rel_pa"])),
            "criterios_ok": r["criteria_ok"],
            "escolhido": bool(r is best),
        })

    pd.DataFrame(rows_restart).to_csv(
        OUT / f"E_restarts_{case_id}.csv", index=False
    )


    pd.DataFrame({
        "nivel": np.arange(1, N_STATES + 1),
        "Analitico": best["E_a"],
        "Galerkin": best["E_g"],
        "PINN": best["E"],
        "ErroRel_PINN_Galerkin": best["rel_pg"],
        "ErroRel_PINN_Analitico": best["rel_pa"],
        "ErroRel_Galerkin_Analitico": best["rel_ga"],
        "Residual_PINN": best["rho"],
        "Nos_PINN": best["nodes"],
        "Nos_esperado": EXPECTED_NODES,
    }).to_csv(
        OUT / f"E_energias_{case_id}.csv", index=False
    )

    summary = {
        "case": case_id,
        "name": cfg.name,
        "grid_level": cfg.grid_level,
        "net_level": cfg.net_level,
        "config": asdict(cfg),
        "best_restart": int(best["restart"]),
        "tempo_h_best": best["time_s"] / 3600.0,
        "modes_correct": int(best["modes_correct"]),
        "modal_ok": bool(best["modal_ok"]),
        "criteria_ok": bool(best["criteria_ok"]),
        "nodes": best["nodes"].tolist(),
        "rho_mean": float(np.mean(best["rho"])),
        "rho_max": float(np.max(best["rho"])),
        "norm_err": float(best["norm_err"]),
        "ortho_err": float(best["ortho_err"]),
        "erro_medio_PINN_Galerkin": float(np.mean(best["rel_pg"])),
        "erro_max_PINN_Galerkin": float(np.max(best["rel_pg"])),
        "erro_medio_PINN_Analitico": float(np.mean(best["rel_pa"])),
        "erro_max_PINN_Analitico": float(np.max(best["rel_pa"])),
    }

    (OUT / f"E_resumo_{case_id}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return summary, best, results






def factorial_effects(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula efeitos descritivos do grid e da capacidade.
    Não é um teste inferencial; com 4 células ele serve para quantificar
    direção e magnitude dos efeitos observados no melhor restart de cada caso.
    """
    rows = []

    metrics = [
        "modos_corretos",
        "rho_max",
        "erro_medio_PINN_Galerkin",
        "erro_max_PINN_Galerkin",
    ]

    d = summary_df.set_index("case")

    for metric in metrics:
        e00 = float(d.loc["E00", metric])
        e10 = float(d.loc["E10", metric])
        e01 = float(d.loc["E01", metric])
        e11 = float(d.loc["E11", metric])

        grid_low_avg = 0.5 * (e00 + e01)
        grid_high_avg = 0.5 * (e10 + e11)
        net_small_avg = 0.5 * (e00 + e10)
        net_large_avg = 0.5 * (e01 + e11)

        grid_effect = grid_high_avg - grid_low_avg
        net_effect = net_large_avg - net_small_avg


        interaction = (e11 - e01) - (e10 - e00)

        rows.append({
            "metrica": metric,
            "media_grid_LOW": grid_low_avg,
            "media_grid_HIGH": grid_high_avg,
            "efeito_grid_HIGH_minus_LOW": grid_effect,
            "media_net_SMALL": net_small_avg,
            "media_net_LARGE": net_large_avg,
            "efeito_net_LARGE_minus_SMALL": net_effect,
            "interacao_2x2": interaction,
        })

    return pd.DataFrame(rows)


def plot_summary(summary_df: pd.DataFrame, best_by_case: dict):
    order = ["E00", "E10", "E01", "E11"]
    d = summary_df.set_index("case").loc[order]


    plt.figure(figsize=(8, 5))
    plt.bar(order, d["modos_corretos"].values)
    plt.axhline(10, linestyle="--", linewidth=1.0)
    plt.ylim(0, 10.5)
    plt.xlabel("Caso")
    plt.ylabel("Número de modos com contagem nodal correta")
    plt.title("Experimento E — validade modal da ablação 2x2")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigE01_Modos_Corretos.png", dpi=300)
    plt.savefig(FIG / "FigE01_Modos_Corretos.pdf")
    plt.close()


    plt.figure(figsize=(8, 5))
    plt.bar(order, d["rho_max"].values)
    plt.axhline(TOL_RHO, linestyle="--", linewidth=1.0, label=r"$\rho_{\max}=10^{-3}$")
    plt.yscale("log")
    plt.xlabel("Caso")
    plt.ylabel(r"$\rho_{\max}$")
    plt.title("Experimento E — residual máximo")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigE02_Residual_Maximo.png", dpi=300)
    plt.savefig(FIG / "FigE02_Residual_Maximo.pdf")
    plt.close()


    plt.figure(figsize=(8, 5))
    plt.bar(order, d["erro_medio_PINN_Galerkin"].values)
    plt.yscale("log")
    plt.xlabel("Caso")
    plt.ylabel("Erro relativo médio PINN–Galerkin")
    plt.title("Experimento E — erro espectral médio")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigE03_Erro_PINN_Galerkin.png", dpi=300)
    plt.savefig(FIG / "FigE03_Erro_PINN_Galerkin.pdf")
    plt.close()


    levels = np.arange(1, N_STATES + 1)
    plt.figure(figsize=(9, 5.5))
    plt.plot(levels, EXPECTED_NODES, "o-", label="Esperado")
    for case in order:
        plt.plot(
            levels,
            best_by_case[case]["nodes"],
            marker="o",
            linestyle="--",
            label=case,
        )
    plt.xlabel("Estado")
    plt.ylabel("Número de nós internos")
    plt.xticks(levels)
    plt.title("Experimento E — estrutura nodal")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigE04_Estrutura_Nodal.png", dpi=300)
    plt.savefig(FIG / "FigE04_Estrutura_Nodal.pdf")
    plt.close()


    for idx in [3, 5, 6, 9]:
        ref = best_by_case["E11"]
        xref = ref["x"]
        Pa = ref["P_a"]

        plt.figure(figsize=(9, 5.5))
        plt.axhline(0.0, linestyle="--", linewidth=0.8)
        plt.plot(xref, Pa[:, idx], linewidth=2.0, label="Analítico")

        for case in order:
            r = best_by_case[case]


            y = np.interp(xref, r["x"], r["P"][:, idx])

            if np.trapezoid(Pa[:, idx] * y, xref) < 0:
                y *= -1.0
            plt.plot(
                xref, y,
                label=f"{case} (nós={int(r['nodes'][idx])})"
            )

        plt.xlabel("x")
        plt.ylabel(fr"$\psi_{{{idx+1}}}(x)$")
        plt.title(f"Experimento E — estado {idx+1}")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(FIG / f"FigE_estado_{idx+1:02d}_comparacao.png", dpi=300)
        plt.savefig(FIG / f"FigE_estado_{idx+1:02d}_comparacao.pdf")
        plt.close()


def integrate(all_outputs: dict):
    rows = []
    best_by_case = {}

    for case_id, (summary, best, results) in all_outputs.items():
        rows.append(summary)
        best_by_case[case_id] = best

    df = pd.DataFrame(rows)
    order = ["E00", "E10", "E01", "E11"]
    df["case"] = pd.Categorical(df["case"], categories=order, ordered=True)
    df = df.sort_values("case").reset_index(drop=True)
    df["case"] = df["case"].astype(str)

    df.to_csv(OUT / "E_Tabela_Ablacao_2x2.csv", index=False)

    effects = factorial_effects(df)
    effects.to_csv(OUT / "E_Efeitos_Fatoriais_Descritivos.csv", index=False)

    plot_summary(df, best_by_case)


    restart_files = []
    for case in order:
        p = OUT / f"E_restarts_{case}.csv"
        if p.exists():
            restart_files.append(pd.read_csv(p))

    if restart_files:
        all_restarts = pd.concat(restart_files, ignore_index=True)
        all_restarts.to_csv(OUT / "E_Todos_os_Restarts.csv", index=False)

        agg = all_restarts.groupby(
            ["case", "grid_level", "net_level", "n_grid",
             "hidden", "layers", "fourier"],
            as_index=False,
        ).agg(
            modos_corretos_media=("modos_corretos", "mean"),
            modos_corretos_min=("modos_corretos", "min"),
            rho_max_media=("rho_max", "mean"),
            rho_max_std=("rho_max", "std"),
            erro_PG_medio=("erro_medio_PINN_Galerkin", "mean"),
            erro_PG_std=("erro_medio_PINN_Galerkin", "std"),
            taxa_criterios_ok=("criterios_ok", "mean"),
            tempo_h_medio=("tempo_h", "mean"),
        )
        agg.to_csv(OUT / "E_Resumo_por_Caso_Todos_Restarts.csv", index=False)


    pd.DataFrame([
        HISTORICAL_B,
        HISTORICAL_C,
    ]).to_csv(OUT / "E_Referencias_Historicas_B_C.csv", index=False)

    final = {
        "physical_parameters": {
            "beta": BETA,
            "sigma": SIGMA,
            "k": K,
            "Lambda": LAMBDA,
            "L": L_DOMAIN,
            "n_states": N_STATES,
        },
        "scientific_design": {
            "factor_1_grid": {"LOW": 900, "HIGH": 1200},
            "factor_2_network": {
                "SMALL": {"hidden": 128, "layers": 4, "fourier": 12},
                "LARGE": {"hidden": 192, "layers": 5, "fourier": 16},
            },
            "controlled_training": {
                "var_steps": 5000,
                "res_steps": 4000,
                "lr_var": 2e-4,
                "lr_res": 1e-4,
                "lbfgs_steps": 250,
                "restarts": 2,
            },
            "important_note": (
                "E00 is B-like and E11 is C-medium-like, but the causal "
                "ablation uses the same optimization protocol in all four cells."
            ),
        },
        "best_case_summaries": rows,
    }

    (OUT / "E_Resumo_Final.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


    lines = [
        "EXPERIMENTO E — ABLATION STUDY CONTROLADO EM L=4",
        "=" * 72,
        "",
        "Pergunta:",
        "A recuperação modal em L=4 é dominada pela resolução espacial,",
        "pela capacidade da rede, ou pela combinação das duas?",
        "",
        "Desenho 2x2:",
        "E00 = grid 900  + rede 128x4 / Fourier 12",
        "E10 = grid 1200 + rede 128x4 / Fourier 12",
        "E01 = grid 900  + rede 192x5 / Fourier 16",
        "E11 = grid 1200 + rede 192x5 / Fourier 16",
        "",
        "Todos os casos usam o mesmo protocolo de otimização.",
        "",
        "RESULTADOS DOS MELHORES RESTARTS:",
    ]

    for _, r in df.iterrows():
        lines.append(
            f"{r['case']}: modos={int(r['modes_correct'])}/10 | "
            f"rho_max={r['rho_max']:.3e} | "
            f"erro PINN-Galerkin médio={r['erro_medio_PINN_Galerkin']:.3e} | "
            f"criteria_ok={bool(r['criteria_ok'])}"
        )

    lines += [
        "",
        "INTERPRETAÇÃO:",
        "1) Se E10 melhora E00, há evidência de efeito da resolução.",
        "2) Se E01 melhora E00, há evidência de efeito da capacidade neural.",
        "3) Se somente E11 recupera 10/10 modos, isso sustenta um efeito combinado",
        "   ou acoplamento domínio–resolução–capacidade.",
        "4) Não usar apenas energia: interpretar nós, residual, Gram e erro espectral.",
        "",
        "Ver também:",
        "- E_Efeitos_Fatoriais_Descritivos.csv",
        "- E_Resumo_por_Caso_Todos_Restarts.csv",
        "- pasta figuras/",
    ]

    (OUT / "LEIA_ME_RESULTADOS_E.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n" + "=" * 96)
    print("EXPERIMENTO E CONCLUÍDO")
    print("=" * 96)
    print(df[[
        "case", "n_grid", "hidden", "layers", "fourier",
        "modes_correct", "rho_max", "erro_medio_PINN_Galerkin",
        "criteria_ok"
    ]].to_string(index=False))
    print("\nResultados:", OUT)






def smoke_test():
    """
    Testa o pipeline sem produzir resultado científico.
    Usa versões muito menores das quatro células.
    """
    print("=" * 96)
    print("SMOKE TEST — NÃO USAR ESTES NÚMEROS NO ARTIGO")
    print("=" * 96)

    smoke_cases = {
        key: replace(
            cfg,
            n_grid=120 if cfg.grid_level == "LOW" else 160,
            hidden=32 if cfg.net_level == "SMALL" else 48,
            layers=2 if cfg.net_level == "SMALL" else 3,
            fourier=4 if cfg.net_level == "SMALL" else 6,
            var_steps=10,
            res_steps=10,
            restarts=1,
            lbfgs_steps=0,
            print_every=5,
        )
        for key, cfg in CASES.items()
    }


    for key, cfg in smoke_cases.items():
        result = train_case(cfg, 1)
        print(
            f"[SMOKE OK] {key}: E1={result['E'][0]:.6f}, "
            f"rho_max={np.max(result['rho']):.3e}"
        )

    print("\nSMOKE TEST concluído.")






def main():
    parser = argparse.ArgumentParser(
        description="Experimento E — ablação controlada 2x2 em L=4."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Executa os quatro casos E00, E10, E01 e E11.",
    )
    parser.add_argument(
        "--case",
        choices=list(CASES.keys()),
        help="Executa apenas um caso.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Teste rápido de pipeline; não é resultado científico.",
    )
    args = parser.parse_args()

    print("=" * 96)
    print("EXPERIMENTO E — ABLATION STUDY EM L=4")
    print("=" * 96)
    print(f"Device: {DEVICE}")
    print(f"Dtype : {DTYPE}")
    print(
        f"beta={BETA} sigma={SIGMA} k={K} Lambda={LAMBDA} "
        f"L={L_DOMAIN} states={N_STATES}"
    )
    print(
        f"Tolerâncias: norm={TOL_NORM:g} ortho={TOL_ORTHO:g} "
        f"rho={TOL_RHO:g}"
    )

    if args.smoke:
        smoke_test()
        return

    if args.case:
        selected = [args.case]
    else:

        selected = ["E00", "E10", "E01", "E11"]

    outputs = {}
    for case_id in selected:
        outputs[case_id] = run_case(case_id, CASES[case_id])



    if set(selected) == set(CASES.keys()):
        integrate(outputs)
    else:
        print(
            "\nCaso individual concluído. Para gerar a análise fatorial integrada, "
            "execute posteriormente o script com --all."
        )


if __name__ == "__main__":
    main()
