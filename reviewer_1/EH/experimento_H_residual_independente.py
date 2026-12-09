# -*- coding: utf-8 -*-
"""
EXPERIMENTO H — RESIDUAL EM MALHA INDEPENDENTE DENSA
=====================================================

Objetivo científico
-------------------
Verificar se redes JÁ TREINADAS no Experimento F mantêm:
  - baixo residual da equação de Wheeler–DeWitt;
  - sequência nodal correta;
  - normalização/ortogonalidade;
  - estabilidade espectral;
quando reavaliadas numa malha mais densa que não foi usada no treinamento.

IMPORTANTE:
  * Este script NÃO treina a rede.
  * Ele apenas carrega checkpoints .pt do Experimento F.
  * Por padrão, compara N=1200 (malha de treino) com N=5000 (malha densa).
  * Se vários checkpoints forem fornecidos, todos são avaliados.

Uso recomendado:
  1) copie os arquivos F_seed_XXXXXXXX.pt para ./input_checkpoints
     OU passe a pasta original do F:

     python -u experimento_H_residual_independente.py --checkpoint-dir "CAMINHO/para/resultados_experimento_F/checkpoints"

  2) execução padrão:

     python -u experimento_H_residual_independente.py

  3) malha ainda mais densa:

     python -u experimento_H_residual_independente.py --n-test 8000

Critério principal:
  A solução é considerada estável na malha densa quando preserva os 10 modos
  e mantém residual, Gram e energias na mesma ordem de grandeza da malha
  de 1200 pontos.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn






BETA = 0.27
SIGMA = 0.9999
K = -1
LAMBDA = -1.0
N_STATES = 10
L_DOMAIN = 4.0
N_TRAIN_DEFAULT = 1200
N_TEST_DEFAULT = 5000

MASS = 6.0 * (BETA + 2.0) / SIGMA
OMEGA2 = 2.0 * K / (BETA + 2.0)

DTYPE = torch.float64
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(DTYPE)

BASE_DIR = Path(__file__).resolve().parent
INPUT = BASE_DIR / "input_checkpoints"
OUT = BASE_DIR / "resultados_experimento_H"
FIG = OUT / "figuras"
INPUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

EXPECTED_NODES = np.arange(N_STATES, dtype=int)






class MultiStateNet(nn.Module):
    def __init__(self, hidden: int, layers: int, fourier: int, n_states: int):
        super().__init__()
        self.fourier = int(fourier)
        nin = 1 + 2 * self.fourier

        blocks = [nn.Linear(nin, hidden), nn.Tanh()]
        for _ in range(layers - 1):
            blocks.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        blocks.append(nn.Linear(hidden, n_states))
        self.net = nn.Sequential(*blocks)

    def forward(self, xcol: torch.Tensor, L: float) -> torch.Tensor:
        z = xcol / L
        ks = torch.arange(
            1, self.fourier + 1,
            dtype=xcol.dtype,
            device=xcol.device,
        )[None, :]
        angle = math.pi * z * ks
        feat = torch.cat([z, torch.sin(angle), torch.cos(angle)], dim=1)


        return z * (1.0 - z) * self.net(feat)






def trap_weights_torch(x: torch.Tensor) -> torch.Tensor:
    dx = x[1] - x[0]
    w = torch.ones_like(x) * dx
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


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
    E = lam / (2.0 * MASS)

    return E, P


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

    scale = (
        torch.abs(D2i)
        + torch.abs(Ui * Pi)
        + torch.abs((2.0 * MASS * E)[None, :] * Pi)
    )
    ns = torch.sqrt(torch.sum(wi * scale**2, dim=0) + 1e-30)

    rho = nr / (ns + 1e-30)
    return rho, R


def norm_ortho_errors(P: torch.Tensor, w: torch.Tensor):
    G = P.T @ (w[:, None] * P)
    diag = torch.diag(G)
    norm_err = torch.max(torch.abs(diag - 1.0))
    off = G - torch.diag(diag)
    ortho_err = torch.max(torch.abs(off))
    return G, norm_err, ortho_err


def count_nodes(y: np.ndarray, tol_frac: float = 2e-3) -> int:
    yy = np.asarray(y, dtype=float)
    scale = max(float(np.max(np.abs(yy))), 1e-30)
    tol = tol_frac * scale
    vals = yy[1:-1][np.abs(yy[1:-1]) > tol]
    if len(vals) < 2:
        return 0
    s = np.sign(vals)
    return int(np.sum(s[1:] * s[:-1] < 0))






def infer_config(checkpoint: Dict) -> Dict:
    cfg = dict(checkpoint.get("config", {}))


    cfg.setdefault("L", L_DOMAIN)
    cfg.setdefault("n_grid", N_TRAIN_DEFAULT)
    cfg.setdefault("hidden", 192)
    cfg.setdefault("layers", 5)
    cfg.setdefault("fourier", 16)
    return cfg


def load_model(checkpoint_path: Path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )
    cfg = infer_config(checkpoint)

    model = MultiStateNet(
        hidden=int(cfg["hidden"]),
        layers=int(cfg["layers"]),
        fourier=int(cfg["fourier"]),
        n_states=N_STATES,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    seed = checkpoint.get("seed", checkpoint_path.stem.replace("F_seed_", ""))
    return model, cfg, checkpoint, seed






def evaluate_on_grid(model: nn.Module, L: float, n_grid: int):
    x = torch.linspace(0.0, L, n_grid, dtype=DTYPE, device=DEVICE)
    w = trap_weights_torch(x)

    with torch.no_grad():
        E, P = ritz(model, x, w, L)
        rho, R = residual_metrics(E, P, x, w)
        G, norm_err, ortho_err = norm_ortho_errors(P, w)

    x_np = x.detach().cpu().numpy()
    E_np = E.detach().cpu().numpy()
    P_np = P.detach().cpu().numpy()
    rho_np = rho.detach().cpu().numpy()
    R_np = R.detach().cpu().numpy()
    G_np = G.detach().cpu().numpy()

    nodes = np.array([count_nodes(P_np[:, j]) for j in range(N_STATES)], dtype=int)

    return {
        "n_grid": int(n_grid),
        "x": x_np,
        "E": E_np,
        "P": P_np,
        "rho": rho_np,
        "R": R_np,
        "G": G_np,
        "nodes": nodes,
        "norm_err": float(norm_err.detach().cpu()),
        "ortho_err": float(ortho_err.detach().cpu()),
        "rho_mean": float(np.mean(rho_np)),
        "rho_max": float(np.max(rho_np)),
        "modes_correct": int(np.sum(nodes == EXPECTED_NODES)),
        "modal_ok": bool(np.array_equal(nodes, EXPECTED_NODES)),
    }






def evaluate_checkpoint(path: Path, n_test: int):
    print("\n" + "=" * 100)
    print(f"CHECKPOINT: {path.name}")
    print("=" * 100)

    model, cfg, checkpoint, seed = load_model(path)
    L = float(cfg.get("L", L_DOMAIN))
    n_train = int(cfg.get("n_grid", N_TRAIN_DEFAULT))

    train_eval = evaluate_on_grid(model, L=L, n_grid=n_train)
    dense_eval = evaluate_on_grid(model, L=L, n_grid=n_test)

    dE_abs = np.abs(dense_eval["E"] - train_eval["E"])
    dE_rel = dE_abs / np.maximum(np.abs(train_eval["E"]), 1e-12)

    rho_ratio = dense_eval["rho"] / np.maximum(train_eval["rho"], 1e-30)

    print(
        f"seed={seed} | Ntrain={n_train} -> Ntest={n_test} | "
        f"modos treino={train_eval['modes_correct']}/10 | "
        f"modos denso={dense_eval['modes_correct']}/10"
    )
    print(
        f"rho_max: {train_eval['rho_max']:.3e} -> {dense_eval['rho_max']:.3e} | "
        f"rho_mean: {train_eval['rho_mean']:.3e} -> {dense_eval['rho_mean']:.3e}"
    )
    print(
        f"max |ΔE|={np.max(dE_abs):.3e} | "
        f"max rel ΔE={np.max(dE_rel):.3e} | "
        f"norm(denso)={dense_eval['norm_err']:.3e} | "
        f"ortho(denso)={dense_eval['ortho_err']:.3e}"
    )


    state_df = pd.DataFrame({
        "nivel": np.arange(1, N_STATES + 1),
        "E_train_grid": train_eval["E"],
        "E_dense_grid": dense_eval["E"],
        "DeltaE_abs": dE_abs,
        "DeltaE_rel": dE_rel,
        "rho_train_grid": train_eval["rho"],
        "rho_dense_grid": dense_eval["rho"],
        "rho_ratio_dense_train": rho_ratio,
        "nodes_train_grid": train_eval["nodes"],
        "nodes_dense_grid": dense_eval["nodes"],
        "nodes_expected": EXPECTED_NODES,
    })
    state_df.to_csv(OUT / f"H_estados_seed_{seed}.csv", index=False)

    np.savez_compressed(
        OUT / f"H_seed_{seed}.npz",
        x_train=train_eval["x"],
        x_dense=dense_eval["x"],
        E_train=train_eval["E"],
        E_dense=dense_eval["E"],
        P_train=train_eval["P"],
        P_dense=dense_eval["P"],
        rho_train=train_eval["rho"],
        rho_dense=dense_eval["rho"],
        nodes_train=train_eval["nodes"],
        nodes_dense=dense_eval["nodes"],
        Gram_train=train_eval["G"],
        Gram_dense=dense_eval["G"],
    )

    return {
        "seed": str(seed),
        "checkpoint": path.name,
        "n_train": n_train,
        "n_test": n_test,
        "train": train_eval,
        "dense": dense_eval,
        "dE_abs": dE_abs,
        "dE_rel": dE_rel,
        "rho_ratio": rho_ratio,
    }






def integrate(all_results: List[Dict], n_test: int):
    rows = []

    for r in all_results:
        tr = r["train"]
        de = r["dense"]

        rows.append({
            "seed": r["seed"],
            "n_train": r["n_train"],
            "n_test": r["n_test"],
            "modes_correct_train": tr["modes_correct"],
            "modes_correct_dense": de["modes_correct"],
            "modal_ok_train": tr["modal_ok"],
            "modal_ok_dense": de["modal_ok"],
            "rho_mean_train": tr["rho_mean"],
            "rho_mean_dense": de["rho_mean"],
            "rho_max_train": tr["rho_max"],
            "rho_max_dense": de["rho_max"],
            "rho_max_ratio_dense_train": de["rho_max"] / max(tr["rho_max"], 1e-30),
            "norm_err_train": tr["norm_err"],
            "norm_err_dense": de["norm_err"],
            "ortho_err_train": tr["ortho_err"],
            "ortho_err_dense": de["ortho_err"],
            "DeltaE_abs_mean": float(np.mean(r["dE_abs"])),
            "DeltaE_abs_max": float(np.max(r["dE_abs"])),
            "DeltaE_rel_mean": float(np.mean(r["dE_rel"])),
            "DeltaE_rel_max": float(np.max(r["dE_rel"])),
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "H_Resumo_por_Checkpoint.csv", index=False)


    stat_cols = [
        "rho_mean_train", "rho_mean_dense",
        "rho_max_train", "rho_max_dense",
        "rho_max_ratio_dense_train",
        "DeltaE_abs_mean", "DeltaE_abs_max",
        "DeltaE_rel_mean", "DeltaE_rel_max",
        "norm_err_dense", "ortho_err_dense",
    ]

    stat_rows = []
    for col in stat_cols:
        v = df[col].astype(float).to_numpy()
        stat_rows.append({
            "metrica": col,
            "media": float(np.mean(v)),
            "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            "min": float(np.min(v)),
            "max": float(np.max(v)),
        })

    pd.DataFrame(stat_rows).to_csv(OUT / "H_Estatisticas_Globais.csv", index=False)


    modal_success_dense = float(np.mean(df["modal_ok_dense"].astype(bool)))
    modal_success_train = float(np.mean(df["modal_ok_train"].astype(bool)))


    labels = [str(x) for x in df["seed"]]

    plt.figure(figsize=(10, 5.5))
    xidx = np.arange(len(df))
    width = 0.38
    plt.bar(xidx - width/2, df["rho_max_train"], width=width, label="N=treino")
    plt.bar(xidx + width/2, df["rho_max_dense"], width=width, label=f"N={n_test}")
    plt.yscale("log")
    plt.xticks(xidx, labels, rotation=45)
    plt.ylabel(r"$\rho_{\max}$")
    plt.xlabel("Semente")
    plt.title("Experimento H — residual máximo em malha de treino e malha densa")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigH01_RhoMax_Train_vs_Dense.png", dpi=300)
    plt.savefig(FIG / "FigH01_RhoMax_Train_vs_Dense.pdf")
    plt.close()

    plt.figure(figsize=(10, 5.5))
    plt.bar(labels, df["DeltaE_abs_max"])
    plt.yscale("log")
    plt.xticks(rotation=45)
    plt.ylabel(r"$\max_n |E_n^{dense}-E_n^{train}|$")
    plt.xlabel("Semente")
    plt.title("Experimento H — estabilidade espectral sob refinamento da malha")
    plt.grid(axis="y", which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigH02_DeltaE_Max_por_Seed.png", dpi=300)
    plt.savefig(FIG / "FigH02_DeltaE_Max_por_Seed.pdf")
    plt.close()

    plt.figure(figsize=(10, 5.5))
    plt.bar(labels, df["modes_correct_dense"])
    plt.axhline(10, linestyle="--", linewidth=1.0)
    plt.ylim(0, 10.5)
    plt.xticks(rotation=45)
    plt.ylabel("Modos corretos na malha densa")
    plt.xlabel("Semente")
    plt.title("Experimento H — preservação da estrutura nodal")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG / "FigH03_Modos_Corretos_Dense.png", dpi=300)
    plt.savefig(FIG / "FigH03_Modos_Corretos_Dense.pdf")
    plt.close()


    rho_dense_stack = np.vstack([r["dense"]["rho"] for r in all_results])
    rho_train_stack = np.vstack([r["train"]["rho"] for r in all_results])

    levels = np.arange(1, N_STATES + 1)
    plt.figure(figsize=(9, 5.5))
    plt.plot(levels, np.mean(rho_train_stack, axis=0), marker="o", label="treino: média")
    plt.plot(levels, np.mean(rho_dense_stack, axis=0), marker="s", label=f"densa N={n_test}: média")
    plt.yscale("log")
    plt.xticks(levels)
    plt.xlabel("Nível")
    plt.ylabel(r"$\rho_n$")
    plt.title("Experimento H — residual médio por nível")
    plt.grid(which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "FigH04_Rho_por_Nivel.png", dpi=300)
    plt.savefig(FIG / "FigH04_Rho_por_Nivel.pdf")
    plt.close()

    final = {
        "experiment": "H_dense_independent_residual",
        "n_checkpoints": len(all_results),
        "n_test": n_test,
        "modal_success_train": modal_success_train,
        "modal_success_dense": modal_success_dense,
        "rho_max_train_mean": float(df["rho_max_train"].mean()),
        "rho_max_dense_mean": float(df["rho_max_dense"].mean()),
        "rho_max_dense_max": float(df["rho_max_dense"].max()),
        "DeltaE_abs_max_overall": float(df["DeltaE_abs_max"].max()),
        "DeltaE_rel_max_overall": float(df["DeltaE_rel_max"].max()),
        "all_dense_modal_ok": bool(df["modal_ok_dense"].all()),
        "interpretation": (
            "Este teste nao realiza novo treinamento. Ele verifica a estabilidade "
            "da solucao neural quando o mesmo modelo e reavaliado em uma malha "
            "mais densa. A conclusao deve combinar residual, energias, Gram e nos."
        ),
    }

    (OUT / "H_Resumo_Final.json").write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "EXPERIMENTO H — RESIDUAL EM MALHA INDEPENDENTE DENSA",
        "=" * 78,
        "",
        f"Checkpoints avaliados: {len(all_results)}",
        f"Malha densa: N={n_test}",
        f"Taxa modal na malha de treino: {100*modal_success_train:.1f}%",
        f"Taxa modal na malha densa: {100*modal_success_dense:.1f}%",
        f"rho_max médio (treino): {final['rho_max_train_mean']:.3e}",
        f"rho_max médio (denso):  {final['rho_max_dense_mean']:.3e}",
        f"rho_max máximo (denso): {final['rho_max_dense_max']:.3e}",
        f"max geral |DeltaE|: {final['DeltaE_abs_max_overall']:.3e}",
        f"max geral rel DeltaE: {final['DeltaE_rel_max_overall']:.3e}",
        "",
        "INTERPRETACAO:",
        "- Este experimento nao treina a rede novamente.",
        "- Avalia a mesma rede em uma malha mais densa.",
        "- Para validar robustez espacial, considerar conjuntamente:",
        "  residual, estabilidade de energia, nos, normalizacao e ortogonalidade.",
        "- Nao interpretar somente uma metrica isolada.",
    ]
    (OUT / "LEIA_ME_RESULTADOS_H.txt").write_text("\n".join(lines), encoding="utf-8")

    print("\n" + "=" * 100)
    print("EXPERIMENTO H CONCLUÍDO")
    print("=" * 100)
    print(df[[
        "seed", "modes_correct_dense", "rho_max_train", "rho_max_dense",
        "DeltaE_abs_max", "DeltaE_rel_max"
    ]].to_string(index=False))
    print(f"\nTaxa modal densa: {100*modal_success_dense:.1f}%")
    print("Resultados:", OUT)






def find_checkpoints(checkpoint_dir: Path) -> List[Path]:
    files = sorted(checkpoint_dir.glob("F_seed_*.pt"))
    if not files:
        files = sorted(checkpoint_dir.glob("*.pt"))
    return files


def main():
    parser = argparse.ArgumentParser(
        description="Experimento H — residual em malha independente densa."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=str(INPUT),
        help="Pasta contendo checkpoints .pt do Experimento F.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Opcional: avaliar apenas um checkpoint específico.",
    )
    parser.add_argument(
        "--n-test",
        type=int,
        default=N_TEST_DEFAULT,
        help="Número de pontos da malha densa (padrão: 5000).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Apenas valida a leitura de checkpoints, se houver, e encerra.",
    )
    args = parser.parse_args()

    print("=" * 100)
    print("EXPERIMENTO H — RESIDUAL EM MALHA INDEPENDENTE")
    print("=" * 100)
    print(f"Device: {DEVICE} | dtype={DTYPE}")
    print(f"L={L_DOMAIN} | k={K} | Lambda={LAMBDA} | estados={N_STATES}")
    print(f"Malha densa solicitada: N={args.n_test}")

    if args.n_test <= N_TRAIN_DEFAULT:
        raise ValueError("Use --n-test maior que 1200 para caracterizar uma malha densa independente.")

    if args.checkpoint:
        checkpoints = [Path(args.checkpoint).expanduser().resolve()]
    else:
        checkpoint_dir = Path(args.checkpoint_dir).expanduser().resolve()
        checkpoints = find_checkpoints(checkpoint_dir)

    checkpoints = [p for p in checkpoints if p.exists()]

    if not checkpoints:
        print("\nNenhum checkpoint .pt foi encontrado.")
        print("Copie os arquivos F_seed_XXXXXXXX.pt para:")
        print(INPUT)
        print("\nou passe a pasta original, por exemplo:")
        print("python experimento_H_residual_independente.py --checkpoint-dir input_checkpoints")
        return

    print(f"Checkpoints encontrados: {len(checkpoints)}")
    for p in checkpoints:
        print(" -", p.name)

    if args.smoke:
        print("\nSMOKE OK: checkpoints localizados.")
        return

    results = []
    for p in checkpoints:
        results.append(evaluate_checkpoint(p, n_test=args.n_test))

    integrate(results, n_test=args.n_test)


if __name__ == "__main__":
    main()
