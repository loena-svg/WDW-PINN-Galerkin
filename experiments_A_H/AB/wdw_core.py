from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.integrate import trapezoid
from scipy.special import ai_zeros, airy
import torch
import torch.nn as nn


@dataclass
class WDWConfig:
    beta: float = 0.27
    sigma: float = 0.9999
    n_states: int = 10
    n_grid: int = 900
    n_base_galerkin: int = 400
    hidden: int = 128
    layers: int = 4
    n_fourier: int = 12
    var_epochs: int = 4000
    res_epochs: int = 3500
    var_lr: float = 2.0e-4
    res_lr: float = 2.0e-4
    trace_weight: float = 2.0e-4
    lbfgs_max_iter: int = 300
    use_lbfgs: bool = True
    print_every: int = 250
    save_every: int = 250
    resume: bool = True
    use_float64: bool = True
    seed: int = 1234

    use_var_early_stop: bool = True
    var_min_epochs: int = 1500
    var_rel_tol: float = 2.0e-6
    var_patience_checks: int = 3
    use_res_early_stop: bool = True
    res_min_epochs: int = 1500
    rho_max_target: float = 5.0e-4
    res_patience_checks: int = 3

    min_restarts: int = 1
    max_restarts: int = 3
    require_modal_validity: bool = True


class WDWSystem:
    def __init__(self, cfg: WDWConfig, device: torch.device | None = None):
        self.cfg = cfg
        self.m = 6.0 * (cfg.beta + 2.0) / cfg.sigma
        self.roots = ai_zeros(cfg.n_states)[0]
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float64 if cfg.use_float64 else torch.float32
        torch.set_default_dtype(self.dtype)

    def omega2(self, k: int) -> float:
        return 2.0 * k / (self.cfg.beta + 2.0)

    def shift_k(self, k: int) -> float:
        return 0.5 * self.m * self.omega2(k)

    def analytic_energies(self, k: int, lam: float) -> np.ndarray:
        return self.shift_k(k) - np.cbrt(2.0 * lam**2 / self.m) * self.roots


class DomainProblem:
    def __init__(self, system: WDWSystem, L: float):
        self.system = system
        self.cfg = system.cfg
        self.L = float(L)
        self.x_np = np.linspace(0.0, self.L, self.cfg.n_grid)
        self.dx = self.x_np[1] - self.x_np[0]
        self.w_np = np.full(self.cfg.n_grid, self.dx)
        self.w_np[0] *= 0.5
        self.w_np[-1] *= 0.5
        self.x_const = torch.tensor(self.x_np[:, None], dtype=system.dtype, device=system.device)
        self.w_t = torch.tensor(self.w_np[:, None], dtype=system.dtype, device=system.device)
        self.XMAT = self._matrix_x(self.cfg.n_base_galerkin)
        jj = np.arange(1, self.cfg.n_base_galerkin + 1)
        self.KIN = (jj * np.pi / self.L) ** 2
        self.PHI = np.sqrt(2.0 / self.L) * np.sin(np.outer(self.x_np, jj * np.pi / self.L))

    def _matrix_x(self, N: int) -> np.ndarray:
        L = self.L
        X = np.zeros((N, N))
        for n in range(1, N + 1):
            X[n - 1, n - 1] = L / 2.0
            for j in range(n + 1, N + 1):
                a = (n - j) * np.pi / L
                b = (n + j) * np.pi / L
                va = (((-1) ** (n - j)) - 1.0) / (a * a)
                vb = (((-1) ** (n + j)) - 1.0) / (b * b)
                v = (va - vb) / L
                X[n - 1, j - 1] = v
                X[j - 1, n - 1] = v
        return X

    def analytic_shapes(self, lam: float) -> np.ndarray:
        alpha = np.cbrt(4.0 * self.system.m * abs(lam))
        P = np.zeros((self.cfg.n_grid, self.cfg.n_states))
        for n, r in enumerate(self.system.roots):
            y = airy(r + alpha * self.x_np)[0]
            norm = np.sqrt(trapezoid(y * y, self.x_np))
            P[:, n] = y / max(norm, 1.0e-15)
        return P

    def galerkin(self, lam: float) -> tuple[np.ndarray, np.ndarray]:
        H = np.diag(self.KIN) + (-4.0 * self.system.m * lam) * self.XMAT
        vals, vecs = eigh(H, subset_by_index=[0, self.cfg.n_states - 1])
        eps = vals / (2.0 * self.system.m)
        P = self.PHI @ vecs
        for n in range(self.cfg.n_states):
            norm = np.sqrt(trapezoid(P[:, n] ** 2, self.x_np))
            P[:, n] /= max(norm, 1.0e-15)
        return eps, P


def align(y: np.ndarray, ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    return -y if trapezoid(y * ref, x) < 0 else y


def count_nodes(y: np.ndarray, tol: float = 1.0e-4) -> int:
    lim = tol * max(np.max(np.abs(y)), 1.0e-15)
    z = y[np.abs(y) > lim]
    if len(z) < 2:
        return 0
    s = np.sign(z)
    return int(np.sum(s[1:] * s[:-1] < 0))


def relerr(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1.0e-12)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def cosine(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    den = np.sqrt(trapezoid(a * a, x) * trapezoid(b * b, x))
    return float(abs(trapezoid(a * b, x)) / max(den, 1.0e-15))


def rayleigh_np(y: np.ndarray, prob: DomainProblem, lam: float) -> float:
    dy = np.gradient(y, prob.x_np, edge_order=2)
    V = -4.0 * prob.system.m * lam * prob.x_np
    return trapezoid(dy * dy + V * y * y, prob.x_np) / (
        2.0 * prob.system.m * trapezoid(y * y, prob.x_np)
    )


class SubspaceNet(nn.Module):
    def __init__(self, cfg: WDWConfig, L: float):
        super().__init__()
        self.cfg = cfg
        self.L = float(L)
        nin = 1 + 2 * cfg.n_fourier
        mods = [nn.Linear(nin, cfg.hidden), nn.Tanh()]
        for _ in range(cfg.layers - 1):
            mods += [nn.Linear(cfg.hidden, cfg.hidden), nn.Tanh()]
        mods += [nn.Linear(cfg.hidden, cfg.n_states)]
        self.net = nn.Sequential(*mods)

        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        feats = [2.0 * x / self.L - 1.0]
        for j in range(1, self.cfg.n_fourier + 1):
            feats += [torch.sin(j * np.pi * x / self.L), torch.cos(j * np.pi * x / self.L)]
        return torch.cat(feats, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        corr = self.net(self.features(x))
        seeds = torch.cat(
            [torch.sin((j + 1) * np.pi * x / self.L) for j in range(self.cfg.n_states)], dim=1
        )
        return seeds + x * (self.L - x) * corr


def derivatives_first(net: SubspaceNet, prob: DomainProblem):
    x = torch.tensor(
        prob.x_np[:, None], dtype=prob.system.dtype, device=prob.system.device, requires_grad=True
    )
    Y = net(x)
    dY = []
    for j in range(prob.cfg.n_states):
        yj = Y[:, j:j+1]
        dj = torch.autograd.grad(
            yj, x, torch.ones_like(yj), create_graph=True, retain_graph=True
        )[0]
        dY.append(dj)
    return x, Y, torch.cat(dY, dim=1)


def derivatives_second(net: SubspaceNet, prob: DomainProblem):
    x = torch.tensor(
        prob.x_np[:, None], dtype=prob.system.dtype, device=prob.system.device, requires_grad=True
    )
    Y = net(x)
    dY, ddY = [], []
    for j in range(prob.cfg.n_states):
        yj = Y[:, j:j+1]
        dj = torch.autograd.grad(
            yj, x, torch.ones_like(yj), create_graph=True, retain_graph=True
        )[0]
        ddj = torch.autograd.grad(
            dj, x, torch.ones_like(dj), create_graph=True, retain_graph=True
        )[0]
        dY.append(dj)
        ddY.append(ddj)
    return x, Y, torch.cat(dY, dim=1), torch.cat(ddY, dim=1)


def orthonormalize_qr(Y, dY, prob: DomainProblem, ddY=None):
    if not (torch.isfinite(Y).all() and torch.isfinite(dY).all()):
        raise FloatingPointError("NaN/Inf antes da QR ponderada.")
    if ddY is not None and not torch.isfinite(ddY).all():
        raise FloatingPointError("NaN/Inf na segunda derivada antes da QR.")

    sqrtw = torch.sqrt(torch.clamp(prob.w_t, min=1.0e-30))
    A = sqrtw * Y
    _, R = torch.linalg.qr(A, mode="reduced")
    if not torch.isfinite(R).all():
        raise FloatingPointError("NaN/Inf na fatoração QR.")

    if float(torch.min(torch.abs(torch.diagonal(R))).detach().cpu()) < 1.0e-10:
        R = R + 1.0e-10 * torch.eye(R.shape[0], dtype=R.dtype, device=R.device)

    I = torch.eye(R.shape[0], dtype=R.dtype, device=R.device)
    C = torch.linalg.solve_triangular(R, I, upper=True)
    Q = Y @ C
    dQ = dY @ C
    if ddY is None:
        return Q, dQ
    return Q, dQ, ddY @ C


def diagonalize_ritz(Q, dQ, x, prob: DomainProblem, lam: float):
    V = -4.0 * prob.system.m * lam * x
    H = dQ.T @ (prob.w_t * dQ) + Q.T @ (prob.w_t * (V * Q))
    H = 0.5 * (H + H.T)
    H = H + 1.0e-12 * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    if not torch.isfinite(H).all():
        raise FloatingPointError("NaN/Inf na matriz física de Ritz H.")
    vals, U = torch.linalg.eigh(H)
    return vals / (2.0 * prob.system.m), U


def ritz_first(net: SubspaceNet, prob: DomainProblem, lam: float):
    x, Y, dY = derivatives_first(net, prob)
    Q, dQ = orthonormalize_qr(Y, dY, prob)
    eps, U = diagonalize_ritz(Q, dQ, x, prob, lam)
    return x, Q @ U, dQ @ U, eps


def ritz_second(net: SubspaceNet, prob: DomainProblem, lam: float):
    x, Y, dY, ddY = derivatives_second(net, prob)
    Q, dQ, ddQ = orthonormalize_qr(Y, dY, prob, ddY)
    eps, U = diagonalize_ritz(Q, dQ, x, prob, lam)
    return x, Q @ U, dQ @ U, ddQ @ U, eps


def relative_residual(x, P, ddP, eps, prob: DomainProblem, lam: float):
    V = -4.0 * prob.system.m * lam * x
    t1 = -ddP
    t2 = V * P
    t3 = -2.0 * prob.system.m * P * eps[None, :]
    R = t1 + t2 + t3
    num = torch.sum(prob.w_t * R**2, dim=0)
    den = torch.sum(prob.w_t * (t1**2 + t2**2 + t3**2), dim=0) + 1.0e-14
    return torch.sqrt(num / den)


def loss_var(net: SubspaceNet, prob: DomainProblem, lam: float):
    *_, eps = ritz_first(net, prob, lam)
    return eps.mean(), eps


def loss_res(net: SubspaceNet, prob: DomainProblem, lam: float):
    x, P, _, ddP, eps = ritz_second(net, prob, lam)
    rho = relative_residual(x, P, ddP, eps, prob, lam)
    lres = torch.mean(rho**2)
    scale = torch.mean(torch.abs(eps)).detach() + 1.0
    trace = eps.mean() / scale
    return lres + prob.cfg.trace_weight * trace, rho, eps


def evaluate(net: SubspaceNet, prob: DomainProblem, lam: float):
    net.eval()
    x, P, _, ddP, eps = ritz_second(net, prob, lam)
    rho = relative_residual(x, P, ddP, eps, prob, lam)
    G = (P.T @ (prob.w_t * P)).detach().cpu().numpy()
    Pn = P.detach().cpu().numpy()
    nodes = np.array([count_nodes(Pn[:, j]) for j in range(prob.cfg.n_states)])
    expected = np.arange(prob.cfg.n_states)
    return {
        "eps": eps.detach().cpu().numpy(),
        "P": Pn,
        "rho": rho.detach().cpu().numpy(),
        "nodes": nodes,
        "expected_nodes": expected,
        "node_mismatch_count": int(np.sum(nodes != expected)),
        "modal_valid": bool(np.array_equal(nodes, expected)),
        "Gram": G,
        "gram_error": float(np.max(np.abs(G - np.eye(prob.cfg.n_states)))),
        "mean_rho": float(rho.mean().detach().cpu()),
        "max_rho": float(rho.max().detach().cpu()),
    }


def _tag_num(x: float) -> str:
    return str(x).replace("-", "m").replace(".", "p")


def checkpoint_path(checkpoint_dir: Path, prefix: str, L: float, lam: float, restart: int):
    return checkpoint_dir / f"{prefix}_L{_tag_num(L)}_Lam{_tag_num(lam)}_R{restart}.pt"


def save_ckpt(path: Path, net, optimizer, scheduler, phase, epoch, meta: dict):
    data = {
        "version": "WDW-core-V4-QR",
        "phase": phase,
        "epoch": int(epoch),
        "model_state": net.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "meta": meta,
    }
    torch.save(data, path)


def train_restart(
    system: WDWSystem,
    prob: DomainProblem,
    lam: float,
    restart: int,
    checkpoint_dir: Path,
    prefix: str,
):
    cfg = system.cfg
    seed = cfg.seed + int(round(prob.L * 1000)) + int(abs(lam) * 10000) + restart * 100000
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    net = SubspaceNet(cfg, prob.L).to(system.device).to(system.dtype)
    ck = checkpoint_path(checkpoint_dir, prefix, prob.L, lam, restart)
    loaded = None
    if cfg.resume and ck.exists():
        try:
            loaded = torch.load(ck, map_location=system.device)
            net.load_state_dict(loaded["model_state"])
            if loaded.get("phase") == "final":
                met = evaluate(net, prob, lam)
                print(f"Checkpoint final carregado | L={prob.L:g} Lambda={lam:g} R={restart}")
                return net, met, 0.0
        except Exception as exc:
            print("Aviso: checkpoint incompatível ignorado:", repr(exc))
            loaded = None

    t0 = time.perf_counter()


    var_start = 1
    if loaded is None or loaded.get("phase") == "variacional":
        print(f"\nL={prob.L:g} | Lambda={lam:g} | Restart {restart} | fase variacional")
        opt = torch.optim.Adam(net.parameters(), lr=cfg.var_lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.var_epochs, eta_min=cfg.var_lr * 0.05)
        if loaded is not None:
            if loaded.get("optimizer_state") is not None:
                opt.load_state_dict(loaded["optimizer_state"])
            if loaded.get("scheduler_state") is not None:
                sch.load_state_dict(loaded["scheduler_state"])
            var_start = loaded.get("epoch", 0) + 1

        stable_checks = 0
        last_mean = None
        for ep in range(var_start, cfg.var_epochs + 1):
            opt.zero_grad(set_to_none=True)
            loss, eps = loss_var(net, prob, lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step(); sch.step()

            if ep == 1 or ep % cfg.print_every == 0:
                e = eps.detach().cpu().numpy()
                meanE = float(e.mean())
                print(f" VAR {ep:5d} meanE={meanE:.9f} E1={e[0]:.9f} E{cfg.n_states}={e[-1]:.9f}")
                if cfg.use_var_early_stop and ep >= cfg.var_min_epochs and last_mean is not None:
                    rel_change = abs(meanE - last_mean) / max(abs(last_mean), 1.0)
                    stable_checks = stable_checks + 1 if rel_change < cfg.var_rel_tol else 0
                    if stable_checks >= cfg.var_patience_checks:
                        print(f" Early stopping variacional em {ep}: energia média estabilizada.")
                        break
                last_mean = meanE

            if ep % cfg.save_every == 0:
                save_ckpt(ck, net, opt, sch, "variacional", ep, {"L": prob.L, "lam": lam, "restart": restart})

        save_ckpt(ck, net, None, None, "residual", 0, {"L": prob.L, "lam": lam, "restart": restart})
        loaded = {"phase": "residual", "epoch": 0}


    print(f"L={prob.L:g} | Lambda={lam:g} | Restart {restart} | fase residual")
    opt = torch.optim.Adam(net.parameters(), lr=cfg.res_lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.res_epochs, eta_min=cfg.res_lr * 0.05)
    res_start = 1
    if loaded is not None and loaded.get("phase") == "residual" and loaded.get("epoch", 0) > 0:
        if loaded.get("optimizer_state") is not None:
            opt.load_state_dict(loaded["optimizer_state"])
        if loaded.get("scheduler_state") is not None:
            sch.load_state_dict(loaded["scheduler_state"])
        res_start = loaded.get("epoch", 0) + 1

    good_checks = 0
    for ep in range(res_start, cfg.res_epochs + 1):
        opt.zero_grad(set_to_none=True)
        loss, rho, eps = loss_res(net, prob, lam)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step(); sch.step()

        if ep == 1 or ep % cfg.print_every == 0:
            r = rho.detach().cpu().numpy(); e = eps.detach().cpu().numpy()
            print(f" RES {ep:5d} rho_mean={r.mean():.3e} rho_max={r.max():.3e} E1={e[0]:.9f} E{cfg.n_states}={e[-1]:.9f}")
            if cfg.use_res_early_stop and ep >= cfg.res_min_epochs and float(r.max()) < cfg.rho_max_target:
                good_checks += 1
            else:
                good_checks = 0

        if ep % cfg.save_every == 0:
            save_ckpt(ck, net, opt, sch, "residual", ep, {"L": prob.L, "lam": lam, "restart": restart})

        if cfg.use_res_early_stop and good_checks >= cfg.res_patience_checks:
            print(f" Early stopping residual em {ep}: rho_max < {cfg.rho_max_target:.1e}.")
            break

    if cfg.use_lbfgs:
        print(" L-BFGS...")
        lb = torch.optim.LBFGS(
            net.parameters(), lr=0.4, max_iter=cfg.lbfgs_max_iter,
            max_eval=cfg.lbfgs_max_iter, history_size=100,
            tolerance_grad=1.0e-11, tolerance_change=1.0e-13,
            line_search_fn="strong_wolfe"
        )
        def closure():
            lb.zero_grad(set_to_none=True)
            loss, _, _ = loss_res(net, prob, lam)
            loss.backward()
            return loss
        try:
            lb.step(closure)
        except Exception as exc:
            print(" Aviso L-BFGS:", repr(exc))

    met = evaluate(net, prob, lam)
    elapsed = time.perf_counter() - t0
    print(
        f" FINAL | rho médio={met['mean_rho']:.3e} | rho máx={met['max_rho']:.3e} | "
        f"Gram={met['gram_error']:.3e} | nós={met['nodes'].tolist()} | "
        f"modal_valida={met['modal_valid']}"
    )
    save_ckpt(ck, net, None, None, "final", cfg.res_epochs, {
        "L": prob.L, "lam": lam, "restart": restart,
        "mean_rho": met["mean_rho"], "max_rho": met["max_rho"],
        "gram_error": met["gram_error"], "nodes": met["nodes"].tolist(),
        "modal_valid": met["modal_valid"]
    })
    return net, met, elapsed


def choose_candidate(candidates):
    valid = [c for c in candidates if c[3]["modal_valid"]]
    if valid:
        return min(valid, key=lambda c: (c[3]["max_rho"], c[3]["mean_rho"], c[3]["gram_error"]))
    return min(
        candidates,
        key=lambda c: (
            c[3]["node_mismatch_count"],
            c[3]["max_rho"],
            c[3]["mean_rho"],
            c[3]["gram_error"],
        ),
    )


def train_adaptive(
    system: WDWSystem,
    prob: DomainProblem,
    lam: float,
    checkpoint_dir: Path,
    prefix: str,
):
    cfg = system.cfg
    candidates = []
    total_time = 0.0
    for rr in range(1, cfg.max_restarts + 1):
        net, met, elapsed = train_restart(system, prob, lam, rr, checkpoint_dir, prefix)
        total_time += elapsed
        candidates.append((rr, net, elapsed, met))

        if rr >= cfg.min_restarts and met["modal_valid"] and met["max_rho"] <= max(cfg.rho_max_target * 1.5, 1.0e-3):
            print(f">> Critério adaptativo satisfeito em R={rr}; restarts adicionais dispensados.")
            break

    rr, net, _, met = choose_candidate(candidates)
    print(
        f">> Escolhido R={rr}; modal_valida={met['modal_valid']}; "
        f"mismatches={met['node_mismatch_count']}; rho_max={met['max_rho']:.3e}"
    )
    restart_rows = []
    for r, _, elapsed, mm in candidates:
        restart_rows.append({
            "restart": r,
            "tempo_s": elapsed,
            "modal_valida": mm["modal_valid"],
            "node_mismatch_count": mm["node_mismatch_count"],
            "rho_medio": mm["mean_rho"],
            "rho_max": mm["max_rho"],
            "gram_error": mm["gram_error"],
            "nodes": " ".join(map(str, mm["nodes"].tolist())),
            "selecionado": r == rr,
        })
    return net, met, rr, total_time, pd.DataFrame(restart_rows)


def smoke_test(system: WDWSystem, L: float, lam: float):
    prob = DomainProblem(system, L)
    net = SubspaceNet(system.cfg, L).to(system.device).to(system.dtype)
    loss, eps = loss_var(net, prob, lam)
    if not torch.isfinite(loss):
        raise FloatingPointError("Loss não finita no smoke test.")
    loss.backward()
    for p in net.parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise FloatingPointError("Gradiente NaN/Inf no smoke test.")
    print("SMOKE TEST: APROVADO | E1 reduzida=", f"{eps[0].detach().cpu().item():.9f}")
