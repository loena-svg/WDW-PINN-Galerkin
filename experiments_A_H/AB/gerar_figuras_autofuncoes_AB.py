# -*- coding: utf-8 -*-
"""
GERADOR DE FIGURAS DE AUTOFUNÇÕES — EXPERIMENTOS A+B
=====================================================

Não treina nenhuma rede.
Lê apenas os arquivos .npz já produzidos pelos Experimentos A e B.

Gera:
  A) L=1.25: Analítico x Galerkin x RN supervisionada x PINN
  B) L=3.0 : Analítico x Galerkin x PINN
  B) L=4.0 : Analítico x Galerkin x PINN

Além dos 10 gráficos individuais por caso, gera figuras-resumo com
estados selecionados e um diagnóstico visual específico de L=3 e L=4.

IMPORTANTE:
O sinal global de uma autofunção é arbitrário. Para tornar a comparação
visual justa, Galerkin/RN/PINN são alinhados em sinal com a solução
analítica antes do gráfico. Isso NÃO altera energias, nós ou resíduos.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt





HERE = Path(__file__).resolve().parent


ESTADOS_DESTAQUE = [0, 2, 4, 9]


GERAR_TODOS_OS_10 = True


DPI = 300





def primeira_pasta_existente(candidatas, arquivos_obrigatorios, nome):
    for pasta in candidatas:
        pasta = Path(pasta)
        if pasta.exists() and all((pasta / a).exists() for a in arquivos_obrigatorios):
            print(f"[OK] {nome}: {pasta}")
            return pasta

    print(f"\n[ERRO] Não encontrei automaticamente a pasta de {nome}.")
    print("Procurei nestes locais:")
    for p in candidatas:
        print("  -", p)
    print("\nEdite as listas CANDIDATAS_A/CANDIDATAS_B no início do script,")
    print("ou copie as pastas de resultados para a mesma pasta deste arquivo.")
    sys.exit(1)



CANDIDATAS_A = [
    HERE / "resultados_experimento_A_L1p25_otimizado",
    HERE.parent / "resultados_experimento_A_L1p25_otimizado",
]

CANDIDATAS_B = [
    HERE / "resultados_experimento_B_final",
    HERE / "resultados_experimento_B",
    HERE.parent / "resultados_experimento_B_final",
    HERE.parent / "resultados_experimento_B",
]

ARQS_A = [
    "autofuncoes_L1p25_Lambda_m15.0.npz",
    "autofuncoes_L1p25_Lambda_m10.0.npz",
    "autofuncoes_L1p25_Lambda_m5.0.npz",
    "autofuncoes_L1p25_Lambda_m1.0.npz",
]


POSSIVEIS_L3 = ["autofuncoes_L_3.npz", "autofuncoes_L_3.0.npz", "autofuncoes_L_3p0.npz"]
POSSIVEIS_L4 = ["autofuncoes_L_4.npz", "autofuncoes_L_4.0.npz", "autofuncoes_L_4p0.npz"]

def resolve_um(pasta, nomes):
    for n in nomes:
        p = pasta / n
        if p.exists():
            return p
    return None

PASTA_A = primeira_pasta_existente(
    CANDIDATAS_A,
    ARQS_A,
    "Experimento A"
)


PASTA_B = None
ARQ_B_L3 = None
ARQ_B_L4 = None

for candidata in CANDIDATAS_B:
    candidata = Path(candidata)
    if candidata.exists():
        p3 = resolve_um(candidata, POSSIVEIS_L3)
        p4 = resolve_um(candidata, POSSIVEIS_L4)
        if p3 is not None and p4 is not None:
            PASTA_B = candidata
            ARQ_B_L3 = p3
            ARQ_B_L4 = p4
            break

if PASTA_B is None:
    print("\n[ERRO] Não encontrei os .npz de L=3 e L=4 do Experimento B.")
    print("A pasta do B precisa conter arquivos como:")
    print("  autofuncoes_L_3.npz")
    print("  autofuncoes_L_4.npz")
    print("\nSe os nomes forem diferentes, veja-os no Explorador e ajuste POSSIVEIS_L3/POSSIVEIS_L4.")
    sys.exit(1)

print(f"[OK] Experimento B: {PASTA_B}")
print(f"     L=3: {ARQ_B_L3.name}")
print(f"     L=4: {ARQ_B_L4.name}")


SAIDA = HERE / "figuras_autofuncoes_AB"
SAIDA.mkdir(parents=True, exist_ok=True)





def trapz(y, x):
    return np.trapezoid(y, x)

def normalizar(y, x):
    n2 = trapz(y*y, x)
    if n2 <= 0:
        return y.copy()
    return y / np.sqrt(n2)

def alinhar_sinal(ref, y, x):
    """Alinha apenas o sinal global de y à referência."""
    refn = normalizar(ref, x)
    yn = normalizar(y, x)
    overlap = trapz(refn * yn, x)
    return -y if overlap < 0 else y

def preparar_coluna(ref, y, x):
    """Normaliza para visualização e alinha o sinal com ref."""
    refn = normalizar(ref, x)
    yn = normalizar(y, x)
    if trapz(refn * yn, x) < 0:
        yn = -yn
    return yn

def salvar_fig(fig, nome):
    png = SAIDA / f"{nome}.png"
    pdf = SAIDA / f"{nome}.pdf"
    fig.savefig(png, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

def carregar_A(path):
    d = np.load(path)
    return {
        "x": d["x"],
        "ana": d["P_analitico"],
        "gal": d["P_galerkin"],
        "rn": d["P_rn"],
        "pinn": d["P_pinn"],
        "rho": d["rho"],
        "nodes": d["nodes"],
        "gram": d["Gram"],
        "Egal": d["eps_galerkin"],
        "Epinn": d["eps_pinn"],
    }

def carregar_B(path):
    d = np.load(path)
    return {
        "x": d["x"],
        "ana": d["P_analitico"],
        "gal": d["P_galerkin"],
        "pinn": d["P_pinn"],
        "rho": d["rho_pinn"],
        "nodes": d["nodes_pinn"],
        "gram": d["Gram"],
        "Eana": d["E_analitico"],
        "Egal": d["E_galerkin"],
        "Epinn": d["E_pinn"],
    }

def plot_individual_A(d, n, lambda_txt):
    x = d["x"]
    ana = normalizar(d["ana"][:, n], x)
    gal = preparar_coluna(d["ana"][:, n], d["gal"][:, n], x)
    rn = preparar_coluna(d["ana"][:, n], d["rn"][:, n], x)
    pinn = preparar_coluna(d["ana"][:, n], d["pinn"][:, n], x)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(x, ana, label="Analítico")
    plt.plot(x, gal, label="Galerkin")
    plt.plot(x, rn, label="RN supervisionada")
    plt.plot(x, pinn, label="PINN")
    plt.axhline(0.0, linewidth=0.7)
    plt.xlabel(r"$x$")
    plt.ylabel(rf"$\psi_{{{n+1}}}(x)$")
    plt.title(
        rf"Experimento A: $L=1.25$, $\Lambda={lambda_txt}$, estado {n+1}"
        + "\n"
        + rf"nós PINN={int(d['nodes'][n])}, $\rho$={d['rho'][n]:.2e}"
    )
    plt.legend()
    plt.tight_layout()
    return fig

def plot_individual_B(d, n, L):
    x = d["x"]
    ana = normalizar(d["ana"][:, n], x)
    gal = preparar_coluna(d["ana"][:, n], d["gal"][:, n], x)
    pinn = preparar_coluna(d["ana"][:, n], d["pinn"][:, n], x)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(x, ana, label="Analítico")
    plt.plot(x, gal, label="Galerkin")
    plt.plot(x, pinn, label="PINN")
    plt.axhline(0.0, linewidth=0.7)
    plt.xlabel(r"$x$")
    plt.ylabel(rf"$\psi_{{{n+1}}}(x)$")
    plt.title(
        rf"Experimento B: $L={L}$, $\Lambda=-1$, $k=-1$, estado {n+1}"
        + "\n"
        + rf"nós PINN={int(d['nodes'][n])}, $\rho$={d['rho'][n]:.2e}"
    )
    plt.legend()
    plt.tight_layout()
    return fig

def plot_resumo_metodo(d, indices, metodo, titulo, nome):
    x = d["x"]
    fig = plt.figure(figsize=(8.5, 5.5))
    for n in indices:
        y = preparar_coluna(d["ana"][:, n], d[metodo][:, n], x)
        plt.plot(x, y, label=rf"$\psi_{{{n+1}}}$")
    plt.axhline(0.0, linewidth=0.7)
    plt.xlabel(r"$x$")
    plt.ylabel(r"$\psi_n(x)$")
    plt.title(titulo)
    plt.legend(ncol=2)
    plt.tight_layout()
    salvar_fig(fig, nome)





print("\n" + "="*80)
print("GERANDO FIGURAS DO EXPERIMENTO A — L=1.25")
print("="*80)

arquivos_A = {
    "-15": PASTA_A / "autofuncoes_L1p25_Lambda_m15.0.npz",
    "-10": PASTA_A / "autofuncoes_L1p25_Lambda_m10.0.npz",
    "-5": PASTA_A / "autofuncoes_L1p25_Lambda_m5.0.npz",
    "-1": PASTA_A / "autofuncoes_L1p25_Lambda_m1.0.npz",
}

for lambda_txt, arq in arquivos_A.items():
    d = carregar_A(arq)

    estados = range(10) if GERAR_TODOS_OS_10 else ESTADOS_DESTAQUE
    for n in estados:
        fig = plot_individual_A(d, n, lambda_txt)
        salvar_fig(fig, f"A_L1p25_Lambda_{lambda_txt.replace('-', 'm')}_estado_{n+1:02d}")


    plot_resumo_metodo(
        d,
        ESTADOS_DESTAQUE,
        "pinn",
        rf"Experimento A — PINN, $L=1.25$, $\Lambda={lambda_txt}$",
        f"A_L1p25_Lambda_{lambda_txt.replace('-', 'm')}_PINN_estados_destaque"
    )





print("\n" + "="*80)
print("GERANDO FIGURAS DO EXPERIMENTO B — L=3")
print("="*80)

d3 = carregar_B(ARQ_B_L3)

estados = range(10) if GERAR_TODOS_OS_10 else ESTADOS_DESTAQUE
for n in estados:
    fig = plot_individual_B(d3, n, 3.0)
    salvar_fig(fig, f"B_L3_estado_{n+1:02d}")

plot_resumo_metodo(
    d3,
    ESTADOS_DESTAQUE,
    "pinn",
    r"Experimento B — PINN, $L=3$, $\Lambda=-1$, $k=-1$",
    "B_L3_PINN_estados_destaque"
)





print("\n" + "="*80)
print("GERANDO FIGURAS DO EXPERIMENTO B — L=4")
print("="*80)

d4 = carregar_B(ARQ_B_L4)

for n in estados:
    fig = plot_individual_B(d4, n, 4.0)
    salvar_fig(fig, f"B_L4_estado_{n+1:02d}")

plot_resumo_metodo(
    d4,
    ESTADOS_DESTAQUE,
    "pinn",
    r"Experimento B — PINN, $L=4$, $\Lambda=-1$, $k=-1$",
    "B_L4_PINN_estados_destaque"
)







ESTADOS_DIAGNOSTICO = [2, 3, 4, 6, 7]

print("\n" + "="*80)
print("GERANDO DIAGNÓSTICOS L=3 x L=4")
print("="*80)

for n in ESTADOS_DIAGNOSTICO:
    fig = plt.figure(figsize=(8.5, 5.5))


    x3 = d3["x"]
    a3 = normalizar(d3["ana"][:, n], x3)
    p3 = preparar_coluna(d3["ana"][:, n], d3["pinn"][:, n], x3)


    x4 = d4["x"]
    a4 = normalizar(d4["ana"][:, n], x4)
    p4 = preparar_coluna(d4["ana"][:, n], d4["pinn"][:, n], x4)

    plt.plot(x3, a3, label=f"Analítico (até L=3)")
    plt.plot(x3, p3, label=f"PINN L=3 — nós={int(d3['nodes'][n])}")
    plt.plot(x4, a4, label=f"Analítico (até L=4)")
    plt.plot(x4, p4, label=f"PINN L=4 — nós={int(d4['nodes'][n])}")
    plt.axhline(0.0, linewidth=0.7)
    plt.xlabel(r"$x$")
    plt.ylabel(rf"$\psi_{{{n+1}}}(x)$")
    plt.title(rf"Diagnóstico modal — estado {n+1}: $L=3$ versus $L=4$")
    plt.legend()
    plt.tight_layout()
    salvar_fig(fig, f"Diagnostico_L3_vs_L4_estado_{n+1:02d}")





resumo = SAIDA / "RESUMO_FIGURAS.txt"
with open(resumo, "w", encoding="utf-8") as f:
    f.write("FIGURAS DE AUTOFUNÇÕES A+B\n")
    f.write("="*70 + "\n\n")
    f.write(f"Pasta A: {PASTA_A}\n")
    f.write(f"Pasta B: {PASTA_B}\n\n")
    f.write("Experimento A: L=1.25; Lambda=-15,-10,-5,-1; 10 estados.\n")
    f.write("Experimento B: L=3 e L=4; Lambda=-1; k=-1; 10 estados.\n\n")
    f.write("Observação: os sinais globais das autofunções foram alinhados à solução\n")
    f.write("analítica apenas para visualização. Isso não altera o conteúdo físico.\n\n")
    f.write("Nós PINN em B, L=3:\n")
    f.write(str(d3["nodes"].tolist()) + "\n")
    f.write("Nós PINN em B, L=4:\n")
    f.write(str(d4["nodes"].tolist()) + "\n")

print("\n" + "="*80)
print("CONCLUÍDO")
print("="*80)
print("Nenhum treinamento foi executado.")
print("Figuras salvas em:")
print(SAIDA)
print("\nNós PINN em L=3:", d3["nodes"].tolist())
print("Nós PINN em L=4:", d4["nodes"].tolist())
print("="*80)
