"""
figuras_rede.py -- Diagramas didáticos da arquitetura final de cada exercício.

Gera figs/ex1_rede, ex2_rede, ex3_rede, ex4_rede (.pdf e .png).
Cores fixas: entrada (violeta), oculta (azul), saída (laranja),
transformação fixa / conhecimento prévio (cinza), física (aqua).

    python figuras/figuras_rede.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(QUI))
from estilo import aplicar_estilo, salvar, LARG_TOTAL, TEXTO, TEXTO2, CORES  # noqa: E402

C_ENT, C_OCU, C_SAI = "#6250d6", "#2a78d6", "#eb6834"
C_FIXO, C_FIS = "#9a9893", CORES["fisica"]
R_NO = 0.17      # raio do nó
DY = 0.48        # espaçamento vertical entre nós
MAX_NOS = 6      # acima disso: reticências


def _ys(k):
    return [(k - 1) / 2 * DY - i * DY for i in range(k)]


def camada(ax, x, n, cor, nomes=None, ativ=None, rotulo=None, lado=None):
    """Desenha uma coluna de nós; devolve as alturas dos nós visíveis."""
    if n > MAX_NOS:
        ys_all = _ys(MAX_NOS)
        gap = 3
        ys = [y for i, y in enumerate(ys_all) if i != gap]
        ax.text(x, ys_all[gap], "⋮", ha="center", va="center", fontsize=13, color=TEXTO2)
    else:
        ys = _ys(n)
    for i, y in enumerate(ys):
        ax.add_patch(Circle((x, y), R_NO, fc=cor, ec="white", lw=1.0, zorder=3))
        if nomes:
            if lado == "esq":
                ax.text(x - R_NO - 0.08, y, nomes[i], ha="right", va="center", fontsize=9.5, color=TEXTO)
            else:
                ax.text(x + R_NO + 0.08, y, nomes[i], ha="left", va="center", fontsize=9.5, color=TEXTO)
    ytop = _ys(min(n, MAX_NOS))[0]
    if ativ:
        ax.text(x, ytop + 0.42, ativ, ha="center", va="bottom", fontsize=8.5, color=cor, fontweight="bold")
    if rotulo:
        ax.text(x, -ytop - 0.42, rotulo, ha="center", va="top", fontsize=8.5, color=TEXTO2)
    return ys


def ligar(ax, x1, ys1, x2, ys2):
    for a in ys1:
        for b in ys2:
            ax.plot([x1 + R_NO, x2 - R_NO], [a, b], color="#b9b7b0", lw=0.45, alpha=0.7, zorder=1)


def caixa(ax, x, y, w, h, texto, cor, fs=9, cor_txt=None):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=cor + "22", ec=cor, lw=1.2, zorder=2))
    ax.text(x, y, texto, ha="center", va="center", fontsize=fs, color=cor_txt or TEXTO, zorder=4)


def seta(ax, x1, y1, x2, y2, cor=TEXTO2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=cor, lw=1.1, shrinkA=0, shrinkB=0), zorder=2)


def rede(ax, x0, dx, specs):
    """specs: lista de (n, cor, nomes, ativ, rotulo, lado). Devolve [(x, ys)]."""
    cols = []
    for k, (n, cor, nomes, ativ, rot, lado) in enumerate(specs):
        x = x0 + k * dx
        cols.append((x, camada(ax, x, n, cor, nomes, ativ, rot, lado)))
    for (xa, ya), (xb, yb) in zip(cols[:-1], cols[1:]):
        ligar(ax, xa, ya, xb, yb)
    return cols


def novo(h, xlim, ylim):
    fig, ax = plt.subplots(figsize=(LARG_TOTAL, h))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("white")
    return fig, ax


def selo(ax, x, y, texto):
    ax.text(x, y, texto, ha="right", va="top", fontsize=8.5, color=TEXTO2,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=TEXTO2, lw=0.6))


# --------------------------------------------------------------------------- ex1
def fig_ex1():
    fig, ax = novo(2.9, (-0.4, 11.4), (-1.95, 2.45))
    cols = rede(ax, 1.0, 1.5, [
        (1, C_ENT, ["$x$"], None, "entrada", "esq"),
        (32, C_OCU, None, "SiLU", "32", None),
        (32, C_OCU, None, "SiLU", "32", None),
        (32, C_OCU, None, "SiLU", "32", None),
        (1, C_SAI, None, None, "$g$", None),
    ])
    xg = cols[-1][0]
    ax.text(4.0, 2.1, "rede $g$ (mesmos pesos para $x$ e $-x$)", ha="center", va="bottom", fontsize=8, color=TEXTO2)
    xc, wc = 8.55, 2.4
    caixa(ax, xc, 0, wc, 0.75, "$y=g(x)-g(-x)$", C_FIXO, fs=9)
    seta(ax, xg + R_NO, 0, xc - wc / 2 - 0.05, 0)
    ax.text(xc, -0.6, "simetria ímpar\nna arquitetura", ha="center", va="top", fontsize=7.5, color=TEXTO2)
    camada(ax, 10.6, 1, C_SAI, ["$y$"], None, "saída", "dir")
    seta(ax, xc + wc / 2 + 0.05, 0, 10.6 - R_NO, 0)
    selo(ax, 11.35, 2.4, "ensemble ×5")
    salvar(fig, "ex1_rede")


# --------------------------------------------------------------------------- ex2
def fig_ex2():
    fig, ax = novo(2.7, (-0.6, 8.6), (-1.95, 2.45))
    rede(ax, 1.0, 2.0, [
        (2, C_ENT, ["$x_1$", "$x_2$"], None, "entrada", "esq"),
        (32, C_OCU, None, r"$e^{-z^2}$", "32", None),
        (32, C_OCU, None, r"$e^{-z^2}$", "32", None),
        (1, C_SAI, ["$y$"], "linear", "saída", "dir"),
    ])
    ax.text(4.0, 2.1, "ativação gaussiana", ha="center", va="bottom", fontsize=8, color=TEXTO2)
    selo(ax, 8.55, 2.4, "ensemble ×5")
    salvar(fig, "ex2_rede")


# --------------------------------------------------------------------------- ex3
def fig_ex3():
    fig, ax = novo(2.6, (-0.6, 11.6), (-1.95, 1.8))
    ent = camada(ax, 0.6, 2, C_ENT, ["$x_1$", "$x_2$"], None, "entrada", "esq")
    feats = [r"$\sin\omega x_1$", r"$\cos\omega x_1$", r"$\sin\omega x_2$", r"$\cos\omega x_2$"]
    cols = rede(ax, 2.6, 1.8, [
        (4, C_FIXO, None, None, r"$\omega=\pi$ (CV)", None),
        (16, C_OCU, None, "tanh", "16", None),
        (16, C_OCU, None, "tanh", "16", None),
        (1, C_SAI, None, None, "MLP", None),
    ])
    fy = cols[0][1]
    for i, y in enumerate(fy):
        ax.plot([0.6 + R_NO, 2.6 - R_NO], [ent[i // 2], y], color=C_FIXO, lw=0.9, zorder=1)
        ax.text(2.6 - R_NO - 0.05, y + 0.1, feats[i], ha="right", va="bottom", fontsize=6.5, color=TEXTO2,
                zorder=5, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    xm = cols[-1][0]
    caixa(ax, 9.2, 0, 1.7, 0.75, "$+\\,x_1^2+x_2^2$", C_FIXO, fs=9)
    seta(ax, xm + R_NO, 0, 9.2 - 0.89, 0)
    camada(ax, 10.6, 1, C_SAI, ["$y$"], None, "saída", "dir")
    seta(ax, 9.2 + 0.89, 0, 10.6 - R_NO, 0)
    selo(ax, 11.55, 1.75, "ensemble ×5")
    salvar(fig, "ex3_rede")


# --------------------------------------------------------------------------- ex4
def fig_ex4():
    fig, ax = novo(4.0, (-0.6, 13.8), (-4.5, 1.8))
    ent = camada(ax, 0.6, 2, C_ENT, ["$T$", "$P$"], None, "entrada", "esq")
    caixa(ax, 2.15, 0, 1.45, 1.05, "polares\nem torno\nde $(T_c,P_c)$", C_FIXO, fs=7)
    for y in ent:
        seta(ax, 0.6 + R_NO, y, 2.15 - 0.76, y * 0.5)
    cols = rede(ax, 3.7, 1.6, [
        (3, C_FIXO, None, None, "$(R,\\cos\\Theta',\\sin\\Theta')$", None),
        (32, C_OCU, None, "tanh", "32", None),
        (32, C_OCU, None, "tanh", "32", None),
        (1, C_SAI, None, None, "MLP", None),
    ])
    seta(ax, 2.15 + 0.76, 0, 3.7 - R_NO - 0.05, 0)
    xm = cols[-1][0]
    xc, wc = 10.3, 2.5
    caixa(ax, xc, 0, wc, 0.95, "$\\rho=\\rho_{H2}(R,\\Theta')$\n$+\\,100\\,R^{\\beta}\\cdot$MLP", C_FIXO, fs=8)
    ax.text(xc, 0.6, "hélice + fator crítico", ha="center", va="bottom", fontsize=7.5, color=TEXTO2)
    seta(ax, xm + R_NO, 0, xc - wc / 2 - 0.05, 0)
    camada(ax, 12.5, 1, C_SAI, ["$\\rho$"], None, "saída", "dir")
    seta(ax, xc + wc / 2 + 0.05, 0, 12.5 - R_NO, 0)
    selo(ax, 13.75, 1.75, "ensemble ×5")

    # bloco da perda (dados + física)
    yL = -3.3
    ax.text(-0.5, yL + 0.85, "perda de treino", ha="left", va="bottom", fontsize=9, fontweight="bold", color=TEXTO)
    caixa(ax, 1.4, yL, 3.7, 1.15, "$\\mathcal{L}_d$  dados\n(erro quadrático nos\npontos de treino)", C_SAI, fs=7.5)
    ax.text(3.6, yL, "+", ha="center", va="center", fontsize=13, color=TEXTO)
    caixa(ax, 6.5, yL, 5.0, 1.15, "$\\lambda\\,\\mathcal{L}_{mono}$  estabilidade\n"
          "$\\partial\\rho/\\partial T<0,\\ \\partial\\rho/\\partial P>0$\n(autograd, 4000 pts sem rótulo)", C_FIS, fs=7.5)
    ax.text(9.4, yL, "+", ha="center", va="center", fontsize=13, color=TEXTO)
    caixa(ax, 11.7, yL, 3.9, 1.15, "$\\lambda_{bc}\\,\\mathcal{L}_{bc}$  saturação\n$\\rho_l,\\rho_v$ de Span–Wagner\n(40 temperaturas)", C_FIS, fs=7.5)
    ax.text(13.6, yL - 0.75, "$\\lambda=1,\\ \\lambda_{bc}=0{,}1$", ha="right", va="top", fontsize=8, color=TEXTO2)
    ax.text(9.1, yL - 0.75, "resíduo físico", ha="center", va="top", fontsize=8, color=C_FIS, fontweight="bold")
    salvar(fig, "ex4_rede")


if __name__ == "__main__":
    aplicar_estilo()
    plt.rcParams["figure.constrained_layout.use"] = False
    fig_ex1(); fig_ex2(); fig_ex3(); fig_ex4()
    print("ok")
