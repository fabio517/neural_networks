"""
figuras_ex123.py -- Figuras de qualidade de publicação dos Exercícios 1-3 (relatório final).

Princípios (ver estilo.py):
  * uma mensagem por figura; sem títulos longos (o texto vai na legenda do LaTeX),
    só rótulos curtos de painel "(a)", "(b)", ...;
  * larguras A4: LARG_TOTAL = 6,3 in e LARG_MEIA = 3,1 in; fontes >= 8 pt no tamanho final;
  * cores por papel (estilo.CORES): verdadeira/treino preto, teste vermelho vazado,
    v1 cinza, final azul, alternativa laranja, física aqua;
  * barras horizontais em escala LINEAR, média ± desvio, valor ao lado; quando um valor
    domina, a barra é cortada (marca de quebra) e o valor é escrito ao lado;
  * nunca eixo y duplo; rótulos diretos em vez de legenda sempre que possível.

NENHUM experimento novo: os números vêm dos CSVs de cada exercício; as curvas e superfícies
vêm de RETREINAR (segundos) apenas o modelo v1 e o modelo final definidos nos scripts
principais (ex1_cubica.py, ex2_peaks.py, ex3_rastrigin.py), cujas funções são importadas.

Uso:
    python figuras/figuras_ex123.py            # todas as figuras
    python figuras/figuras_ex123.py ex2_3d ex3_corte   # só algumas (nomes de função/figura)
Saída: figs/<nome>.pdf e figs/<nome>.png (via estilo.salvar).
"""
import csv
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import torch
import torch.nn as nn

torch.set_num_threads(1)

QUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(QUI)                       # projeto1_final/
for p in (RAIZ, os.path.join(RAIZ, "ex1"), os.path.join(RAIZ, "ex2"), os.path.join(RAIZ, "ex3")):
    sys.path.insert(0, p)

from estilo import (aplicar_estilo, CORES, salvar, cmap_seq, cmap_erro,  # noqa: E402
                    LARG_TOTAL, LARG_MEIA, TEXTO, TEXTO2)
from comum import ANN, ANNv2, Ensemble, set_seed, rmse  # noqa: E402
import ex1_cubica as E1      # noqa: E402  (modelo final do Ex. 1: ensemble ímpar + L-BFGS)
import ex2_peaks as E2       # noqa: E402  (peaks)
import ex3_rastrigin as E3   # noqa: E402  (Rastrigin)

aplicar_estilo()
PRETO = CORES["verdadeira"]


# =============================================================================
# Utilidades gerais
# =============================================================================
def fmt(v, nd=2):
    """Número com vírgula decimal (padrão pt-BR)."""
    return f"{v:.{nd}f}".replace(".", ",")


def fmt_val(v):
    """Rótulo de valor com casas adequadas à magnitude."""
    if v >= 10:
        return fmt(v, 1)
    if v >= 1:
        return fmt(v, 2)
    if v >= 0.01:
        return fmt(v, 3)
    if v >= 1e-3:
        return fmt(v, 4)
    m, e = f"{v:.1e}".split("e")
    return r"$" + m.replace(".", "{,}") + r"\!\times\!10^{" + str(int(e)) + r"}$"


def virgula(ax, eixos="xy"):
    """Troca o ponto decimal por vírgula nos eixos lineares indicados."""
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    if "x" in eixos and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(f)
    if "y" in eixos and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(f)


def painel(ax, texto):
    """Rótulo curto de painel, alinhado à esquerda: '(a) Verdadeira'."""
    ax.set_title(texto, loc="left", fontsize=9, fontweight="bold", pad=3)


def ler_csv(ex, nome):
    """Lê um CSV do exercício como lista de dicts (valores numéricos convertidos)."""
    with open(os.path.join(RAIZ, ex, nome), newline="", encoding="utf-8") as fh:
        linhas = list(csv.DictReader(fh))
    for r in linhas:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return linhas


def marcadores_pontos():
    """Handles (treino preto cheio, teste vermelho vazado) para legenda única."""
    return [Line2D([], [], ls="", marker="o", color=CORES["treino"], ms=4.5, label="treino"),
            Line2D([], [], ls="", marker="s", mfc="none", mec=CORES["teste"], mew=1.2, ms=5,
                   label="teste")]


def plot_treino(ax, X, Y=None, s=10):
    """Pontos de treino: marcador cheio preto (pequeno)."""
    if Y is None:
        ax.scatter(X[:, 0], X[:, 1], s=s, c=CORES["treino"], edgecolors="white", linewidths=0.4,
                   zorder=5)
    else:
        ax.scatter(X, Y, s=s * 1.6, c=CORES["treino"], edgecolors="white", linewidths=0.4, zorder=5)


def plot_teste(ax, X, Y=None, s=12):
    """Pontos de teste: marcador vermelho vazado."""
    kw = dict(marker="s", facecolors="none", edgecolors=CORES["teste"], linewidths=1.1, zorder=5)
    if Y is None:
        ax.scatter(X[:, 0], X[:, 1], s=s, **kw)
    else:
        ax.scatter(X, Y, s=s * 1.6, **kw)


# =============================================================================
# Modelos (retreinados a partir dos scripts principais; segundos)
# =============================================================================
_CACHE = {}


def modelos_ex1():
    """Ex. 1: dados, v1 (ANN SiLU [32,32], Adam 1e-3, 5000 ép.) e final (ensemble 5 ímpar+L-BFGS)."""
    if "ex1" in _CACHE:
        return _CACHE["ex1"]
    set_seed(E1.SEMENTE)
    rng = np.random.default_rng(E1.SEMENTE)
    x_tr, y_tr, x_te, y_te = E1.gerar_dados(rng)
    # v1 de referência (RESUMO.md: SiLU 32x2, Adam lr 1e-3, 5000 épocas, semente 0)
    set_seed(E1.SEMENTE)
    v1 = ANN(1, [32, 32], 1, activation=nn.SiLU, epochs=5000, lr=1e-3)
    v1.fit(x_tr, y_tr, x_te, y_te, verbose=False)
    # final: mesmo laço de E1.main() (as constantes vêm de ex1_cubica)
    membros = []
    for k in range(E1.N_ENSEMBLE):
        set_seed(E1.SEMENTE + k)
        m = ANNv2(1, E1.HIDDEN, 1, E1.ATIVACAO, epochs=E1.EPOCHS, lr=E1.LR, sched="cos",
                  lbfgs_iters=E1.LBFGS_ITERS, odd=True)
        m.fit(x_tr, y_tr, x_te, y_te, verbose=False)
        membros.append(m)
    d = dict(dados=(x_tr, y_tr, x_te, y_te), v1=v1, final=Ensemble(membros), membro0=membros[0])
    _CACHE["ex1"] = d
    return d


def _modelos_2d(mod, nome):
    """Ex. 2/3: v1 (mod.treinar com padrões) e final (mod.treinar_ensemble)."""
    if nome in _CACHE:
        return _CACHE[nome]
    xtr, ytr, xte, yte = mod.gerar_dados()
    v1 = mod.treinar(xtr, ytr, xte, yte)
    ens, membros = mod.treinar_ensemble(xtr, ytr, xte, yte)
    d = dict(dados=(xtr, ytr, xte, yte), v1=v1, final=ens, membro0=membros[0])
    _CACHE[nome] = d
    return d


def modelos_ex2():
    return _modelos_2d(E2, "ex2")


def modelos_ex3():
    return _modelos_2d(E3, "ex3")


# =============================================================================
# Figuras genéricas 2D (Ex. 2 e 3)
# =============================================================================
def _grade(mod, n=100):
    X1, X2, P = mod.malha(n)
    return X1, X2, P


def _fig_superficies(ex, mod, funcao, d):
    """1x3: verdadeira (+treino/teste) | v1 | final, com colorbar comum."""
    xtr, ytr, xte, yte = d["dados"]
    X1, X2, P = _grade(mod)
    Z = funcao(P).reshape(X1.shape)
    Zs = [Z, d["v1"].predict(P).reshape(X1.shape), d["final"].predict(P).reshape(X1.shape)]
    vmin, vmax = Z.min(), Z.max()
    titulos = ["(a) Verdadeira", "(b) v1", "(c) Final"]
    fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.55), sharey=True)
    for ax, Zi, t in zip(axs, Zs, titulos):
        pc = ax.pcolormesh(X1, X2, Zi, cmap=cmap_seq, vmin=vmin, vmax=vmax, shading="auto",
                           rasterized=True)
        ax.set_aspect("equal")
        ax.grid(False)
        painel(ax, t)
        ax.set_xlabel("$x_1$")
        plot_treino(ax, xtr)
    plot_teste(axs[0], xte)
    axs[0].set_ylabel("$x_2$")
    cb = fig.colorbar(pc, ax=axs, shrink=0.82, aspect=22, pad=0.02, extend="both")
    cb.set_label("$y$")
    cb.ax.tick_params(labelsize=8)
    fig.legend(handles=marcadores_pontos(), loc="outside lower center", ncol=2, frameon=False,
               handletextpad=0.3, columnspacing=1.5)
    salvar(fig, f"{ex}_superficies")


def _fig_erro(ex, mod, funcao, d):
    """1x2: |erro| de v1 e final sobre a malha, mesma escala e uma colorbar."""
    xtr = d["dados"][0]
    X1, X2, P = _grade(mod)
    Z = funcao(P)
    E = [np.abs(d[k].predict(P).ravel() - Z).reshape(X1.shape) for k in ("v1", "final")]
    R = [rmse(d[k].predict(P).ravel(), Z) for k in ("v1", "final")]
    vmax = max(e.max() for e in E)
    fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL * 0.72, 2.55), sharey=True)
    for ax, Ei, r, t in zip(axs, E, R, ["(a) v1", "(b) Final"]):
        pc = ax.pcolormesh(X1, X2, Ei, cmap=cmap_erro, vmin=0, vmax=vmax, shading="auto",
                           rasterized=True)
        ax.set_aspect("equal")
        ax.grid(False)
        painel(ax, f"{t}: RMSE {fmt(r, 2)}")
        ax.set_xlabel("$x_1$")
        plot_treino(ax, xtr, s=8)
    axs[0].set_ylabel("$x_2$")
    cb = fig.colorbar(pc, ax=axs, shrink=0.82, aspect=22, pad=0.02)
    cb.set_label("|erro|")
    cb.ax.tick_params(labelsize=8)
    salvar(fig, f"{ex}_erro")


def _fig_3d(ex, mod, funcao, d, n=44, passo=3, view=(26, -58)):
    """Vista 3D: verdadeira em malha de arame cinza, final em azul, pontos de treino/teste."""
    xtr, ytr, xte, yte = d["dados"]
    X1, X2, P = _grade(mod, n)
    Z = funcao(P).reshape(X1.shape)
    Zp = d["final"].predict(P).reshape(X1.shape)
    fig = plt.figure(figsize=(5.2, 3.7))
    ax = fig.add_subplot(111, projection="3d")
    ax.computed_zorder = False          # respeita zorder: pontos sempre visíveis por cima
    ax.plot_surface(X1, X2, Zp, color=CORES["final"], alpha=0.6, linewidth=0, antialiased=True,
                    rstride=1, cstride=1, zorder=1)
    ax.plot_wireframe(X1, X2, Z, color="#5a5853", linewidth=0.5, rstride=passo, cstride=passo,
                      zorder=2)
    ax.scatter(xtr[:, 0], xtr[:, 1], ytr, s=14, c=CORES["treino"], depthshade=False,
               edgecolors="white", linewidths=0.4, zorder=10)
    ax.scatter(xte[:, 0], xte[:, 1], yte, s=20, marker="s", facecolors="none",
               edgecolors=CORES["teste"], linewidths=1.2, depthshade=False, zorder=10)
    ax.set_box_aspect((1, 1, 0.6), zoom=1.25)
    ax.set_xlabel("$x_1$", labelpad=-2)
    ax.set_ylabel("$x_2$", labelpad=-2)
    ax.set_zlabel("$y$", labelpad=-4)
    ax.tick_params(labelsize=8, pad=-2)
    ax.view_init(elev=view[0], azim=view[1])
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white")
        a.pane.set_alpha(0)
    ax.grid(False)
    hs = [Line2D([], [], color="#6f6d68", lw=1, label="verdadeira (arame)"),
          Line2D([], [], color=CORES["final"], lw=4, alpha=0.6, label="final")] + marcadores_pontos()
    fig.legend(handles=hs, loc="outside lower center", ncol=4, frameon=False, fontsize=8,
               handletextpad=0.4, columnspacing=1.2)
    salvar(fig, f"{ex}_3d")


def _fig_perda(ex, d, lado_teste="acima"):
    """
    Perdas de treino/teste do modelo final (membro 0) e da v1 (cinza claro), meia largura.
    Só as épocas do Adam entram na curva do modelo final: o último passo (L-BFGS) derruba a
    perda em várias ordens de grandeza e distorceria a escala log; ele é indicado por um
    triângulo na borda inferior em t = 3000 (valores finais vão na legenda do relatório).
    """
    v1, fin = d["v1"], d["membro0"]
    cinza = "#c9c7c1"
    n1, nf = len(v1.loss_history), len(fin.loss_history) - 1
    ep1, epf = np.arange(1, n1 + 1), np.arange(1, nf + 1)
    ftr, fte = np.array(fin.loss_history[:nf]), np.array(fin.test_loss_history[:nf])
    fig, ax = plt.subplots(figsize=(LARG_MEIA, 2.5))
    ax.semilogy(ep1, v1.loss_history, color=cinza, lw=1.3)
    ax.semilogy(ep1, v1.test_loss_history, color=cinza, lw=1.3, ls="--")
    ax.semilogy(epf, ftr, color=CORES["treino"], lw=1.4)
    ax.semilogy(epf, fte, color=CORES["teste"], lw=1.4, ls="--")
    lo = min(np.min(v1.loss_history), ftr.min()) / 60
    hi = max(np.max(v1.test_loss_history), fte.max(), np.max(v1.loss_history)) * 3
    ax.set_ylim(lo, hi)
    ax.set_xlim(0, n1)
    ax.plot([nf], [lo * 1.6], marker="v", color=CORES["fisica"], ms=6, clip_on=False, zorder=6)
    ax.text(nf - 120, lo * 1.6, "L-BFGS", color=CORES["fisica"], fontsize=8, ha="right", va="center")
    ax.set_xlabel("época  (cheio: treino; tracejado: teste)")
    ax.set_ylabel("MSE normalizado")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", ".")))
    k = nf // 2
    ax.text(nf * 0.5, fte[k] * (2.5 if lado_teste == "acima" else 0.25), "final: teste",
            color=CORES["teste"], fontsize=8, ha="center", va=("bottom" if lado_teste == "acima" else "top"))
    ax.text(nf * 0.5, ftr[k] * 0.25, "final: treino", color=CORES["treino"], fontsize=8,
            ha="center", va="top")
    ax.text(n1 * 0.99, np.median(v1.loss_history[-500:]) * 0.2, "v1 (cinza)", color="#8d8b85",
            fontsize=8, ha="right", va="top", fontweight="bold")
    salvar(fig, f"{ex}_perda")


# =============================================================================
# Barras horizontais de estratégias (Ex. 1, 2, 3) e pontos de arquitetura (Ex. 1)
# =============================================================================
COR_GRUPO = {"v1": CORES["v1"], "generica": CORES["alternativa"],
             "conhecimento": CORES["final"], "fisica": CORES["fisica"]}
NOME_GRUPO = {"v1": "Referência (v1)", "generica": "Melhorias genéricas",
              "conhecimento": "Conhecimento da forma", "fisica": "Restrições físicas (PINN)"}


def _cap_automatico(vals):
    """Se um valor domina (> 2,5x o segundo maior), devolve o limite de corte; senão None."""
    ordenados = sorted(vals, key=lambda t: -t[0])
    if len(ordenados) > 1 and ordenados[0][0] > 2.5 * ordenados[1][0]:
        return 1.3 * (ordenados[1][0] + ordenados[1][1])
    return None


def grafico_horizontal(nome, linhas, colunas, titulos, xlabels, figsize, tipo="barra",
                       ordenar=True, refs=None, largura_rot=None, grupos=None):
    """
    Barras (ou pontos) horizontais com média ± desvio em escala linear.

    linhas  : lista de dicts {label, grupo, destaque(bool, opcional), cor(opcional),
              vals: {coluna: (media, desvio)}}.
    colunas : chaves de vals, uma por painel (os painéis compartilham o eixo y).
    ordenar : ordena cada grupo (decrescente) pela ÚLTIMA coluna; mesma ordem em todos os painéis.
    refs    : {indice_painel: [(valor, rótulo), ...]} linhas verticais de referência.
    """
    grupos = grupos or list(dict.fromkeys(l["grupo"] for l in linhas))
    # monta a lista de linhas na ordem de desenho, com cabeçalhos de grupo
    seq = []
    for g in grupos:
        itens = [l for l in linhas if l["grupo"] == g]
        if ordenar:
            itens.sort(key=lambda l: -l["vals"][colunas[-1]][0])
        seq.append(("cab", g))
        seq += [("item", l) for l in itens]
    ypos = np.arange(len(seq))
    fig, axs = plt.subplots(1, len(colunas), figsize=figsize, sharey=True)
    axs = np.atleast_1d(axs)
    for k, (ax, col) in enumerate(zip(axs, colunas)):
        vals = [l["vals"][col] for t, l in seq if t == "item"]
        cap = _cap_automatico(vals) if tipo == "barra" else None
        xmax = (cap if cap else max(m + s for m, s in vals)) * 1.0
        for y, (t, l) in zip(ypos, seq):
            if t == "cab":
                continue
            m, s = l["vals"][col]
            cor = l.get("cor") or COR_GRUPO[l["grupo"]]
            cortada = cap is not None and m > cap
            mm = cap if cortada else m
            if tipo == "barra":
                ax.barh(y, mm, height=0.66, color=cor, edgecolor=(TEXTO if l.get("destaque") else "none"),
                        linewidth=1.0, zorder=3)
            else:
                ax.hlines(y, 0, mm, color=cor, lw=0.8, alpha=0.5, zorder=2)
                ax.plot(mm, y, "o", color=cor, ms=5.5, zorder=4)
            if cortada:
                # marca de quebra: duas barras diagonais brancas
                for dx in (0.90, 0.93):
                    ax.plot([cap * dx - cap * 0.012, cap * dx + cap * 0.012], [y + 0.36, y - 0.36],
                            color="white", lw=1.6, zorder=6)
                xt = cap * 1.02
            else:
                lo = min(s, m) if tipo == "barra" else s
                ax.errorbar(m, y, xerr=[[lo], [s]], fmt="none", ecolor=TEXTO2, elinewidth=0.8,
                            capsize=1.6, capthick=0.8, zorder=5)
                xt = m + s + xmax * 0.025
            ax.text(xt, y, fmt_val(m), va="center", ha="left", fontsize=8,
                    fontweight=("bold" if l.get("destaque") else "normal"), color=TEXTO, zorder=7)
        ax.set_xlim(0, xmax * (1.30 if cap else 1.22))
        ax.set_ylim(len(seq) - 0.4, -0.7)
        ax.set_xlabel(xlabels[k])
        painel(ax, titulos[k])
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(k == 0)
        ax.tick_params(axis="y", length=0 if k else 3)
        virgula(ax, "x")
        for v, rot in (refs or {}).get(k, []):
            ax.axvline(v, color=TEXTO2, lw=0.9, ls=(0, (4, 3)), zorder=1)
            # rótulo na linha do cabeçalho (sem barras): "parábola" à esquerda, "constante" à direita
            ax.text(v, 0, (rot + " " if rot.startswith("par") else " " + rot), fontsize=8, color=TEXTO2,
                    ha=("right" if rot.startswith("par") else "left"), va="center")
    # rótulos do eixo y: cabeçalhos de grupo (negrito, cor) e itens
    axs[0].set_yticks(ypos)
    labs = []
    for t, l in seq:
        labs.append(NOME_GRUPO.get(l, l) if t == "cab" else l["label"])
    axs[0].set_yticklabels(labs, fontsize=8)
    for lab, (t, l) in zip(axs[0].get_yticklabels(), seq):
        if t == "cab":
            lab.set_fontweight("bold")
            lab.set_color(COR_GRUPO.get(l, TEXTO) if l in COR_GRUPO else TEXTO)
        elif l.get("destaque"):
            lab.set_fontweight("bold")
    salvar(fig, nome)


def _linhas_estrategias(ex, colmed, esp):
    """
    Junta resultados_melhorias.csv e resultados_pinn.csv segundo a tabela `esp`:
    lista de (arquivo, nome_no_csv, rótulo curto, grupo, destaque).
    """
    tab = {a: {r["estrategia"]: r for r in ler_csv(ex, f"resultados_{a}.csv")}
           for a in ("melhorias", "pinn")}
    linhas = []
    for arq, nome_csv, rotulo, grupo, dest in esp:
        r = tab[arq][nome_csv]
        linhas.append(dict(label=rotulo, grupo=grupo, destaque=dest, vals={
            "teste": (r["rmse_teste_media"], r["rmse_teste_desvio"]),
            "dom": (r[colmed + "_media"], r[colmed + "_desvio"])}))
    return linhas


# =============================================================================
# EXERCÍCIO 1
# =============================================================================
def ex1_ajuste():
    """Ajuste em [-6,6]: verdadeira, v1, final (± 2 desvios), pontos e erro absoluto (log)."""
    d = modelos_ex1()
    x_tr, y_tr, x_te, y_te = d["dados"]
    xp = np.linspace(-6, 6, 801)
    yv = xp ** 3
    y1 = d["v1"].predict(xp).ravel()
    yf, sf = (a.ravel() for a in d["final"].predict_std(xp))
    fig, (ax, ae) = plt.subplots(2, 1, figsize=(LARG_TOTAL, 4.5), sharex=True,
                                 gridspec_kw=dict(height_ratios=[3, 1.15]))
    for a in (ax, ae):
        a.axvspan(-6, -4, color=CORES["regiao"], zorder=0, lw=0)
        a.axvspan(4, 6, color=CORES["regiao"], zorder=0, lw=0)
        a.set_xlim(-6, 6)
    ax.plot(xp, yv, color=CORES["verdadeira"], lw=1.1, ls=(0, (5, 2)), zorder=3)
    ax.plot(xp, y1, color=CORES["v1"], lw=1.8, zorder=3)
    ax.fill_between(xp, yf - 2 * sf, yf + 2 * sf, color=CORES["final"], alpha=0.3, lw=0, zorder=2)
    ax.plot(xp, yf, color=CORES["final"], lw=1.8, zorder=4)
    plot_treino(ax, x_tr, y_tr, s=12)
    plot_teste(ax, x_te, y_te, s=12)
    ax.set_ylabel("$y$")
    painel(ax, "(a) Ajuste")
    ax.text(-5.0, 0.97, "extrapolação", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color=TEXTO2)
    ax.text(5.0, 0.97, "extrapolação", transform=ax.get_xaxis_transform(), ha="center", va="top",
            fontsize=8, color=TEXTO2)
    # rótulos diretos nas curvas (lado x > 0)
    ax.annotate("verdadeira $x^3$", xy=(4.6, 4.6 ** 3), xytext=(1.0, 175), fontsize=8,
                color=PRETO, arrowprops=dict(arrowstyle="-", color=PRETO, lw=0.7), va="center")
    ax.annotate("v1", xy=(5.3, d["v1"].predict(np.array([5.3])).ravel()[0]), xytext=(5.0, 20),
                fontsize=8, color="#7d7b75", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-", color=CORES["v1"], lw=0.8))
    ax.annotate("final (média ± 2σ)", xy=(3.2, float(d["final"].predict(np.array([3.2])).ravel()[0])),
                xytext=(0.6, -20), fontsize=8, color=CORES["final"], va="center",
                arrowprops=dict(arrowstyle="-", color=CORES["final"], lw=0.8))
    ax.legend(handles=marcadores_pontos(), loc="lower right", frameon=False, fontsize=8,
              handletextpad=0.3, borderaxespad=0.3)
    virgula(ax, "y")
    # erro absoluto (log)
    piso = 1e-3
    ae.semilogy(xp, np.maximum(np.abs(y1 - yv), piso), color=CORES["v1"], lw=1.4)
    ae.semilogy(xp, np.maximum(np.abs(yf - yv), piso), color=CORES["final"], lw=1.4)
    ae.set_ylim(piso, 1e2)
    ae.set_yticks([1e-2, 1, 1e2])
    ae.set_xlabel("$x$")
    ae.set_ylabel("|erro|")
    painel(ae, "(b) Erro absoluto")
    ae.text(-3.1, 8e-1 * 0.02, "final", color=CORES["final"], fontsize=8, fontweight="bold",
            va="center")
    ae.text(-1.6, 6, "v1", color="#7d7b75", fontsize=8, fontweight="bold", va="center")
    virgula(ax, "x")
    salvar(fig, "ex1_ajuste")


def ex1_perda():
    _fig_perda("ex1", modelos_ex1())


def ex1_estrategias():
    """Barras: RMSE de teste e em [-6,6] para v1, genéricas, conhecimento e PINN."""
    esp = [
        ("melhorias", "v1 (Adam 1e-3, 5000 ep)", "v1 (Adam, 5000 ép.)", "v1", False),
        ("melhorias", "lr cosseno", "lr cosseno", "generica", False),
        ("melhorias", "cosseno + L-BFGS", "cosseno + L-BFGS", "generica", False),
        ("melhorias", "cos+LBFGS + weight decay 1e-3", "+ weight decay 1e-3", "generica", False),
        ("melhorias", "cos+LBFGS, 10000 ep", "+ 10 000 épocas", "generica", False),
        ("melhorias", "cos+LBFGS + CV (LOO)", "+ CV (LOO), 32×3", "generica", False),
        ("melhorias", "ensemble 5 (cos+LBFGS)", "ensemble de 5", "generica", False),
        ("melhorias", "simetria impar", "simetria ímpar", "conhecimento", False),
        ("melhorias", "simetria impar + CV (LOO)", "ímpar + CV (LOO)", "conhecimento", False),
        ("melhorias", "impar + CV + ensemble 5 (v2)", "ímpar + CV + ens. 5 (final)", "conhecimento", True),
        ("pinn", "fraca: y'' (curvatura, Tikhonov)", "$y''$ pequena (Tikhonov)", "fisica", False),
        ("pinn", "fraca: y'''' = 0 (grau polinomial <= 3)", "$y''''=0$ (grau ≤ 3)", "fisica", False),
        ("pinn", "forte: Euler x y' - 3y = 0", "Euler $xy'-3y=0$", "fisica", False),
        ("pinn", "forte: Euler, colocação só em [-4,4]", "Euler, colocação em [−4, 4]", "fisica", False),
        ("pinn", "forte: Euler + y''' = 6", "Euler + $y'''=6$", "fisica", False),
        ("pinn", "forte: y''' = 6", "$y'''=6$", "fisica", False),
        ("pinn", "forte: Euler + ímpar", "Euler + ímpar", "fisica", False),
    ]
    linhas = _linhas_estrategias("ex1", "rmse_plot", esp)
    grafico_horizontal("ex1_estrategias", linhas, ["teste", "dom"],
                       ["(a) Teste", "(b) Domínio [−6, 6]"], ["RMSE", "RMSE"],
                       figsize=(LARG_TOTAL, 4.7))


def ex1_arquitetura():
    """Largura, profundidade e ativação (média ± desvio em 3 sementes), pontos horizontais."""
    L = ler_csv("ex1", "resultados_arquiteturas.csv")
    por = {(r["configuracao"]): r for r in L}

    def v(cfg):
        r = por[cfg]
        return {"teste": (r["rmse_teste_media"], r["rmse_teste_desvio"]),
                "dom": (r["rmse_plot_media"], r["rmse_plot_desvio"])}
    cinza, azul = CORES["v1"], CORES["final"]
    # grupos (rótulo de cabeçalho via NOME_GRUPO), cada um com sua sequência natural
    NOME_GRUPO.update({"g_larg": "Largura (1 camada, SiLU)", "g_prof": "Profundidade (32, SiLU)",
                       "g_ativ": "Ativação (2 × 32)"})
    COR_GRUPO.update({"g_larg": TEXTO, "g_prof": TEXTO, "g_ativ": TEXTO})
    linhas = [
        dict(label="8 neurônios", grupo="g_larg", cor=azul, vals=v("[8]")),
        dict(label="32 neurônios", grupo="g_larg", cor=azul, vals=v("[32]")),
        dict(label="128 neurônios", grupo="g_larg", cor=azul, vals=v("[128]")),
        dict(label="1 camada", grupo="g_prof", cor=azul, vals=v("[32]")),
        dict(label="2 camadas (v1)", grupo="g_prof", cor=cinza, destaque=True, vals=v("[32, 32]")),
        dict(label="3 camadas", grupo="g_prof", cor=azul, vals=v("[32, 32, 32]")),
        dict(label="ReLU", grupo="g_ativ", cor=azul, vals=v("[32, 32] ReLU")),
        dict(label="Tanh", grupo="g_ativ", cor=azul, vals=v("[32, 32] Tanh")),
        dict(label="SiLU (v1)", grupo="g_ativ", cor=cinza, destaque=True, vals=v("[32, 32]")),
    ]
    grafico_horizontal("ex1_arquitetura", linhas, ["teste", "dom"],
                       ["(a) Teste", "(b) Domínio [−6, 6]"], ["RMSE", "RMSE"],
                       figsize=(LARG_TOTAL, 3.0), tipo="ponto", ordenar=False)


# =============================================================================
# EXERCÍCIO 2
# =============================================================================
def ex2_superficies():
    _fig_superficies("ex2", E2, E2.peaks, modelos_ex2())


def ex2_erro():
    _fig_erro("ex2", E2, E2.peaks, modelos_ex2())


def ex2_3d():
    _fig_3d("ex2", E2, E2.peaks, modelos_ex2(), n=45, passo=3)


def ex2_perda():
    _fig_perda("ex2", modelos_ex2(), "abaixo")


def ex2_estrategias():
    esp = [
        ("melhorias", "v1 (Tanh 32x2, Adam 5000 ep)", "v1 (Tanh 32×2)", "v1", False),
        ("melhorias", "lr cosseno", "lr cosseno", "generica", False),
        ("melhorias", "cosseno + L-BFGS", "cosseno + L-BFGS", "generica", False),
        ("melhorias", "cos+LBFGS + wd 1e-3", "+ weight decay 1e-3", "generica", False),
        ("melhorias", "ensemble 5 (cos+LBFGS)", "ensemble de 5", "generica", False),
        ("melhorias", "CV 5-fold (Tanh 16x2)", "CV 5-fold (16×2)", "generica", False),
        ("melhorias", "envelope gaussiano (Tanh)", "envelope gaussiano", "conhecimento", False),
        ("melhorias", "ativação gaussiana 32x2", "ativação gaussiana", "conhecimento", False),
        ("melhorias", "ensemble 5 ativação gaussiana (v2)", "gaussiana + ens. 5 (final)", "conhecimento", True),
        ("pinn", "fraca Tanh: y->0 longe (BC no anel 4,5-7)", "Tanh + decaimento", "fisica", False),
        ("pinn", "fraca Tanh: Laplaciano (suavidade)", "Tanh + Laplaciano", "fisica", False),
        ("pinn", "fraca Tanh: decaimento + Laplaciano", "Tanh + decaim. + Lapl.", "fisica", False),
        ("pinn", "fraca Gauss: y->0 longe (BC no anel 4,5-7)", "Gauss + decaimento", "fisica", False),
        ("pinn", "fraca Gauss: y~0 na borda do domínio", "Gauss + $y\\approx0$ na borda", "fisica", False),
        ("pinn", "fraca Gauss: Laplaciano (suavidade)", "Gauss + Laplaciano", "fisica", False),
        ("pinn", "fraca Gauss: |grad y|² (suavidade)", "Gauss + $|\\nabla y|^2$", "fisica", False),
        ("pinn", "fraca Gauss: decaimento + Laplaciano", "Gauss + decaim. + Lapl.", "fisica", False),
        ("pinn", "fraca Gauss: decaimento + ensemble 5", "Gauss + decaim. + ens. 5", "fisica", False),
    ]
    linhas = _linhas_estrategias("ex2", "rmse_malha", esp)
    grafico_horizontal("ex2_estrategias", linhas, ["teste", "dom"],
                       ["(a) Teste (10 pontos)", "(b) Malha densa"], ["RMSE", "RMSE"],
                       figsize=(LARG_TOTAL, 5.0))


# =============================================================================
# EXERCÍCIO 3
# =============================================================================
def ex3_superficies():
    _fig_superficies("ex3", E3, E3.rastrigin, modelos_ex3())


def ex3_erro():
    _fig_erro("ex3", E3, E3.rastrigin, modelos_ex3())


def ex3_3d():
    _fig_3d("ex3", E3, E3.rastrigin, modelos_ex3(), n=61, passo=6, view=(30, -58))


def ex3_perda():
    _fig_perda("ex3", modelos_ex3(), "abaixo")


def ex3_estrategias():
    esp = [
        ("melhorias", "v1 (Tanh 64x2, Adam 5000 ep)", "v1 (Tanh 64×2)", "v1", False),
        ("melhorias", "lr cosseno", "lr cosseno", "generica", False),
        ("melhorias", "cosseno + L-BFGS", "cosseno + L-BFGS", "generica", False),
        ("melhorias", "cos+LBFGS + wd 1e-2", "+ weight decay 1e-2", "generica", False),
        ("melhorias", "ensemble 5 (cos+LBFGS)", "ensemble de 5", "generica", False),
        ("melhorias", "CV 5-fold (largura/wd) + ens. 5", "CV 5-fold + ens. 5", "generica", False),
        ("melhorias", "híbrido: parábola + rede", "parábola + rede", "conhecimento", False),
        ("melhorias", "features x, sin/cos(pi x) (sem parábola)", "features sen/cos (sem parábola)", "conhecimento", False),
        ("melhorias", "parábola + Fourier, w por CV (1pi)", "parábola + Fourier (ω por CV)", "conhecimento", False),
        ("melhorias", "parábola + Fourier, w por CV + ens. 5 (v2)", "parábola + Fourier + ens. 5 (final)", "conhecimento", True),
        ("pinn", "fraca: separabilidade ∂²y/∂x1∂x2 = 0", "separabilidade (branda)", "fisica", False),
        ("pinn", "fraca: paridade+troca brandas", "paridade + troca (branda)", "fisica", False),
        ("pinn", "fraca: separabilidade + paridade/troca", "separ. + par./troca (branda)", "fisica", False),
        ("pinn", "dura: aditiva f(x1)+f(x2) (arquitetura)", "aditiva $f(x_1)+f(x_2)$", "fisica", False),
        ("pinn", "dura: aditiva com f par", "aditiva com $f$ par", "fisica", False),
        ("pinn", "dura: par + troca x1<->x2 (arquitetura)", "par + troca (dura)", "fisica", False),
        ("pinn", "forte: EDP Δy + π²y = 4 + π²|x|²", "EDP de Helmholtz", "fisica", False),
        ("pinn", "forte: EDP + par/troca duras", "EDP + par/troca (dura)", "fisica", False),
    ]
    linhas = _linhas_estrategias("ex3", "rmse_malha", esp)
    refs = {1: [(15.2, "constante 15,2"), (10.05, "parábola 10,05")]}
    grafico_horizontal("ex3_estrategias", linhas, ["teste", "dom"],
                       ["(a) Teste (20 pontos)", "(b) Malha densa"], ["RMSE", "RMSE"],
                       figsize=(LARG_TOTAL, 5.0), refs=refs)


def ex3_corte():
    """Corte y(x1, x2=0): verdadeira vs v1 vs final."""
    d = modelos_ex3()
    x = np.linspace(-5, 5, 801)
    P = np.column_stack([x, np.zeros_like(x)])
    yv = E3.rastrigin(P)
    y1 = d["v1"].predict(P).ravel()
    yf = d["final"].predict(P).ravel()
    fig, ax = plt.subplots(figsize=(LARG_TOTAL, 2.6))
    ax.plot(x, yv, color=CORES["verdadeira"], lw=1.2, ls=(0, (5, 2)), zorder=3)
    ax.plot(x, y1, color=CORES["v1"], lw=1.8, zorder=3)
    ax.plot(x, yf, color=CORES["final"], lw=1.6, zorder=4)
    ax.set_xlim(-5, 5)
    ax.set_xlabel("$x_1$  (com $x_2=0$)")
    ax.set_ylabel("$y$")
    ymin, ymax = min(yv.min(), y1.min(), yf.min()), max(yv.max(), y1.max(), yf.max())
    ax.set_ylim(ymin - 4, ymax + 14)
    # rótulos diretos, posicionados em regiões livres no alto do gráfico
    ax.annotate("verdadeira", xy=(-3.0, E3.rastrigin(np.array([[-3.0, 0.0]]))[0]),
                xytext=(-4.1, ymax + 8), fontsize=8, color=PRETO, ha="center",
                arrowprops=dict(arrowstyle="-", color=PRETO, lw=0.7))
    ax.annotate("final (coincide)", xy=(-1.0, float(d["final"].predict(np.array([[-1.0, 0.0]])).ravel()[0])),
                xytext=(-1.4, ymax + 8), fontsize=8, color=CORES["final"], ha="center",
                arrowprops=dict(arrowstyle="-", color=CORES["final"], lw=0.8))
    ia = int(np.argmin(np.abs(x - 2.2)))
    ax.annotate("v1", xy=(x[ia], y1[ia]), xytext=(1.8, ymax + 8), fontsize=8,
                color="#7d7b75", fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="-", color=CORES["v1"], lw=0.8))
    virgula(ax)
    salvar(fig, "ex3_corte")


# =============================================================================
# Heatmaps de arquitetura (Ex. 2 e 3) e nº de pontos
# =============================================================================
def _fig_arquitetura(ex, ref=None):
    """Três heatmaps (um por ativação): largura x profundidade, RMSE na malha; colorbar comum."""
    G = [r for r in ler_csv(ex, "resultados_arquiteturas.csv") if r["grupo"] == "grade"]
    acts = ["ReLU", "Tanh", "SiLU"]
    larg = sorted({int(r["largura"]) for r in G})
    prof = sorted({int(r["profundidade"]) for r in G})
    M = {a: np.array([[next(r["rmse_malha"] for r in G if r["ativacao"] == a and int(r["largura"]) == w
                            and int(r["profundidade"]) == p) for w in larg] for p in prof]) for a in acts}
    vmin = min(m.min() for m in M.values())
    vmax = max(m.max() for m in M.values())
    fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.35), sharey=True)
    for ax, a, t in zip(axs, acts, ["(a) ReLU", "(b) Tanh", "(c) SiLU"]):
        im = ax.imshow(M[a], cmap=cmap_erro, vmin=vmin, vmax=vmax, aspect="equal")
        ax.set_xticks(range(len(larg)), [str(w) for w in larg])
        ax.set_yticks(range(len(prof)), [str(p) for p in prof])
        ax.grid(False)
        painel(ax, t)
        ax.set_xlabel("largura")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        for i in range(len(prof)):
            for j in range(len(larg)):
                val = M[a][i, j]
                cl = "white" if (val - vmin) / (vmax - vmin) > 0.55 else TEXTO
                ax.text(j, i, fmt(val, 1), ha="center", va="center", fontsize=8, color=cl)
        i, j = np.unravel_index(np.argmin(M[a]), M[a].shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=CORES["final"], lw=1.8))
    axs[0].set_ylabel("profundidade\n(camadas ocultas)")
    cb = fig.colorbar(im, ax=axs, shrink=0.85, aspect=20, pad=0.02)
    cb.set_label("RMSE na malha")
    cb.ax.tick_params(labelsize=8)
    if ref:
        cb.ax.axhline(ref[0], color=CORES["final"], lw=1.2)
        cb.ax.text(-0.15, ref[0], ref[1], transform=cb.ax.get_yaxis_transform(), ha="right",
                   va="center", fontsize=8, color=CORES["final"])
    salvar(fig, f"{ex}_arquitetura")


def ex2_arquitetura():
    _fig_arquitetura("ex2")


def ex3_arquitetura():
    _fig_arquitetura("ex3", ref=None)


def _fig_npontos(ex, rot_curva, ref_cte=None, final=None):
    """RMSE na malha vs nº de pontos (log-log), grupo extra_npontos do CSV de arquiteturas."""
    G = [r for r in ler_csv(ex, "resultados_arquiteturas.csv") if r["grupo"] == "extra_npontos"]
    n = np.array([r["n_treino"] for r in G])
    e = np.array([r["rmse_malha"] for r in G])
    fig, ax = plt.subplots(figsize=(LARG_MEIA + 0.4, 2.6))
    ax.loglog(n, e, "-o", color=CORES["v1"], lw=1.8, ms=5.5, zorder=4)
    ax.loglog(n[0], e[0], "o", mfc="none", mec=TEXTO, mew=1.2, ms=10, zorder=5)
    for ni, ei in zip(n, e):
        ax.annotate(fmt(ei, 2 if ei >= 1 else (2 if ei >= 0.1 else 3)), (ni, ei),
                    textcoords="offset points", xytext=(5, 5), fontsize=8, color=TEXTO)
    ax.set_xlabel("pontos de treino $N$")
    ax.set_ylabel("RMSE na malha")
    ax.set_xticks(n, [str(int(v)) for v in n])
    ax.minorticks_off()
    ax.annotate("enunciado", (n[0], e[0]), textcoords="offset points", xytext=(-8, -24),
                fontsize=8, color=TEXTO, ha="left")
    ax.text(n[2] * 0.85, e[2] * 0.42, rot_curva, ha="right", va="top", fontsize=8,
            color="#7d7b75", fontweight="bold")
    xlo, xhi = n.min() * 0.8, n.max() * 1.5
    ax.set_xlim(xlo, xhi)
    if ref_cte:
        ax.axhline(ref_cte[0], color=TEXTO2, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.text(xhi / 1.05, ref_cte[0] * 0.9, ref_cte[1], ha="right", va="top", fontsize=8,
                color=TEXTO2)
    if final:
        ax.axhline(final[0], color=CORES["final"], lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.text(xhi / 1.05, final[0] * 1.08, final[1], ha="right", va="bottom", fontsize=8,
                color=CORES["final"])
    ymin = min(e.min(), final[0] if final else e.min())
    ymax = max(e.max(), ref_cte[0] if ref_cte else e.max())
    ax.set_ylim(ymin * 0.55, ymax * 2.2)
    salvar(fig, f"{ex}_npontos")


def ex2_npontos():
    v2 = next(r for r in ler_csv("ex2", "resultados_melhorias.csv") if r["estrategia"].endswith("(v2)"))
    _fig_npontos("ex2", "v1 (Tanh 32×2)", final=(v2["rmse_malha_media"], f"final (N = 20): {fmt(v2['rmse_malha_media'], 2)}"))


def ex3_npontos():
    v2 = next(r for r in ler_csv("ex3", "resultados_melhorias.csv") if r["estrategia"].endswith("(v2)"))
    _fig_npontos("ex3", "v1 (Tanh 128×3)", ref_cte=(15.2, "chute constante 15,2"),
                 final=(v2["rmse_malha_media"], f"final (N = 30): {fmt(v2['rmse_malha_media'], 2)}"))


# =============================================================================
# Execução
# =============================================================================
FIGURAS = [ex1_ajuste, ex1_perda, ex1_estrategias, ex1_arquitetura,
           ex2_superficies, ex2_erro, ex2_3d, ex2_perda, ex2_npontos, ex2_estrategias, ex2_arquitetura,
           ex3_superficies, ex3_erro, ex3_3d, ex3_perda, ex3_npontos, ex3_estrategias, ex3_arquitetura,
           ex3_corte]

if __name__ == "__main__":
    pedidas = set(sys.argv[1:])
    t0 = time.time()
    for f in FIGURAS:
        if pedidas and f.__name__ not in pedidas:
            continue
        t = time.time()
        f()
        print(f"{f.__name__:20s} ok  ({time.time() - t:5.1f} s)", flush=True)
    print(f"total {time.time() - t0:.0f} s")
