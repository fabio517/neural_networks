"""
ex2_peaks.py -- Exercício 2: rede feed-forward para a função "peaks" (MATLAB).

Objetivo
    Aproximar y(x1,x2) = 3(1-x1)^2 exp(-x1^2-(x2+1)^2)
                         - 10(x1/5 - x1^3 - x2^5) exp(-x1^2-x2^2)
                         - (1/3) exp(-(x1+1)^2 - x2^2)
    com uma rede feed-forward treinada com poucos pontos.

Dados
    Treino: 20 pontos uniformes aleatórios em [-3,3]^2.  Teste: 10 pontos (mesma
    distribuição).  Semente fixa (SEMENTE_DADOS / SEMENTE_REDE).

VERSÃO 2 (modelo final): ensemble de 5 redes 2 -> 32 -> 32 -> 1 com ativação gaussiana
    exp(-x^2) (usa o conhecimento de que peaks é soma de gaussianas; ainda é um MLP
    feed-forward), cada uma com Adam (lr 3e-3, cosseno, 3000 ép.) + L-BFGS (300 it.),
    weight decay 1e-4.  O painel extra "desvio do ensemble" mostra a incerteza.
    Comparação com a v1 e outras estratégias: python ex2_arquiteturas.py melhorias.

Arquitetura v1 (ver ex2_arquiteturas.py para o estudo que a justifica)
    2 -> 32 -> 32 -> 1, ativação Tanh, Adam lr=3e-3, 5000 épocas, weight_decay 1e-4.

Como rodar
    python ex2_peaks.py        # gera figs/ex2_superficies.png, ex2_superficie_3d.png, ex2_perda.png

Observação: além das métricas em treino/teste (poucos pontos), calculamos o RMSE
numa malha densa 100x100 do domínio, que é a medida real de generalização.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(QUI))
from comum import ANN, ANNv2, Ensemble, Gauss, set_seed, count_parameters, rmse, r2  # noqa: E402
import torch
torch.set_num_threads(1)

LIM = 3.0
SEMENTE_DADOS = 42
SEMENTE_REDE = 0
FIGS = os.path.join(QUI, "figs")


def peaks(x):
    """Função 'peaks'. x tem forma (N,2); devolve (N,)."""
    x1, x2 = x[:, 0], x[:, 1]
    return (3 * (1 - x1) ** 2 * np.exp(-x1 ** 2 - (x2 + 1) ** 2)
            - 10 * (x1 / 5 - x1 ** 3 - x2 ** 5) * np.exp(-x1 ** 2 - x2 ** 2)
            - (1 / 3) * np.exp(-(x1 + 1) ** 2 - x2 ** 2))


def gerar_dados(n_treino=20, n_teste=10, seed=SEMENTE_DADOS):
    """Pontos uniformes aleatórios em [-3,3]^2 para treino e teste."""
    rng = np.random.default_rng(seed)
    xtr = rng.uniform(-LIM, LIM, (n_treino, 2))
    xte = rng.uniform(-LIM, LIM, (n_teste, 2))
    return xtr, peaks(xtr), xte, peaks(xte)


def malha(n=100):
    """Malha densa n x n do domínio: devolve X1, X2 (n,n) e pontos (n*n,2)."""
    g = np.linspace(-LIM, LIM, n)
    X1, X2 = np.meshgrid(g, g)
    return X1, X2, np.column_stack([X1.ravel(), X2.ravel()])


def treinar(xtr, ytr, xte, yte, hidden=(32, 32), act=nn.Tanh, epochs=5000,
            lr=3e-3, wd=1e-4, seed=SEMENTE_REDE, verbose=False):
    """Treina uma ANN e devolve o modelo."""
    set_seed(seed)
    m = ANN(2, list(hidden), 1, activation=act, epochs=epochs, lr=lr, weight_decay=wd)
    m.fit(xtr, ytr, xte, yte, verbose=verbose)
    return m


def treinar_ensemble(xtr, ytr, xte, yte, n=5, act=Gauss, hidden=(32, 32), epochs=3000,
                     lr=3e-3, wd=1e-4, lbfgs=300, seed0=0):
    """v2: ensemble de n redes (Adam cosseno + L-BFGS). Devolve (Ensemble, lista de membros)."""
    membros = []
    for k in range(n):
        set_seed(seed0 + k)
        m = ANNv2(2, list(hidden), 1, act, epochs=epochs, lr=lr, weight_decay=wd,
                  sched="cos", lbfgs_iters=lbfgs)
        m.fit(xtr, ytr, xte, yte)
        membros.append(m)
    return Ensemble(membros), membros


def metricas(m, xtr, ytr, xte, yte):
    """RMSE treino, teste e na malha densa (e R2 na malha)."""
    X1, X2, P = malha(100)
    yv = peaks(P)
    pv = m.predict(P).ravel()
    return dict(params=count_parameters(m.modelos[0] if isinstance(m, Ensemble) else m),
                rmse_treino=rmse(ytr, m.predict(xtr)), rmse_teste=rmse(yte, m.predict(xte)),
                rmse_malha=rmse(yv, pv), r2_malha=r2(yv, pv))


def painel_contorno(ax, Z, X1, X2, vmin, vmax, titulo, cmap="viridis"):
    """Contorno preenchido padronizado; devolve o objeto para colorbar."""
    cs = ax.contourf(X1, X2, Z, levels=np.linspace(vmin, vmax, 25), cmap=cmap, extend="both")
    ax.set_title(titulo, fontsize=10)
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$")
    ax.set_aspect("equal")
    return cs


def figura_superficies(m, xtr, xte, caminho):
    ens = isinstance(m, Ensemble)
    """3 painéis: função verdadeira + pontos, rede, erro absoluto."""
    X1, X2, P = malha(100)
    Z = peaks(P).reshape(X1.shape)
    Zp = m.predict(P).reshape(X1.shape)
    vmin, vmax = Z.min(), Z.max()
    fig, ax = plt.subplots(1, 4 if ens else 3, figsize=(21 if ens else 16, 4.8),
                           constrained_layout=True)
    cs = painel_contorno(ax[0], Z, X1, X2, vmin, vmax, "Função verdadeira (peaks)")
    ax[0].scatter(*xtr.T, c="k", marker="o", s=30, label="treino (20)")
    ax[0].scatter(*xte.T, c="w", edgecolors="k", marker="s", s=35, label="teste (10)")
    ax[0].legend(loc="upper right", fontsize=8)
    painel_contorno(ax[1], Zp, X1, X2, vmin, vmax,
                    "Saída da rede (média do ensemble)" if ens else "Saída da rede")
    ax[1].scatter(*xtr.T, c="k", s=15)
    fig.colorbar(cs, ax=ax[:2], shrink=0.85, label="y")
    erro = np.abs(Z - Zp)
    ce = ax[2].contourf(X1, X2, erro, levels=25, cmap="magma")
    ax[2].scatter(*xtr.T, c="w", edgecolors="k", s=20)
    ax[2].set_title(f"Erro absoluto (máx. {erro.max():.2f})", fontsize=10)
    ax[2].set_xlabel("$x_1$"); ax[2].set_ylabel("$x_2$"); ax[2].set_aspect("equal")
    fig.colorbar(ce, ax=ax[2], shrink=0.85, label="|erro|")
    if ens:
        _, sd = m.predict_std(P)
        cd = ax[3].contourf(X1, X2, sd.reshape(X1.shape), levels=25, cmap="cividis")
        ax[3].scatter(*xtr.T, c="w", edgecolors="k", s=20)
        ax[3].set_title(f"Desvio entre as {len(m.modelos)} redes (incerteza)", fontsize=10)
        ax[3].set_xlabel("$x_1$"); ax[3].set_ylabel("$x_2$"); ax[3].set_aspect("equal")
        fig.colorbar(cd, ax=ax[3], shrink=0.85, label="desvio")
    fig.savefig(caminho, dpi=200); plt.close(fig)


def figura_3d(m, xtr, xte, caminho):
    """3D: verdadeira translúcida, prevista e pontos de treino/teste."""
    X1, X2, P = malha(60)
    Z = peaks(P).reshape(X1.shape)
    Zp = m.predict(P).reshape(X1.shape)
    fig = plt.figure(figsize=(10, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X1, X2, Z, cmap="viridis", alpha=0.35, linewidth=0)
    ax.plot_surface(X1, X2, Zp, color="tab:orange", alpha=0.6, linewidth=0)
    ax.scatter(*xtr.T, peaks(xtr), c="k", s=40, depthshade=False, label="treino")
    ax.scatter(*xte.T, peaks(xte), c="r", marker="^", s=40, depthshade=False, label="teste")
    ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_zlabel("y")
    ax.set_title("Peaks: verdadeira (colorida, translúcida) vs. rede (laranja)")
    ax.view_init(elev=28, azim=-60)
    ax.legend(loc="upper left")
    fig.savefig(caminho, dpi=200, bbox_inches="tight"); plt.close(fig)


def figura_perda(m, caminho):
    """Perda (MSE normalizado) de treino e teste vs. épocas."""
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.semilogy(m.loss_history, label="treino")
    ax.semilogy(m.test_loss_history, label="teste")
    ax.set_xlabel("Época"); ax.set_ylabel("MSE (escala normalizada)")
    ax.set_title("Evolução da perda"); ax.grid(alpha=0.3); ax.legend()
    fig.savefig(caminho, dpi=200); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGS, exist_ok=True)
    xtr, ytr, xte, yte = gerar_dados()
    m, membros = treinar_ensemble(xtr, ytr, xte, yte)
    r = metricas(m, xtr, ytr, xte, yte)
    print("RMSE malha por membro:", [round(metricas(k, xtr, ytr, xte, yte)["rmse_malha"], 3)
                                     for k in membros])
    print({k: round(v, 4) for k, v in r.items()})
    figura_superficies(m, xtr, xte, os.path.join(FIGS, "ex2_superficies.png"))
    figura_3d(m, xtr, xte, os.path.join(FIGS, "ex2_superficie_3d.png"))
    figura_perda(membros[0], os.path.join(FIGS, "ex2_perda.png"))
