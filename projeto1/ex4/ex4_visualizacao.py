"""
ex4_visualizacao.py -- Exercício 4 (parte a): visualização dos dados de densidade do CO2
==========================================================================================

Objetivo
--------
Antes de modelar, OLHAR para os dados rho(T, P) do CO2 na vizinhança do ponto
crítico (Tc = 304.13 K, Pc = 7.3773 MPa):
  * superfície 3D rho(T, P);
  * mapa de contorno em (T, P) com o ponto crítico e a linha de saturação
    (pressão de vapor pela equação auxiliar de Wagner de Span & Wagner, 1996);
  * cortes rho(T) a P fixo e rho(P) a T fixo, mostrando o salto
    líquido/vapor ao cruzar a linha de saturação e a variação contínua
    (mas muito íngreme) na região supercrítica;
  * os mesmos dados no sistema de coordenadas (R, Theta) centrado no ponto
    crítico, para verificar a ideia da "escada em caracol" (helicoide).

Ideia das coordenadas (R, Theta)
--------------------------------
Adimensionaliza-se  t = (T - Tc)/dT  e  p = (P - Pc)/dP  (dT = 15 K e dP = 0.5 MPa,
metade das faixas dos dados) e usa-se  R = sqrt(t^2 + p^2),  Theta = atan2(p, t).
Ao dar uma volta em torno do ponto crítico, a densidade varia continuamente
pela região supercrítica (do vapor ao líquido) e só salta ao cruzar a linha de
saturação. Medindo o ângulo A PARTIR da linha de saturação,
    Theta' = (Theta - Theta_s(R)) mod 2*pi ,
onde Theta_s(R) é o ângulo em que o círculo de raio R corta a curva de saturação,
o salto fica exatamente na fronteira Theta' = 0 / 2*pi do domínio e rho(R, Theta')
é contínua no interior: rho cresce do vapor saturado (Theta'=0+) ao líquido
saturado (Theta'=2*pi-).

Este arquivo também define (e exporta) as funções usadas por ex4_rede_R_theta.py:
carregar_dados, psat_wagner, coordenadas_R_theta, separar_treino_teste.

Como rodar
----------
    cd projeto1/ex4
    python ex4_visualizacao.py          # ~10 s; figuras em ex4/figs/
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

# ----------------------------------------------------------------- constantes
AQUI = os.path.dirname(os.path.abspath(__file__))
ARQ_DADOS = os.path.join(AQUI, "..", "dados", "CO2_properties_dataset.csv")
FIGS = os.path.join(AQUI, "figs")

TC = 304.1282          # K      temperatura crítica do CO2 (Span & Wagner 1996)
PC = 7.3773e6          # Pa     pressão crítica
RHOC = 467.6           # kg/m3  densidade crítica
DT = 15.0              # K      escala de temperatura (metade da faixa 288-318 K)
DP = 0.5e6             # Pa     escala de pressão (metade da faixa 7-8 MPa)
SEMENTE = 0            # semente da separação treino/teste
N_TESTE = 100


# --------------------------------------------------------------- dados
def carregar_dados():
    """Lê o CSV e devolve T [K], P [Pa], rho [kg/m3] (arrays 1D, 400 pontos)."""
    df = pd.read_csv(ARQ_DADOS)
    df = df[df["Status"] == "Valid"]
    return (df["Temperature [K]"].to_numpy(), df["Pressure [Pa]"].to_numpy(),
            df["Density [kg/m^3]"].to_numpy())


def separar_treino_teste(n, n_teste=N_TESTE, semente=SEMENTE):
    """Índices aleatórios (semente fixa) de treino e de teste."""
    rng = np.random.default_rng(semente)
    perm = rng.permutation(n)
    return np.sort(perm[n_teste:]), np.sort(perm[:n_teste])


# ------------------------------------------------- linha de saturação (Wagner)
def psat_wagner(T):
    """
    Pressão de vapor do CO2 [Pa] pela equação auxiliar de Span & Wagner (1996):
        ln(Ps/Pc) = (Tc/T) * sum_i a_i * tau^{t_i},   tau = 1 - T/Tc  (T <= Tc).
    """
    T = np.asarray(T, dtype=float)
    tau = np.clip(1.0 - T / TC, 0.0, None)
    soma = (-7.0602087 * tau + 1.9391218 * tau ** 1.5
            - 1.6463597 * tau ** 2 - 3.2995634 * tau ** 4)
    return PC * np.exp(TC / T * soma)


def fase(T, P):
    """Rótulo de fase: 0 = vapor (P<Psat), 1 = líquido (P>Psat), 2 = supercrítico (T>=Tc)."""
    T, P = np.asarray(T), np.asarray(P)
    f = np.where(P > psat_wagner(T), 1, 0)
    return np.where(T >= TC, 2, f)


# --------------------------------------------------- coordenadas (R, Theta)
def adimensionalizar(T, P):
    """t = (T - Tc)/dT ,  p = (P - Pc)/dP."""
    return (np.asarray(T) - TC) / DT, (np.asarray(P) - PC) / DP


# Tabela da curva de saturação em (R, Theta): para cada R, o ângulo Theta_s(R)
# em que o círculo de raio R corta a curva. A curva é monótona em R, então
# basta tabelar R(T) e Theta(T) para T de 220 K até Tc e interpolar.
_T_SAT = np.linspace(216.6, TC, 4000)
_t_s, _p_s = adimensionalizar(_T_SAT, psat_wagner(_T_SAT))
_R_SAT = np.hypot(_t_s, _p_s)[::-1]                       # crescente
_TH_SAT = np.unwrap(np.arctan2(_p_s, _t_s))[::-1]
_TH_SAT[0] = _TH_SAT[1]                                    # R=0: usa tangente


def theta_saturacao(R):
    """Ângulo Theta_s(R) (rad) da linha de saturação no raio R."""
    return np.interp(R, _R_SAT, _TH_SAT)


def coordenadas_R_theta(T, P):
    """
    Devolve (R, Theta, Theta') com Theta' = (Theta - Theta_s(R)) mod 2*pi em [0, 2*pi).
    Theta' = 0+ : lado do vapor saturado;  Theta' -> 2*pi- : lado do líquido saturado.
    """
    t, p = adimensionalizar(T, P)
    R = np.hypot(t, p)
    th = np.arctan2(p, t)
    thl = np.mod(th - theta_saturacao(R), 2 * np.pi)
    return R, th, thl


def T_P_de_R_theta(R, thl):
    """Transformação inversa (R, Theta') -> (T, P)."""
    th = thl + theta_saturacao(R)
    return TC + DT * R * np.cos(th), PC + DP * R * np.sin(th)


# ------------------------------------------------------------------ figuras
def salvar(fig, nome):
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, nome), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  figura:", nome)


def malha(T, P, rho):
    """Reorganiza os 400 pontos na malha regular 20x20 (linhas = P, colunas = T)."""
    Tu, Pu = np.unique(T), np.unique(P)
    Z = np.full((len(Pu), len(Tu)), np.nan)
    Z[np.searchsorted(Pu, P), np.searchsorted(Tu, T)] = rho
    return Tu, Pu, Z


def fig_superficie_3d(T, P, rho):
    Tu, Pu, Z = malha(T, P, rho)
    TT, PP = np.meshgrid(Tu, Pu / 1e6)
    fig = plt.figure(figsize=(12, 5))
    for k, (elev, azim) in enumerate([(25, -135), (20, -60)]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        ax.plot_surface(TT, PP, Z, cmap="viridis", edgecolor="k", lw=0.2, alpha=0.9)
        # linha de saturação no "chão" e ponto crítico
        Ts = np.linspace(Tu.min(), TC, 200)
        Ps = psat_wagner(Ts) / 1e6
        ok = Ps >= Pu.min() / 1e6
        ax.plot(Ts[ok], Ps[ok], np.full(ok.sum(), 150), "r-", lw=2, label="linha de saturação")
        ax.scatter([TC], [PC / 1e6], [RHOC], c="r", s=50, depthshade=False,
                   label="ponto crítico")
        ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]"); ax.set_zlabel(r"$\rho$ [kg/m$^3$]")
        ax.view_init(elev, azim)
        if k == 0:
            ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(r"CO$_2$: densidade $\rho(T,P)$ perto do ponto crítico (400 pontos, malha 20$\times$20)")
    salvar(fig, "ex4_dados_superficie3d.png")


def fig_contorno(T, P, rho, itr, ite):
    Tu, Pu, Z = malha(T, P, rho)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2))
    ax = axs[0]
    cf = ax.contourf(Tu, Pu / 1e6, Z, levels=30, cmap="viridis")
    ax.contour(Tu, Pu / 1e6, Z, levels=[RHOC], colors="w", linewidths=1, linestyles="--")
    fig.colorbar(cf, ax=ax, label=r"$\rho$ [kg/m$^3$]")
    Ts = np.linspace(295, TC, 200)
    ax.plot(Ts, psat_wagner(Ts) / 1e6, "r-", lw=2.5, label="linha de saturação (Wagner)")
    ax.plot(TC, PC / 1e6, "r*", ms=16, mec="k", label="ponto crítico")
    ax.axvline(TC, color="0.8", lw=0.8, ls=":"); ax.axhline(PC / 1e6, color="0.8", lw=0.8, ls=":")
    ax.text(292, 7.75, "LÍQUIDO", color="w", fontsize=12, weight="bold")
    ax.text(308, 7.08, "VAPOR / GÁS", color="w", fontsize=12, weight="bold")
    ax.text(306.5, 7.85, "SUPERCRÍTICO", color="w", fontsize=11, weight="bold")
    ax.set_xlim(Tu.min(), Tu.max()); ax.set_ylim(Pu.min() / 1e6, Pu.max() / 1e6)
    ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]")
    ax.set_title(r"Contorno de $\rho$ (tracejado branco: $\rho=\rho_c$)")
    ax.legend(loc="lower left", fontsize=8)

    # painel 2: pontos amostrados (treino/teste) e classificação de fase
    ax = axs[1]
    f = fase(T, P)
    cores = np.array(["tab:orange", "tab:blue", "tab:green"])
    ax.scatter(T[itr], P[itr] / 1e6, c=cores[f[itr]], s=28, marker="o", label="treino (300)")
    ax.scatter(T[ite], P[ite] / 1e6, c=cores[f[ite]], s=60, marker="x", lw=2, label="teste (100)")
    ax.plot(Ts, psat_wagner(Ts) / 1e6, "r-", lw=2)
    ax.plot(TC, PC / 1e6, "r*", ms=16, mec="k")
    for c, lab in zip(cores, ["vapor", "líquido", "supercrítico (T>Tc)"]):
        ax.scatter([], [], c=c, s=30, label=lab)
    ax.set_xlim(Tu.min() - 0.5, Tu.max() + 0.5); ax.set_ylim(6.95, 8.05)
    ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]")
    ax.set_title("Amostragem: treino/teste (semente 0) e fase pela eq. de Wagner")
    ax.legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.95)
    salvar(fig, "ex4_dados_contorno_TP.png")


def fig_cortes(T, P, rho):
    Tu, Pu, Z = malha(T, P, rho)
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axs[0]
    idx = [0, 4, 7, 9, 12, 19]
    cores = cm.plasma(np.linspace(0, 0.9, len(idx)))
    for c, j in zip(cores, idx):
        ax.plot(Tu, Z[j], "o-", color=c, ms=4, label=f"P = {Pu[j]/1e6:.3f} MPa")
        if Pu[j] < PC:   # temperatura de saturação para esta pressão
            Ts = np.linspace(280, TC, 5000)
            ax.axvline(Ts[np.argmin(abs(psat_wagner(Ts) - Pu[j]))], color=c, ls=":", lw=1)
    ax.axvline(TC, color="k", ls="--", lw=1, label="Tc")
    ax.axhline(RHOC, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax.set_title(r"Cortes $\rho(T)$ a P fixo  (pontilhado: $T_{sat}(P)$)")
    ax.legend(fontsize=8)

    ax = axs[1]
    idx = [8, 9, 10, 11, 12, 14, 19]
    cores = cm.viridis(np.linspace(0, 0.9, len(idx)))
    for c, i in zip(cores, idx):
        ax.plot(Pu / 1e6, Z[:, i], "o-", color=c, ms=4, label=f"T = {Tu[i]:.2f} K")
        if Tu[i] < TC:
            ax.axvline(psat_wagner(Tu[i]) / 1e6, color=c, ls=":", lw=1)
    ax.axvline(PC / 1e6, color="k", ls="--", lw=1, label="Pc")
    ax.axhline(RHOC, color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("P [MPa]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax.set_title(r"Cortes $\rho(P)$ a T fixo  (pontilhado: $P_{sat}(T)$)")
    ax.legend(fontsize=8, ncol=2)
    fig.suptitle("Salto vapor→líquido ao cruzar a saturação (T<Tc); acima de Tc a variação é "
                 "contínua mas muito íngreme (linha de Widom)", fontsize=10)
    salvar(fig, "ex4_dados_cortes.png")


def fig_R_theta(T, P, rho):
    t, p = adimensionalizar(T, P)
    R, th, thl = coordenadas_R_theta(T, P)
    fig = plt.figure(figsize=(16, 5))

    # (a) plano adimensional com círculos R=cte, a linha de saturação (corte) e Theta'
    ax = fig.add_subplot(1, 3, 1)
    sc = ax.scatter(t, p, c=rho, cmap="viridis", s=22)
    for r in [0.25, 0.5, 0.75, 1.0, 1.25]:
        a = np.linspace(0, 2 * np.pi, 300)
        ax.plot(r * np.cos(a), r * np.sin(a), color="0.6", lw=0.6)
    Ts = np.linspace(285, TC, 300)
    ts, ps = adimensionalizar(Ts, psat_wagner(Ts))
    ax.plot(ts, ps, "r-", lw=2.5, label=r"saturação = corte ($\Theta'=0\,|\,2\pi$)")
    ax.plot(0, 0, "r*", ms=14, mec="k")
    ax.annotate("", xy=(0.55, 0.45), xytext=(0.3, -0.62),
                arrowprops=dict(arrowstyle="->", color="k", connectionstyle="arc3,rad=0.5"))
    ax.text(0.62, -0.25, r"$\Theta'$ cresce", fontsize=9)
    ax.set_aspect("equal"); ax.set_xlim(-1.15, 1.15); ax.set_ylim(-0.85, 1.35)
    ax.set_xlabel(r"$t=(T-T_c)/15\,$K"); ax.set_ylabel(r"$p=(P-P_c)/0.5\,$MPa")
    ax.set_title("Plano adimensional (cor = ρ)")
    ax.legend(fontsize=8, loc="upper left")
    fig.colorbar(sc, ax=ax, shrink=0.8, label=r"$\rho$")

    # (b) rho vs Theta' colorido por R
    ax = fig.add_subplot(1, 3, 2)
    sc = ax.scatter(np.degrees(thl), rho, c=R, cmap="turbo", s=16)
    ax.axhline(RHOC, color="k", ls="--", lw=0.8)
    ax.set_xlim(0, 360); ax.set_xticks(np.arange(0, 361, 60))
    ax.set_xlabel(r"$\Theta'$ [graus] (medido a partir da linha de saturação)")
    ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax.set_title(r"Vapor ($\Theta'$=0) → supercrítico → líquido ($\Theta'$=360°)")
    fig.colorbar(sc, ax=ax, label="R")

    # (c) "escada em caracol": rho em 3D sobre o plano (t,p), pontos ligados por R ~ cte
    ax = fig.add_subplot(1, 3, 3, projection="3d")
    ax.scatter(t, p, rho, c=thl, cmap="hsv", s=10, depthshade=False)
    for r0 in [0.3, 0.6, 0.9]:
        a = np.linspace(0, 2 * np.pi - 1e-3, 400)
        Ti, Pi = T_P_de_R_theta(np.full_like(a, r0), a)
        ti, pi_ = adimensionalizar(Ti, Pi)
        # densidade interpolada pelo vizinho mais próximo (só para guiar o olho)
        d = (t[None] - ti[:, None]) ** 2 + (p[None] - pi_[:, None]) ** 2
        k = np.argmin(d, axis=1)
        ok = d[np.arange(len(a)), k] < 0.01
        ax.plot(ti[ok], pi_[ok], rho[k][ok], "k-", lw=1.2)
    ok = ps >= -0.76                              # só o trecho dentro do domínio dos dados
    ax.plot(ts[ok], ps[ok], np.full(ok.sum(), 150), "r-", lw=2)
    ax.set_xlabel("t"); ax.set_ylabel("p"); ax.set_zlabel(r"$\rho$")
    ax.view_init(28, -120)
    ax.set_title(r"Pontos coloridos por $\Theta'$; linhas: voltas a R=cte" "\n" "(sobem como hélice e descem no corte)",
                 fontsize=9)
    salvar(fig, "ex4_dados_R_theta.png")

    # Figura polar: rho em coordenadas (Theta, R)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.4), subplot_kw=dict(projection="polar"))
    ax = axs[0]
    sc = ax.scatter(th, R, c=rho, cmap="viridis", s=25)
    rr = np.linspace(0, 1.3, 100)
    ax.plot(theta_saturacao(rr), rr, "r-", lw=2, label="saturação")
    ax.set_rticks([0.5, 1.0, 1.5]); ax.set_rlabel_position(160)
    ax.set_title(r"$\rho$ em coordenadas polares ($\Theta$, R)", pad=15)
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(-0.1, -0.1))
    fig.colorbar(sc, ax=ax, shrink=0.7, label=r"$\rho$")
    ax = axs[1]
    sc = ax.scatter(thl, rho, c=R, cmap="turbo", s=15)
    ax.set_title(r"Hélice: raio = $\rho$, ângulo = $\Theta'$ (cor = R)", pad=15)
    ax.set_rlim(0, 900)
    fig.colorbar(sc, ax=ax, shrink=0.7, label="R")
    salvar(fig, "ex4_dados_polar.png")


def main():
    T, P, rho = carregar_dados()
    itr, ite = separar_treino_teste(len(T))
    print(f"{len(T)} pontos: T em [{T.min():.2f}, {T.max():.2f}] K, P em "
          f"[{P.min()/1e6:.2f}, {P.max()/1e6:.2f}] MPa, rho em [{rho.min():.0f}, {rho.max():.0f}]")
    # verificação: a fase pela eq. de Wagner é consistente com os dados?
    f = fase(T, P)
    print("  vapor: rho máx =", rho[f == 0].max().round(1), " | líquido: rho mín =",
          rho[f == 1].min().round(1))
    R, th, thl = coordenadas_R_theta(T, P)
    print(f"  R em [{R.min():.3f}, {R.max():.3f}];  Theta_s(0) = {np.degrees(theta_saturacao(0)):.1f} graus")
    fig_superficie_3d(T, P, rho)
    fig_contorno(T, P, rho, itr, ite)
    fig_cortes(T, P, rho)
    fig_R_theta(T, P, rho)


if __name__ == "__main__":
    main()
