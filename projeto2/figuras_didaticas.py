"""
figuras_didaticas.py -- Figuras ilustrativas do Projeto 2 (PINN para Buckley-Leverett).

Gera em figs/ (prefixo p2_): fluxo_welge, solucao, malha_amostragem, ruido,
arquitetura_pinn, neuronio, fluxograma.   Uso:  python figuras_didaticas.py
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib import cm

from buckley import fluxo, dfluxo, saturacao_frente, analitica, numerica, dados_ruidosos
from estilo import aplicar_estilo, CORES, salvar, cmap_seq, cmap_erro, LARG_TOTAL, TEXTO, TEXTO2

M_VERD = 0.5
AZUL, LARANJA, VERDE, VIOLETA = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
PRETO, CINZA = "#2b2b2b", "#9a9893"
COR_CC = VIOLETA            # condições inicial/de contorno (mesma cor em todas as figuras)

aplicar_estilo()


# --------------------------------------------------------------------- utilidades
def caixa(ax, xc, yc, w, h, texto="", cor=AZUL, fc=None, fs=8, alpha=0.12, lw=1.2,
          peso="normal", cor_txt=None, **kw):
    fc = fc if fc is not None else cor
    p = FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.15",
                       fc=fc, ec=cor, lw=lw, zorder=2)
    p.set_facecolor((*plt.matplotlib.colors.to_rgb(fc), alpha))
    ax.add_patch(p)
    if texto:
        ax.text(xc, yc, texto, ha="center", va="center", fontsize=fs, zorder=3,
                color=cor_txt or TEXTO, fontweight=peso, **kw)
    return p


def seta(ax, p0, p1, cor=TEXTO2, lw=1.1, estilo="-|>", ms=9, ls="-", con="arc3", z=1):
    a = FancyArrowPatch(p0, p1, arrowstyle=estilo, mutation_scale=ms, color=cor, lw=lw,
                        linestyle=ls, connectionstyle=con, zorder=z,
                        shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def eixo_vazio(fig_or_ax):
    ax = fig_or_ax
    ax.set_axis_off()
    return ax


# =================================================================== 1. fluxo/Welge
def fig_fluxo_welge():
    M = M_VERD
    S = np.linspace(0, 1, 400)
    Sf = saturacao_frente(M)
    vf = fluxo(Sf, M) / Sf
    fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.25))

    ax = axs[0]
    ax.plot(S, fluxo(S, M), color=AZUL, label=r"$f(S)$")
    ax.plot([0, 1], [0, vf], color=LARANJA, lw=1.2, ls="--", label="tangente\nde Welge")
    ax.plot(Sf, fluxo(Sf, M), "o", color=LARANJA, ms=6, zorder=5)
    ax.vlines(Sf, 0, fluxo(Sf, M), color=LARANJA, lw=0.8, ls=":")
    ax.annotate(rf"$S^*={Sf:.3f}$", (Sf, 0.02), (Sf + 0.06, 0.08), fontsize=8,
                color=LARANJA, va="bottom")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel=r"saturação de água $S$", ylabel=r"$f(S)$",
           title=f"(a) fluxo, M = {M}")
    ax.legend(loc="upper left", handlelength=1.3, fontsize=7.5)

    ax = axs[1]
    ax.plot(S, dfluxo(S, M), color=AZUL)
    msk = S >= Sf
    ax.fill_between(S[msk], 0, dfluxo(S[msk], M), color=AZUL, alpha=0.12, lw=0)
    ax.axhline(vf, color=LARANJA, lw=1.0, ls="--")
    ax.text(0.98, 1.75, "velocidade\ndo choque\n" + rf"$f(S^*)/S^*={vf:.2f}$",
            color=LARANJA, fontsize=7.5, ha="right")
    ax.text(0.80, 0.35, "leque de\nrarefação", ha="center", fontsize=7.5, color=AZUL)
    ax.set(xlim=(0, 1), ylim=(0, 2.6), xlabel=r"$S$", ylabel=r"$f\,'(S)$",
           title="(b) velocidade característica")

    ax = axs[2]
    Ms = [0.2, 0.5, 1.0, 2.0]
    cores = cm.viridis(np.linspace(0.1, 0.85, len(Ms)))
    for Mi, c in zip(Ms, cores):
        ax.plot(S, fluxo(S, Mi), color=c, lw=2.2 if Mi == M else 1.4, label=f"M = {Mi:g}")
        ax.plot(saturacao_frente(Mi), fluxo(saturacao_frente(Mi), Mi), "o", color=c, ms=4)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel=r"$S$", ylabel=r"$f(S;M)$",
           title="(c) sensibilidade a M")
    ax.legend(loc="upper left", handlelength=1.4, fontsize=7.5)
    salvar(fig, "p2_fluxo_welge")


# =================================================================== 2. solução
def fig_solucao():
    M = M_VERD
    x, t, Sn = numerica(M)
    Sa = analitica(x[None, :], t[:, None], M)
    Sf = saturacao_frente(M)
    vf = dfluxo(Sf, M)

    fig = plt.figure(figsize=(LARG_TOTAL, 4.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    ext = [0, 1, 0, t[-1]]
    kw = dict(origin="lower", aspect="auto", extent=ext, interpolation="nearest")

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(Sa, cmap=cmap_seq, vmin=0, vmax=1, **kw)
    ax.set(title="(a) analítica", xlabel=r"$x$", ylabel=r"$t$")
    ax.grid(False)
    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(Sn, cmap=cmap_seq, vmin=0, vmax=1, **kw)
    ax.set(title="(b) numérica (upwind)", xlabel=r"$x$")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.07, pad=0.02)
    cb.set_label(r"$S(x,t)$")
    ax = fig.add_subplot(gs[0, 2])
    im2 = ax.imshow(np.abs(Sn - Sa), cmap=cmap_erro, vmin=0, vmax=0.3, **kw)
    ax.set(title="(c) |numérica − analítica|", xlabel=r"$x$")
    ax.grid(False)
    cb = fig.colorbar(im2, ax=ax, fraction=0.07, pad=0.02, extend="max")
    cb.set_label("erro abs.")

    ax = fig.add_subplot(gs[1, :2])
    xf = np.linspace(0, 1, 1500)
    for tk, c in zip([0.1, 0.3, 0.5], cm.viridis([0.15, 0.5, 0.8])):
        ax.plot(xf, analitica(xf, tk, M), color=c, lw=1.8, label=f"t = {tk}")
        k = np.argmin(np.abs(t - tk))
        ax.plot(x, Sn[k], color=c, lw=1.4, ls="--")
    ax.plot([], [], color=TEXTO2, lw=1.8, label="analítica")
    ax.plot([], [], color=TEXTO2, lw=1.4, ls="--", label="numérica")
    ax.annotate("choque " + rf"($S^*={Sf:.2f}$)", (vf * 0.3 + 0.004, 0.3),
                (0.5, 0.3), fontsize=7.5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=TEXTO2, lw=0.8))
    ax.annotate("leque de\nrarefação", (0.12, 0.82), (0.28, 0.93), fontsize=7.5,
                ha="left", va="center", arrowprops=dict(arrowstyle="-|>", color=TEXTO2, lw=0.8))
    ax.set(xlim=(0, 1), ylim=(-0.02, 1.05), xlabel=r"$x$", ylabel=r"$S$",
           title="(d) perfis de saturação")
    ax.legend(ncol=1, loc="upper right", fontsize=7.5, handlelength=1.8)

    ax = fig.add_subplot(gs[1, 2])
    T = t[-1]
    Ss = np.linspace(Sf, 1, 12)
    for s in Ss:
        v = dfluxo(s, M)
        ax.plot([0, v * T], [0, T], color=cm.viridis(s), lw=0.9)
    for x0 in np.linspace(0.08, 1, 12):
        ax.plot([x0, x0], [min(x0 / vf, T), 0], color=cm.viridis(0.0), lw=0.9)
    ax.plot([0, vf * T], [0, T], color=LARANJA, lw=2.2, label="choque")
    ax.set(xlim=(0, 1), ylim=(0, T), xlabel=r"$x$", ylabel=r"$t$",
           title=r"(e) características $x=f'(S)\,t$")
    ax.legend(loc="lower right", fontsize=7.5)
    salvar(fig, "p2_solucao")


# =================================================================== 3. amostragem
def fig_malha():
    M = M_VERD
    x, t, Sn = numerica(M)
    xo, to, _ = dados_ruidosos(x, t, Sn, 200, 0.0, seed=0)
    rng = np.random.default_rng(1)
    xc, tc = rng.uniform(0, 1, 2000), rng.uniform(0, t[-1], 2000)
    fig, ax = plt.subplots(figsize=(LARG_TOTAL, 3.0))
    ax.grid(False)
    for xv in np.linspace(0, 1, 41):
        ax.axvline(xv, color="#e4e2dc", lw=0.5, zorder=0)
    for tv in np.linspace(0, t[-1], 31):
        ax.axhline(tv, color="#e4e2dc", lw=0.5, zorder=0)
    ax.scatter(xc, tc, s=3, color=VERDE, alpha=0.55, lw=0, label="colocação (2000): resíduo da EDP")
    ax.scatter(xo, to, s=14, color=PRETO, marker="o", lw=0, label="observação (200): dados")
    ax.scatter(np.linspace(0, 1, 30), np.zeros(30), s=12, color=COR_CC, marker="s",
               clip_on=False, zorder=5, label=r"CI: $S(x,0)=0$")
    ax.scatter(np.zeros(20), np.linspace(0, t[-1], 20), s=14, color=COR_CC, marker="^",
               clip_on=False, zorder=5, label=r"CC: $S(0,t)=1$")
    vf = dfluxo(saturacao_frente(M), M)
    ax.plot([0, 1], [0, 1 / vf], color=LARANJA, lw=1.4, ls="--", label="frente de choque")
    ax.set(xlim=(0, 1), ylim=(0, t[-1]), xlabel=r"$x$", ylabel=r"$t$")
    ax.plot([], [], color="#d6d3cb", lw=0.8, label="malha do solver (indicativa; 400×101)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.5, frameon=False,
              markerscale=1.6)
    salvar(fig, "p2_malha_amostragem")


# =================================================================== 4. ruído
def fig_ruido():
    M = M_VERD
    x, t, Sn = numerica(M)
    k = np.argmin(np.abs(t - 0.3))
    xs = x[::8]
    rng = np.random.default_rng(3)
    xf = np.linspace(0, 1, 800)
    Sa = analitica(xf, t[k], M)
    sig = [0.0, 0.01, 0.05, 0.10]
    fig, axs = plt.subplots(1, 4, figsize=(LARG_TOTAL, 1.95), sharey=True)
    for ax, s in zip(axs, sig):
        d = Sn[k, ::8] + s * rng.standard_normal(len(xs))
        ax.plot(xf, Sa, color=AZUL, lw=1.5)
        ax.plot(xs, d, "o", color=PRETO, ms=3)
        ax.set(xlim=(0, 1), ylim=(-0.25, 1.25), xlabel=r"$x$", title=rf"$\sigma={s:g}$")
    axs[0].set_ylabel(r"$S(x,\ t=0{,}3)$")
    axs[0].plot([], [], color=AZUL, label="analítica")
    axs[0].plot([], [], "o", color=PRETO, ms=3, label="dados")
    axs[0].legend(loc="lower left", fontsize=7, handlelength=1.2)
    salvar(fig, "p2_ruido")


# =================================================================== 5. arquitetura
def fig_arquitetura():
    fig = plt.figure(figsize=(LARG_TOTAL, 2.9))
    fig.set_constrained_layout(False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0.2, 7.4)
    ax.set_axis_off()

    yc = 3.75
    # --- entradas
    ent = {"x": yc + 0.8, "t": yc - 0.8}
    for nome, y in ent.items():
        ax.add_patch(Circle((0.45, y), 0.3, fc="white", ec=PRETO, lw=1.2, zorder=3))
        ax.text(0.45, y, rf"${nome}$", ha="center", va="center", fontsize=10, zorder=4)
    ax.text(0.45, yc + 1.55, "entradas", ha="center", fontsize=7.5, color=TEXTO2)
    # --- normalização
    caixa(ax, 1.45, yc, 0.62, 2.7, "", cor=CINZA, alpha=0.15)
    ax.text(1.45, yc, "normalização\n" + r"$[-1,\,1]$", rotation=90, ha="center",
            va="center", fontsize=7.5)
    for y in ent.values():
        seta(ax, (0.76, y), (1.13, y), cor=PRETO, ms=7)
    # --- camadas ocultas
    xs_c = [2.55, 3.45, 4.35, 5.25]
    ys_n = [yc + 2.0, yc + 1.4, yc + 0.8, yc - 0.8, yc - 1.4, yc - 2.0]
    r = 0.2
    # conexões
    for y in ys_n:
        ax.plot([1.77, xs_c[0] - r], [yc, y], color=AZUL, lw=0.35, alpha=0.6, zorder=1)
    for a, b in zip(xs_c[:-1], xs_c[1:]):
        for y0 in ys_n:
            for y1 in ys_n:
                ax.plot([a + r, b - r], [y0, y1], color=AZUL, lw=0.3, alpha=0.35, zorder=1)
    xo = 6.35
    for y0 in ys_n:
        ax.plot([xs_c[-1] + r, xo - 0.3], [y0, yc], color=AZUL, lw=0.35, alpha=0.6, zorder=1)
    for xc in xs_c:
        for y in ys_n:
            ax.add_patch(Circle((xc, y), r, fc="white", ec=AZUL, lw=1.0, zorder=3))
            ax.text(xc, y, "", zorder=4)
        ax.text(xc, yc, r"$\vdots$", ha="center", va="center", fontsize=11, color=AZUL)
    ax.annotate("", (xs_c[0] - 0.25, yc + 2.55), (xs_c[-1] + 0.25, yc + 2.55),
                arrowprops=dict(arrowstyle="-", color=AZUL, lw=0.9))
    ax.text(np.mean(xs_c), yc + 2.75, r"4 camadas ocultas $\times$ 32 neurônios, tanh",
            ha="center", fontsize=7.5, color=AZUL, fontweight="bold")
    ax.text(np.mean(xs_c), yc - 2.6, r"pesos e vieses $\theta$", ha="center",
            fontsize=8, color=AZUL)
    # --- saída
    ax.add_patch(Circle((xo, yc), 0.3, fc=AZUL, ec=AZUL, alpha=0.18, lw=0, zorder=2))
    ax.add_patch(Circle((xo, yc), 0.3, fc="none", ec=AZUL, lw=1.3, zorder=3))
    ax.text(xo, yc, r"$\sigma$", ha="center", va="center", fontsize=10, zorder=4)
    ax.text(xo, yc - 0.55, r"$S(x,t;\theta)$", ha="center", va="top", fontsize=8.5,
            color=AZUL, fontweight="bold")
    ax.text(xo, yc - 0.98, "sigmoide:\n" + r"$0\leq S\leq 1$", ha="center", va="top",
            fontsize=7, color=TEXTO2)
    # --- autograd
    xa = 7.75
    caixa(ax, xa, yc, 1.35, 2.3, "", cor=PRETO, alpha=0.06)
    ax.text(xa, yc + 0.82, "autograd", ha="center", fontsize=7.5, fontweight="bold")
    ax.text(xa, yc - 0.15, r"$S_t$" + "\n" + r"$S_x$" + "\n" + r"$S_{xx}$", ha="center",
            va="center", fontsize=9, linespacing=1.5)
    seta(ax, (xo + 0.32, yc), (xa - 0.69, yc), cor=AZUL, lw=1.3)
    # --- resíduo
    xr = 10.65
    caixa(ax, xr, yc, 3.7, 1.55, "", cor=VERDE, alpha=0.12, lw=1.4)
    ax.text(xr, yc + 0.42, "resíduo da EDP", ha="center", fontsize=8, fontweight="bold",
            color="#0d7a52")
    ax.text(xr, yc - 0.22, r"$r=S_t+f\,'(S;\,$" + r"$\mathbf{M}$" + r"$)\,S_x-\varepsilon\, S_{xx}$",
            ha="center", va="center", fontsize=8.2)
    seta(ax, (xa + 0.69, yc), (xr - 1.87, yc), cor=PRETO, lw=1.3)
    # --- parâmetro M
    ym = yc + 1.45
    caixa(ax, xr, ym, 2.5, 0.62, "", cor=LARANJA, alpha=0.18, lw=1.6)
    ax.text(xr, ym, r"$\mathbf{M}$" + "  (treinável)", ha="center", va="center",
            fontsize=8.5, color="#b4430f", fontweight="bold")
    seta(ax, (xr, ym - 0.33), (xr, yc + 0.8), cor=LARANJA, lw=1.5)
    # --- dados / CI / CC
    xd, yd = 11.9, 6.95
    caixa(ax, xd, yd, 3.0, 0.62, "", cor=PRETO, alpha=0.07)
    ax.text(xd, yd, r"dados $(x_i,t_i,S_i)$, CI, CC", ha="center", va="center", fontsize=7.5)
    # --- perdas
    xl = 14.5
    caixa(ax, xl, yc, 2.9, 3.55, "", cor=PRETO, alpha=0.04, lw=1.2)
    ax.text(xl, yc + 1.4, "função perda", ha="center", fontsize=8, fontweight="bold")
    termos = [(r"$w_d\,\mathcal{L}_{\mathrm{dados}}$", PRETO),
              (r"$w_r\,\mathcal{L}_{\mathrm{física}}$", "#0d7a52"),
              (r"$w_{ic}\,\mathcal{L}_{\mathrm{CI}}$", COR_CC),
              (r"$w_{bc}\,\mathcal{L}_{\mathrm{CC}}$", COR_CC)]
    yt = [yc + 0.8, yc + 0.25, yc - 0.3, yc - 0.85]
    for i, ((tx, c), y) in enumerate(zip(termos, yt)):
        ax.text(xl - 0.65, y, tx, ha="left", va="center", fontsize=8.5, color=c)
        if i:
            ax.text(xl - 0.95, y, "+", ha="center", va="center", fontsize=9, color=TEXTO2)
    ax.plot([xl - 1.15, xl + 1.15], [yc - 1.17, yc - 1.17], color=TEXTO2, lw=0.8)
    ax.text(xl, yc - 1.47, r"$\mathcal{L}(\theta,\mathbf{M})$", ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    # resíduo -> L_física
    seta(ax, (xr + 1.87, yc + 0.1), (xl - 1.47, yt[1]), cor=VERDE, lw=1.4)
    # S -> perdas (caminho por cima)
    ys = 6.05
    ax.plot([xo, xo], [yc + 0.32, ys], color=AZUL, lw=1.2)
    ax.plot([xo, xl - 0.35], [ys, ys], color=AZUL, lw=1.2)
    seta(ax, (xl - 0.35, ys), (xl - 0.35, yc + 1.8), cor=AZUL, lw=1.2)
    ax.text(10.3, ys + 0.1, r"$S$ nos pontos de dados, em $t=0$ e em $x=0$", ha="center",
            va="bottom", fontsize=7, color=AZUL)
    ax.plot([xd + 1.5, xl + 0.35], [yd, yd], color=PRETO, lw=1.2)
    seta(ax, (xl + 0.35, yd), (xl + 0.35, yc + 1.8), cor=PRETO, lw=1.2)
    # --- retropropagação
    yb = 0.45
    vermelho = "#e34948"
    tr = (0, (4, 2))
    ax.plot([xl, xl], [yc - 1.8, yb], color=vermelho, lw=1.4, ls=tr)
    ax.plot([np.mean(xs_c), xl], [yb, yb], color=vermelho, lw=1.4, ls=tr)
    seta(ax, (np.mean(xs_c), yb), (np.mean(xs_c), yc - 2.85), cor=vermelho, lw=1.4)
    xm = 12.7
    ax.plot([xm, xm], [yb, ym], color=vermelho, lw=1.4, ls=tr)
    seta(ax, (xm, ym), (xr + 1.27, ym), cor=vermelho, lw=1.4)
    ax.text(8.1, yb + 0.12, r"retropropagação (Adam):  $\theta \leftarrow \theta-\eta\,\nabla_\theta\mathcal{L}$,"
            r"   $\mathbf{M} \leftarrow \mathbf{M}-\eta\,\partial\mathcal{L}/\partial \mathbf{M}$",
            ha="center", va="bottom", fontsize=7.5, color=vermelho)
    salvar(fig, "p2_arquitetura_pinn")


# =================================================================== 6. neurônio
def fig_neuronio():
    fig = plt.figure(figsize=(LARG_TOTAL, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.set_axis_off()
    ys = [5.8, 3.5, 1.2]
    nomes = [r"$a_1$", r"$a_2$", r"$a_n$"]
    pes = [r"$w_1$", r"$w_2$", r"$w_n$"]
    for y, n, w in zip(ys, nomes, pes):
        ax.add_patch(Circle((0.8, y), 0.55, fc="white", ec=PRETO, lw=1.0))
        ax.text(0.8, y, n, ha="center", va="center", fontsize=9)
        seta(ax, (1.35, y), (4.1, 3.5 + (y - 3.5) * 0.25), cor=AZUL, lw=1.0)
        ax.text(2.6, 3.5 + (y - 3.5) * 0.62 + 0.3, w, fontsize=8.5, color=AZUL, ha="center")
    ax.text(0.8, 2.35, r"$\vdots$", ha="center", va="center", fontsize=10)
    ax.add_patch(Circle((4.8, 3.5), 0.75, fc=AZUL, alpha=0.15, lw=0))
    ax.add_patch(Circle((4.8, 3.5), 0.75, fc="none", ec=AZUL, lw=1.3))
    ax.text(4.8, 3.5, r"$\Sigma$", ha="center", va="center", fontsize=12)
    ax.text(4.8, 4.55, r"$+\,b$", ha="center", fontsize=8.5, color=AZUL)
    seta(ax, (5.55, 3.5), (6.55, 3.5), cor=PRETO)
    ax.text(6.05, 2.85, r"$z$", ha="center", fontsize=9)
    caixa(ax, 7.4, 3.5, 1.6, 1.4, r"$\sigma(z)$", cor=VERDE, fs=10, alpha=0.15)
    seta(ax, (8.2, 3.5), (9.6, 3.5), cor=PRETO)
    ax.text(9.0, 3.85, r"$y$", ha="center", fontsize=9)
    ax.text(5.0, 0.05, r"$y=\sigma\!\left(\sum_i w_i a_i+b\right)$", ha="center",
            fontsize=9)
    ax.set_title("(a) um neurônio", loc="left")

    z = np.linspace(-3, 3, 600)
    sg = 1 / (1 + np.exp(-z))
    funcs = {
        "tanh": (np.tanh(z), -2 * np.tanh(z) / np.cosh(z)**2, AZUL),
        "sin": (np.sin(z), -np.sin(z), VERDE),
        "SiLU": (z * sg, sg * (1 - sg) * (2 + z * (1 - 2 * sg)), "#eda100"),
        "ReLU": (np.maximum(z, 0), np.zeros_like(z), "#e34948"),
    }
    a1 = fig.add_subplot(gs[1])
    a2 = fig.add_subplot(gs[2], sharex=a1)
    for nome, (f, f2, c) in funcs.items():
        lw = 2.0 if nome == "ReLU" else 1.5
        a1.plot(z, f, color=c, lw=lw, label=nome)
        a2.plot(z, f2, color=c, lw=lw)
    a1.set(ylim=(-1.6, 3.1), xlabel=r"$z$", title=r"(b) ativação $\sigma(z)$")
    a1.legend(loc="upper left", fontsize=7.5, handlelength=1.3)
    a2.set(ylim=(-1.1, 1.1), xlabel=r"$z$", title=r"(c) 2ª derivada $\sigma''(z)$")
    a2.annotate("ReLU: σ'' = 0\n⇒ $S_{xx}$ nulo", (-1.3, 0.0), (-2.95, -0.95), fontsize=7.5,
                color="#e34948", arrowprops=dict(arrowstyle="-|>", color="#e34948", lw=0.8))
    salvar(fig, "p2_neuronio")


# =================================================================== 7. fluxograma
def fig_fluxograma():
    fig = plt.figure(figsize=(LARG_TOTAL, 2.2))
    fig.set_constrained_layout(False)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 16)
    ax.set_ylim(0.4, 4.8)
    ax.set_axis_off()
    y1, y2 = 3.9, 1.3
    w, h = 2.2, 1.5
    nos = [
        (1.3, y1, "parâmetro\nverdadeiro\n" + r"$M^*=0{,}5$", LARANJA),
        (4.0, y1, "solver\nanalítico /\nnumérico", PRETO),
        (6.7, y1, "amostragem\n+ ruído " + r"$\sigma$", PRETO),
        (9.4, y1, "PINN\n" + r"($M$ treinável)", AZUL),
        (12.1, y1, r"$\hat M_{\mathrm{PINN}}$", LARANJA),
        (14.75, y1, "erro relativo\n" + r"$|\hat M-M^*|/M^*$", VERDE),
    ]
    for xc, yc, tx, c in nos:
        caixa(ax, xc, yc, w, h, tx, cor=c, fs=7.8, alpha=0.13, lw=1.3)
    for (a, *_), (b, *_) in zip(nos[:-1], nos[1:]):
        seta(ax, (a + w / 2 + 0.02, y1), (b - w / 2 - 0.05, y1), cor=TEXTO2, lw=1.2)
    # ramo híbrido
    caixa(ax, 9.4, y2, w + 0.6, h, "híbrido: ajuste\ndo solver por\nmínimos quadrados",
          cor=CINZA, fs=7.8, alpha=0.18, lw=1.3)
    caixa(ax, 12.1, y2, w, h, r"$\hat M_{\mathrm{híbrido}}$", cor=LARANJA, fs=7.8,
          alpha=0.13, lw=1.3)
    seta(ax, (6.7, y1 - h / 2), (6.7, y2), cor=TEXTO2, lw=1.2, estilo="-")
    seta(ax, (6.7, y2), (9.4 - (w + 0.6) / 2 - 0.05, y2), cor=TEXTO2, lw=1.2)
    seta(ax, (9.4 + (w + 0.6) / 2, y2), (12.1 - w / 2 - 0.05, y2), cor=TEXTO2, lw=1.2)
    seta(ax, (12.1 + w / 2, y2), (14.75, y2), cor=TEXTO2, lw=1.2, estilo="-")
    seta(ax, (14.75, y2), (14.75, y1 - h / 2 - 0.05), cor=TEXTO2, lw=1.2)
    ax.text(6.85, 2.45, "comparação", ha="left", va="center", fontsize=7,
            color=TEXTO2, style="italic")
    salvar(fig, "p2_fluxograma")


if __name__ == "__main__":
    fig_fluxo_welge()
    fig_solucao()
    fig_malha()
    fig_ruido()
    fig_arquitetura()
    fig_neuronio()
    fig_fluxograma()
    print("figuras p2_* salvas em figs/")
