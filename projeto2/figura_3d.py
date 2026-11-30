"""figura_3d.py -- Superfície S(x,t) em 3D: referência (numérica) x previsão da PINN.
Lê resultados/p2_campo_base.npz (gerado por experimentos.py) e grava figs/p2_superficie_3d."""
import numpy as np
import matplotlib.pyplot as plt
from estilo import aplicar_estilo, CORES, salvar

aplicar_estilo()
d = np.load("resultados/p2_campo_base.npz")
x, t, Sn, Sp = d["x"], d["t"], d["S_num"], d["S_pinn"]
X, T = np.meshgrid(x, t)
it = np.arange(5, len(t), 10)                # curvas S(x) a cada 0,06 de tempo

fig = plt.figure(figsize=(12.5, 4.6))
vistas = dict(elev=28, azim=-125)

def eixos(ax, ztit="S"):
    ax.set_xlabel("x"); ax.set_ylabel("t"); ax.set_zlabel(ztit)
    ax.view_init(**vistas)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white")

# (a) superfície de referência + curvas S(x) da PINN em cada tempo
ax = fig.add_subplot(1, 3, 1, projection="3d", computed_zorder=False)
ax.plot_surface(X, T, Sn, cmap="viridis", alpha=0.45, zorder=1, linewidth=0, rstride=1, cstride=2, antialiased=False)
for k in it:
    ax.plot(x, np.full_like(x, t[k]), Sp[k], color=CORES["alternativa"], lw=1.6, zorder=5)
ax.scatter(d["xd"], d["td"], d["sd"], s=4, color=CORES["verdadeira"], depthshade=False, zorder=6)
ax.plot([], [], color=CORES["alternativa"], label="PINN: S(x) em cada t")
ax.scatter([], [], s=6, color=CORES["verdadeira"], label="observações (σ = 0,01)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
ax.set_title("(a) Referência (superfície) e PINN (curvas)")
eixos(ax)

# (b) superfície prevista pela PINN
ax = fig.add_subplot(1, 3, 2, projection="3d")
ax.plot_surface(X, T, Sp, cmap="viridis", linewidth=0, rstride=1, cstride=2, antialiased=False)
ax.set_title("(b) Superfície prevista pela PINN")
eixos(ax)

# (c) erro absoluto
ax = fig.add_subplot(1, 3, 3, projection="3d")
E_ = np.abs(Sp - Sn)
ax.plot_surface(X, T, E_, cmap="magma_r", linewidth=0, rstride=1, cstride=2, antialiased=False)
ax.set_title("(c) |PINN − referência| (máx. " + f"{E_.max():.2f}".replace(".", ",") + ")")
eixos(ax, "|erro|")


salvar(fig, "p2_superficie_3d")
