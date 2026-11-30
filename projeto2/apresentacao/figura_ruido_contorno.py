"""figura_ruido_contorno.py -- figuras do relatório sobre como contornar o ruído alto.

Lê resultados/ruido_testes_bruto_5sementes.json (60 treinos: 6 configurações x 2 níveis de ruído x 5 sementes)
e grava em ../figs/:
  p2_ruido_contorno.pdf/png   erro em M por configuração (média, desvio, mediana e cada semente)
  p2_ruido_contorno_M.pdf/png M ao longo do treino (mediana das 5 sementes e faixa mín.-máx.)
Uso:  python apresentacao/figura_ruido_contorno.py
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(AQUI))
from estilo import aplicar_estilo, salvar, CORES, LARG_TOTAL, TEXTO2

aplicar_estilo()
r = pd.DataFrame(json.load(open(os.path.join(AQUI, "resultados", "ruido_testes_bruto_5sementes.json"), encoding="utf-8")))
r["err"] = (r.M - 0.5).abs() / 0.5 * 100
r["err4"] = (r.M_4000 - 0.5).abs() / 0.5 * 100
FIGS = os.path.join(os.path.dirname(AQUI), "figs")

linhas = [("base (medidas ×100)", "err", r"base ($w_d=100$)"), ("medidas ×10", "err", r"$w_d=10$"),
          ("medidas ×1", "err", r"$w_d=1$"), ("1000 medidas", "err", "1000 obs."),
          ("perda robusta (|erro|)", "err", r"robusta $|e|$"), ("perda robusta + 1000 medidas", "err", "robusta + 1000 obs."),
          ("medidas ×10", "err4", r"$w_d=10$, parada ép. 4000"), ("medidas ×1", "err4", r"$w_d=1$, parada ép. 4000")]
LIM = 100
fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 3.0), sharey=True)
for ax, sg in zip(axs, (0.05, 0.10)):
    for i, (cfg, col, lab) in enumerate(linhas):
        v = r[(r.cfg == cfg) & (r.sigma == sg)][col].values
        mu, sd, md = v.mean(), v.std(ddof=1), np.median(v)
        cor = CORES["fisica"] if "robusta + 1000" in lab else (CORES["alternativa"] if col == "err4" else CORES["final"])
        ax.barh(i, min(mu, LIM), color=cor, alpha=0.55, height=0.65)
        ax.plot([max(mu - sd, 0), min(mu + sd, LIM)], [i, i], color="k", lw=1)
        ax.plot([md, md], [i - 0.32, i + 0.32], color="k", lw=2)
        ax.plot(np.minimum(v, LIM), np.full(len(v), i), "o", ms=2.5, mfc="white", mec="k", mew=0.6, zorder=4)
        ax.text(LIM + 2, i, f"{mu:.0f}±{sd:.0f}", va="center", fontsize=7, clip_on=False)
    ax.axhline(5.5, color=TEXTO2, lw=0.6, ls=":")
    ax.set_xlim(0, LIM); ax.set_xlabel(r"erro em $M$ (%)")
    ax.set_title(rf"$\sigma={str(sg).replace('.', '{,}')}$")
    ax.grid(axis="y", visible=False)
axs[0].set_yticks(range(len(linhas))); axs[0].set_yticklabels([l[2] for l in linhas]); axs[0].invert_yaxis()
salvar(fig, "p2_ruido_contorno", FIGS)

cfgs = [("base (medidas ×100)", r"base ($w_d=100$)", CORES["v1"]), ("medidas ×1", r"$w_d=1$", CORES["final"]),
        ("perda robusta + 1000 medidas", "robusta + 1000 obs.", CORES["fisica"])]
ep = np.minimum(np.arange(241) * 50, 12000)
fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.4), sharey=True)
for ax, sg in zip(axs, (0.05, 0.10)):
    ax.axvspan(0, 1500, color=CORES["regiao"], lw=0); ax.axhline(0.5, color="k", ls="--", lw=1)
    for cfg, lab, c in cfgs:
        Ms = np.array([np.array(m) for m in r[(r.cfg == cfg) & (r.sigma == sg)].Ms])
        ax.fill_between(ep, Ms.min(0), Ms.max(0), color=c, alpha=0.18, lw=0)
        ax.plot(ep, np.median(Ms, 0), color=c, lw=1.5, label=lab)
    ax.set_xlim(0, 12000); ax.set_ylim(0, 1.5); ax.set_xlabel("época")
    ax.set_title(rf"$\sigma={str(sg).replace('.', '{,}')}$")
axs[0].set_ylabel(r"$\hat M$"); axs[1].legend(loc="upper left", fontsize=7)
salvar(fig, "p2_ruido_contorno_M", FIGS)
print("ok")
