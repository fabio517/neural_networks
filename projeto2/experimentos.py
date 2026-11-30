"""
experimentos.py -- Estudos da PINN inversa de Buckley-Leverett (estimar M, M* = 0.5).

Uso:
    python experimentos.py --rapido                    # o que foi rodado no relatório (CPU)
    python experimentos.py                             # completo (mais épocas/sementes)
    python experimentos.py --estudo ruido eps --sementes 5 --epocas 10000
    python experimentos.py --estudo figuras            # só refaz as figuras a partir dos CSVs

Estudos: ruido, eps, arq, ativ, coloc, obs, peso (ou todos). Resultados em resultados/p2_*.csv,
figuras em figs/p2_*.pdf/.png (via estilo.salvar).
"""
import argparse
import os
import time
import multiprocessing as mp

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import buckley as bl

AQUI = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(AQUI, "resultados")
M_VERD = 0.5
NX, NT = 400, 101
SIGMA_BASE, ND_BASE = 0.01, 200
ESTUDOS = ["ruido", "eps", "arq", "ativ", "coloc", "obs", "peso"]


# ----------------------------------------------------------------------------- dados
_CACHE = {}


def campo(fonte):
    """Malha (x, t) e S de referência: 'numerica' (Godunov, nx=400) ou 'analitica' (Welge)."""
    if fonte not in _CACHE:
        x, t, Sn = bl.numerica(M_VERD, NX, nt_saida=NT)
        S = Sn if fonte == "numerica" else bl.analitica(x[None, :], t[:, None], M_VERD)
        _CACHE[fonte] = (x, t, S)
    return _CACHE[fonte]


def interp_malha(x, t, S, xq, tq):
    """Interpolação bilinear de S[t, x] nos pontos (xq, tq)."""
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((t, x), S, bounds_error=False, fill_value=None)
    return f(np.column_stack([tq, xq]))


def minimos_quadrados(xd, td, sd):
    """Linha de base híbrida: M que minimiza o EQM entre o solver numérico e os dados."""
    def custo(logM):
        x, t, S = bl.numerica(np.exp(logM), NX, nt_saida=NT)
        return np.mean((interp_malha(x, t, S, xd, td) - sd)**2)
    t0 = time.time()
    r = minimize_scalar(custo, bounds=(np.log(0.05), np.log(5.0)), method="bounded",
                        options={"xatol": 1e-4})
    return float(np.exp(r.x)), time.time() - t0


# ----------------------------------------------------------------------------- tarefas
def _init_trabalhador():
    import torch
    torch.set_num_threads(1)            # 1 thread por processo (CPU): paraleliza tarefas


def rodar(cfg):
    """Executa um treino descrito por cfg e devolve uma linha de resultados."""
    import pinn
    x, t, S = campo(cfg["fonte"])
    xd, td, sd = bl.dados_ruidosos(x, t, S, cfg["nd"], cfg["sigma"], seed=cfg["semente"])
    modelo, h = pinn.treinar(xd, td, sd, seed=cfg["semente"], **cfg["kw"])
    Mest = h["M"][-1]
    _, _, Sref = campo("numerica")
    Sp = pinn.prever(modelo, x, t)
    lin = dict(estudo=cfg["estudo"], rotulo=cfg["rotulo"], valor=cfg["valor"],
               fonte=cfg["fonte"], sigma=cfg["sigma"], n_obs=cfg["nd"],
               semente=cfg["semente"], M_est=Mest,
               erro_rel_pct=100 * abs(Mest - M_VERD) / M_VERD, tempo_s=h["tempo"],
               perda_dados=h["dados"][-1], perda_residuo=h["res"][-1],
               rmse_S=float(np.sqrt(np.mean((Sp - Sref)**2))))
    if cfg.get("mq"):
        Mmq, tmq = minimos_quadrados(xd, td, sd)
        lin.update(M_mq=Mmq, erro_mq_pct=100 * abs(Mmq - M_VERD) / M_VERD, tempo_mq_s=tmq)
    extra = {}
    if cfg.get("guardar_hist"):
        extra["hist"] = {k: np.asarray(h[k][::10]) for k in ("M", "total", "dados", "res", "ic", "bc")}
    if cfg.get("guardar_campo"):
        extra["campo"] = dict(x=x, t=t, S_pinn=Sp, S_num=Sref,
                              S_ana=campo("analitica")[2], xd=xd, td=td, sd=sd)
    print(f"[{cfg['estudo']:5s}] {cfg['rotulo']:>18s} s={cfg['semente']} "
          f"M={Mest:.4f} erro={lin['erro_rel_pct']:6.2f}% t={h['tempo']:.0f}s", flush=True)
    return lin, extra


def montar_tarefas(estudos, sementes, epocas):
    """Lista de configurações (cfg) para os estudos pedidos. Custo relativo em 'custo'."""
    base = dict(epocas=epocas)
    tarefas = []

    def add(estudo, rotulo, valor, kw=None, sigma=SIGMA_BASE, fonte="numerica", nd=ND_BASE,
            ns=sementes, custo=1.0, **extra):
        for s in range(ns):
            tarefas.append(dict(estudo=estudo, rotulo=rotulo, valor=valor, sigma=sigma,
                                fonte=fonte, nd=nd, semente=s, kw={**base, **(kw or {})},
                                custo=custo, **extra))

    if "ruido" in estudos:
        for fonte in ("numerica", "analitica"):
            for sg in (0.0, 0.01, 0.05, 0.10):
                add("ruido", f"{fonte} sigma={sg}", sg, sigma=sg, fonte=fonte,
                    ns=max(3, sementes), mq=True, guardar_hist=True)
        for c in tarefas:     # caso base: numérica, sigma=0.01, semente 0 -> campo completo
            if c["fonte"] == "numerica" and c["sigma"] == SIGMA_BASE and c["semente"] == 0:
                c["guardar_campo"] = True
    if "eps" in estudos:
        for lam in (0.0, 10.0):
            for e in (0.0, 0.001, 0.0025, 0.005, 0.01):
                add("eps", f"eps={e} lam={lam:g}", e, dict(eps=e, lam_choque=lam))
    if "arq" in estudos:
        for cam, c in (((16, 16), 0.4), ((32,) * 4, 1.0), ((64,) * 6, 3.5)):
            add("arq", f"{len(cam)}x{cam[0]}", len(cam) * cam[0], dict(camadas=cam), custo=c)
    if "ativ" in estudos:
        for a in ("tanh", "sin", "silu", "relu"):
            add("ativ", a, a, dict(ativacao=a))
    if "coloc" in estudos:
        for n, c in ((500, 0.4), (2000, 1.0), (8000, 4.0)):
            add("coloc", f"n_col={n}", n, dict(n_col=n), custo=c)
    if "obs" in estudos:
        for n in (50, 200, 1000):
            add("obs", f"n_obs={n}", n, nd=n)
    if "peso" in estudos:
        for w in (0.01, 0.1, 1.0, 10.0):
            add("peso", f"w_r={w:g}", w, dict(w_r=w))
    return sorted(tarefas, key=lambda c: -c["custo"])       # longas primeiro


def executar(tarefas, procs):
    if procs <= 1:
        return [rodar(c) for c in tarefas]
    os.environ["PINN_THREADS"] = "1"
    with mp.get_context("fork").Pool(procs, initializer=_init_trabalhador) as pool:
        return pool.map(rodar, tarefas, chunksize=1)


def salvar_resultados(saida):
    os.makedirs(RES, exist_ok=True)
    df = pd.DataFrame([lin for lin, _ in saida])
    for est, g in df.groupby("estudo"):
        g.sort_values(["rotulo", "semente"]).to_csv(os.path.join(RES, f"p2_{est}.csv"), index=False)
    hs = [(lin, ex["hist"]) for lin, ex in saida if "hist" in ex]
    if hs:
        linhas = []
        for lin, h in hs:
            n = len(h["M"])
            linhas.append(pd.DataFrame(dict(fonte=lin["fonte"], sigma=lin["sigma"],
                                            semente=lin["semente"], epoca=np.arange(n) * 10,
                                            M=h["M"], perda_total=h["total"], perda_dados=h["dados"],
                                            perda_residuo=h["res"], perda_ci=h["ic"],
                                            perda_cc=h["bc"])))
        pd.concat(linhas).to_csv(os.path.join(RES, "p2_historico.csv"), index=False)
    for _, ex in saida:
        if "campo" in ex:
            np.savez_compressed(os.path.join(RES, "p2_campo_base.npz"), **ex["campo"])


# ----------------------------------------------------------------------------- figuras
def figuras():
    import matplotlib.pyplot as plt
    from estilo import aplicar_estilo, CORES, PALETA, salvar, cmap_seq, cmap_erro, LARG_TOTAL
    aplicar_estilo()

    def ler(est):
        p = os.path.join(RES, f"p2_{est}.csv")
        return pd.read_csv(p) if os.path.exists(p) else None

    def resumo(df, col="erro_rel_pct"):
        g = df.groupby("rotulo", sort=False)[col]
        return g.mean(), g.std().fillna(0)

    def barras(df, ordem, titulo, xlabel, nome, cores=None):
        m, s = resumo(df)
        m, s = m.reindex(ordem), s.reindex(ordem)
        fig, ax = plt.subplots(figsize=(LARG_TOTAL * 0.55, 2.4))
        cs = cores or [CORES["final"]] * len(ordem)
        ax.bar(range(len(ordem)), m.values, yerr=[np.minimum(s.values, 0.9 * m.values), s.values], color=cs, capsize=3,
               error_kw=dict(lw=1, ecolor=CORES["verdadeira"]))
        for i, (v, r) in enumerate(zip(m.values, ordem)):   # pontos individuais (sementes)
            pts = df[df.rotulo == r].erro_rel_pct
            ax.plot([i] * len(pts), pts, "o", ms=3.5, color=CORES["verdadeira"], alpha=.6)
            ax.text(i, v * 1.15 + 0.05, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(ordem)))
        ax.set_xticklabels([str(o).split("=")[-1] for o in ordem])
        ax.set_yscale("log")
        ax.set_ylabel("erro relativo em M (%)")
        ax.set_xlabel(xlabel)
        ax.set_title(titulo)
        salvar(fig, nome)

    # (1) ruído
    df = ler("ruido")
    if df is not None:
        fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.5))
        sig = sorted(df.sigma.unique())
        for fonte, cor, mk in (("numerica", CORES["final"], "o"), ("analitica", CORES["fisica"], "s")):
            g = df[df.fonte == fonte].groupby("sigma")
            axs[0].errorbar(sig, g.erro_rel_pct.mean(), [0 * g.erro_rel_pct.std(), g.erro_rel_pct.std()], color=cor,
                            marker=mk, capsize=3, label=f"PINN, dados {fonte[:-1]}os".replace("numericos", "numéricos").replace("analiticos", "analíticos"))
            axs[1].errorbar(sig, g.tempo_s.mean(), g.tempo_s.std(), color=cor, marker=mk, capsize=3,
                            label=f"PINN ({fonte})")
        g = df[df.fonte == "numerica"].groupby("sigma")
        axs[0].errorbar(sig, g.erro_mq_pct.mean().clip(lower=1e-3), [0 * g.erro_mq_pct.std(), g.erro_mq_pct.std()], color=CORES["alternativa"],
                        marker="^", ls="--", capsize=3, label="mín. quadrados + solver")
        axs[1].errorbar(sig, g.tempo_mq_s.mean(), g.tempo_mq_s.std(), color=CORES["alternativa"],
                        marker="^", ls="--", capsize=3, label="mín. quadrados + solver")
        axs[0].set_yscale("log")
        axs[0].set_ylim(1e-3, 300)
        axs[0].set_xlabel("ruído σ"); axs[0].set_ylabel("erro relativo em M (%)")
        axs[0].set_title("Erro em M × ruído (média ± desvio)")
        axs[0].legend(loc="lower right", fontsize=7)
        axs[1].set_yscale("log")
        axs[1].set_xlabel("ruído σ"); axs[1].set_ylabel("tempo (s)")
        axs[1].set_title("Tempo de estimação")
        salvar(fig, "p2_ruido_erroM")

    # (2) viscosidade artificial × ponderação do choque
    df = ler("eps")
    if df is not None:
        eps = sorted(df.valor.unique())
        fig, ax = plt.subplots(figsize=(LARG_TOTAL * 0.65, 2.5))
        w = 0.38
        for j, (lam, cor, nome) in enumerate(((0, CORES["v1"], "sem ponderação (λ=0)"),
                                              (10, CORES["final"], "ponderação do choque (λ=10)"))):
            m, s = [], []
            for e in eps:
                v = df[(df.valor == e) & (df.rotulo.str.endswith(f"lam={lam}"))].erro_rel_pct
                m.append(v.mean()); s.append(v.std())
            xs = np.arange(len(eps)) + (j - .5) * w
            m, s = np.array(m), np.array(s)
            ax.bar(xs, m, w, yerr=[np.minimum(s, 0.9 * m), s], color=cor, capsize=3, label=nome,
                   error_kw=dict(lw=1, ecolor=CORES["verdadeira"]))
            for xx, v in zip(xs, m):
                ax.text(xx, v * 1.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(eps))); ax.set_xticklabels([f"{e:g}" for e in eps])
        ax.set_yscale("log"); ax.set_xlabel("viscosidade artificial ε")
        ax.set_ylabel("erro relativo em M (%)")
        ax.set_title("Regularização do choque: ε e ponderação λ")
        ax.set_ylim(top=ax.get_ylim()[1] * 8)
        ax.legend(loc="upper center", ncol=2, fontsize=7)
        salvar(fig, "p2_eps")

    for est, ordem_f, tit, xl in (
            ("arq", lambda d: ["2x16", "4x32", "6x64"], "Arquitetura", "camadas × neurônios"),
            ("ativ", lambda d: ["tanh", "sin", "silu", "relu"], "Função de ativação", "ativação"),
            ("coloc", lambda d: ["n_col=500", "n_col=2000", "n_col=8000"], "Pontos de colocação", "nº de pontos de colocação"),
            ("obs", lambda d: ["n_obs=50", "n_obs=200", "n_obs=1000"], "Observações", "nº de observações"),
            ("peso", lambda d: ["w_r=0.01", "w_r=0.1", "w_r=1", "w_r=10"], "Peso da física (w_d = 100)", "peso do resíduo w_r")):
        df = ler(est)
        if df is not None:
            ordem = [o for o in ordem_f(df) if o in set(df.rotulo)]
            cores = None
            if est == "ativ":
                cores = None   # ReLU não falhou (ver README)
            barras(df, ordem, tit, xl, f"p2_{est}", cores)

    # tempos médios por estudo
    dfs = [d for d in (ler(e) for e in ESTUDOS) if d is not None]
    if dfs:
        tudo = pd.concat(dfs)
        tudo.groupby(["estudo", "rotulo"]).agg(M_medio=("M_est", "mean"), M_desvio=("M_est", "std"),
                                               erro_medio_pct=("erro_rel_pct", "mean"),
                                               erro_desvio_pct=("erro_rel_pct", "std"),
                                               tempo_medio_s=("tempo_s", "mean"),
                                               n=("semente", "count")).round(4).to_csv(
            os.path.join(RES, "p2_resumo.csv"))

    # histórico de M e das perdas
    p = os.path.join(RES, "p2_historico.csv")
    if os.path.exists(p):
        h = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(LARG_TOTAL * 0.6, 2.5))
        hn = h[(h.fonte == "numerica") & (h.semente == 0)]
        for i, sg in enumerate(sorted(hn.sigma.unique())):
            g = hn[hn.sigma == sg]
            ax.plot(g.epoca, g.M, color=PALETA[i], label=f"σ = {sg:g}")
        ax.axhline(M_VERD, color=CORES["verdadeira"], ls="--", lw=1, label="M* = 0,5")
        ax.axvspan(0, 1500, color=CORES["regiao"], zorder=0)
        ax.text(750, 0.47, "aquecimento\n(só dados)", ha="center", va="top", fontsize=7)
        ax.set_ylim(0.4, None)
        ax.set_xlabel("época"); ax.set_ylabel("M estimado")
        ax.set_title("Convergência de M durante o treino")
        ax.legend(ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        salvar(fig, "p2_evolucao_M")

        g = hn[hn.sigma == SIGMA_BASE]
        fig, ax = plt.subplots(figsize=(LARG_TOTAL * 0.6, 2.5))
        for col, cor, nome in (("perda_dados", CORES["treino"], "dados"),
                               ("perda_residuo", CORES["fisica"], "resíduo da EDP"),
                               ("perda_ci", CORES["alternativa"], "cond. inicial"),
                               ("perda_cc", CORES["extra"], "cond. de contorno")):
            ax.plot(g.epoca, g[col], color=cor, label=nome, lw=1.2)
        ax.axvspan(0, 1500, color=CORES["regiao"], zorder=0)
        ax.set_yscale("log"); ax.set_xlabel("época"); ax.set_ylabel("MSE (sem peso)")
        ax.set_title(f"Termos da perda (σ = {SIGMA_BASE})")
        ax.legend()
        salvar(fig, "p2_perdas")

    # campo do caso base
    p = os.path.join(RES, "p2_campo_base.npz")
    if os.path.exists(p):
        c = np.load(p)
        x, t = c["x"], c["t"]
        fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.2), sharey=True)
        ext = [x[0], x[-1], t[0], t[-1]]
        for ax, Z, tit in ((axs[0], c["S_num"], "numérica (Godunov)"),
                           (axs[1], c["S_pinn"], "PINN")):
            im = ax.imshow(Z, origin="lower", extent=ext, aspect="auto", cmap=cmap_seq, vmin=0, vmax=1)
            ax.set_title(tit); ax.set_xlabel("x"); ax.grid(False)
        axs[0].plot(c["xd"], c["td"], ".", ms=1.5, color="w", alpha=.7)
        fig.colorbar(im, ax=axs[:2], label="S", shrink=.9)
        im = axs[2].imshow(np.abs(c["S_pinn"] - c["S_num"]), origin="lower", extent=ext,
                           aspect="auto", cmap=cmap_erro, vmin=0)
        axs[2].set_title("|PINN − numérica|"); axs[2].set_xlabel("x"); axs[2].grid(False)
        fig.colorbar(im, ax=axs[2], label="erro absoluto", shrink=.9)
        axs[0].set_ylabel("t")
        salvar(fig, "p2_superficie")

        fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.2), sharey=True)
        for ax, tk in zip(axs, (0.15, 0.35, 0.55)):
            k = int(np.argmin(np.abs(t - tk)))
            sel = np.abs(c["td"] - t[k]) < 0.03
            ax.plot(c["xd"][sel], c["sd"][sel], "o", ms=3.5, color=CORES["treino"], alpha=.6,
                    label="dados ruidosos (|Δt|<0,03)")
            ax.plot(x, c["S_ana"][k], color=CORES["verdadeira"], lw=1.2, ls="--", label="analítica")
            ax.plot(x, c["S_num"][k], color=CORES["alternativa"], lw=1.4, label="numérica")
            ax.plot(x, c["S_pinn"][k], color=CORES["final"], label="PINN")
            ax.set_title(f"t = {t[k]:.2f}"); ax.set_xlabel("x")
        axs[0].set_ylabel("S"); axs[0].legend(fontsize=6.5)
        salvar(fig, "p2_perfis")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estudo", nargs="+", default=["todos"],
                    choices=ESTUDOS + ["todos", "figuras"],
                    help="estudo(s) a rodar; 'figuras' só refaz figuras a partir dos CSVs")
    ap.add_argument("--rapido", action="store_true",
                    help="modo do relatório: 6000 épocas, 2 sementes (3 no estudo de ruído)")
    ap.add_argument("--sementes", type=int, default=None, help="nº de sementes por configuração")
    ap.add_argument("--epocas", type=int, default=None, help="épocas de Adam por treino")
    ap.add_argument("--procs", type=int, default=None,
                    help="processos paralelos (padrão: 4 na CPU, 1 na GPU)")
    a = ap.parse_args()

    import pinn
    sementes = a.sementes or (2 if a.rapido else 5)
    epocas = a.epocas or (6000 if a.rapido else 12000)
    procs = a.procs or (1 if pinn.DEVICE.type == "cuda" else min(4, os.cpu_count() or 1))
    estudos = ESTUDOS if "todos" in a.estudo else [e for e in a.estudo if e != "figuras"]

    if estudos:
        tarefas = montar_tarefas(estudos, sementes, epocas)
        print(f"dispositivo={pinn.DEVICE}  tarefas={len(tarefas)}  épocas={epocas}  "
              f"sementes={sementes}  processos={procs}", flush=True)
        t0 = time.time()
        saida = executar(tarefas, procs)
        salvar_resultados(saida)
        print(f"tempo total: {(time.time() - t0) / 60:.1f} min", flush=True)
    figuras()


if __name__ == "__main__":
    main()
