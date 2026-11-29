"""
ex2_arquiteturas.py -- Estudo de arquiteturas para o Exercício 2 (peaks).

Objetivo
    Medir o impacto de largura, profundidade e função de ativação (ReLU/Tanh/SiLU),
    da regularização (weight decay) e -- EXPERIMENTO EXTRA, fora do enunciado --
    do número de pontos de treino (20, 50, 100, 400) sobre a qualidade da aproximação.

Dados
    Os mesmos de ex2_peaks.py (20 treino / 10 teste, semente fixa).  Cada
    configuração é treinada com 2 sementes de inicialização; reportamos a média.
    "RMSE malha" é medido numa malha densa 100x100 do domínio (a medida real de
    generalização; o teste com 10 pontos é muito ruidoso).

Saídas (em figs/ e no CSV)
    ex2_arq_contornos.png   : superfícies previstas de arquiteturas selecionadas
    ex2_arq_mapa_rmse.png   : mapas de calor (largura x profundidade) por ativação
    ex2_arq_npontos.png     : EXTRA, efeito do nº de pontos de treino
    ex2_arq_wd.png          : efeito do weight decay
    resultados_arquiteturas.csv

Como rodar:  python ex2_arquiteturas.py   (~1-2 min com 4 núcleos)
"""
import csv
import os
import sys
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

QUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, QUI)
sys.path.insert(0, os.path.dirname(QUI))
from comum import (ANN, ANNv2, ANNPinn, Gauss, set_seed, rmse, kfold_indices,  # noqa: E402
                   avalia_estrategia, barras_melhorias, barras_pinn, dgrad)
from ex2_peaks import (peaks, gerar_dados, malha, treinar, metricas,  # noqa: E402
                       painel_contorno, LIM, FIGS)

ATIVS = {"ReLU": nn.ReLU, "Tanh": nn.Tanh, "SiLU": nn.SiLU}
LARGURAS = [8, 32, 128]
PROFUNDIDADES = [1, 2, 3]
SEMENTES = [0, 1]
EPOCAS = 3000
LR = 3e-3
N_TREINO_EXTRA = [20, 50, 100, 400]
WDS = [0.0, 1e-4, 1e-3, 1e-2]


def tarefa(args):
    """Treina uma configuração (executada em processo separado)."""
    torch.set_num_threads(1)
    grupo, larg, prof, ativ, wd, ntr, seed = args
    xtr, ytr, xte, yte = gerar_dados() if ntr == 20 else _dados_extra(ntr)
    m = treinar(xtr, ytr, xte, yte, hidden=[larg] * prof, act=ATIVS[ativ],
                epochs=EPOCAS, lr=LR, wd=wd, seed=seed)
    r = metricas(m, xtr, ytr, xte, yte)
    X1, X2, P = malha(60)
    r["Zp"] = m.predict(P).reshape(X1.shape)
    r["perda_teste_min"] = float(np.min(m.test_loss_history))
    return args, r


def _dados_extra(ntr):
    """Mais pontos de treino (extra); o teste continua sendo o mesmo de 10 pontos."""
    xtr, ytr, xte, yte = gerar_dados()
    rng = np.random.default_rng(100 + ntr)
    x = rng.uniform(-LIM, LIM, (ntr, 2))
    return x, peaks(x), xte, yte


def agrega(resultados, chave):
    """Média por configuração (sobre sementes)."""
    d = {}
    for a, r in resultados:
        if chave(a) is not None:
            d.setdefault(chave(a), []).append((a, r))
    out = {}
    for k, lst in d.items():
        out[k] = {m: float(np.mean([r[m] for _, r in lst]))
                  for m in ("params", "rmse_treino", "rmse_teste", "rmse_malha")}
        out[k]["Zp"] = lst[0][1]["Zp"]   # superfície da 1ª semente (para os contornos)
    return out



# =============================================================================
# v2: estudo de estratégias de melhoria  (python ex2_arquiteturas.py melhorias)
# =============================================================================
def melhorias():
    import time
    import pandas as pd
    t0 = time.time()
    torch.set_num_threads(1)
    xtr, ytr, xte, yte = gerar_dados()              # mesmos dados da v1
    X1, X2, P = malha(100)
    yv = peaks(P)

    def avalia(m):
        return dict(rmse_teste=rmse(yte, m.predict(xte)), rmse_malha=rmse(yv, m.predict(P)))

    def treina(seed, ep=3000, lr=3e-3, h=(32, 32), wd=1e-4, lb=300, act=nn.Tanh, sched="cos",
               env=None, x=xtr, y=ytr):
        set_seed(seed)
        m = ANNv2(2, list(h), 1, act, epochs=ep, lr=lr, weight_decay=wd, sched=sched,
                  lbfgs_iters=lb, envelope=env)
        m.fit(x, y)
        return m

    def v1(seed):
        m = treinar(xtr, ytr, xte, yte, seed=seed)  # Tanh 32x2, Adam 3e-3, 5000 ep, wd 1e-4
        return m

    # selecao por validacao cruzada 5-fold no TREINO (teste nunca usado)
    grade = [(h, a) for h in ((16, 16), (32, 32), (64, 64)) for a in ("Tanh", "SiLU", "Gauss")]
    acts = {"Tanh": nn.Tanh, "SiLU": nn.SiLU, "Gauss": Gauss}
    pont = []
    for h, a in grade:
        e = []
        for itr, iva in kfold_indices(len(xtr), 5):
            m = treina(0, ep=1500, lb=100, h=h, act=acts[a], x=xtr[itr], y=ytr[itr])
            e.append(np.mean((ytr[iva] - m.predict(xtr[iva]).ravel()) ** 2))
        pont.append(float(np.sqrt(np.mean(e))))
    k = int(np.argmin(pont))
    h_cv, a_cv = grade[k]
    print("CV 5-fold:", {f"{h}-{a}": round(p, 3) for (h, a), p in zip(grade, pont)}, "->", grade[k])

    env = lambda x: torch.exp(-(x ** 2).sum(1) / (2 * 2.0 ** 2))   # envelope gaussiano (sigma=2)
    S5, S15 = range(5), range(15)
    est = [
        ("v1 (Tanh 32x2, Adam 5000 ep)", "base", v1, S5, False),
        ("lr cosseno", "generica", lambda s: treina(s, lb=0), S5, False),
        ("cosseno + L-BFGS", "generica", lambda s: treina(s), S5, False),
        ("cos+LBFGS + wd 1e-3", "generica", lambda s: treina(s, wd=1e-3), S5, False),
        ("ensemble 5 (cos+LBFGS)", "generica", lambda s: treina(s), S15, True),
        (f"CV 5-fold ({a_cv} {h_cv[0]}x2)", "generica",
         lambda s: treina(s, h=h_cv, act=acts[a_cv]), S5, False),
        ("envelope gaussiano (Tanh)", "conhecimento", lambda s: treina(s, env=env), S5, False),
        ("ativação gaussiana 32x2", "conhecimento",
         lambda s: treina(s, act=Gauss), S5, False),
        ("ensemble 5 ativação gaussiana (v2)", "conhecimento",
         lambda s: treina(s, act=Gauss), S15, True),
    ]
    linhas = []
    for nome, grupo, ctor, sem, ens in est:
        modelos = [ctor(s) for s in sem]
        l = dict(estrategia=nome, grupo=grupo, **avalia_estrategia(modelos, ens, avalia))
        linhas.append(l)
        print(f"{nome:40s} teste {l['rmse_teste_media']:.3f}±{l['rmse_teste_desvio']:.3f}  "
              f"malha {l['rmse_malha_media']:.3f}±{l['rmse_malha_desvio']:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(QUI, "resultados_melhorias.csv"), index=False, float_format="%.5g")
    barras_melhorias(res, ["rmse_teste", "rmse_malha"],
                     ["RMSE de teste (10 pontos)", "RMSE na malha densa 100x100"],
                     os.path.join(FIGS, "ex2_melhorias.png"),
                     "Ex2 (peaks): v1 vs. estratégias de melhoria", log=False)
    print(f"Tempo total: {time.time() - t0:.1f} s")


# =============================================================================
# v3: princípios de PINN  (python ex2_arquiteturas.py pinn)
# =============================================================================
# A peaks NÃO satisfaz uma EDP simples; só há restrições fracas/qualitativas, aplicadas por
# autograd/avaliação em pontos de colocação SEM rótulo (como BC loss e regularização na aula de vigas).
# Simetria: peaks não tem nenhuma (nem par/ímpar em x1 ou x2, nem troca x1<->x2), então não há o que testar.
def _lap(f, xc):
    y = f(xc)
    g = dgrad(y, xc)
    y11 = dgrad(g[:, 0:1], xc)[:, 0:1]
    y22 = dgrad(g[:, 1:2], xc)[:, 1:2]
    return y11 + y22


def _grad(f, xc):
    return dgrad(f(xc), xc)


def _valor(f, xc):             # condição de contorno y = 0 (resíduo = valor da rede)
    return f(xc)


RES2 = {"decay": _valor, "borda": _valor, "lap": _lap, "grad": _grad}
_E2 = {}


def _colloc2(kind):
    r = np.random.default_rng(123)
    if kind == "decay":          # y -> 0 longe da origem: anel 4,5 <= |x|_inf <= 7 (fora do domínio de treino)
        x = r.uniform(-7, 7, (3000, 2))
        x = x[np.abs(x).max(1) >= 4.5][:150]
        return x
    if kind == "borda":          # y ~ 0 na borda |x|_inf = 3 (aproximação: |peaks| <~ 0,3 lá)
        t = r.uniform(-3, 3, 100)
        lado = r.integers(0, 4, 100)
        x = np.where(lado[:, None] < 2, np.stack([t, np.where(lado == 0, -3, 3)], 1),
                     np.stack([np.where(lado == 2, -3, 3), t], 1))
        return x
    return r.uniform(-LIM, LIM, (200, 2))      # lap / grad: dentro do domínio


def _fit2(spec, lam, seed, x, y, ep, lb):
    phys = [(RES2[k], lam, _colloc2(k)) for k in spec["res"]]
    set_seed(seed)
    act = Gauss if spec["act"] == "Gauss" else nn.Tanh
    m = ANNPinn(2, [32, 32], 1, act, epochs=ep, lr=3e-3, weight_decay=1e-4, sched="cos",
                lbfgs_iters=lb)
    m.fit(x, y, phys=phys)
    return m


def _tarefa_cv2(a):
    torch.set_num_threads(1)
    i, j, k = a
    spec, lam = _E2["specs"][i], _E2["grade"][j]
    x, y = _E2["x"], _E2["y"]
    itr, iva = _E2["folds"][k]
    m = _fit2(spec, lam, 0, x[itr], y[itr], 1000, 50)
    return a, float(np.mean((y[iva] - m.predict(x[iva]).ravel()) ** 2))


def _tarefa_final2(a):
    torch.set_num_threads(1)
    i, seed = a
    m = _fit2(_E2["specs"][i], _E2["lam"].get(i, 0.0), seed, _E2["x"], _E2["y"], 3000, 100)
    return a, m


def pinn():
    import time
    import pandas as pd
    from multiprocessing import Pool
    t0 = time.time()
    torch.set_num_threads(1)
    xtr, ytr, xte, yte = gerar_dados()
    X1, X2, P = malha(100)
    yv = peaks(P)

    def avalia(m):
        return dict(rmse_teste=rmse(yte, m.predict(xte)), rmse_malha=rmse(yv, m.predict(P)))

    # nome, grupo, ativação, resíduos, ensemble
    S = [
        ("v1 genérica: Tanh 32x2 cos+LBFGS", "ref", "Tanh", [], False),
        ("v2: ativação gaussiana (rede única)", "ref", "Gauss", [], False),
        ("v2 final: gaussiana + ensemble 5", "ref", "Gauss", [], True),
        ("fraca Tanh: y->0 longe (BC no anel 4,5-7)", "fraca", "Tanh", ["decay"], False),
        ("fraca Tanh: Laplaciano (suavidade)", "fraca", "Tanh", ["lap"], False),
        ("fraca Tanh: decaimento + Laplaciano", "fraca", "Tanh", ["decay", "lap"], False),
        ("fraca Gauss: y->0 longe (BC no anel 4,5-7)", "fraca", "Gauss", ["decay"], False),
        ("fraca Gauss: y~0 na borda do domínio", "fraca", "Gauss", ["borda"], False),
        ("fraca Gauss: Laplaciano (suavidade)", "fraca", "Gauss", ["lap"], False),
        ("fraca Gauss: |grad y|² (suavidade)", "fraca", "Gauss", ["grad"], False),
        ("fraca Gauss: decaimento + Laplaciano", "fraca", "Gauss", ["decay", "lap"], False),
        ("fraca Gauss: decaimento + ensemble 5", "fraca", "Gauss", ["decay"], True),
    ]
    specs = [dict(nome=n, grupo=g, act=a, res=r, ens=e) for n, g, a, r, e in S]
    grade = [1e-3, 1e-1, 10.0]
    folds = kfold_indices(len(xtr), 5)
    _E2.update(specs=specs, grade=grade, x=xtr, y=ytr, folds=folds)

    com_peso = [i for i, s in enumerate(specs) if s["res"]]
    tarefas = [(i, j, k) for i in com_peso for j in range(len(grade)) for k in range(5)]
    with Pool(4) as pool:
        out = pool.map(_tarefa_cv2, tarefas)
    cv = {}
    for (i, j, k), e in out:
        cv.setdefault((i, j), []).append(e)
    lam = {}
    for i in com_peso:
        sc = [float(np.sqrt(np.mean(cv[(i, j)]))) for j in range(len(grade))]
        lam[i] = grade[int(np.argmin(sc))]
        print(f"CV {specs[i]['nome']:46s} RMSE val {[f'{v:.3g}' for v in sc]} -> lambda {lam[i]:g}", flush=True)
    _E2["lam"] = lam
    print(f"CV pronta ({time.time() - t0:.0f}s)", flush=True)

    tarefas = [(i, s) for i, sp in enumerate(specs) for s in range(15 if sp["ens"] else 5)]
    with Pool(4) as pool:
        out = pool.map(_tarefa_final2, tarefas)
    modelos = {}
    for (i, s), m in out:
        modelos.setdefault(i, []).append(m)
    linhas = []
    for i, sp in enumerate(specs):
        ms = modelos[i]
        l = dict(estrategia=sp["nome"], grupo=sp["grupo"], ativacao=sp["act"],
                 residuos="+".join(sp["res"]) or "-", lambda_cv=lam.get(i, 0.0),
                 **avalia_estrategia(ms, sp["ens"], avalia))
        linhas.append(l)
        print(f"{sp['nome']:46s} teste {l['rmse_teste_media']:.3f}±{l['rmse_teste_desvio']:.3f}  "
              f"malha {l['rmse_malha_media']:.3f}±{l['rmse_malha_desvio']:.3f}", flush=True)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(QUI, "resultados_pinn.csv"), index=False, float_format="%.5g")
    barras_pinn(res, ["rmse_teste", "rmse_malha"],
                ["RMSE de teste (10 pontos)", "RMSE na malha densa 100x100"],
                os.path.join(FIGS, "ex2_pinn.png"),
                "Ex2 (peaks): v1/v2 vs. restrições fracas por autograd (5 sementes)", log=False)
    print(f"Tempo total: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    if "pinn" in sys.argv:
        pinn()
        sys.exit(0)
    if "melhorias" in sys.argv:
        melhorias()
        sys.exit(0)
    os.makedirs(FIGS, exist_ok=True)
    tarefas = []
    for ativ in ATIVS:
        for L in LARGURAS:
            for p in PROFUNDIDADES:
                for s in SEMENTES:
                    tarefas.append(("grade", L, p, ativ, 1e-4, 20, s))
    for wd in WDS:                      # weight decay (Tanh 32x2)
        for s in SEMENTES:
            tarefas.append(("wd", 32, 2, "Tanh", wd, 20, s))
    for n in N_TREINO_EXTRA[1:]:        # EXTRA: nº de pontos
        for s in SEMENTES:
            tarefas.append(("npontos", 32, 2, "Tanh", 1e-4, n, s))
    with Pool(4) as pool:
        res = pool.map(tarefa, tarefas)

    # ---------------- CSV
    g_grade = agrega([x for x in res if x[0][0] == "grade"], lambda a: (a[3], a[1], a[2]))
    g_wd = agrega([x for x in res if x[0][0] == "wd"], lambda a: a[4])
    g_n = agrega([x for x in res if x[0][0] == "npontos"], lambda a: a[5])
    g_n[20] = g_wd[1e-4]   # mesma configuração (Tanh 32x2, wd=1e-4, 20 pontos)
    with open(os.path.join(QUI, "resultados_arquiteturas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["grupo", "ativacao", "largura", "profundidade", "weight_decay",
                    "n_treino", "n_parametros", "rmse_treino", "rmse_teste", "rmse_malha"])
        def lin(g, a, r):
            w.writerow([g, a[0], a[1], a[2], a[3], a[4], int(r["params"]),
                        f"{r['rmse_treino']:.4f}", f"{r['rmse_teste']:.4f}", f"{r['rmse_malha']:.4f}"])
        for (at, L, p), r in g_grade.items():
            lin("grade", (at, L, p, 1e-4, 20), r)
        for wd, r in g_wd.items():
            lin("weight_decay", ("Tanh", 32, 2, wd, 20), r)
        for n, r in sorted(g_n.items()):
            lin("extra_npontos", ("Tanh", 32, 2, 1e-4, n), r)
    print("CSV salvo.")
    for (at, L, p), r in g_grade.items():
        print(f"{at:5s} L={L:3d} p={p}  treino {r['rmse_treino']:.3f}  teste {r['rmse_teste']:.3f}  malha {r['rmse_malha']:.3f}")

    # ---------------- Figura 1: mapas de calor largura x profundidade
    fig, axs = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    todos = [r["rmse_malha"] for r in g_grade.values()]
    for ax, at in zip(axs, ATIVS):
        M = np.array([[g_grade[(at, L, p)]["rmse_malha"] for L in LARGURAS] for p in PROFUNDIDADES])
        im = ax.imshow(M, cmap="viridis_r", vmin=min(todos), vmax=max(todos), origin="lower")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w", fontsize=11,
                        bbox=dict(boxstyle="round", fc="k", alpha=0.4, lw=0))
        ax.set_xticks(range(len(LARGURAS)), LARGURAS); ax.set_yticks(range(len(PROFUNDIDADES)), PROFUNDIDADES)
        ax.set_xlabel("largura (neurônios/camada)"); ax.set_ylabel("nº de camadas ocultas")
        ax.set_title(at)
    fig.colorbar(im, ax=axs, shrink=0.9, label="RMSE na malha densa")
    fig.suptitle("Ex. 2: erro de generalização (RMSE na malha) vs. largura, profundidade e ativação")
    fig.savefig(os.path.join(FIGS, "ex2_arq_mapa_rmse.png"), dpi=200); plt.close(fig)

    # ---------------- Figura 2: contornos lado a lado
    X1, X2, P = malha(60)
    Z = peaks(P).reshape(X1.shape)
    xtr = gerar_dados()[0]
    sel = [("Tanh", 8, 1), ("Tanh", 32, 2), ("Tanh", 128, 3),
           ("ReLU", 8, 1), ("ReLU", 32, 2), ("ReLU", 128, 3),
           ("SiLU", 8, 1), ("SiLU", 32, 2), ("SiLU", 128, 3)]
    fig, axs = plt.subplots(3, 4, figsize=(16, 11.5), constrained_layout=True)
    cs = painel_contorno(axs[0, 0], Z, X1, X2, Z.min(), Z.max(), "Verdadeira")
    axs[0, 0].scatter(*xtr.T, c="k", s=18)
    cen = [axs[1, 0], axs[2, 0]]
    for a in cen:
        a.axis("off")
    # linhas = ativação, colunas = tamanho
    for k, (at, L, p) in enumerate(sel):
        i, j = k // 3, k % 3
        ax = axs[i, j + 1]
        r = g_grade[(at, L, p)]
        painel_contorno(ax, r["Zp"], X1, X2, Z.min(), Z.max(),
                        f"{at}, {L}x{p}  (malha {r['rmse_malha']:.2f}, treino {r['rmse_treino']:.3f})")
        ax.scatter(*xtr.T, c="k", s=10)
    axs[1, 0].text(0.5, 0.5, "Linhas: Tanh / ReLU / SiLU\nColunas: 8x1, 32x2, 128x3\n(pontos pretos = treino)",
                   ha="center", va="center", fontsize=11, transform=axs[1, 0].transAxes)
    fig.colorbar(cs, ax=axs[:, :], shrink=0.5, label="y")
    fig.savefig(os.path.join(FIGS, "ex2_arq_contornos.png"), dpi=200); plt.close(fig)

    # ---------------- Figura 3: weight decay
    fig, axs = plt.subplots(1, 5, figsize=(20, 4.3), constrained_layout=True)
    painel_contorno(axs[0], Z, X1, X2, Z.min(), Z.max(), "Verdadeira")
    for ax, wd in zip(axs[1:], WDS):
        r = g_wd[wd]
        painel_contorno(ax, r["Zp"], X1, X2, Z.min(), Z.max(),
                        f"wd={wd:g}: malha {r['rmse_malha']:.2f}, teste {r['rmse_teste']:.2f}, treino {r['rmse_treino']:.3f}")
    for ax in axs:
        ax.scatter(*xtr.T, c="k", s=10)
    fig.suptitle("Ex. 2: efeito do weight decay (Tanh 32x2, 20 pontos)")
    fig.savefig(os.path.join(FIGS, "ex2_arq_wd.png"), dpi=200); plt.close(fig)

    # ---------------- Figura 4: EXTRA nº de pontos
    ns = N_TREINO_EXTRA
    fig, axs = plt.subplots(1, len(ns) + 1, figsize=(20, 4.3), constrained_layout=True)
    painel_contorno(axs[0], Z, X1, X2, Z.min(), Z.max(), "Verdadeira")
    for ax, n in zip(axs[1:], ns):
        r = g_n[n]
        painel_contorno(ax, r["Zp"], X1, X2, Z.min(), Z.max(),
                        f"N={n}: malha {r['rmse_malha']:.3f}, treino {r['rmse_treino']:.3f}")
        x = gerar_dados()[0] if n == 20 else _dados_extra(n)[0]
        ax.scatter(*x.T, c="k", s=6 if n > 50 else 12)
    fig.suptitle("EXTRA (fora do enunciado): efeito do nº de pontos de treino (Tanh 32x2)")
    fig.savefig(os.path.join(FIGS, "ex2_arq_npontos.png"), dpi=200); plt.close(fig)
    print({n: round(g_n[n]["rmse_malha"], 3) for n in ns})
    print({wd: (round(g_wd[wd]["rmse_malha"], 3), round(g_wd[wd]["rmse_teste"], 3)) for wd in WDS})
