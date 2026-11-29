"""
ex3_arquiteturas.py -- Estudo de arquiteturas para o Exercício 3 (Rastrigin).

Objetivo
    Medir o impacto de largura, profundidade e ativação (ReLU/Tanh/SiLU) com os
    30 pontos de treino do enunciado e, como EXPERIMENTO EXTRA (fora do enunciado),
    mostrar que o problema é de subamostragem: com N = 200, 1000 e 4000 pontos
    (rede maior, Tanh 128x3) a função passa a ser recuperada.

Dados
    Os mesmos de ex3_rastrigin.py (30 treino / 20 teste).  2 sementes de inicialização
    por configuração (média).  "RMSE malha" é medido numa malha densa 100x100.
    Referência: RMSE de prever a média de y (desvio-padrão) e da parábola x1^2+x2^2
    (que ignora as oscilações) -- impressos e salvos no CSV como linhas de base.

Saídas (em figs/ e CSV)
    ex3_arq_contornos.png, ex3_arq_mapa_rmse.png, ex3_arq_wd.png,
    ex3_arq_npontos.png (EXTRA), ex3_arq_corte.png (corte 1D em x2=0, EXTRA),
    resultados_arquiteturas.csv

Como rodar:  python ex3_arquiteturas.py   (~2-3 min com 4 núcleos)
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
sys.path.insert(0, os.path.dirname(QUI))
from comum import (ANN, ANNv2, ANNPinn, set_seed, rmse, kfold_indices,  # noqa: E402
                   avalia_estrategia, barras_melhorias, barras_pinn, dgrad)
sys.path.insert(0, QUI)
from ex3_rastrigin import (rastrigin, gerar_dados, malha, treinar, metricas,  # noqa: E402
                       painel_contorno, LIM, FIGS, rmse)

ATIVS = {"ReLU": nn.ReLU, "Tanh": nn.Tanh, "SiLU": nn.SiLU}
LARGURAS = [16, 64, 128]
PROFUNDIDADES = [1, 2, 3]
SEMENTES = [0, 1]
EPOCAS = 3000
LR = 3e-3
N_TREINO_EXTRA = [30, 200, 1000, 4000]
WDS = [0.0, 1e-4, 1e-3, 1e-2]


def tarefa(args):
    """Treina uma configuração (executada em processo separado)."""
    torch.set_num_threads(1)
    grupo, larg, prof, ativ, wd, ntr, seed = args
    xtr, ytr, xte, yte = gerar_dados() if ntr == 30 else _dados_extra(ntr)
    extra = grupo == "npontos"      # experimento extra: rede maior e mais épocas
    m = treinar(xtr, ytr, xte, yte, hidden=[larg] * prof, act=ATIVS[ativ],
                epochs=4000 if extra else EPOCAS, lr=LR, wd=wd, seed=seed)
    r = metricas(m, xtr, ytr, xte, yte)
    X1, X2, P = malha(60)
    r["Zp"] = m.predict(P).reshape(X1.shape)
    g = np.linspace(-LIM, LIM, 500)
    r["corte"] = m.predict(np.column_stack([g, np.zeros_like(g)])).ravel()
    r["perda_teste_min"] = float(np.min(m.test_loss_history))
    return args, r


def _dados_extra(ntr):
    """Mais pontos de treino (extra); o teste continua sendo o mesmo de 10 pontos."""
    xtr, ytr, xte, yte = gerar_dados()
    rng = np.random.default_rng(100 + ntr)
    x = rng.uniform(-LIM, LIM, (ntr, 2))
    return x, rastrigin(x), xte, yte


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
        out[k]["corte"] = lst[0][1]["corte"]
        out[k]["Zp"] = lst[0][1]["Zp"]   # superfície da 1ª semente (para os contornos)
    return out



# =============================================================================
# v2: estudo de estratégias de melhoria  (python ex3_arquiteturas.py melhorias)
# =============================================================================
def parabola(x):
    return (x ** 2).sum(1)


def fourier(w):
    """Features [sin(w x), cos(w x)] por coordenada (4 features)."""
    return lambda x: torch.cat([torch.sin(w * x), torch.cos(w * x)], 1)


def melhorias():
    import time
    import pandas as pd
    t0 = time.time()
    torch.set_num_threads(1)
    xtr, ytr, xte, yte = gerar_dados()              # mesmos dados da v1
    X1, X2, P = malha(100)
    yv = rastrigin(P)

    def avalia(m):
        return dict(rmse_teste=rmse(yte, m.predict(xte)), rmse_malha=rmse(yv, m.predict(P)))

    def treina(seed, ep=3000, lr=3e-3, h=(64, 64), wd=1e-4, lb=300, base=None, w=None,
               x=xtr, y=ytr):
        set_seed(seed)
        kw = dict(feat=fourier(w), feat_dim=4) if w is not None else {}
        m = ANNv2(2, list(h), 1, nn.Tanh, epochs=ep, lr=lr, weight_decay=wd,
                  lbfgs_iters=lb, base=base, **kw)
        m.fit(x, y)
        return m

    def v1(seed):
        return treinar(xtr, ytr, xte, yte, seed=seed)   # Tanh 64x2, Adam 3e-3, 5000 ep

    def cv(grade, **fixo):
        pont = []
        for g in grade:
            e = []
            for itr, iva in kfold_indices(len(xtr), 5):
                m = treina(0, ep=1500, lb=100, x=xtr[itr], y=ytr[itr], **{**fixo, **g})
                e.append(np.mean((ytr[iva] - m.predict(xtr[iva]).ravel()) ** 2))
            pont.append(float(np.sqrt(np.mean(e))))
        return int(np.argmin(pont)), pont

    # CV generica (largura/wd) e CV da frequencia w do modelo hibrido (so no treino)
    g_arq = [dict(h=h, wd=wd) for h in ((32, 32), (64, 64), (128, 128)) for wd in (1e-4, 1e-3)]
    k_a, p_a = cv(g_arq)
    print("CV arquitetura:", [round(p, 2) for p in p_a], "->", g_arq[k_a])
    ws = np.pi * np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    k_w, p_w = cv([dict(w=w) for w in ws], base=parabola, h=(16, 16))
    w_cv = float(ws[k_w])
    print("CV frequencia (x pi):", {round(w / np.pi, 2): round(p, 2) for w, p in zip(ws, p_w)},
          "->", round(w_cv / np.pi, 2), "pi")

    S5, S15 = range(5), range(15)
    est = [
        ("v1 (Tanh 64x2, Adam 5000 ep)", "base", v1, S5, False),
        ("lr cosseno", "generica", lambda s: treina(s, lb=0), S5, False),
        ("cosseno + L-BFGS", "generica", lambda s: treina(s), S5, False),
        ("cos+LBFGS + wd 1e-2", "generica", lambda s: treina(s, wd=1e-2), S5, False),
        ("ensemble 5 (cos+LBFGS)", "generica", lambda s: treina(s), S15, True),
        ("CV 5-fold (largura/wd) + ens. 5", "generica",
         lambda s: treina(s, **g_arq[k_a]), S15, True),
        ("híbrido: parábola + rede", "conhecimento", lambda s: treina(s, base=parabola), S5, False),
        ("features x, sin/cos(pi x) (sem parábola)", "conhecimento",
         lambda s: treina_xf(s), S5, False),
        (f"parábola + Fourier, w por CV ({w_cv / np.pi:.2g}pi)", "conhecimento",
         lambda s: treina(s, h=(16, 16), base=parabola, w=w_cv), S5, False),
        (f"parábola + Fourier, w por CV + ens. 5 (v2)", "conhecimento",
         lambda s: treina(s, h=(16, 16), base=parabola, w=w_cv), S15, True),
        ("parábola + Fourier w=pi dado (oráculo)", "conhecimento",
         lambda s: treina(s, h=(16, 16), base=parabola, w=np.pi), S5, False),
    ]

    def treina_xf(seed):
        set_seed(seed)
        m = ANNv2(2, [64, 64], 1, nn.Tanh, epochs=3000, lr=3e-3, weight_decay=1e-4, lbfgs_iters=300,
                  feat=lambda x: torch.cat([x / 3, torch.sin(np.pi * x), torch.cos(np.pi * x)], 1),
                  feat_dim=6)
        m.fit(xtr, ytr)
        return m

    linhas = []
    for nome, grupo, ctor, sem, ens in est:
        modelos = [ctor(s) for s in sem]
        l = dict(estrategia=nome, grupo=grupo, **avalia_estrategia(modelos, ens, avalia))
        linhas.append(l)
        print(f"{nome:46s} teste {l['rmse_teste_media']:.3f}±{l['rmse_teste_desvio']:.3f}  "
              f"malha {l['rmse_malha_media']:.3f}±{l['rmse_malha_desvio']:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(QUI, "resultados_melhorias.csv"), index=False, float_format="%.5g")
    barras_melhorias(res, ["rmse_teste", "rmse_malha"],
                     ["RMSE de teste (20 pontos)", "RMSE na malha densa 100x100"],
                     os.path.join(FIGS, "ex3_melhorias.png"),
                     "Ex3 (Rastrigin): v1 vs. estratégias de melhoria (linhas de base: constante 15,2; parábola 10,05)")
    print(f"Tempo total: {time.time() - t0:.1f} s")


# =============================================================================
# v3: princípios de PINN  (python ex3_arquiteturas.py pinn)
# =============================================================================
# Rastrigin: y = x1² + x2² - 10 cos(pi x1) - 10 cos(pi x2). Verificação:
#   Δy = 4 + 10 pi² (cos pi x1 + cos pi x2)  e  10(cos pi x1 + cos pi x2) = x1² + x2² - y
#   =>  Δy + pi² y = 4 + pi² (x1² + x2²)    (EDP tipo Helmholtz com fonte conhecida: FORTE)
# Restrições FRACAS/genéricas: separabilidade  ∂²y/∂x1∂x2 = 0  (y = f(x1) + f(x2)), paridade
# y(x1,x2) = y(±x1,±x2) e simetria de troca y(x1,x2) = y(x2,x1).
def _sep(f, xc):
    g = dgrad(f(xc), xc)
    return dgrad(g[:, 0:1], xc)[:, 1:2]


def _helm(f, xc):
    y = f(xc)
    g = dgrad(y, xc)
    lap = dgrad(g[:, 0:1], xc)[:, 0:1] + dgrad(g[:, 1:2], xc)[:, 1:2]
    return lap + np.pi ** 2 * y - 4.0 - np.pi ** 2 * (xc ** 2).sum(1, keepdim=True)


def _par(f, xc):               # paridade em cada coordenada (penalidade branda)
    y = f(xc)
    return torch.cat([y - f(xc * torch.tensor([-1.0, 1.0])), y - f(xc * torch.tensor([1.0, -1.0]))], 1)


def _troca(f, xc):             # simetria x1 <-> x2
    return f(xc) - f(xc[:, [1, 0]])


def _par_troca(f, xc):
    return torch.cat([_par(f, xc), _troca(f, xc)], 1)


RES3 = {"sep": _sep, "helm": _helm, "par": _par, "troca": _troca, "par_troca": _par_troca}
_flip1 = lambda x: x * torch.tensor([-1.0, 1.0])
_flip2 = lambda x: x * torch.tensor([1.0, -1.0])
SYM_PAR = [lambda x: x, _flip1, _flip2, lambda x: -x]
SYM_PAR_TROCA = SYM_PAR + [lambda x: x[:, [1, 0]], lambda x: _flip1(x)[:, [1, 0]],
                           lambda x: _flip2(x)[:, [1, 0]], lambda x: -x[:, [1, 0]]]


class AditivaPinn(ANNPinn):
    """MLP genérica 1-D compartilhada: y = f(x1) + f(x2) (separabilidade DURA; f par opcional)."""

    def __init__(self, hidden, act, even=False, **kw):
        super().__init__(2, hidden, 1, act, feat=lambda x: x[:, :1], feat_dim=1, **kw)
        self.even = even

    def _g(self, xp):
        z = xp / self.x_sc
        t = 0.0
        for i in range(2):
            zi = z[:, i:i + 1]
            t = t + (0.5 * (self.model(zi) + self.model(-zi)) if self.even else self.model(zi))
        return t


_E3 = {}


def _fit3(spec, lam, seed, x, y, ep, lb):
    set_seed(seed)
    kw = dict(epochs=ep, lr=3e-3, weight_decay=1e-4, sched="cos", lbfgs_iters=lb)
    if spec["arq"] == "aditiva":
        m = AditivaPinn([64, 64], nn.Tanh, even=spec.get("even", False), **kw)
    elif spec["arq"] == "v2":
        w = np.pi
        m = ANNPinn(2, [16, 16], 1, nn.Tanh, base=parabola,
                    feat=lambda z: torch.cat([torch.sin(w * z), torch.cos(w * z)], 1), feat_dim=4, **kw)
    else:
        m = ANNPinn(2, [64, 64], 1, nn.Tanh, symm=spec.get("symm"), **kw)
    xc = np.random.default_rng(321).uniform(-LIM, LIM, (250, 2))
    m.fit(x, y, phys=[(RES3[k], lam, xc) for k in spec["res"]])
    return m


def _tarefa_cv3(a):
    torch.set_num_threads(1)
    i, j, k = a
    spec, lam = _E3["specs"][i], _E3["grade"][j]
    x, y = _E3["x"], _E3["y"]
    itr, iva = _E3["folds"][k]
    m = _fit3(spec, lam, 0, x[itr], y[itr], 700, 50)
    return a, float(np.mean((y[iva] - m.predict(x[iva]).ravel()) ** 2))


def _tarefa_final3(a):
    torch.set_num_threads(1)
    i, seed = a
    m = _fit3(_E3["specs"][i], _E3["lam"].get(i, 0.0), seed, _E3["x"], _E3["y"], _E3["ep"], 150)
    return a, (m.predict(_E3["xte"]).ravel(), m.predict(_E3["P"]).ravel())   # (lambdas não são serializáveis)


def pinn():
    import time
    import pandas as pd
    from multiprocessing import Pool
    t0 = time.time()
    torch.set_num_threads(1)
    xtr, ytr, xte, yte = gerar_dados()
    X1, X2, P = malha(100)
    yv = rastrigin(P)

    def avalia(pr):
        return dict(rmse_teste=rmse(yte, pr[0]), rmse_malha=rmse(yv, pr[1]))

    # nome, grupo, arquitetura, resíduos, simetria dura, ensemble, extra
    S = [
        ("v1 genérica: Tanh 64x2 cos+LBFGS", "ref", "mlp", [], None, False, {}),
        ("v2: parábola+Fourier (rede única)", "ref", "v2", [], None, False, {}),
        ("v2 final: parábola+Fourier + ens. 5", "ref", "v2", [], None, True, {}),
        ("fraca: separabilidade ∂²y/∂x1∂x2 = 0", "fraca", "mlp", ["sep"], None, False, {}),
        ("fraca: paridade+troca brandas", "fraca", "mlp", ["par_troca"], None, False, {}),
        ("fraca: separabilidade + paridade/troca", "fraca", "mlp", ["sep", "par_troca"], None, False, {}),
        ("dura: par + troca x1<->x2 (arquitetura)", "estrutural", "mlp", [], SYM_PAR_TROCA, False, {}),
        ("dura: aditiva f(x1)+f(x2) (arquitetura)", "estrutural", "aditiva", [], None, False, {}),
        ("dura: aditiva com f par", "estrutural", "aditiva", [], None, False, dict(even=True)),
        ("forte: EDP Δy + π²y = 4 + π²|x|²", "forte", "mlp", ["helm"], None, False, {}),
        ("forte: EDP + par/troca duras", "forte", "mlp", ["helm"], SYM_PAR_TROCA, False, {}),
    ]
    specs = [dict(nome=n, grupo=g, arq=a, res=r, symm=sy, ens=e, **ex) for n, g, a, r, sy, e, ex in S]
    grade = [1e-2, 1.0, 100.0]
    folds = kfold_indices(len(xtr), 5)
    _E3.update(specs=specs, grade=grade, x=xtr, y=ytr, folds=folds, ep=2000, xte=xte, P=P)

    com_peso = [i for i, s in enumerate(specs) if s["res"]]
    tarefas = [(i, j, k) for i in com_peso for j in range(len(grade)) for k in range(5)]
    with Pool(4) as pool:
        out = pool.map(_tarefa_cv3, tarefas)
    cv = {}
    for (i, j, k), e in out:
        cv.setdefault((i, j), []).append(e)
    lam = {}
    for i in com_peso:
        sc = [float(np.sqrt(np.mean(cv[(i, j)]))) for j in range(len(grade))]
        lam[i] = grade[int(np.argmin(sc))]
        print(f"CV {specs[i]['nome']:46s} RMSE val {[f'{v:.3g}' for v in sc]} -> lambda {lam[i]:g}", flush=True)
    _E3["lam"] = lam
    print(f"CV pronta ({time.time() - t0:.0f}s)", flush=True)

    tarefas = [(i, s) for i, sp in enumerate(specs) for s in range(15 if sp["ens"] else 5)]
    with Pool(4) as pool:
        out = pool.map(_tarefa_final3, tarefas)
    modelos = {}
    for (i, s), m in out:
        modelos.setdefault(i, []).append(m)
    linhas = []
    for i, sp in enumerate(specs):
        ps = modelos[i]
        if sp["ens"]:
            ps = [tuple(np.mean([q[k] for q in ps[j:j + 5]], axis=0) for k in range(2))
                  for j in range(0, len(ps), 5)]
        mets = [avalia(q) for q in ps]
        l = dict(estrategia=sp["nome"], grupo=sp["grupo"], residuos="+".join(sp["res"]) or "-",
                 lambda_cv=lam.get(i, 0.0), n_rep=len(mets), unidade="ensemble" if sp["ens"] else "rede")
        for c in mets[0]:
            v = np.array([q[c] for q in mets])
            l[c + "_media"], l[c + "_desvio"] = float(v.mean()), float(v.std(ddof=1))
        linhas.append(l)
        print(f"{sp['nome']:46s} teste {l['rmse_teste_media']:.3f}±{l['rmse_teste_desvio']:.3f}  "
              f"malha {l['rmse_malha_media']:.3f}±{l['rmse_malha_desvio']:.3f}", flush=True)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(QUI, "resultados_pinn.csv"), index=False, float_format="%.5g")
    barras_pinn(res, ["rmse_teste", "rmse_malha"],
                ["RMSE de teste (20 pontos)", "RMSE na malha densa 100x100 (escala log)"],
                os.path.join(FIGS, "ex3_pinn.png"),
                "Ex3 (Rastrigin): v1/v2 vs. restrições/EDP por autograd (5 sementes; constante 15,2, parábola 10,05)",
                refs={"rmse_malha": [(15.2, "constante"), (10.05, "parábola")]})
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
                    tarefas.append(("grade", L, p, ativ, 1e-4, 30, s))
    for wd in WDS:                      # weight decay (Tanh 64x2)
        for s in SEMENTES:
            tarefas.append(("wd", 64, 2, "Tanh", wd, 30, s))
    for n in N_TREINO_EXTRA:            # EXTRA: nº de pontos (Tanh 128x3)
        for s in SEMENTES:
            tarefas.append(("npontos", 128, 3, "Tanh", 1e-4, n, s))
    with Pool(4) as pool:
        res = pool.map(tarefa, tarefas)

    # ---------------- CSV
    g_grade = agrega([x for x in res if x[0][0] == "grade"], lambda a: (a[3], a[1], a[2]))
    g_wd = agrega([x for x in res if x[0][0] == "wd"], lambda a: a[4])
    g_n = agrega([x for x in res if x[0][0] == "npontos"], lambda a: a[5])
    with open(os.path.join(QUI, "resultados_arquiteturas.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["grupo", "ativacao", "largura", "profundidade", "weight_decay",
                    "n_treino", "n_parametros", "rmse_treino", "rmse_teste", "rmse_malha"])
        def lin(g, a, r):
            w.writerow([g, a[0], a[1], a[2], a[3], a[4], int(r["params"]),
                        f"{r['rmse_treino']:.4f}", f"{r['rmse_teste']:.4f}", f"{r['rmse_malha']:.4f}"])
        for (at, L, p), r in g_grade.items():
            lin("grade", (at, L, p, 1e-4, 30), r)
        for wd, r in g_wd.items():
            lin("weight_decay", ("Tanh", 64, 2, wd, 30), r)
        for n, r in sorted(g_n.items()):
            lin("extra_npontos", ("Tanh", 128, 3, 1e-4, n), r)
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
    fig.suptitle("Ex. 3: erro de generalização (RMSE na malha) vs. largura, profundidade e ativação")
    fig.savefig(os.path.join(FIGS, "ex3_arq_mapa_rmse.png"), dpi=200); plt.close(fig)

    # ---------------- Figura 2: contornos lado a lado
    X1, X2, P = malha(60)
    Z = rastrigin(P).reshape(X1.shape)
    xtr = gerar_dados()[0]
    sel = [("Tanh", 16, 1), ("Tanh", 64, 2), ("Tanh", 128, 3),
           ("ReLU", 16, 1), ("ReLU", 64, 2), ("ReLU", 128, 3),
           ("SiLU", 16, 1), ("SiLU", 64, 2), ("SiLU", 128, 3)]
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
    axs[1, 0].text(0.5, 0.5, "Linhas: Tanh / ReLU / SiLU\nColunas: 16x1, 64x2, 128x3\n(pontos pretos = treino)",
                   ha="center", va="center", fontsize=11, transform=axs[1, 0].transAxes)
    fig.colorbar(cs, ax=axs[:, :], shrink=0.5, label="y")
    fig.savefig(os.path.join(FIGS, "ex3_arq_contornos.png"), dpi=200); plt.close(fig)

    # ---------------- Figura 3: weight decay
    fig, axs = plt.subplots(1, 5, figsize=(20, 4.3), constrained_layout=True)
    painel_contorno(axs[0], Z, X1, X2, Z.min(), Z.max(), "Verdadeira")
    for ax, wd in zip(axs[1:], WDS):
        r = g_wd[wd]
        painel_contorno(ax, r["Zp"], X1, X2, Z.min(), Z.max(),
                        f"wd={wd:g}: malha {r['rmse_malha']:.2f}, teste {r['rmse_teste']:.2f}, treino {r['rmse_treino']:.3f}")
    for ax in axs:
        ax.scatter(*xtr.T, c="k", s=10)
    fig.suptitle("Ex. 3: efeito do weight decay (Tanh 64x2, 30 pontos)")
    fig.savefig(os.path.join(FIGS, "ex3_arq_wd.png"), dpi=200); plt.close(fig)

    # ---------------- Figura 4: EXTRA nº de pontos
    ns = N_TREINO_EXTRA
    fig, axs = plt.subplots(1, len(ns) + 1, figsize=(20, 4.3), constrained_layout=True)
    painel_contorno(axs[0], Z, X1, X2, Z.min(), Z.max(), "Verdadeira")
    for ax, n in zip(axs[1:], ns):
        r = g_n[n]
        painel_contorno(ax, r["Zp"], X1, X2, Z.min(), Z.max(),
                        f"N={n}: malha {r['rmse_malha']:.3f}, treino {r['rmse_treino']:.3f}")
        x = gerar_dados()[0] if n == 30 else _dados_extra(n)[0]
        ax.scatter(*x.T, c="k", s=6 if n > 50 else 12)
    fig.suptitle("EXTRA (fora do enunciado): efeito do nº de pontos de treino (Tanh 128x3, 4000 épocas)")
    fig.savefig(os.path.join(FIGS, "ex3_arq_npontos.png"), dpi=200); plt.close(fig)
    print({n: round(g_n[n]["rmse_malha"], 3) for n in ns})
    print({wd: (round(g_wd[wd]["rmse_malha"], 3), round(g_wd[wd]["rmse_teste"], 3)) for wd in WDS})

    # ---------------- Figura 5: corte 1D em x2 = 0 (EXTRA)
    g = np.linspace(-LIM, LIM, 500)
    yc = rastrigin(np.column_stack([g, np.zeros_like(g)]))
    fig, axs = plt.subplots(2, 2, figsize=(14, 7.5), constrained_layout=True, sharex=True, sharey=True)
    for ax, n in zip(axs.ravel(), ns):
        ax.plot(g, yc, "k", lw=1.5, label="verdadeira")
        ax.plot(g, g_n[n]["corte"], "tab:red", lw=1.5, label="rede")
        x = gerar_dados()[0] if n == 30 else _dados_extra(n)[0]
        faixa = np.abs(x[:, 1]) < 0.5 if n <= 200 else np.abs(x[:, 1]) < 0.1
        ax.scatter(x[faixa, 0], rastrigin(x[faixa]), c="b", s=18, zorder=3,
                   label=f"treino com |$x_2$|<{0.5 if n <= 200 else 0.1}")
        ax.set_title(f"N = {n}  (RMSE malha {g_n[n]['rmse_malha']:.2f})")
        ax.set_xlabel("$x_1$"); ax.set_ylabel("y"); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper center")
    fig.suptitle("EXTRA: corte da função em $x_2=0$ -- 5 períodos de oscilação por eixo")
    fig.savefig(os.path.join(FIGS, "ex3_arq_corte.png"), dpi=200); plt.close(fig)

    # ---------------- Linhas de base
    X1b, X2b, Pb = malha(100)
    yb = rastrigin(Pb)
    print("RMSE de prever a média:", round(float(np.std(yb)), 3),
          "| parábola x1^2+x2^2:", round(rmse(yb, Pb[:, 0] ** 2 + Pb[:, 1] ** 2), 3))
