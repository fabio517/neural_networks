"""
ex1_arquiteturas.py -- Exercício 1: estudo da influência da arquitetura em y = x^3.

Objetivo
    Comparar, de forma controlada, como a largura (neurônios por camada), a
    profundidade (nº de camadas ocultas) e a função de ativação afetam o ajuste
    e, principalmente, a extrapolação para x em [-6, 6] (treino só em [-4, 4]).

Dados
    Os mesmos do ex1_cubica.py: 10 pontos de treino e 5 de teste com
    x ~ U[-4, 4], y = x^3, sem ruído. Todas as configurações usam exatamente
    os mesmos dados, para que a comparação seja justa.

Configurações (7 no total, cada uma com 3 sementes de inicialização)
    Largura   (profundidade 1, SiLU)  : [8], [32], [128]
    Profundid. (largura 32, SiLU)     : [32], [32, 32], [32, 32, 32]
    Ativação  ([32, 32])              : ReLU, Tanh, SiLU
    A configuração [32, 32] com SiLU é o baseline e aparece uma única vez.

Métricas (em unidades físicas, médias e desvios sobre as 3 sementes)
    * RMSE de treino, RMSE de teste e RMSE em [-6, 6] (grade de 801 pontos).
    * Nº de parâmetros treináveis.

Saídas
    * ex1/resultados_arquiteturas.csv (uma linha por configuração única;
      a coluna "grupo" lista em quais eixos de estudo ela aparece)
    * ex1/figs/ex1_estudo_arquitetura.png (3 painéis, um por eixo de estudo,
      com as curvas previstas da semente 0 e a região de extrapolação sombreada)

Como rodar
    python ex1/ex1_arquiteturas.py
    Tempo esperado: poucos minutos em CPU (épocas reduzidas para 3000).
"""
import csv
import os
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")  # gera PNG sem janela gráfica
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

# Importa comum.py, que fica na pasta pai de ex1/ (projeto1/)
PASTA_EX = os.path.dirname(os.path.abspath(__file__))
PASTA_PAI = os.path.dirname(PASTA_EX)
sys.path.insert(0, PASTA_PAI)
from comum import (ANN, ANNv2, ANNPinn, Ensemble, kfold_indices, count_parameters, rmse,  # noqa: E402
                   set_seed, dgrad, barras_pinn)

# ----------------------------------------------------------------- parâmetros
SEMENTE_DADOS = 0                 # semente dos dados (fixa para todas as configs)
SEMENTES_INIT = [0, 1, 2]         # sementes de inicialização da rede
N_TREINO, N_TESTE = 10, 5
INTERVALO_DADOS = (-4.0, 4.0)
INTERVALO_PLOT = (-6.0, 6.0)
EPOCHS = 3000
LR = 1e-3
DPI = 200
PASTA_FIGS = os.path.join(PASTA_EX, "figs")
CAMINHO_CSV = os.path.join(PASTA_EX, "resultados_arquiteturas.csv")

# Configurações: (grupo, rótulo, camadas ocultas, ativação)
CONFIGS = [
    ("largura", "[8]", [8], nn.SiLU),
    ("largura", "[32]", [32], nn.SiLU),
    ("largura", "[128]", [128], nn.SiLU),
    ("profundidade", "[32]", [32], nn.SiLU),
    ("profundidade", "[32, 32]", [32, 32], nn.SiLU),       # baseline
    ("profundidade", "[32, 32, 32]", [32, 32, 32], nn.SiLU),
    ("ativacao", "[32, 32] ReLU", [32, 32], nn.ReLU),
    ("ativacao", "[32, 32] Tanh", [32, 32], nn.Tanh),
    ("ativacao", "[32, 32] SiLU", [32, 32], nn.SiLU),       # baseline (mesmo modelo)
]
# O baseline aparece em mais de um grupo: é treinado uma única vez e reaproveitado.
GRUPOS = ["largura", "profundidade", "ativacao"]
TITULOS = {"largura": "Largura (1 camada oculta, SiLU)",
           "profundidade": "Profundidade (largura 32, SiLU)",
           "ativacao": "Ativação ([32, 32])"}


def f(x):
    """Função original y = x^3."""
    return x ** 3


def gerar_dados():
    """Gera os mesmos pontos de treino e teste do ex1_cubica.py."""
    rng = np.random.default_rng(SEMENTE_DADOS)
    x_tr = rng.uniform(*INTERVALO_DADOS, N_TREINO)
    x_te = rng.uniform(*INTERVALO_DADOS, N_TESTE)
    return x_tr, f(x_tr), x_te, f(x_te)


def treinar(hidden, ativacao, semente, dados):
    """Treina uma ANN com a semente indicada e devolve o modelo e suas métricas."""
    x_tr, y_tr, x_te, y_te = dados
    set_seed(semente)
    modelo = ANN(input_dim=1, hidden_layers=hidden, output_dim=1,
                 activation=ativacao, epochs=EPOCHS, lr=LR)
    modelo.fit(x_tr, y_tr, x_te, y_te, verbose=False)

    x_plot = np.linspace(*INTERVALO_PLOT, 801)
    y_plot = modelo.predict(x_plot).ravel()
    metricas = {
        "n_parametros": count_parameters(modelo),
        "rmse_treino": rmse(modelo.predict(x_tr), y_tr),
        "rmse_teste": rmse(modelo.predict(x_te), y_te),
        "rmse_plot": rmse(y_plot, f(x_plot)),
    }
    return modelo, metricas, x_plot, y_plot


def media_desvio(valores):
    """Média e desvio padrão amostral de uma lista de números."""
    return float(np.mean(valores)), float(np.std(valores, ddof=1))


def main():
    inicio = time.time()
    os.makedirs(PASTA_FIGS, exist_ok=True)
    dados = gerar_dados()
    x_tr, y_tr, x_te, y_te = dados

    # Treina cada configuração com 3 sementes; guarda as curvas da semente 0.
    cache = {}           # (hidden, ativação) -> execuções (uma por semente)
    resultados = []      # uma linha por configuração ÚNICA (para o CSV)
    for grupo, rotulo, hidden, ativ in CONFIGS:
        chave = (tuple(hidden), ativ.__name__)
        if chave in cache:
            continue     # já treinada (baseline aparece em mais de um grupo)
        cache[chave] = [treinar(hidden, ativ, s, dados) for s in SEMENTES_INIT]
        mets = [e[1] for e in cache[chave]]
        grupos = [g for g, _, h, a in CONFIGS if (tuple(h), a.__name__) == chave]
        linha = {
            "grupo": ";".join(grupos),
            "configuracao": rotulo,
            "ativacao": ativ.__name__,
            "n_parametros": mets[0]["n_parametros"],
        }
        for chave in ["rmse_treino", "rmse_teste", "rmse_plot"]:
            m, d = media_desvio([x[chave] for x in mets])
            linha[f"{chave}_media"] = m
            linha[f"{chave}_desvio"] = d
        resultados.append(linha)
        print(f"{grupo:13s} {rotulo:18s} params={linha['n_parametros']:6d}  "
              f"RMSE tr={linha['rmse_treino_media']:.3f}  "
              f"te={linha['rmse_teste_media']:.3f}  "
              f"[-6,6]={linha['rmse_plot_media']:.2f} "
              f"(±{linha['rmse_plot_desvio']:.2f})")

    # CSV
    campos = ["grupo", "configuracao", "ativacao", "n_parametros",
              "rmse_treino_media", "rmse_treino_desvio",
              "rmse_teste_media", "rmse_teste_desvio",
              "rmse_plot_media", "rmse_plot_desvio"]
    with open(CAMINHO_CSV, "w", newline="", encoding="utf-8") as arq:
        escritor = csv.DictWriter(arq, fieldnames=campos)
        escritor.writeheader()
        for linha in resultados:
            escritor.writerow({c: (round(linha[c], 6) if isinstance(linha[c], float) else linha[c])
                               for c in campos})
    print(f"\nCSV salvo em: {CAMINHO_CSV}")

    # Figura: 3 painéis lado a lado (um por eixo de estudo)
    fig, eixos = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    x_ref = np.linspace(*INTERVALO_PLOT, 801)
    cores = ["tab:purple", "tab:orange", "tab:blue"]
    for ax, grupo in zip(eixos, GRUPOS):
        ax.axvspan(INTERVALO_PLOT[0], INTERVALO_DADOS[0], color="orange", alpha=0.12)
        ax.axvspan(INTERVALO_DADOS[1], INTERVALO_PLOT[1], color="orange", alpha=0.12)
        ax.plot(x_ref, f(x_ref), "k--", lw=1.3, label=r"original $x^3$")
        ax.scatter(x_tr, y_tr, color="tab:green", s=30, zorder=3, label="treino")
        ax.scatter(x_te, y_te, color="tab:red", marker="^", s=40, zorder=3, label="teste")
        grupo_cfgs = [c for c in CONFIGS if c[0] == grupo]
        for (_, rotulo, hidden, ativ), cor in zip(grupo_cfgs, cores):
            _, _, xp, yp = cache[(tuple(hidden), ativ.__name__)][0]  # semente 0
            ax.plot(xp, yp, color=cor, lw=2, label=f"previsão {rotulo}")
        ax.set_xlim(*INTERVALO_PLOT)
        ax.set_ylim(-260, 260)
        ax.set_title(TITULOS[grupo])
        ax.set_xlabel("x")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)
    eixos[0].set_ylabel("y")
    fig.suptitle("Estudo de arquitetura: previsões (semente 0); "
                 "região laranja = extrapolação", fontsize=13)
    fig.tight_layout()
    caminho_fig = os.path.join(PASTA_FIGS, "ex1_estudo_arquitetura.png")
    fig.savefig(caminho_fig, dpi=DPI)
    plt.close(fig)
    print(f"Figura salva em: {caminho_fig}")
    print(f"Tempo total: {time.time() - inicio:.1f} s")


# =============================================================================
# v2: estudo de estratégias de melhoria  (python ex1_arquiteturas.py melhorias)
# =============================================================================
def _avalia(modelo, dados, x_plot):
    x_tr, y_tr, x_te, y_te = dados
    yp = modelo.predict(x_plot).ravel()
    fora = np.abs(x_plot) > INTERVALO_DADOS[1]
    return dict(rmse_teste=rmse(y_te, modelo.predict(x_te)),
                rmse_plot=rmse(yp, f(x_plot)),
                rmse_extrap=rmse(yp[fora], f(x_plot[fora])))


def _cv_loo(dados, grade, odd, epochs=1500, lbfgs=150):
    """Escolhe a configuracao por leave-one-out no TREINO (o teste nunca e usado)."""
    x_tr, y_tr = dados[0], dados[1]
    pontuacao = []
    for (h, wd) in grade:
        erros = []
        for itr, iva in kfold_indices(len(x_tr), len(x_tr)):
            set_seed(0)
            m = ANNv2(1, h, 1, nn.SiLU, epochs=epochs, lr=3e-3, weight_decay=wd,
                      lbfgs_iters=lbfgs, odd=odd)
            m.fit(x_tr[itr], y_tr[itr])
            erros.append(rmse(y_tr[iva], m.predict(x_tr[iva])) ** 2)
        pontuacao.append(float(np.sqrt(np.mean(erros))))
    k = int(np.argmin(pontuacao))
    return grade[k], pontuacao


def melhorias():
    import pandas as pd
    t0 = time.time()
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEMENTE_DADOS)
    x_tr = rng.uniform(*INTERVALO_DADOS, N_TREINO)
    x_te = rng.uniform(*INTERVALO_DADOS, N_TESTE)
    dados = (x_tr, f(x_tr), x_te, f(x_te))            # mesmos dados da v1
    x_plot = np.linspace(*INTERVALO_PLOT, 801)

    def treina(seed, ep=3000, lr=3e-3, h=(32, 32), wd=0.0, lb=300, odd=False, sched="cos",
               act=nn.SiLU):
        set_seed(seed)
        m = ANNv2(1, list(h), 1, act, epochs=ep, lr=lr, weight_decay=wd, sched=sched,
                  lbfgs_iters=lb, odd=odd)
        m.fit(dados[0], dados[1], dados[2], dados[3])
        return m

    def v1(seed):
        set_seed(seed)
        m = ANN(1, [32, 32], 1, nn.SiLU, epochs=5000, lr=1e-3)
        m.fit(dados[0], dados[1], dados[2], dados[3], verbose=False)
        return m

    # selecao por leave-one-out (so no treino)
    grade = [((32, 32), 0.0), ((32, 32, 32), 0.0), ((32, 32), 1e-3), ((32, 32, 32), 1e-3)]
    cfg_g, sc_g = _cv_loo(dados, grade, odd=False)
    cfg_o, sc_o = _cv_loo(dados, grade, odd=True)
    print("LOO generico:", [round(s, 3) for s in sc_g], "->", cfg_g)
    print("LOO impar   :", [round(s, 3) for s in sc_o], "->", cfg_o)

    S5, S15 = range(5), range(15)
    estrategias = [   # (nome, grupo, construtor(seed), nº de sementes, ensemble?)
        ("v1 (Adam 1e-3, 5000 ep)", "base", v1, S5, False),
        ("lr cosseno", "generica", lambda s: treina(s, lb=0), S5, False),
        ("cosseno + L-BFGS", "generica", lambda s: treina(s), S5, False),
        ("cos+LBFGS + weight decay 1e-3", "generica", lambda s: treina(s, wd=1e-3), S5, False),
        ("cos+LBFGS, 10000 ep", "generica", lambda s: treina(s, ep=10000), S5, False),
        ("cos+LBFGS + CV (LOO)", "generica",
         lambda s: treina(s, h=cfg_g[0], wd=cfg_g[1]), S5, False),
        ("ensemble 5 (cos+LBFGS)", "generica", lambda s: treina(s), S15, True),
        ("ensemble 5 + CV (LOO)", "generica",
         lambda s: treina(s, h=cfg_g[0], wd=cfg_g[1]), S15, True),
        ("simetria impar", "conhecimento", lambda s: treina(s, odd=True), S5, False),
        ("simetria impar + CV (LOO)", "conhecimento",
         lambda s: treina(s, h=cfg_o[0], wd=cfg_o[1], odd=True), S5, False),
        ("impar + CV + ensemble 5 (v2)", "conhecimento",
         lambda s: treina(s, h=cfg_o[0], wd=cfg_o[1], odd=True), S15, True),
    ]
    linhas, cache = [], {}
    for nome, grupo, ctor, sementes, ens in estrategias:
        chave = (nome.split(" (")[0], ens)
        modelos = [ctor(s) for s in sementes]
        if ens:
            grupos = [modelos[i:i + 5] for i in range(0, len(modelos), 5)]
            mets = [_avalia(Ensemble(g), dados, x_plot) for g in grupos]
        else:
            mets = [_avalia(m, dados, x_plot) for m in modelos]
        df = pd.DataFrame(mets)
        linha = dict(estrategia=nome, grupo=grupo, n_rep=len(mets), unidade="ensemble" if ens else "rede")
        for c in df.columns:
            linha[c + "_media"], linha[c + "_desvio"] = df[c].mean(), df[c].std(ddof=1)
        linhas.append(linha)
        print(f"{nome:34s} teste {linha['rmse_teste_media']:.3f}±{linha['rmse_teste_desvio']:.3f}  "
              f"[-6,6] {linha['rmse_plot_media']:.2f}±{linha['rmse_plot_desvio']:.2f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(PASTA_EX, "resultados_melhorias.csv"), index=False, float_format="%.5g")

    cores = {"base": "gray", "generica": "tab:blue", "conhecimento": "tab:orange"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for a, (c, tit) in zip(ax, [("rmse_teste", "RMSE de teste (5 pontos)"),
                                ("rmse_plot", "RMSE em [-6, 6] (inclui extrapolação)")]):
        y = np.arange(len(res))[::-1]
        a.barh(y, res[c + "_media"], xerr=res[c + "_desvio"], capsize=3,
               color=[cores[g] for g in res.grupo])
        a.set_yticks(y); a.set_yticklabels(res.estrategia, fontsize=8)
        a.set_xscale("log"); a.set_title(tit); a.grid(alpha=0.3, axis="x", which="both")
        a.set_xlabel("RMSE (média ± desvio entre sementes/ensembles, escala log)")
    from matplotlib.patches import Patch
    ax[1].legend(handles=[Patch(color=cores["base"], label="v1"),
                          Patch(color=cores["generica"], label="genérica (treino/ensemble/CV)"),
                          Patch(color=cores["conhecimento"], label="usa conhecimento da função")],
                 loc="lower left", fontsize=8)
    fig.suptitle("Ex1 (y=x³): v1 vs. estratégias de melhoria")
    fig.savefig(os.path.join(PASTA_FIGS, "ex1_melhorias.png"), dpi=DPI)
    plt.close(fig)
    print(f"Tempo total: {time.time() - t0:.1f} s")


# =============================================================================
# v3: princípios de PINN  (python ex1_arquiteturas.py pinn)
# =============================================================================
# "Física" aqui = uma EDO que a função satisfaz (conhecimento prévio da função!), aplicada por
# autograd em pontos de colocação SEM rótulo (como loss2/loss3/BC da aula de vigas).
def _derivs(f, xc, n):
    ds = [f(xc)]
    for _ in range(n):
        ds.append(dgrad(ds[-1], xc))
    return ds


def res_euler(f, xc):          # x y' - 3 y = 0  (homogeneidade de grau 3; y = c x^3)
    y, y1 = _derivs(f, xc, 1)
    return xc * y1 - 3 * y


def res_d3(f, xc):             # y''' = 6  (y = x^3 + polinômio de grau <= 2)
    return _derivs(f, xc, 3)[3] - 6.0


def res_d4(f, xc):             # y'''' = 0  (polinômio de grau <= 3; só "suavidade polinomial")
    return _derivs(f, xc, 4)[4]


def res_curv(f, xc):           # y'' = 0  (regularização de curvatura genérica, tipo Tikhonov)
    return _derivs(f, xc, 2)[2]


RES1 = {"euler": res_euler, "d3": res_d3, "d4": res_d4, "curv": res_curv}
_E1 = {}                        # estado compartilhado com os processos filhos (fork)


def _fit1(spec, lam, seed, x, y, ep, lb):
    """Treina uma rede SiLU 32x3 com os termos de resíduo de `spec` (peso lam)."""
    xc_all = np.linspace(-6, 6, 50)
    xc_in = np.linspace(-4, 4, 34)
    phys = [(RES1[k], lam, xc_in if spec.get("colloc") == "dentro" else xc_all) for k in spec["res"]]
    set_seed(seed)
    m = ANNPinn(1, [32, 32, 32], 1, nn.SiLU, epochs=ep, lr=3e-3, sched="cos",
                lbfgs_iters=lb, odd=spec.get("odd", False))
    m.fit(x, y, phys=phys)
    return m


def _tarefa_cv1(a):
    torch.set_num_threads(1)
    i, j, k = a
    spec, lam = _E1["specs"][i], _E1["grade"][j]
    x, y = _E1["x"], _E1["y"]
    itr, iva = _E1["folds"][k]
    m = _fit1(spec, lam, 0, x[itr], y[itr], 600, 60)
    return a, float(np.mean((y[iva] - m.predict(x[iva]).ravel()) ** 2))


def _tarefa_final1(a):
    torch.set_num_threads(1)
    i, seed = a
    spec = _E1["specs"][i]
    ep, lb = 3000, 300
    m = _fit1(spec, _E1["lam"].get(i, 0.0), seed, _E1["x"], _E1["y"], ep, lb)
    return a, m


def pinn():
    import pandas as pd
    from multiprocessing import Pool
    t0 = time.time()
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEMENTE_DADOS)
    x_tr = rng.uniform(*INTERVALO_DADOS, N_TREINO)
    x_te = rng.uniform(*INTERVALO_DADOS, N_TESTE)
    dados = (x_tr, f(x_tr), x_te, f(x_te))                 # mesmos dados da v1/v2
    x_plot = np.linspace(*INTERVALO_PLOT, 801)

    # nome, grupo, termos de resíduo, odd, colloc, ensemble
    S = [
        ("v1 genérica: cos+LBFGS 32x3 (sem simetria)", "ref", [], False, None, False),
        ("v2: ímpar + L-BFGS (rede única)", "ref", [], True, None, False),
        ("v2 final: ímpar + ensemble 5", "ref", [], True, None, True),
        ("fraca: y'' (curvatura, Tikhonov)", "fraca", ["curv"], False, None, False),
        ("fraca: y'''' = 0 (grau polinomial <= 3)", "fraca", ["d4"], False, None, False),
        ("forte: y''' = 6", "forte", ["d3"], False, None, False),
        ("forte: Euler x y' - 3y = 0", "forte", ["euler"], False, None, False),
        ("forte: Euler, colocação só em [-4,4]", "forte", ["euler"], False, "dentro", False),
        ("forte: Euler + y''' = 6", "forte", ["euler", "d3"], False, None, False),
        ("forte: Euler + ímpar", "forte", ["euler"], True, None, False),
    ]
    specs = [dict(nome=n, grupo=g, res=r, odd=o, colloc=c, ens=e) for n, g, r, o, c, e in S]
    grade = [1e-2, 1.0, 100.0]
    folds = kfold_indices(len(x_tr), 5)
    _E1.update(specs=specs, grade=grade, x=x_tr, y=dados[1], folds=folds)

    # --- seleção do peso lambda por CV 5-fold SÓ no treino (o teste nunca é usado)
    com_peso = [i for i, s in enumerate(specs) if s["res"]]
    tarefas = [(i, j, k) for i in com_peso for j in range(len(grade)) for k in range(5)]
    with Pool(4) as pool:
        out = pool.map(_tarefa_cv1, tarefas)
    cv = {}
    for (i, j, k), e in out:
        cv.setdefault((i, j), []).append(e)
    lam = {}
    for i in com_peso:
        sc = [float(np.sqrt(np.mean(cv[(i, j)]))) for j in range(len(grade))]
        lam[i] = grade[int(np.argmin(sc))]
        print(f"CV {specs[i]['nome']:46s} RMSE val por lambda {[f'{v:.2g}' for v in sc]} -> {lam[i]:g}",
              flush=True)
    _E1["lam"] = lam
    print(f"CV pronta ({time.time() - t0:.0f}s)", flush=True)

    # --- treino final: 5 sementes (rede única) ou 15 sementes (3 ensembles de 5)
    tarefas = [(i, s) for i, sp in enumerate(specs) for s in range(15 if sp["ens"] else 5)]
    with Pool(4) as pool:
        out = pool.map(_tarefa_final1, tarefas)
    modelos = {}
    for (i, s), m in out:
        modelos.setdefault(i, []).append(m)

    linhas, curvas = [], {}
    for i, sp in enumerate(specs):
        ms = modelos[i]
        if sp["ens"]:
            unidades = [Ensemble(ms[j:j + 5]) for j in range(0, len(ms), 5)]
        else:
            unidades = ms
        mets = pd.DataFrame([_avalia(u, dados, x_plot) for u in unidades])
        l = dict(estrategia=sp["nome"], grupo=sp["grupo"], residuos="+".join(sp["res"]) or "-",
                 lambda_cv=lam.get(i, 0.0), n_rep=len(unidades),
                 unidade="ensemble" if sp["ens"] else "rede")
        for c in mets.columns:
            l[c + "_media"], l[c + "_desvio"] = mets[c].mean(), mets[c].std(ddof=1)
        linhas.append(l)
        curvas[i] = unidades[0].predict(x_plot).ravel()
        print(f"{sp['nome']:46s} teste {l['rmse_teste_media']:.4f}±{l['rmse_teste_desvio']:.4f}  "
              f"[-6,6] {l['rmse_plot_media']:.3f}±{l['rmse_plot_desvio']:.3f}  "
              f"extrap {l['rmse_extrap_media']:.3f}", flush=True)
    res = pd.DataFrame(linhas)
    res.to_csv(os.path.join(PASTA_EX, "resultados_pinn.csv"), index=False, float_format="%.5g")

    barras_pinn(res, ["rmse_teste", "rmse_plot"],
                ["RMSE de teste (5 pontos)", "RMSE em [-6, 6] (inclui extrapolação)"],
                os.path.join(PASTA_FIGS, "ex1_pinn.png"),
                "Ex1 (y=x³): v1/v2 vs. perdas físicas por autograd (5 sementes; log)")

    # --- extrapolação em [-6, 6] com/sem PINN (semente 0 / 1º ensemble)
    esc = [0, 2, 3, 4, 5, 6, 9]
    cor = {"ref": ["#7f7f7f", "#333333"], "fraca": ["#0072B2", "#56B4E9"],
           "forte": ["#D55E00", "#CC79A7", "#E69F00"]}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    for a in ax:
        a.axvspan(-6, -4, color="orange", alpha=0.12)
        a.axvspan(4, 6, color="orange", alpha=0.12, label="extrapolação")
    ax[0].plot(x_plot, f(x_plot), "k--", lw=1.6, label=r"verdade $x^3$")
    ax[0].scatter(x_tr, f(x_tr), c="tab:green", s=35, zorder=5, label="treino (10)")
    ax[0].scatter(x_te, f(x_te), c="tab:red", marker="^", s=40, zorder=5, label="teste (5)")
    cont = {}
    estilos = ["-", "--", "-."]
    for i in esc:
        g = specs[i]["grupo"]
        k = cont.get(g, 0)
        cont[g] = k + 1
        c = cor[g][k % len(cor[g])]
        ax[0].plot(x_plot, curvas[i], color=c, lw=1.8, ls=estilos[k % 3], label=specs[i]["nome"])
        ax[1].semilogy(x_plot, np.abs(curvas[i] - f(x_plot)) + 1e-8, color=c, lw=1.6, ls=estilos[k % 3])
    ax[0].set_ylim(-260, 260)
    ax[0].set_title("Extrapolação em [-6, 6] (semente 0)")
    ax[1].set_title("Erro absoluto |ŷ - x³| (escala log)")
    ax[1].set_ylim(1e-6, 1e2)
    for a in ax:
        a.set_xlabel("x")
        a.grid(alpha=0.3, which="both")
    ax[0].set_ylabel("y")
    ax[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Ex1: com e sem perdas físicas (EDO por autograd em pontos de colocação)")
    fig.savefig(os.path.join(PASTA_FIGS, "ex1_pinn_extrapolacao.png"), dpi=DPI)
    plt.close(fig)
    print(f"Tempo total: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    if "pinn" in sys.argv:
        pinn()
    elif "melhorias" in sys.argv:
        melhorias()
    else:
        main()
