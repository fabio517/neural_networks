"""
figuras_ex4.py -- Figuras de publicação do Exercício 4 (densidade do CO2 perto do ponto crítico)
=================================================================================================

Gera, no estilo único do relatório (../estilo.py), as figuras do Ex. 4 em
projeto1_final/figs/ (PDF vetorial para o LaTeX + PNG de pré-visualização):

    ex4_dados                  mapa rho(T,P) com isócoras, saturação e regiões; cortes rho(T)
    ex4_coordenadas            (t,p) -> (R, Theta'): diagrama do corte + "escada em caracol"
    ex4_helice_3d              superfície 3D do modelo final (v3) no disco R <= 0,75
    ex4_comparacao_superficies mapas do |erro|: MLP(T,P) | v1 | final, colorbar comum (log)
    ex4_salto                  corte a 7,21 MPa através da saturação + zoom com a versão suavizada
    ex4_ponto_critico          dispersão angular de rho vs R (log-log): R^beta força rho -> rho_c
    ex4_evolucao               v1 -> L-BFGS -> (cos, sin) -> monotonia (-> ensemble) -> BC S-W
    ex4_comparacao_justa       (T,P) x (R,Theta') com o MESMO protocolo
    ex4_pinn                   estratégias PINN da v3: RMSE + métricas físicas
    ex4_perdas                 curvas de treino/teste (Adam -> L-BFGS) da v1 e do final
    ex4_superficie_original    superfície 3D dos dados (degrau na saturação), duas vistas
    ex4_superficie_predita     superfície 3D do final (malha fina), mesmas vistas e escala
    ex4_superficies_lado_a_lado  dados | MLP(T,P) | v1 | final na janela da saturação (degrau de perfil)
    ex4_vistas_cortes          isotermas e isóbaras do final + dados (pequenos múltiplos 2 x 4)

REGRA: nenhum experimento novo.  As métricas vêm dos CSVs de ../ex4/ e as superfícies/cortes
vêm de RETREINAR apenas modelos já definidos em ../ex4/ex4_rede_R_theta.py (importando as
funções do script, sem reescrevê-las), com as mesmas sementes e a mesma divisão 300/100:
    * H2 com beta = 0,326 (esqueleto do híbrido) e H1/H2 com beta livre;
    * MLP(R,Theta') [64,64,64] (v1, só para o comportamento em R -> 0);
    * v1 = híbrido H2 + R^beta MLP(R,Theta'), Adam + cosseno, semente 0;
    * final v2 (monotonia lambda=1) e v3 (+ BC Span-Wagner lambda_bc=0,1): ensembles de 5 redes,
      Adam idêntico, só a fase L-BFGS difere (como em executar_v3);
    * baseline MLP(T,P) [64,64,64] + monotonia com o mesmo protocolo (ensemble de 5).
Os modelos treinados e as previsões ficam em cache (figuras/cache/), então ajustar uma figura
não retreina nada:
    python figuras_ex4.py                 # usa o cache (cria se faltar; ~2-3 min com 4 processos)
    python figuras_ex4.py --retreinar     # refaz o cache
    python figuras_ex4.py salto pinn      # só as figuras cujo nome contém essas palavras

Convenções visuais (iguais em todas as figuras do Ex. 4)
    * cores por papel (estilo.CORES): dados preto, v1 cinza, final (v3) azul, baseline (T,P)
      laranja, variantes com restrição física aqua, experimento extra violeta; v2 (antecessor
      do final) num azul claro da mesma família;
    * linha de saturação = linha preta com halo branco; ponto crítico = estrela branca de borda preta;
    * barras horizontais lineares = média +- desvio em 5 sementes; losango vazado = ensemble;
    * vírgula decimal em todos os números.
"""
import copy
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
EX4 = os.path.join(RAIZ, "ex4")
sys.path.insert(0, RAIZ)
sys.path.insert(0, EX4)

import ex4_rede_R_theta as m4          # noqa: E402  (modelos, treino e métricas do Ex. 4)
import ex4_visualizacao as vis         # noqa: E402  (dados, coordenadas, Wagner)
from comum import ANN                  # noqa: E402

import matplotlib                      # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt        # noqa: E402
import matplotlib.patheffects as pe    # noqa: E402
from matplotlib import colors, ticker  # noqa: E402

import estilo                          # noqa: E402
from estilo import CORES, aplicar_estilo, cmap_seq, cmap_erro, LARG_TOTAL  # noqa: E402

torch.set_num_threads(1)
CACHE = os.path.join(AQUI, "cache")
ARQ_MODELOS = os.path.join(CACHE, "ex4_modelos.pt")
ARQ_PREV = os.path.join(CACHE, "ex4_previsoes.npz")
N_PROC = 4
N_SEM = m4.N_SEMENTES

TC, PC, RHOC, DT, DP = vis.TC, vis.PC, vis.RHOC, vis.DT, vis.DP
P_CORTE = 7.2e6                                    # corte das métricas de "salto" (tabelas do RESUMO)
P_DADOS = np.linspace(7e6, 8e6, 20)[4]            # 7,2105 MPa: isóbara dos dados mais próxima
DELTA_SUAVE = 0.005                                # rad: delta da suavização C-inf escolhido na v2

# ---------------------------------------------------------------- cores (papéis)
C_DADOS, C_V1, C_FINAL = CORES["verdadeira"], CORES["v1"], CORES["final"]
C_TP, C_FIS, C_EXTRA = CORES["alternativa"], CORES["fisica"], CORES["extra"]
C_V2 = "#8db8ec"                                   # v2: azul claro (antecessor direto do final)
SAT_EST = dict(color=C_DADOS, lw=1.6, solid_capstyle="round",
               path_effects=[pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()])
PC_EST = dict(marker="*", ms=11, mfc="white", mec=C_DADOS, mew=0.9, ls="none", zorder=10)


# =====================================================================================
# 1) CACHE: retreino dos modelos já definidos (sem experimentos novos)
# =====================================================================================
def _registrador(M, Xtr, ytr, Xte, yte, hist):
    """
    Forward hook que registra RMSE de treino/teste sempre que o modelo é avaliado no conjunto
    de treino completo (uma vez por época no Adam e por avaliação da função no L-BFGS).
    Assim reaproveitamos adam_v3 / lbfgs_v3 do script sem reescrevê-los.
    """
    ntr = Xtr.shape[0]

    def hook(mod, inp, out):
        if inp[0].shape[0] == ntr:
            with torch.no_grad():
                hist["tr"].append(float(((out.detach() - ytr) ** 2).mean().sqrt()))
                hist["te"].append(float(((mod(Xte) - yte) ** 2).mean().sqrt()))
    return M.register_forward_hook(hook)


def treinar_final(job):
    """
    Uma semente do modelo final: Adam (adam_v3) uma vez e duas fases L-BFGS (lbfgs_v3):
    v2 = monotonia lambda=1; v3 = v2 + BC Span-Wagner lambda_bc=0,1. Igual a executar_v3
    (grupo 'hib'), só que guarda os estados e, na semente 0, as curvas de treino/teste da v3.
    """
    torch.set_num_threads(1)
    d = m4.dados()
    X, rho = d["X"], d["rho"]
    s, itr, ite = job["semente"], job["itr"], job["ite"]
    torch.manual_seed(s); np.random.seed(s)
    Xtr, ytr = X[itr], torch.as_tensor(rho[itr], dtype=torch.float32)
    Xte, yte = X[ite], torch.as_tensor(rho[ite], dtype=torch.float32)
    g = m4.GRUPOS_PINN["hib"]
    M0 = m4.construir_v3(g, job["h2"], Xtr.numpy(), rho[itr])
    hist = dict(tr=[], te=[])
    h = _registrador(M0, Xtr, ytr, Xte, yte, hist) if s == 0 else None
    m4.adam_v3(M0, Xtr, ytr, g, s)
    if h is not None:
        h.remove()
    n_adam = len(hist["tr"])
    out = dict(id=job["id"], estados={})
    for nome, var in [("v2", m4.VARIANTES_HIB["v2: monotonia λ=1"]),
                      ("v3", m4.VARIANTES_HIB["+ BC Span–Wagner λbc=0.1"])]:
        M = copy.deepcopy(M0)
        h = _registrador(M, Xtr, ytr, Xte, yte, hist) if (s == 0 and nome == "v3") else None
        m4.lbfgs_v3(M, Xtr, ytr, var, s, "hib_cs")
        if h is not None:
            h.remove()
        out["estados"][nome] = {k: v.clone() for k, v in M.state_dict().items()}
    if s == 0:
        out["hist"] = dict(tr=np.array(hist["tr"]), te=np.array(hist["te"]), n_adam=n_adam)
    return out


def _trabalho(job):
    torch.set_num_threads(1)
    if job["tipo"] == "final":
        return treinar_final(job)
    out = m4.executar(job)                       # 'helice', 'ann', 'hib' e 'v3' (baseline)
    if "modelo" in out:                          # ANN: guarda só o estado (picklável e leve)
        out["estado"] = out.pop("modelo").state_dict()
    return out


def _rodar(jobs):
    ordem = sorted(jobs, key=lambda j: -j.get("custo", 1))
    with get_context("fork").Pool(N_PROC) as pool:
        res = pool.map(_trabalho, ordem, chunksize=1)
    return {r["id"]: r for r in res}


def treinar_tudo():
    """Retreina os modelos já definidos (mesmas sementes/divisão) e salva os estados."""
    t0 = time.time()
    T, P, rho = vis.carregar_dados()
    itr, ite = vis.separar_treino_teste(len(T))
    print("[cache] etapa 1: hélices H1/H2/H2(beta=0,326) e MLP(R,Θ') [64,64,64]")
    jobs = [dict(tipo="helice", id="H1", forma="rampa", itr=itr, ite=ite, custo=2),
            dict(tipo="helice", id="H2", forma="sigmoide", itr=itr, ite=ite, custo=2),
            dict(tipo="helice", id="H2i", forma="sigmoide", beta_fixo=m4.BETA_ISING, itr=itr, ite=ite, custo=2),
            dict(tipo="ann", id="rth", entradas="(R,Θ')", hidden=[64, 64, 64], act="Tanh", itr=itr, ite=ite, custo=4)]
    rA = _rodar(jobs)
    h2 = rA["H2i"]["estado"]
    print(f"   {time.time() - t0:.0f} s.  etapa 2: v1, final (v2/v3) x5 e MLP(T,P)+monotonia x5")
    g_tp = dict(m4.GRUPOS_JUSTA["mlp64"], variantes={"tp": m4.V2})
    jobs = [dict(tipo="hib", id="v1", cfg=dict(m4.CFG_V1), semente=0, h2=h2, itr=itr, ite=ite, custo=1)]
    jobs += [dict(tipo="final", id=("final", s), semente=s, h2=h2, itr=itr, ite=ite, custo=4) for s in range(N_SEM)]
    jobs += [dict(tipo="v3", id=("tp", s), grupo=g_tp, semente=s, h2=h2, itr=itr, ite=ite, custo=2.5)
             for s in range(N_SEM)]
    rB = _rodar(jobs)
    pacote = dict(
        H1=rA["H1"]["estado"], H2=rA["H2"]["estado"], H2i=h2, rth=rA["rth"]["estado"],
        v1=rB["v1"]["estado"], hist_v1=dict(tr=np.array(rB["v1"]["htr"]), te=np.array(rB["v1"]["hte"])),
        v2=[rB[("final", s)]["estados"]["v2"] for s in range(N_SEM)],
        v3=[rB[("final", s)]["estados"]["v3"] for s in range(N_SEM)],
        hist_v3=rB[("final", 0)]["hist"],
        tp=[rB[("tp", s)]["variantes"]["tp"]["estado"] for s in range(N_SEM)])
    os.makedirs(CACHE, exist_ok=True)
    torch.save(pacote, ARQ_MODELOS)
    print(f"[cache] modelos salvos em {ARQ_MODELOS} ({time.time() - t0:.0f} s)")
    return pacote


def carregar_preditores(pac):
    """Reconstrói os modelos a partir dos estados e devolve preditores f(T, P) -> rho."""
    T, P, rho = vis.carregar_dados()
    itr, _ = vis.separar_treino_teste(len(T))
    Xtr = m4.feats_polar(T, P)[itr].numpy()

    def hel(forma, est, bf=None):
        H = m4.Helicoide(forma, beta_fixo=bf); H.load_state_dict(est); H.eval(); return H

    def hib(grupo_ou_cfg, est):
        if isinstance(grupo_ou_cfg, dict) and "modelo" in grupo_ou_cfg:
            M = m4.construir_v3(grupo_ou_cfg, pac["H2i"], Xtr, rho[itr])
        else:
            M = m4.montar_hibrido(grupo_ou_cfg, pac["H2i"], Xtr)
        M.load_state_dict(est); M.eval(); return M

    ann = ANN(2, [64, 64, 64], 1, nn.Tanh); ann.load_state_dict(pac["rth"])
    v2 = [hib(m4.GRUPOS_PINN["hib"], e) for e in pac["v2"]]
    v3 = [hib(m4.GRUPOS_PINN["hib"], e) for e in pac["v3"]]
    tp = [hib(m4.GRUPOS_JUSTA["mlp64"], e) for e in pac["tp"]]
    return dict(
        h1=m4.preditor_torch(hel("rampa", pac["H1"])), h2=m4.preditor_torch(hel("sigmoide", pac["H2"])),
        rth=m4.preditor_ann(ann, m4.entradas_Rth), v1=m4.preditor_torch(hib(dict(m4.CFG_V1), pac["v1"])),
        v2=m4.preditor_ensemble(v2), v3=m4.preditor_ensemble(v3), tp=m4.preditor_ensemble(tp),
        v3s=m4.suavizar_cinf(v3, DELTA_SUAVE))


def gerar_previsoes(retreinar=False):
    """Previsões em todas as malhas/cortes usados nas figuras -> cache .npz."""
    if os.path.exists(ARQ_PREV) and not retreinar:
        return dict(np.load(ARQ_PREV))
    pac = treinar_tudo() if (retreinar or not os.path.exists(ARQ_MODELOS)) else torch.load(ARQ_MODELOS, weights_only=False)
    f = carregar_preditores(pac)
    T, P, rho = vis.carregar_dados()
    itr, _ = vis.separar_treino_teste(len(T))
    out = {}
    for k in ["tp", "v1", "v2", "v3", "h1", "h2", "rth"]:                   # nos 400 pontos
        out[f"p400_{k}"] = f[k](T, P)
    Ts = m4.brentq_tsat(P_CORTE)
    out["Ts_corte"] = Ts
    out["corte_T"] = np.linspace(298.0, 310.0, 3001)                         # corte a 7,21 MPa
    out["zoom_T"] = np.linspace(Ts - 0.08, Ts + 0.08, 3001)                  # zoom no salto
    for k in ["tp", "v1", "v2", "v3", "v3s"]:
        out[f"corte_{k}"] = f[k](out["corte_T"], np.full(3001, P_CORTE))
        out[f"zoom_{k}"] = f[k](out["zoom_T"], np.full(3001, P_CORTE))
    # critério da suavização (o mesmo da v2) verificado para o final v3
    out["suave_mud_treino"] = float(np.max(np.abs(f["v3s"](T[itr], P[itr]) - f["v3"](T[itr], P[itr]))))
    # disco R <= 0,75 (inteiro dentro do domínio dos dados) em coordenadas (R, Theta')
    R = np.linspace(0, 0.75, 61); A = np.linspace(1e-6, 2 * np.pi - 1e-6, 289)
    RR, AA = np.meshgrid(R, A, indexing="ij")
    Ti, Pi = vis.T_P_de_R_theta(RR, AA)
    out["disco_R"], out["disco_A"], out["disco_v3"] = R, A, f["v3"](Ti, Pi)
    # dispersão angular (max - min de rho numa volta) vs R, e uma volta em R = 1e-3
    rr = np.logspace(-6, np.log10(1.5), 46)
    out["disp_R"] = rr
    for k in ["rth", "h2", "v1", "v3", "tp"]:
        out[f"disp_{k}"] = np.array([np.ptp(m4.rho_no_circulo(f[k], r)) for r in rr])
        out[f"circ_{k}"] = m4.rho_no_circulo(f[k], 1e-3)
    out["circ_A"] = np.linspace(1e-6, 2 * np.pi - 1e-6, 361)
    for k in ["v1", "v3"]:                                                   # curvas de treino
        h = pac[f"hist_{k}"]
        out[f"hist_{k}_tr"], out[f"hist_{k}_te"] = np.asarray(h["tr"]), np.asarray(h["te"])
    out["hist_v3_nadam"] = pac["hist_v3"]["n_adam"]
    np.savez_compressed(ARQ_PREV, **out)
    print(f"[cache] previsões salvas em {ARQ_PREV}")
    return out


# =====================================================================================
# 2) utilitários de figura
# =====================================================================================
def num(x, nd=2):
    """Número com vírgula decimal."""
    return f"{x:.{nd}f}".replace(".", ",")


class _FmtVirgula(ticker.ScalarFormatter):
    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def virgula(fig):
    """Vírgula decimal nos rótulos de todos os eixos lineares da figura."""
    for ax in fig.axes:
        eixos = [("x", ax.xaxis), ("y", ax.yaxis)] + ([("z", ax.zaxis)] if hasattr(ax, "zaxis") else [])
        for nome, eixo in eixos:
            escala = getattr(ax, f"get_{nome}scale")()
            if escala == "linear" and isinstance(eixo.get_major_formatter(), ticker.ScalarFormatter):
                f = _FmtVirgula(); f.set_useOffset(False); eixo.set_major_formatter(f)


def rotulo(ax, letra, x=-0.02, y=1.02, **kw):
    """Rótulo de painel '(a)', '(b)'... no canto superior esquerdo, fora da área de dados."""
    ax.text(x, y, f"({letra})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9.5, fontweight="bold", color=estilo.TEXTO, **kw)


def saturacao_TP(ax, T0=None):
    """Linha de saturação (Wagner) dentro do domínio + ponto crítico, em eixos (T [K], P [MPa])."""
    T0 = T0 or m4.brentq_tsat(7.0e6)
    Ts = np.linspace(T0, TC, 200)
    ax.plot(Ts, vis.psat_wagner(Ts) / 1e6, **SAT_EST)
    ax.plot(TC, PC / 1e6, **PC_EST)


def dados():
    T, P, rho = vis.carregar_dados()
    itr, ite = vis.separar_treino_teste(len(T))
    return T, P, rho, itr, ite


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def ler_csvs():
    mel = pd.read_csv(os.path.join(EX4, "resultados_melhorias.csv"))
    pin = pd.read_csv(os.path.join(EX4, "resultados_pinn.csv"))
    res = pd.read_csv(os.path.join(EX4, "resultados.csv"))
    return mel, pin, res


def linha(df, aval, estr):
    """Uma linha de um CSV de resultados (avaliação começando por `aval`, estratégia exata)."""
    m = df[df.avaliacao.str.startswith(aval) & (df.estrategia == estr)]
    assert len(m) == 1, (aval, estr, len(m))
    return m.iloc[0]


def barras_h(ax, mu, sd=None, ens=None, cores=None, ref=None, pontos=False, xmax=None, fmt=2, hachura=None):
    """
    Barras horizontais lineares (linha 0 no topo): média +- desvio em 5 sementes e, se houver,
    losango vazado = ensemble das 5 redes. pontos=True desenha ponto+barra de erro em vez de
    barra (para grandezas cujo zero não tem sentido, como o salto). Valores fora de xmax são
    cortados na borda e anotados com o valor numérico.
    """
    n = len(mu); y = np.arange(n)
    sd = np.zeros(n) if sd is None else np.nan_to_num(np.asarray(sd, float))
    cores = cores or [C_FINAL] * n
    lim = xmax if xmax is not None else np.inf
    for i in range(n):
        v = min(mu[i], lim)
        if pontos:
            ax.errorbar(mu[i], i, xerr=sd[i], fmt="o", color=cores[i], ms=5, capsize=2.5, lw=1.2, zorder=3)
        else:
            ax.barh(i, v, height=0.68, color=cores[i], edgecolor="none", zorder=2,
                    hatch=(hachura[i] if hachura else None))
            if sd[i] > 0 and mu[i] < lim:
                ax.errorbar(mu[i], i, xerr=sd[i], fmt="none", ecolor=estilo.TEXTO2, capsize=2.5, lw=1.0, zorder=3)
        if ens is not None and np.isfinite(ens[i]):
            ax.plot(min(ens[i], lim), i + (0.3 if pontos else 0), "D", ms=5, mfc="white", mec=C_DADOS, mew=1.0,
                    zorder=4)                            # nos pontos, logo abaixo para não esconder a média
        if mu[i] > lim:
            ax.text(lim * 0.93, i, f"{num(mu[i], fmt)} →", ha="right", va="center", fontsize=8,
                    color=estilo.TEXTO, fontweight="bold", zorder=5)
    if ref is not None:
        ax.axvline(ref, color=C_DADOS, lw=1.0, ls="--", zorder=1)
    ax.set_ylim(n - 0.4, -0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    if xmax is not None:
        ax.set_xlim(0 if not pontos else None, xmax)


# =====================================================================================
# 3) figuras
# =====================================================================================
def fig_dados(prev):
    """(a) mapa rho(T,P) dos 400 pontos com isócoras, saturação e regiões; (b) cortes rho(T)."""
    T, P, rho, itr, ite = dados()
    Tu, Pu, Z = vis.malha(T, P, rho)
    fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.75), gridspec_kw=dict(width_ratios=[1.12, 1]))
    ax = axs[0]
    norm = colors.Normalize(150, 900)
    im = ax.pcolormesh(Tu, Pu / 1e6, Z, cmap=cmap_seq, norm=norm, shading="nearest", rasterized=True)
    cs = ax.contour(Tu, Pu / 1e6, Z, levels=[250, 350, 450, 550, 650, 750], colors="white", linewidths=0.6, alpha=0.9)
    # rótulos só nas isócoras afastadas da saturação (perto dela as linhas se acumulam: é o salto)
    ax.clabel(cs, levels=[250, 750], fmt=lambda v: f"{v:.0f}", fontsize=8, inline_spacing=2)
    ax.plot([TC, TC], [PC / 1e6, 8.0], color="white", lw=0.8, ls=(0, (3, 2)))
    ax.plot([TC, 318.15], [PC / 1e6, PC / 1e6], color="white", lw=0.8, ls=(0, (3, 2)))
    saturacao_TP(ax)
    halo = [pe.withStroke(linewidth=2.2, foreground="black", alpha=0.35)]
    ax.text(292.5, 7.30, "líquido", color="black", fontsize=9, fontweight="bold", ha="center")
    ax.text(311.5, 7.12, "vapor / gás", color="white", fontsize=9, fontweight="bold", ha="center", path_effects=halo)
    ax.text(311.5, 7.80, "supercrítico", color="white", fontsize=9, fontweight="bold", ha="center", path_effects=halo)
    ax.set_xlim(Tu[0] - 0.8, Tu[-1] + 0.8); ax.set_ylim(Pu[0] / 1e6 - 0.026, Pu[-1] / 1e6 + 0.026)
    ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]"); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.set_label(r"$\rho$ [kg/m$^3$]")
    rotulo(ax, "a")

    ax = axs[1]
    idx = [0, 4, 7, 12, 19]
    tons = plt.get_cmap("Greys")(np.linspace(0.95, 0.45, len(idx)))
    for c, j in zip(tons, idx):
        ax.plot(Tu, Z[j], "-o", color=c, ms=2.8, lw=1.2, label=num(Pu[j] / 1e6))
        if Pu[j] < PC:
            Ts = m4.brentq_tsat(Pu[j]); rl, rv = m4.densidades_saturadas_SW(Ts)
            ax.plot([Ts, Ts], [rv, rl], color=c, lw=0.9, ls=":")
    ax.axhline(RHOC, color=estilo.TEXTO2, lw=0.7, ls="--")
    ax.text(288.6, RHOC + 12, r"$\rho_c$", color=estilo.TEXTO2, fontsize=8)
    ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax.set_xlim(288, 318.3)
    ax.legend(title="P [MPa]", title_fontsize=8, loc="upper right", handlelength=1.6, labelspacing=0.3)
    rotulo(ax, "b")
    virgula(fig)
    estilo.salvar(fig, "ex4_dados")


def fig_coordenadas(prev):
    """(a) plano (t,p) com círculos R, o corte na saturação e Theta'; (b) rho vs Theta' por R."""
    T, P, rho, itr, ite = dados()
    t, p = vis.adimensionalizar(T, P)
    R, _, thl = vis.coordenadas_R_theta(T, P)
    normR = colors.Normalize(0, 1.6)
    cm = plt.get_cmap(cmap_seq)
    fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.95), gridspec_kw=dict(width_ratios=[1, 1.15]))

    ax = axs[0]
    t0, t1 = (288.15 - TC) / DT, (318.15 - TC) / DT
    p0, p1 = (7e6 - PC) / DP, (8e6 - PC) / DP
    ax.add_patch(plt.Rectangle((t0, p0), t1 - t0, p1 - p0, fc=CORES["regiao"], ec=estilo.TEXTO2, lw=0.6, zorder=0))
    ax.scatter(t, p, s=2.5, color=estilo.TEXTO2, lw=0, zorder=1)
    a = np.linspace(0, 2 * np.pi, 400)
    for r in [0.25, 0.5, 0.75, 1.0, 1.25]:
        ax.plot(r * np.cos(a), r * np.sin(a), color=cm(normR(r)), lw=1.1, zorder=2)
    Tw = np.linspace(250, TC, 600)                                  # saturação estendida (define Theta_s)
    ts, ps = vis.adimensionalizar(Tw, vis.psat_wagner(Tw))
    dentro = ps >= p0
    ax.plot(ts[~dentro], ps[~dentro], color=C_DADOS, lw=1.2, ls=(0, (2, 1.5)), zorder=3)
    ax.plot(ts[dentro], ps[dentro], zorder=4, **SAT_EST)
    ax.plot(0, 0, **PC_EST)
    # exemplo: ponto em R = 1, Theta' medido ao longo do círculo a partir do corte
    r0, th_pt = 1.0, np.radians(35)
    th_s = vis.theta_saturacao(r0)
    ax.plot([0, r0 * np.cos(th_pt)], [0, r0 * np.sin(th_pt)], color=C_DADOS, lw=0.9, zorder=5)
    ax.plot(r0 * np.cos(th_pt), r0 * np.sin(th_pt), "o", ms=5, mfc=C_FINAL, mec="white", zorder=6)
    ax.text(0.47 * np.cos(th_pt) - 0.02, 0.47 * np.sin(th_pt) + 0.05, "R", fontsize=9, ha="right")
    arco = np.linspace(th_s + 0.05, th_pt - 0.06, 100)
    ra = 1.13
    ax.plot(ra * np.cos(arco), ra * np.sin(arco), color=C_FINAL, lw=1.4, zorder=5)
    ax.annotate("", xy=(ra * np.cos(arco[-1]), ra * np.sin(arco[-1])),
                xytext=(ra * np.cos(arco[-6]), ra * np.sin(arco[-6])),
                arrowprops=dict(arrowstyle="-|>", color=C_FINAL, lw=1.4, mutation_scale=9), zorder=5)
    ax.text(1.2 * np.cos(-0.55), 1.2 * np.sin(-0.55) - 0.02, r"$\Theta'$", color=C_FINAL, fontsize=10,
            ha="left", va="center")
    caixa = dict(fc="white", ec="none", alpha=0.85, pad=1.0)
    ax.text(-0.10, -1.08, "vapor\n" r"$\Theta'\!\to 0^+$", fontsize=8, ha="left", va="center", bbox=caixa)
    ax.text(-0.36, -1.08, "líquido\n" r"$\Theta'\!\to 2\pi^-$", fontsize=8, ha="right", va="center", bbox=caixa)
    ax.set_aspect("equal")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.35)
    ax.set_xlabel(r"$t=(T-T_c)/15$ K"); ax.set_ylabel(r"$p=(P-P_c)/0{,}5$ MPa")
    ax.grid(False)
    rotulo(ax, "a")

    ax = axs[1]
    sc = ax.scatter(np.degrees(thl), rho, c=R, cmap=cmap_seq, norm=normR, s=7, lw=0)
    ax.axhline(RHOC, color=estilo.TEXTO2, lw=0.7, ls="--")
    ax.text(352, RHOC + 14, r"$\rho_c$", color=estilo.TEXTO2, fontsize=8, ha="right")
    ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 90))
    ax.set_xlabel(r"$\Theta'$ [graus]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
    seta = dict(arrowstyle="->", color=estilo.TEXTO2, lw=0.8)
    ax.annotate("vapor saturado\n" r"($\Theta'=0^+$)", xy=(3, 330), xytext=(40, 420), fontsize=8, arrowprops=seta)
    ax.annotate("líquido saturado\n" r"($\Theta'=2\pi^-$)", xy=(357, 640), xytext=(225, 520), fontsize=8,
                arrowprops=seta)
    cb = fig.colorbar(sc, ax=axs, pad=0.02, fraction=0.04, aspect=30)
    cb.set_label("R  (cor dos círculos em (a))")
    rotulo(ax, "b")
    virgula(fig)
    estilo.salvar(fig, "ex4_coordenadas")


def fig_helice_3d(prev):
    """Superfície do modelo final no disco R <= 0,75: a "escada em caracol" e o degrau no corte."""
    R, A, Z = prev["disco_R"], prev["disco_A"], prev["disco_v3"]
    RR, AA = np.meshgrid(R, A, indexing="ij")
    Ti, Pi = vis.T_P_de_R_theta(RR, AA)
    tt, pp = vis.adimensionalizar(Ti, Pi)
    zmin = 150
    norm = colors.Normalize(150, 900)
    fig = plt.figure(figsize=(LARG_TOTAL, 4.6))
    ax = fig.add_subplot(projection="3d", computed_zorder=False)
    fc = plt.get_cmap(cmap_seq)(norm(Z))
    ax.plot_surface(tt, pp, Z, facecolors=fc, rstride=1, cstride=2, lw=0, antialiased=True, shade=True,
                    zorder=1)
    # voltas a R constante (a "escada"): sobem girando e descem no corte
    for r0 in [0.25, 0.5, 0.75]:
        i = np.argmin(abs(R - r0))
        ax.plot(tt[i], pp[i], Z[i], color=C_DADOS, lw=0.9, zorder=3)
    # as duas bordas do corte: líquido saturado (Theta'=2pi-) e vapor saturado (Theta'=0+)
    ax.plot(tt[:, -1], pp[:, -1], Z[:, -1], color=C_FINAL, lw=2.4, zorder=4)
    ax.plot(tt[:, 0], pp[:, 0], Z[:, 0], color=C_FINAL, lw=2.4, zorder=4)
    for i in range(12, len(R), 12):                                  # degraus verticais no corte
        ax.plot([tt[i, 0]] * 2, [pp[i, 0]] * 2, [Z[i, 0], Z[i, -1]], color=C_FINAL, lw=0.9, ls=(0, (2, 1.5)),
                zorder=4)
    # ponto crítico (o "eixo" da escada); a saturação é a projeção do corte (bordas azuis)
    ax.plot([0], [0], [RHOC], **{**PC_EST, "zorder": 6})
    ax.set_xlabel(r"$t=(T-T_c)/15$ K", labelpad=2)
    ax.set_ylabel(r"$p=(P-P_c)/0{,}5$ MPa", labelpad=2)
    ax.set_zlabel(r"$\rho$ [kg/m$^3$]", labelpad=4)
    ax.set_zlim(zmin, 900)
    ax.set_xticks([-0.5, 0, 0.5]); ax.set_yticks([-0.5, 0, 0.5]); ax.set_zticks([200, 400, 600, 800])
    ax.view_init(elev=22, azim=-20)               # olhando o degrau a partir do lado do vapor
    ax.set_box_aspect((1, 1, 0.85), zoom=1.0)
    for e in (ax.xaxis, ax.yaxis, ax.zaxis):
        e.pane.set_facecolor((1, 1, 1, 0)); e.pane.set_edgecolor(estilo.GRADE)
        e._axinfo["grid"].update(color=estilo.GRADE, linewidth=0.5)
    ax.text(tt[-1, -1], pp[-1, -1], Z[-1, -1] - 40, r"líquido saturado ($\Theta'\to2\pi^-$)", fontsize=8,
            ha="left", va="top", zorder=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    ax.text(tt[-1, 0], pp[-1, 0], Z[-1, 0] + 40, r"vapor saturado ($\Theta'\to0^+$)", fontsize=8,
            ha="left", va="bottom", zorder=7, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
    ax.text(tt[-1, 0], pp[-1, 0], 0.5 * (Z[-1, 0] + Z[-1, -1]), r"  salto $2aR^\beta$", fontsize=8,
            color=C_FINAL, ha="left", va="center", zorder=7)
    virgula(fig)
    estilo.salvar(fig, "ex4_helice_3d")


def fig_comparacao_superficies(prev):
    """|erro| nos 400 pontos (malha 20x20): MLP(T,P) mesmo protocolo | v1 | final, log comum."""
    T, P, rho, itr, ite = dados()
    Tu, Pu = np.unique(T), np.unique(P)
    casos = [("tp", "MLP(T,P)"), ("v1", "v1"), ("v3", "final (v3)")]
    norm = colors.LogNorm(0.1, 100)
    fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.45), sharey=True)
    for k, (ax, (m, nome)) in enumerate(zip(axs, casos)):
        yp = prev[f"p400_{m}"]
        E = np.full((len(Pu), len(Tu)), np.nan)
        E[np.searchsorted(Pu, P), np.searchsorted(Tu, T)] = np.abs(yp - rho)
        im = ax.pcolormesh(Tu, Pu / 1e6, np.clip(E, 0.1, None), norm=norm, cmap=cmap_erro, shading="nearest",
                           rasterized=True)
        ax.plot(T[ite], P[ite] / 1e6, "o", ms=2.6, mfc="none", mec=CORES["teste"], mew=0.7)
        saturacao_TP(ax)
        ax.set_xlim(Tu[0] - 0.8, Tu[-1] + 0.8); ax.set_ylim(6.974, 8.026); ax.grid(False)
        ax.set_xlabel("T [K]"); ax.set_xticks([290, 300, 310])
        ax.set_title(f"({'abc'[k]}) {nome}\nRMSE teste {num(rmse(rho[ite], yp[ite]))} kg/m³", fontsize=8.5,
                     fontweight="normal", loc="left", pad=3)
    axs[0].set_ylabel("P [MPa]")
    cb = fig.colorbar(im, ax=axs, pad=0.015, fraction=0.035, aspect=25)
    cb.set_label(r"|erro| [kg/m$^3$]")
    virgula(fig)
    estilo.salvar(fig, "ex4_comparacao_superficies")


def fig_salto(prev):
    """Corte rho(T) a 7,21 MPa através da saturação: (a) janela de 12 K; (b) zoom de +-0,08 K."""
    T, P, rho, itr, ite = dados()
    Ts = float(prev["Ts_corte"]); rl, rv = m4.densidades_saturadas_SW(Ts)
    fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    est = [("tp", C_TP, "-", "MLP(T,P)"), ("v1", C_V1, "-", "v1"),
           ("v3", C_FINAL, "-", "final (v3)")]
    ax = axs[0]
    x = prev["corte_T"]
    for m, c, ls, nome in est:
        ax.plot(x, prev[f"corte_{m}"], color=c, ls=ls, lw=1.5, label=nome, zorder=3 if m == "v3" else 2)
    msk = np.isclose(P, P_DADOS) & (T > x[0]) & (T < x[-1])
    ax.plot(T[msk], rho[msk], "o", color=C_DADOS, ms=4.5, label="dados (7,21 MPa)", zorder=5)
    ax.axvline(Ts, color=estilo.TEXTO2, lw=0.7, ls=":", zorder=1)
    ax.plot([Ts, Ts], [rl, rv], "D", ms=5, mfc="white", mec=C_DADOS, mew=1.1, zorder=6,
            label=r"$\rho_l,\rho_v$ (Span–Wagner)")
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(180, 820)
    ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
    ax.text(Ts + 0.15, 790, r"$T_{sat}$", fontsize=8, color=estilo.TEXTO2)
    ax.legend(loc="lower left", handlelength=1.6, labelspacing=0.3, borderaxespad=0.2)
    rotulo(ax, "a")

    ax = axs[1]
    dz = (prev["zoom_T"] - Ts) * 1e3                                         # mK
    for m, c, ls, nome in est:
        ax.plot(dz, prev[f"zoom_{m}"], color=c, ls=ls, lw=1.5, zorder=3 if m == "v3" else 2)
    ax.plot(dz, prev["zoom_v3s"], color=C_FINAL, ls=(0, (2.5, 1.5)), lw=1.4, zorder=4,
            label=r"final suavizado C$^\infty$ ($\delta$ = 0,005 rad)")
    ax.plot([0, 0], [rl, rv], "D", ms=5, mfc="white", mec=C_DADOS, mew=1.1, zorder=6)
    ax.axvline(0, color=estilo.TEXTO2, lw=0.7, ls=":", zorder=1)
    ax.set_xlim(dz[0], dz[-1]); ax.set_ylim(180, 820)
    ax.set_xlabel(r"$T-T_{sat}$ [mK]")
    ax.legend(loc="upper right", handlelength=2.0, borderaxespad=0.2)
    j3 = np.interp(-1, dz, prev["zoom_v3"]) - np.interp(1, dz, prev["zoom_v3"])
    ax.text(-75, 0.5 * (rl + rv), f"salto final {num(j3, 0)}\nSpan–Wagner {num(rl - rv, 0)}", fontsize=8,
            va="center", ha="left")
    rotulo(ax, "b")
    virgula(fig)
    estilo.salvar(fig, "ex4_salto")


def fig_ponto_critico(prev):
    """(a) dispersão angular de rho vs R (log-log); (b) uma volta em R = 10^-3."""
    rr = prev["disp_R"]
    est = [("rth", C_EXTRA, "MLP(R,Θ') pura"), ("h2", C_FIS, r"hélice H2 ($\beta$ livre = 0,095)"),
           ("v1", C_V1, r"v1 ($\beta$ = 0,326)"), ("v3", C_FINAL, "final (v3)"), ("tp", C_TP, "MLP(T,P)")]
    fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.7), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axs[0]
    ax.axvspan(rr[0], 0.022, color=CORES["regiao"], lw=0, zorder=0)
    ax.text(1.5e-6, 2e-4, "sem dados\n(R < 0,022)", fontsize=8, color=estilo.TEXTO2, va="bottom")
    for m, c, nome in est:                       # v1 tracejado: coincide com o final em R < 0,1
        ax.loglog(rr, prev[f"disp_{m}"], color=c, lw=1.6, label=nome, zorder=4 if m == "v1" else 2,
                  ls=(0, (3, 2)) if m == "v1" else "-")
    ax.loglog(rr, 2 * 216 * rr ** 0.326, color=C_DADOS, lw=0.9, ls="--", label=r"$\propto R^{0{,}326}$")
    ax.set_xlim(rr[0], rr[-1]); ax.set_ylim(1e-4, 2e3)
    ax.set_xlabel("R"); ax.set_ylabel(r"$\max\rho-\min\rho$ na volta [kg/m$^3$]")
    ax.grid(True, which="major")
    ax.legend(loc="lower right", handlelength=1.5, labelspacing=0.25, borderaxespad=0.2)
    rotulo(ax, "a")

    ax = axs[1]
    a = np.degrees(prev["circ_A"])
    for m, c, nome in est:
        ax.plot(a, prev[f"circ_{m}"] - RHOC, color=c, lw=1.5, zorder=4 if m == "v1" else 2,
                ls=(0, (3, 2)) if m == "v1" else "-")
    ax.axhline(0, color=estilo.TEXTO2, lw=0.7, ls="--")
    ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 90))
    ax.set_xlabel(r"$\Theta'$ [graus]  (volta em R = 10$^{-3}$)"); ax.set_ylabel(r"$\rho-\rho_c$ [kg/m$^3$]")
    rotulo(ax, "b")
    virgula(fig)
    estilo.salvar(fig, "ex4_ponto_critico")


def fig_evolucao(prev):
    """Evolução v1 -> v3: RMSE de teste | salto em T_sat(7,2 MPa) | % de violação de monotonia."""
    mel, pin, res = ler_csvs()
    T5 = "teste (5"
    passos = [("v1: Adam + cosseno, (R, Θ')", mel, "v1 (Adam+cosseno)", None),
              ("+ refinamento L-BFGS", mel, "+ L-BFGS", None),
              ("+ entradas (R, cos Θ', sin Θ')", mel, "+ entradas (R,cosΘ',sinΘ')", None),
              ("+ monotonia λ = 1  (v2)", mel, "v2: + CV → cs + monotonia λ=1", ("mel", "v2: ensemble 5× (final)")),
              ("+ BC Span–Wagner  (v3, final)", pin, "+ BC Span–Wagner λbc=0.1", ("pin", "+ BC Span–Wagner λbc=0.1"))]
    rot = [p[0] for p in passos]
    cores = [C_V1, C_V2, C_V2, C_V2, C_FINAL]

    def col(c):
        mu, sd, en = [], [], []
        for _, df, e, ens in passos:
            r = linha(df, T5, e); mu.append(r[f"{c}_media"]); sd.append(r[f"{c}_desvio"])
            if ens is None:
                en.append(np.nan)
            else:
                d = mel if ens[0] == "mel" else pin
                en.append(linha(d, "teste (ensemble", ens[1])[f"{c}_media"])
        return np.array(mu), np.array(sd), np.array(en)

    fig, axs = plt.subplots(1, 3, figsize=(LARG_TOTAL, 2.3), sharey=True,
                            gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    mu, sd, en = col("rmse_teste")
    barras_h(axs[0], mu, sd, en, cores, xmax=3.1)
    for i in range(len(mu)):
        axs[0].text(mu[i] + sd[i] + 0.08, i, num(mu[i]), va="center", fontsize=8)
    axs[0].set_xlabel(r"RMSE teste [kg/m$^3$]")
    mu, sd, en = col("salto_na_sat_7p2MPa")
    barras_h(axs[1], mu, sd, en, cores, ref=255.0, pontos=True)
    axs[1].set_xlim(245, 315); axs[1].set_xticks([250, 270, 290, 310])
    axs[1].text(256.5, 0.0, "S–W 255", fontsize=8, color=C_DADOS, va="center")
    axs[1].set_xlabel(r"salto 7,2 MPa [kg/m$^3$]")
    mu, sd, en = col("pct_viola_monotonia_malha_fina")
    barras_h(axs[2], mu, sd, en, cores, xmax=0.45)
    axs[2].set_xlabel("% viol. monotonia")
    axs[0].set_yticks(range(len(rot))); axs[0].set_yticklabels(rot)
    for k, ax in enumerate(axs):
        rotulo(ax, "abc"[k], x=0.0)
    h = axs[0].plot([], [], "D", ms=5, mfc="white", mec=C_DADOS, label="ensemble (5 redes)")
    h += axs[0].plot([], [], "s", ms=6, color=estilo.TEXTO2, label="média ± desvio (5 sementes)")
    fig.legend(handles=h, loc="outside lower center", ncol=2, handletextpad=0.3)
    virgula(fig)
    estilo.salvar(fig, "ex4_evolucao")


def fig_comparacao_justa(prev):
    """
    (T,P) x (R,Theta') com o MESMO protocolo v2 (Adam+cosseno -> L-BFGS, monotonia lambda=1,
    5 sementes + ensemble): só muda a representação.  2x2 painéis pequenos, cada um com sua escala.
    """
    _, pin, _ = ler_csvs()
    mods = [("MLP(T,P) [64,64,64]", "MLP(T,P) [64,64,64] + monot.", C_TP),
            (r"H2 + $R^\beta$·MLP(t, p)", "H2 + R^β·MLP(t,p) + monot.", C_EXTRA),
            (r"v2: H2 + $R^\beta$·MLP(R, cos Θ', sin Θ')", "v2: monotonia λ=1", C_V2),
            ("final (v3 = v2 + BC S–W)", "+ BC Span–Wagner λbc=0.1", C_FINAL)]
    rot = [m[0] for m in mods]
    cores = [m[2] for m in mods]

    def col(c):
        r5 = [linha(pin, "teste (5", m[1]) for m in mods]
        re = [linha(pin, "teste (ensemble", m[1]) for m in mods]
        return (np.array([r[f"{c}_media"] for r in r5]), np.array([r[f"{c}_desvio"] for r in r5]),
                np.array([r[f"{c}_media"] for r in re]))

    fig, axs = plt.subplots(2, 2, figsize=(LARG_TOTAL, 3.3), sharey=True)
    itens = [("rmse_teste", r"RMSE teste [kg/m$^3$]", 3.5, False),
             ("rmse_teste_R_menor_0p4", r"RMSE teste com R < 0,4 [kg/m$^3$]", 7.0, False),
             ("salto_na_sat_7p2MPa", r"salto em $T_{sat}$(7,2 MPa) [kg/m$^3$]", None, True),
             ("erro_rho_saturadas_SW", r"erro de $\rho_l,\rho_v$ saturadas vs S–W [kg/m$^3$]", 160, False)]
    for k, (ax, (c, nome, xmax, pts)) in enumerate(zip(axs.ravel(), itens)):
        mu, sd, en = col(c)
        barras_h(ax, mu, sd, en, cores, ref=255.0 if pts else None, pontos=pts, xmax=xmax)
        if pts:
            ax.set_xlim(-10, 300); ax.set_xticks([0, 50, 100, 150, 200, 250])
            ax.text(250, -0.45, "S–W 255", fontsize=8, ha="right", va="center")
        for i in range(len(mu)):
            if pts:                                       # valor ao lado do ponto
                dx = 12 if mu[i] < 150 else -22
                ax.text(mu[i] + dx, i, num(mu[i], 0), ha="left" if dx > 0 else "right", va="center", fontsize=8)
            else:
                xv = mu[i] + (sd[i] if np.isfinite(sd[i]) else 0)
                txt = num(mu[i], 0 if mu[i] >= 100 else (1 if mu[i] >= 10 else 2))
                if c == "erro_rho_saturadas_SW" and i == 3:
                    txt += "*"                            # S–W usada no treino: não é métrica independente
                ax.text(xv + 0.025 * ax.get_xlim()[1], i, txt, va="center", fontsize=8)
        ax.set_xlabel(nome)
        rotulo(ax, "abcd"[k], x=0.0)
    for ax in axs[:, 0]:
        ax.set_yticks(range(len(rot))); ax.set_yticklabels(rot)
    h = axs[0, 1].plot([], [], "D", ms=5, mfc="white", mec=C_DADOS, label="ensemble (5 redes)")
    h += axs[0, 1].plot([], [], "s", ms=6, color=estilo.TEXTO2, label="média ± desvio (5 sementes)")
    fig.legend(handles=h, loc="outside lower center", ncol=2, handletextpad=0.3)
    virgula(fig)
    estilo.salvar(fig, "ex4_comparacao_justa")


def fig_pinn(prev):
    """Estratégias PINN da v3 (teste, 5 sementes + ensemble): RMSE e três métricas físicas."""
    _, pin, _ = ler_csvs()
    grupos = [
        [("v2 sem física (λ = 0)", "v2 sem física (λ=0)"), ("v2 (monotonia λ = 1)", "v2: monotonia λ=1"),
         ("monotonia λ = 10", "monotonia λ=10")],
        [("+ diâmetro λd = 0,1", "+ diâmetro retilíneo λd=0.1"),
         ("+ diâmetro λd = 1", "+ diâmetro retilíneo λd=1"),
         ("+ BC S–W λbc = 0,1 (v3)", "+ BC Span–Wagner λbc=0.1"),
         ("+ BC S–W λbc = 1", "+ BC Span–Wagner λbc=1")],
        [("+ colocação RAR", "+ colocação adaptativa (RAR)"), ("λ adaptativo (Wang)", "λ adaptativo (Wang)"),
         ("λ incerteza (Kendall)", "λ por incerteza (Kendall)"),
         ("curriculum (Adam)", "curriculum: monotonia em rampa no Adam")],
        [("Gibbs (g contínua)", "Gibbs: g contínua por construção"),
         ("Gibbs (g penalizada)", "Gibbs: continuidade de g penalizada")]]
    lista = [x for g in grupos for x in g]
    rot = [x[0] for x in lista]
    cores = []
    for _, e in lista:
        cores.append(C_FINAL if "λbc=0.1" in e else (C_V2 if e == "v2: monotonia λ=1" else
                     ("#c6dcf5" if e.startswith("v2 sem") else C_FIS)))

    def col(c):
        r5 = [linha(pin, "teste (5", e) for _, e in lista]
        re = [linha(pin, "teste (ensemble", e) for _, e in lista]
        return (np.array([r[f"{c}_media"] for r in r5]), np.array([r[f"{c}_desvio"] for r in r5]),
                np.array([r[f"{c}_media"] for r in re]))

    fig, axs = plt.subplots(1, 4, figsize=(LARG_TOTAL, 3.6), sharey=True,
                            gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    itens = [("rmse_teste", r"RMSE teste [kg/m$^3$]", 2.0, False, None),
             ("pct_viola_monotonia_malha_fina", "% viol. monotonia", 0.08, False, None),
             ("salto_na_sat_7p2MPa", r"salto [kg/m$^3$]", None, True, 255.0),
             ("diametro_residuo_rms", r"resíduo diâm. [kg/m$^3$]", 4.5, False, None)]
    for k, (ax, (c, nome, xmax, pts, ref)) in enumerate(zip(axs, itens)):
        mu, sd, en = col(c)
        barras_h(ax, mu, sd, en, cores, ref=ref, pontos=pts, xmax=xmax, fmt=2 if c != "diametro_residuo_rms" else 1)
        if pts:
            ax.set_xlim(250, 295); ax.set_xticks([255, 270, 285])
        if c == "pct_viola_monotonia_malha_fina":
            ax.set_xticks([0, 0.04, 0.08])
        ax.set_xlabel(nome)
        y = -0.5
        for g in grupos[:-1]:                                    # separadores entre grupos
            y += len(g); ax.axhline(y, color=estilo.GRADE, lw=0.8)
        rotulo(ax, "abcd"[k], x=0.0)
    axs[0].set_yticks(range(len(rot))); axs[0].set_yticklabels(rot)
    h = axs[3].plot([], [], "D", ms=5, mfc="white", mec=C_DADOS, label="ensemble (5 redes)")
    h += axs[3].plot([], [], "s", ms=6, color=estilo.TEXTO2, label="média ± desvio (5 sementes)")
    fig.legend(handles=h, loc="outside lower center", ncol=2, handletextpad=0.3)
    virgula(fig)
    estilo.salvar(fig, "ex4_pinn")


def fig_perdas(prev):
    """RMSE de treino/teste da v1 e do final (semente 0): (a) Adam + cosseno; (b) L-BFGS."""
    v1tr, v1te = prev["hist_v1_tr"], prev["hist_v1_te"]
    tr, te, na = prev["hist_v3_tr"], prev["hist_v3_te"], int(prev["hist_v3_nadam"])
    fig, axs = plt.subplots(1, 2, figsize=(LARG_TOTAL, 2.45), sharey=True,
                            gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axs[0]
    ep = np.arange(1, na + 1)
    ax.plot(ep, v1tr[:na], color=C_V1, lw=1.2, label="v1 treino")
    ax.plot(ep, v1te[:na], color=C_V1, lw=1.2, ls=(0, (3, 1.5)), label="v1 teste")
    ax.plot(ep, tr[:na], color=C_FINAL, lw=1.2, label="final treino")
    ax.plot(ep, te[:na], color=C_FINAL, lw=1.2, ls=(0, (3, 1.5)), label="final teste")
    ax.set_yscale("log"); ax.set_xlim(0, na); ax.set_ylim(0.1, 300)
    ax.set_xlabel("época (Adam + cosseno)"); ax.set_ylabel(r"RMSE [kg/m$^3$]")
    ax.grid(True, which="major")
    ax.legend(ncol=2, loc="upper right", handlelength=2.0, columnspacing=1.0)
    rotulo(ax, "a")
    ax = axs[1]
    it = np.arange(1, len(tr) - na + 1)
    ax.plot(it, tr[na:], color=C_FINAL, lw=1.2)
    ax.plot(it, te[na:], color=C_FINAL, lw=1.2, ls=(0, (3, 1.5)))
    ax.axhline(tr[na - 1], color=estilo.TEXTO2, lw=0.6, ls=":")
    ax.set_xlim(0, it[-1]); ax.set_xlabel("avaliação (L-BFGS)")
    ax.grid(True, which="major")
    ax.text(0.95, 0.95, f"treino {num(tr[na - 1])} → {num(tr[-1])}\nteste {num(te[na - 1])} → {num(te[-1])}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8)
    rotulo(ax, "b")
    virgula(fig)
    estilo.salvar(fig, "ex4_perdas")


# =====================================================================================
# 4) superfícies rho(T,P): dados (original) x preditas, em 3D, e cortes
# =====================================================================================
ARQ_SUP = os.path.join(CACHE, "ex4_superficies.npz")
DOM = (288.15, 318.15, 7.0e6, 8.0e6)             # domínio dos dados (T0, T1, P0, P1)
ZOOM = (301.3, 304.8, 7.0e6, 7.42e6)             # janela em torno do trecho de saturação
NORM_RHO = colors.Normalize(150, 900)            # mesma escala de cores do ex4_dados
VISTA_A = dict(elev=26, azim=-58)                # câmera do lado do vapor (T alto, P baixo): vê a parede
VISTA_B = dict(elev=8, azim=-80)                 # de frente para a isóbara de 7 MPa: perfil do degrau
VISTA_Z = dict(elev=14, azim=-128)               # janela ZOOM: olhando AO LONGO da saturação (parede de perfil)
ISOTERMAS = [5, 9, 10, 13]                       # colunas da malha dos dados (T = 296,0 / 302,4 / 303,9 / 308,7 K)
ISOBARAS = [0, 4, 8, 19]                         # linhas da malha dos dados (P = 7,00 / 7,21 / 7,42 / 8,00 MPa)


def grade_ramos(Ps, jan=DOM, nl=100, nv=100, eps=2e-3):
    """
    Malha curvilínea que se ajusta à saturação: em cada linha P, nl nós no ramo líquido
    [T0 ; T_b - eps] e nv no ramo vapor/gás [T_b + eps ; T1], com T_b = T_sat(P) (Wagner) abaixo
    de P_c e T_c acima. A célula entre os dois ramos fica vertical (largura 2 eps = 4 mK), então um
    salto verdadeiro aparece como parede vertical nítida, sem rampa interpolada pelo gráfico.
    """
    T0, T1 = jan[:2]
    Ps = np.asarray(Ps, float)
    Tb = np.array([m4.brentq_tsat(p) if p < PC else TC for p in Ps])
    s_l, s_v = np.linspace(0, 1, nl), np.linspace(0, 1, nv)
    TL = T0 + s_l[None] * (Tb[:, None] - eps - T0)
    TV = Tb[:, None] + eps + s_v[None] * (T1 - Tb[:, None] - eps)
    return np.hstack([TL, TV]), np.repeat(Ps[:, None], nl + nv, axis=1)


def superficie_dados(Ps, jan=DOM, nl=100, nv=100):
    """
    Superfície 'original' a partir dos 400 pontos CoolProp: interpolação linear ao longo de T em
    cada isóbara dos dados, separadamente em cada ramo, com as bordas do salto nas densidades
    saturadas de Span–Wagner em T_sat(P); entre isóbaras, interpolação linear em P na
    coordenada do ramo. Nada é ajustado: é a malha dos dados com o degrau no lugar certo.
    """
    T0, T1 = jan[:2]
    T, P, rho = vis.carregar_dados()
    Tu, Pu, Z = vis.malha(T, P, rho)
    s_l, s_v = np.linspace(0, 1, nl), np.linspace(0, 1, nv)

    def linha_ramos(p, zrow):
        tb = m4.brentq_tsat(p) if p < PC else TC
        if p < PC:
            rl, rv = m4.densidades_saturadas_SW(tb)
            liq, vap = Tu < tb, Tu > tb
            xl, yl = np.r_[Tu[liq], tb], np.r_[zrow[liq], rl]
            xv, yv = np.r_[tb, Tu[vap]], np.r_[rv, zrow[vap]]
        else:
            xl = xv = Tu; yl = yv = zrow
        return np.r_[np.interp(T0 + s_l * (tb - T0), xl, yl), np.interp(tb + s_v * (T1 - tb), xv, yv)]

    Zs = np.stack([linha_ramos(p, Z[j]) for j, p in enumerate(Pu)])
    out = np.stack([[np.interp(p, Pu, Zs[:, k]) for k in range(nl + nv)] for p in Ps])
    for i, p in enumerate(Ps):                      # bordas exatas do salto na saturação
        if p <= PC:
            rl, rv = m4.densidades_saturadas_SW(m4.brentq_tsat(p) if p < PC else TC)
            out[i, nl - 1], out[i, nl] = rl, rv
    return out


def gerar_superficies(refazer=False):
    """Previsões nas malhas das figuras de superfície -> cache próprio (só avalia; não treina)."""
    if os.path.exists(ARQ_SUP) and not refazer:
        sup = dict(np.load(ARQ_SUP))
        if "zsup_T" in sup:
            return sup
    if not os.path.exists(ARQ_MODELOS):
        gerar_previsoes()
    f = carregar_preditores(torch.load(ARQ_MODELOS, weights_only=False))
    T, P, rho = vis.carregar_dados()
    Tu, Pu, _ = vis.malha(T, P, rho)
    out = {}
    for pre, jan, nP, n in [("sup", DOM, 200, 100), ("zsup", ZOOM, 160, 120)]:
        Ps = np.unique(np.r_[np.linspace(jan[2], jan[3], nP), PC])
        TT, PP = grade_ramos(Ps, jan, n, n)
        out[f"{pre}_T"], out[f"{pre}_P"], out[f"{pre}_nl"] = TT, PP, n
        out[f"{pre}_dados"] = superficie_dados(Ps, jan, n, n)
        for k in ["tp", "v1", "v3"]:
            out[f"{pre}_{k}"] = f[k](TT, PP)
    xP = np.linspace(7e6, 8e6, 1201); xT = np.linspace(DOM[0], DOM[1], 1201)    # cortes
    out["corte_xP"], out["corte_xT"] = xP, xT
    for k in ["tp", "v3"]:
        out[f"iso_T_{k}"] = np.stack([f[k](np.full_like(xP, Tu[i]), xP) for i in ISOTERMAS])
        out[f"iso_P_{k}"] = np.stack([f[k](xT, np.full_like(xT, Pu[j])) for j in ISOBARAS])
    np.savez_compressed(ARQ_SUP, **out)
    print(f"[cache] superfícies salvas em {ARQ_SUP}")
    return out


def _eixo3d(ax, vista, jan=DOM, zlim=(150, 900), zlab=True):
    ax.view_init(**vista)
    ax.set_box_aspect((1.25, 1, 0.85))
    ax.set_xlim(*jan[:2]); ax.set_ylim(jan[2] / 1e6, jan[3] / 1e6); ax.set_zlim(*zlim)
    if jan == DOM:
        ax.set_xticks([290, 300, 310]); ax.set_yticks([7.0, 7.5, 8.0]); ax.set_zticks([200, 400, 600, 800])
    else:
        ax.set_xticks([302, 303, 304]); ax.set_yticks([7.0, 7.2, 7.4]); ax.set_zticks([300, 400, 500, 600, 700])
    ax.set_xlabel("T [K]", labelpad=-2); ax.set_ylabel("P [MPa]", labelpad=-1)
    ax.set_zlabel(r"$\rho$ [kg/m$^3$]" if zlab else "", labelpad=1)
    ax.tick_params(axis="both", pad=-2)
    ax.tick_params(axis="z", pad=1)
    ax.set_facecolor((1, 1, 1, 0))
    for e in (ax.xaxis, ax.yaxis, ax.zaxis):
        e.pane.set_facecolor((1, 1, 1, 0)); e.pane.set_edgecolor(estilo.GRADE)
        e._axinfo["grid"].update(color=estilo.GRADE, linewidth=0.5)


def _sombra(TT, PP, Z, jan, zlim):
    """
    Cores viridis (escala comum) com sombreamento lambertiano |n.L| calculado nas coordenadas
    normalizadas da caixa: o valor absoluto evita faces 'de costas' pretas nas células verticais.
    """
    X = (TT - jan[0]) / (jan[1] - jan[0]) * 1.25
    Y = (PP - jan[2]) / (jan[3] - jan[2])
    W = (Z - zlim[0]) / (zlim[1] - zlim[0]) * 0.85
    Q = np.stack([X, Y, W], -1)
    d1, d2 = Q[1:, 1:] - Q[:-1, :-1], Q[:-1, 1:] - Q[1:, :-1]
    n = np.cross(d1, d2); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    L = np.array([0.45, -0.55, 0.70]); L /= np.linalg.norm(L)
    k = 0.62 + 0.38 * np.abs(n @ L)
    Zf = 0.25 * (Z[1:, 1:] + Z[:-1, :-1] + Z[1:, :-1] + Z[:-1, 1:])
    fc = plt.get_cmap(cmap_seq)(NORM_RHO(Zf))
    fc[..., :3] *= k[..., None]
    return np.pad(fc, ((0, 1), (0, 1), (0, 0)), mode="edge")


def _superficie3d(ax, sup, pre, chave, jan=DOM, zlim=(150, 900), n_parede=12):
    """Superfície na malha curvilínea + parede do salto em degradê + bordas de saturação + ponto crítico."""
    TT, PP, Z, nl = sup[f"{pre}_T"], sup[f"{pre}_P"], sup[f"{pre}_{chave}"], int(sup[f"{pre}_nl"])
    w = np.linspace(0, 1, n_parede + 2)[1:-1]           # nós extras dentro da célula vertical
    ins = lambda A: A[:, nl - 1, None] + w[None] * (A[:, nl, None] - A[:, nl - 1, None])
    TT, PP, Z = [np.hstack([A[:, :nl], ins(A), A[:, nl:]]) for A in (TT, PP, Z)]
    Zc = np.clip(Z, *zlim)
    ax.plot_surface(TT, PP / 1e6, Zc, facecolors=_sombra(TT, PP, Zc, jan, zlim), rstride=1, cstride=1,
                    lw=0, antialiased=False, shade=False, rasterized=True, zorder=1)
    Ps = np.linspace(max(jan[2], 7e6), PC, 150)
    Ts = np.array([m4.brentq_tsat(p) for p in Ps[:-1]] + [TC])
    rl, rv = m4.densidades_saturadas_SW(Ts)
    for r in (rl, rv):                                   # bordas do salto (rho_l e rho_v de Span–Wagner)
        ax.plot(Ts, Ps / 1e6, r, zorder=4, **{**SAT_EST, "lw": 1.2,
                "path_effects": [pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()]})
    ax.plot([TC], [PC / 1e6], [RHOC], **{**PC_EST, "ms": 10, "zorder": 6})


def _pontos3d(ax, s=2.0):
    T, P, rho, itr, ite = dados()
    ax.scatter(T[itr], P[itr] / 1e6, rho[itr], s=s, c=C_DADOS, lw=0, depthshade=False, zorder=5)
    ax.scatter(T[ite], P[ite] / 1e6, rho[ite], s=s * 3.5, facecolors="none", edgecolors=CORES["teste"],
               lw=0.6, depthshade=False, zorder=5)


def _colorbar_rho(fig, rect, **kw):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM_RHO, cmap=cmap_seq), cax=cax, **kw)
    cb.set_label(r"$\rho$ [kg/m$^3$]")
    return cb


def _rot3d(ax, txt):
    ax.text2D(0.0, 1.0, txt, transform=ax.transAxes, fontsize=9, va="top", ha="left")


def _fig_par_3d(chave, nome, pontos):
    """Duas vistas (A: parede vista do lado do vapor; B: perfil a partir de P baixo), mesma escala."""
    sup = gerar_superficies()
    fig = plt.figure(figsize=(LARG_TOTAL, 3.05), layout="none")
    rects = [[-0.04, 0.0, 0.50, 1.0], [0.44, 0.0, 0.50, 1.0]]
    for k, (r, vista) in enumerate(zip(rects, [VISTA_A, VISTA_B])):
        ax = fig.add_axes(r, projection="3d", computed_zorder=False)
        _superficie3d(ax, sup, "sup", chave)
        if pontos:
            _pontos3d(ax)
        _eixo3d(ax, vista, zlab=(k == 1))
        if k == 0:                       # rótulo z da vista A posto à mão (o automático cai sobre (b))
            ax.text2D(0.95, 0.80, r"$\rho$ [kg/m$^3$]", transform=ax.transAxes, ha="center", va="bottom",
                      fontsize=9)
        ax.text2D(0.08, 0.95, f"({'ab'[k]})", transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="top")
    _colorbar_rho(fig, [0.985, 0.2, 0.017, 0.62])
    virgula(fig)
    estilo.salvar(fig, nome)


def fig_superficie_original(prev):
    """Superfície dos dados CoolProp (400 pontos) com o salto na saturação; duas vistas."""
    _fig_par_3d("dados", "ex4_superficie_original", pontos=True)


def fig_superficie_predita(prev):
    """Superfície do modelo final (ensemble v3) na malha fina 201 x 200, mesmas vistas e cores."""
    _fig_par_3d("v3", "ex4_superficie_predita", pontos=True)


def fig_superficies_lado_a_lado(prev):
    """2 x 2, janela em torno da saturação, mesma vista e escala: dados | MLP(T,P) | v1 | final."""
    sup = gerar_superficies()
    T, P, rho, itr, ite = dados()
    casos = [("dados", "dados (CoolProp)", None), ("tp", "MLP(T,P)", "tp"), ("v1", "v1", "v1"),
             ("v3", "final (v3)", "v3")]
    fig = plt.figure(figsize=(LARG_TOTAL, 5.3), layout="none")
    rects = [[-0.02, 0.54, 0.5, 0.46], [0.48, 0.54, 0.5, 0.46], [-0.02, 0.08, 0.5, 0.46], [0.48, 0.08, 0.5, 0.46]]
    for k, (r, (ch, nome, m)) in enumerate(zip(rects, casos)):
        ax = fig.add_axes(r, projection="3d", computed_zorder=False)
        _superficie3d(ax, sup, "zsup", ch, jan=ZOOM, zlim=(250, 720))
        _eixo3d(ax, VISTA_Z, jan=ZOOM, zlim=(250, 720))
        txt = f"({'abcd'[k]}) {nome}"
        if m is not None:
            txt += f"\nRMSE teste {num(rmse(rho[ite], prev[f'p400_{m}'][ite]))} kg/m³"
        ax.text2D(0.08, 0.97, txt, transform=ax.transAxes, fontsize=8.5, va="top")
    cb = _colorbar_rho(fig, [0.3, 0.035, 0.4, 0.016], orientation="horizontal")
    virgula(fig)
    estilo.salvar(fig, "ex4_superficies_lado_a_lado")


def fig_vistas_cortes(prev):
    """Pequenos múltiplos 2 x 4: isotermas rho(P) e isóbaras rho(T) do final + dados."""
    sup = gerar_superficies()
    T, P, rho, itr, ite = dados()
    Tu, Pu, _ = vis.malha(T, P, rho)
    eh_teste = np.zeros(len(T), bool); eh_teste[ite] = True
    fig, axs = plt.subplots(2, 4, figsize=(LARG_TOTAL, 3.6), sharey=True)
    for lin, (cols, xs, chave, fixo, unid) in enumerate(
            [(ISOTERMAS, sup["corte_xP"] / 1e6, "iso_T", Tu, "K"), (ISOBARAS, sup["corte_xT"], "iso_P", Pu / 1e6, "MPa")]):
        for c, idx in enumerate(cols):
            ax = axs[lin, c]
            ax.plot(xs, sup[f"{chave}_tp"][c], color=C_TP, lw=1.0, zorder=2)
            ax.plot(xs, sup[f"{chave}_v3"][c], color=C_FINAL, lw=1.5, zorder=3)
            msk = np.isclose(T, Tu[idx]) if lin == 0 else np.isclose(P, Pu[idx])
            x = (P / 1e6 if lin == 0 else T)
            ax.plot(x[msk & ~eh_teste], rho[msk & ~eh_teste], "o", color=C_DADOS, ms=2.8, zorder=4)
            ax.plot(x[msk & eh_teste], rho[msk & eh_teste], "o", ms=3.6, mfc="white", mec=CORES["teste"],
                    mew=0.8, zorder=5)
            v = fixo[idx]
            ax.text(0.96, 0.04 if lin == 0 else 0.96, f"{num(v, 1 if lin == 0 else 2)} {unid}", transform=ax.transAxes,
                    fontsize=8, ha="right", va="bottom" if lin == 0 else "top")
            ax.axhline(RHOC, color=estilo.TEXTO2, lw=0.6, ls="--", zorder=1)
            ax.set_ylim(150, 900)
            if lin == 0:
                ax.set_xlim(7.0, 8.0); ax.set_xticks([7.0, 7.5, 8.0])
                ax.set_xlabel("P [MPa]")
            else:
                ax.set_xlim(*DOM[:2]); ax.set_xticks([290, 300, 310])
                ax.set_xlabel("T [K]")
        axs[lin, 0].set_ylabel(r"$\rho$ [kg/m$^3$]")
    rotulo(axs[0, 0], "a", x=-0.3); rotulo(axs[1, 0], "b", x=-0.3)
    h = axs[0, 0].plot([], [], color=C_FINAL, lw=1.5, label="final (v3)")
    h += axs[0, 0].plot([], [], color=C_TP, lw=1.0, label="MLP(T,P)")
    h += axs[0, 0].plot([], [], "o", color=C_DADOS, ms=2.8, label="treino")
    h += axs[0, 0].plot([], [], "o", ms=3.6, mfc="white", mec=CORES["teste"], mew=0.8, label="teste")
    fig.legend(handles=h, loc="outside lower center", ncol=4, handletextpad=0.4)
    virgula(fig)
    estilo.salvar(fig, "ex4_vistas_cortes")


FIGURAS = {"dados": fig_dados, "coordenadas": fig_coordenadas, "helice_3d": fig_helice_3d,
           "comparacao_superficies": fig_comparacao_superficies, "salto": fig_salto,
           "ponto_critico": fig_ponto_critico, "evolucao": fig_evolucao,
           "comparacao_justa": fig_comparacao_justa, "pinn": fig_pinn, "perdas": fig_perdas,
           "superficie_original": fig_superficie_original, "superficie_predita": fig_superficie_predita,
           "superficies_lado_a_lado": fig_superficies_lado_a_lado, "vistas_cortes": fig_vistas_cortes}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    t0 = time.time()
    aplicar_estilo()
    prev = gerar_previsoes(retreinar="--retreinar" in sys.argv)
    T, P, rho, itr, ite = dados()
    for k in ["tp", "v1", "v2", "v3", "h1", "h2", "rth"]:
        print(f"  RMSE teste {k:4s}: {rmse(rho[ite], prev['p400_' + k][ite]):6.2f}")
    print(f"  suavização δ={DELTA_SUAVE}: mudança máx. nos pontos de treino = {float(prev['suave_mud_treino']):.2f} kg/m3")
    for nome, f in FIGURAS.items():
        if args and not any(a in nome for a in args):
            continue
        f(prev)
        print(f"  figura ex4_{nome}")
    print(f"tempo: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
