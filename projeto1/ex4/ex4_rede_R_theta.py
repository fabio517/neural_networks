"""
ex4_rede_R_theta.py -- Exercício 4 (parte b): densidade do CO2 com redes em (T,P) e em (R, Theta')
=====================================================================================================

Objetivo
--------
"Aprender" rho(T, P) do CO2 perto do ponto crítico (400 pontos, 300 treino / 100 teste,
semente 0, a MESMA divisão da v1) para usar a rede como função contínua num simulador.

Parte v1 (mantida para comparação)
  (i)   MLP baseline com entradas (T, P) normalizadas;
  (ii)  MLP com entradas (R, Theta'), coordenadas polares centradas no ponto crítico,
        com Theta' medido a partir da linha de saturação (salto vapor/líquido na fronteira
        Theta' = 0 | 2*pi do domínio);
  (iii) funções HELICOIDAIS paramétricas H1 (rampa) e H2 (sigmoide):
          rho = rho_c + a R^beta G(Theta') + fundo(t,p);
  (iv)  HÍBRIDO v1: H2 + R^beta * 100 * MLP[32,32](R, Theta'), beta livre ou fixo = 0.326,
        Adam + cosseno (6000 épocas).

Parte v2 (estudo de melhorias, várias sementes, escolhas por validação cruzada)
  * robustez: 5 sementes por estratégia (média ± desvio) e ENSEMBLE (média das 5 redes)
    com banda de incerteza (desvio entre as redes);
  * otimização: refinamento L-BFGS (full-batch, busca de Wolfe) depois de Adam+cosseno;
  * entradas: (R, Theta'), (R^beta, Theta') ou (R, cos Theta', sin Theta').  Com (cos, sin)
    a correção da rede é PERIÓDICA em Theta' e o salto na saturação passa a ser só o da
    hélice, 2 a R^beta (lei de escala da curva de coexistência);
  * física como restrição suave (como loss2/loss3 da aula de vigas): penaliza
    d rho/dT > 0 e d rho/dP < 0, calculadas por AUTOGRAD em pontos de colocação (sem rótulo)
    sorteados no domínio; as coordenadas (R, Theta') são diferenciáveis em torch;
  * ativação GELU, largura [64,64], peso maior na perda perto do ponto crítico;
  * k-fold (k=5) NO TREINO escolhe a configuração (o teste nunca é usado para escolher);
  * suavização C-infinito para o simulador, com delta escolhido por critério;
  * nova métrica física: erro das densidades saturadas rho_l, rho_v previstas na linha de
    saturação contra as equações auxiliares de Span & Wagner (1996) (não usadas no treino).

Parte v3 (princípios de PINN; `python ex4_rede_R_theta.py pinn`)
  * modelo de Gibbs ("PINN por construção"): a rede aprende g(T,P) e rho = 1/(dg/dP) por
    autograd; continuidade de g na saturação por construção ou por penalidade;
  * restrições na linha de saturação: diâmetro retilíneo (sem rótulos) e "condição de contorno"
    com as densidades saturadas de Span & Wagner (conhecimento físico externo);
  * colocação adaptativa (RAR), pesos fixos (CV) vs adaptativos (Wang et al.; Kendall et al.),
    curriculum (monotonia em rampa no Adam);
  * comparação justa: MLP (T,P) com o MESMO protocolo v2 (Adam+cos+L-BFGS, 5 sementes, ensemble).
  Saídas: resultados_pinn.csv, figs/ex4_pinn_estrategias.png, ex4_comparacao_justa_TP_vs_Rtheta.png,
  ex4_pinn_gibbs.png, ex4_pinn_diametro.png.

Como rodar
----------
    cd projeto1_v3/ex4
    python ex4_rede_R_theta.py       # v1 + v2: ~4-5 min em CPU com 4 processos de 1 thread cada
                                     # (variável EX4_PROC muda o nº de processos)
    python ex4_rede_R_theta.py pinn  # v3: ~25 min de CPU (~7 min com 4 núcleos livres)
Saídas: figs/*.png, resultados.csv, resultados_arquiteturas.csv, resultados_melhorias.csv,
        resultados_melhorias_sementes.csv, resultados_suavizacao.csv
Depende de ../comum.py (ANN, set_seed, ...) e de ex4_visualizacao.py (coordenadas, dados).
"""
import copy
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors

AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AQUI, ".."))
sys.path.insert(0, AQUI)
from comum import ANN, set_seed, count_parameters, rmse, r2, np_to_th  # noqa: E402
import ex4_visualizacao as vis  # noqa: E402
from ex4_visualizacao import (TC, PC, RHOC, DT, DP, carregar_dados, separar_treino_teste,  # noqa: E402
                              coordenadas_R_theta, adimensionalizar, psat_wagner,
                              T_P_de_R_theta, salvar)

# Com redes pequenas e 300 pontos, 1 thread por processo é MAIS rápido; o paralelismo vem
# de rodar vários treinos (sementes/folds) ao mesmo tempo em processos separados.
torch.set_num_threads(1)
N_PROC = int(os.environ.get("EX4_PROC", min(4, os.cpu_count() or 1)))
SEMENTE = 0
EPOCAS = 6000
LR = 3e-3
R_CRIT = 0.4            # "perto do ponto crítico": R < 0.4 (~ +-6 K, +-0.2 MPa)
BETA_ISING = 0.326      # expoente crítico da curva de coexistência (Ising 3D)
N_SEMENTES = 5          # sementes por estratégia (inicialização da rede)
K_FOLDS = 5             # validação cruzada no conjunto de treino
NOME_V2 = "v2: ensemble 5× (final)"
CORES = {"MLP (T,P)": "tab:gray", "MLP (R,Θ')": "tab:blue", "Hélice H1 (rampa)": "tab:orange",
         "Hélice H2 (sigmoide)": "tab:green", "Híbrido H2 + R^β·MLP": "tab:red",
         "Híbrido β=0.326 (Ising)": "tab:purple", NOME_V2: "k", "v2: 1 rede (semente 0)": "k"}


# =============================================================== entradas
def entradas_TP(T, P):
    """Entradas do baseline: (T [K], P [MPa]); a ANN padroniza internamente."""
    return np.column_stack([T, np.asarray(P) / 1e6])


def entradas_Rth(T, P):
    """Entradas da rede polar: (R, Theta') com Theta' em [0, 2pi)."""
    R, _, thl = coordenadas_R_theta(T, P)
    return np.column_stack([R, thl])


ENTRADAS = {"(T,P)": entradas_TP, "(R,Θ')": entradas_Rth}


def feats_polar(T, P, dtype=torch.float32):
    """Matriz (t, p, R, Theta') usada pelos modelos paramétricos/híbrido."""
    t, p = adimensionalizar(T, P)
    R, _, thl = coordenadas_R_theta(T, P)
    return torch.tensor(np.column_stack([t, p, R, thl]), dtype=dtype)


# Versão TORCH (diferenciável) das coordenadas, para derivadas d rho/dt, d rho/dp por autograd.
# Theta_s(R) é a mesma tabela de ex4_visualizacao, interpolada linearmente.
_R_SAT_T = torch.tensor(vis._R_SAT.copy(), dtype=torch.float32)
_TH_SAT_T = torch.tensor(vis._TH_SAT.copy(), dtype=torch.float32)
T_LIM = ((288.15 - TC) / DT, (318.15 - TC) / DT)        # domínio dos dados em t
P_LIM = ((7.0e6 - PC) / DP, (8.0e6 - PC) / DP)          # e em p


def theta_sat_torch(R):
    Rc = R.clamp(float(_R_SAT_T[0]), float(_R_SAT_T[-1]))
    i = torch.searchsorted(_R_SAT_T, Rc.detach()).clamp(1, len(_R_SAT_T) - 1)
    w = (Rc - _R_SAT_T[i - 1]) / (_R_SAT_T[i] - _R_SAT_T[i - 1])
    return _TH_SAT_T[i - 1] + w * (_TH_SAT_T[i] - _TH_SAT_T[i - 1])


def feats_torch(tp):
    """(t, p) -> (t, p, R, Theta') diferenciável (mesmo resultado que feats_polar)."""
    t, p = tp[:, 0], tp[:, 1]
    R = torch.sqrt(t ** 2 + p ** 2 + 1e-12)
    thl = torch.remainder(torch.atan2(p, t) - theta_sat_torch(R), 2 * np.pi)
    return torch.stack([t, p, R, thl], 1)


def pontos_colocacao(n, gen=None):
    """n pontos (t, p) uniformes no domínio dos dados (sem rótulo)."""
    u = torch.rand(n, 2, generator=gen)
    return torch.stack([T_LIM[0] + (T_LIM[1] - T_LIM[0]) * u[:, 0],
                        P_LIM[0] + (P_LIM[1] - P_LIM[0]) * u[:, 1]], 1)


# ===================================================== funções helicoidais
class Helicoide(nn.Module):
    """
    Superfície helicoidal paramétrica em torno do ponto crítico:
        rho = rho_c + a R^beta G(Theta') + fundo(t, p)
    tipo = "rampa"    -> G = Theta'/pi - 1                       (hélice "linear")
    tipo = "sigmoide" -> G = degrau tanh normalizado em u = -cos(Theta'/2), com
                         inclinação kappa(R) = k0 R^-gamma e centro u0.
    Em ambos G(0+) = -1 (vapor saturado) e G(2pi-) = +1 (líquido saturado): o salto no
    corte é 2 a R^beta, que imita a curva de coexistência rho_l - rho_v ~ (Tc - T)^beta.
    """

    def __init__(self, tipo="sigmoide", beta_fixo=None):
        super().__init__()
        self.tipo = tipo
        self.log_a = nn.Parameter(torch.tensor(np.log(250.0)))
        self.beta_raw = nn.Parameter(torch.tensor(-0.7))     # beta = sigmoid(.) ~ 0.33
        if beta_fixo is not None:                            # expoente crítico imposto (não treinado)
            self.beta_raw.data = torch.logit(torch.tensor(float(beta_fixo)))
            self.beta_raw.requires_grad_(False)
        self.log_k0 = nn.Parameter(torch.tensor(np.log(3.0)))
        self.gamma_raw = nn.Parameter(torch.tensor(-1.4))    # gamma = 2 sigmoid(.) ~ 0.4
        self.u0 = nn.Parameter(torch.tensor(0.0))
        self.b = nn.Parameter(torch.zeros(5))                # fundo regular

    @property
    def beta(self):
        return torch.sigmoid(self.beta_raw)

    def G(self, R, thl):
        if self.tipo == "rampa":
            return thl / np.pi - 1.0
        k = torch.exp(self.log_k0) * R.clamp_min(1e-6) ** (-2 * torch.sigmoid(self.gamma_raw))
        s = lambda v: torch.tanh(k * (v - self.u0))
        u = -torch.cos(thl / 2)                              # -1 em Theta'=0, +1 em 2pi
        return 2 * (s(u) - s(-torch.ones_like(u))) / (s(torch.ones_like(u)) - s(-torch.ones_like(u))) - 1

    def fundo(self, t, p):
        return (self.b[0] * t + self.b[1] * p + self.b[2] * t ** 2 + self.b[3] * t * p
                + self.b[4] * p ** 2) * 100.0                # escala ~100 kg/m3 por unidade

    def forward(self, X):
        """X = colunas (t, p, R, Theta') em tensores."""
        t, p, R, thl = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        return (RHOC + torch.exp(self.log_a) * R.clamp_min(0) ** self.beta * self.G(R, thl)
                + self.fundo(t, p))


def entradas_mlp(feat, R, thl, lib=np):
    """Entradas da MLP do híbrido: 'Rth' = (R, Θ'), 'Rb' = (R^β, Θ'), 'cs' = (R, cos Θ', sin Θ')."""
    if feat == "Rb":
        return lib.stack([R ** BETA_ISING, thl], 1)
    if feat == "cs":
        return lib.stack([R, lib.cos(thl), lib.sin(thl)], 1)
    return lib.stack([R, thl], 1)


class Hibrido(nn.Module):
    """
    rho = H2(t,p,R,Θ') + R^beta * 100 * MLP(entradas normalizadas): hélice + rede no resíduo.
    v1: feat='Rth', ativação tanh.  Com feat='cs' a correção é periódica em Θ' e o salto na
    saturação fica igual ao da hélice (2 a R^beta).
    """

    def __init__(self, helice, hidden=(32, 32), stats=None, act=nn.Tanh, feat="Rth"):
        super().__init__()
        self.helice, self.feat = helice, feat
        nin = 3 if feat == "cs" else 2
        self.mlp = ANN(nin, list(hidden), 1, act).model      # reaproveita o construtor da ANN
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)  # começa = H2
        self.register_buffer("mu", torch.tensor(stats[0], dtype=torch.float32))
        self.register_buffer("sd", torch.tensor(stats[1], dtype=torch.float32))

    def forward(self, X):
        R = X[:, 2].clamp_min(0)
        z = (entradas_mlp(self.feat, R, X[:, 3], torch) - self.mu) / self.sd
        return self.helice(X) + R ** self.helice.beta * 100.0 * self.mlp(z)[:, 0]


def stats_entradas(feat, X):
    F = entradas_mlp(feat, np.asarray(X[:, 2]), np.asarray(X[:, 3]))
    return F.mean(0), F.std(0)


ATIV = {"tanh": nn.Tanh, "gelu": nn.GELU, "silu": nn.SiLU}
CFG_V1 = dict(hidden=(32, 32), act="tanh", feat="Rth", epocas=EPOCAS, lr=2e-3, beta_fixo=BETA_ISING,
              lbfgs=0, lam=0.0, ncol=1000, wcrit=0.0)


def montar_hibrido(cfg, h2_estado, Xtr):
    H = Helicoide("sigmoide", beta_fixo=cfg["beta_fixo"])
    H.load_state_dict(h2_estado)
    return Hibrido(H, cfg["hidden"], stats_entradas(cfg["feat"], Xtr), ATIV[cfg["act"]], cfg["feat"])


def penalidade_monotonia(modelo, tp):
    """
    Física como restrição suave: média de relu(d rho/dt)^2 + relu(-d rho/dp)^2 nos pontos de
    colocação (derivadas por autograd através das coordenadas (R, Θ')). Pontos com R < 0.02
    ficam de fora: lá d rho ~ R^(beta-1) diverge (singularidade crítica).
    """
    tp = tp.clone().requires_grad_(True)
    F = feats_torch(tp)
    g = torch.autograd.grad(modelo(F).sum(), tp, create_graph=True)[0] / 100.0
    ok = (F[:, 2] > 0.02).float()
    return (ok * (torch.relu(g[:, 0]) ** 2 + torch.relu(-g[:, 1]) ** 2)).mean()


def treinar_hibrido(cfg, semente, h2_estado, Xtr, ytr, Xte=None, yte=None):
    """
    Treina o híbrido: Adam + cosseno (só dados) e, se cfg['lbfgs'] > 0, refinamento L-BFGS
    full-batch (busca de Wolfe) com perda = dados + lam * penalidade de monotonia em
    4*ncol pontos de colocação fixos. cfg['wcrit'] > 0 pondera a perda perto do ponto crítico.
    Devolve o modelo e os históricos de RMSE (treino, teste) por época/iteração.
    """
    torch.manual_seed(semente); np.random.seed(semente)
    M = montar_hibrido(cfg, h2_estado, Xtr)
    X, y = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(ytr, dtype=torch.float32)
    w = 1 + cfg["wcrit"] * torch.exp(-X[:, 2] / 0.3); w = w / w.mean()
    tem_te = Xte is not None
    if tem_te:
        Xt, yt = torch.as_tensor(Xte, dtype=torch.float32), torch.as_tensor(yte, dtype=torch.float32)
    h_tr, h_te = [], []

    def registra(loss_dados):
        h_tr.append(100 * loss_dados ** 0.5)
        if tem_te:
            with torch.no_grad():
                h_te.append(100 * (((M(Xt) - yt) / 100) ** 2).mean().item() ** 0.5)

    opt = torch.optim.Adam(M.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epocas"], eta_min=cfg["lr"] / 50)
    for _ in range(cfg["epocas"]):
        opt.zero_grad()
        loss = (w * ((M(X) - y) / 100) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        registra(loss.item())
    if cfg["lbfgs"] > 0:
        gen = torch.Generator().manual_seed(1000 + semente)
        tp = pontos_colocacao(4 * cfg["ncol"], gen)
        opt = torch.optim.LBFGS(M.parameters(), lr=1, max_iter=cfg["lbfgs"], history_size=50,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            ld = (w * ((M(X) - y) / 100) ** 2).mean()
            loss = ld + (cfg["lam"] * penalidade_monotonia(M, tp) if cfg["lam"] > 0 else 0)
            loss.backward()
            registra(ld.item())
            return loss
        opt.step(closure)
    return M, h_tr, h_te


def treinar_modelo_torch(modelo, Xtr, ytr, Xte, yte, epocas, lr, nome):
    """Adam + decaimento cosseno, perda MSE (escala de rho / 100). Usado nas hélices."""
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    yte_t = torch.tensor(yte, dtype=torch.float32)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epocas, eta_min=lr / 50)
    h_tr, h_te = [], []
    for ep in range(epocas):
        opt.zero_grad()
        loss = (((modelo(Xtr) - ytr_t) / 100.0) ** 2).mean()
        loss.backward()
        opt.step(); sched.step()
        with torch.no_grad():
            h_tr.append(100 * loss.item() ** 0.5)
            h_te.append(100 * (((modelo(Xte) - yte_t) / 100.0) ** 2).mean().item() ** 0.5)
    return h_tr, h_te


def _dtype(modelo):
    """float32 por padrão; float64 se a MLP do híbrido foi convertida com .double()."""
    return modelo.mlp[0].weight.dtype if hasattr(modelo, "mlp") else torch.float32


def preditor_torch(modelo):
    def f(T, P):
        with torch.no_grad():
            X = feats_polar(np.ravel(T), np.ravel(P), _dtype(modelo))
            return modelo(X).numpy().reshape(np.shape(T))
    return f


def preditor_ensemble(modelos, desvio=False):
    """Média (e, se pedido, desvio-padrão) das previsões de várias redes."""
    fs = [preditor_torch(M) for M in modelos]

    def f(T, P):
        Z = np.stack([g(T, P) for g in fs])
        return (Z.mean(0), Z.std(0)) if desvio else Z.mean(0)
    return f


def preditor_ann(modelo, entradas):
    return lambda T, P: modelo.predict(entradas(np.ravel(T), np.ravel(P))).reshape(np.shape(T))


# ======================================================= trabalhos paralelos
_DADOS = {}


def dados():
    """Dados e features carregados uma vez por processo."""
    if not _DADOS:
        T, P, rho = carregar_dados()
        _DADOS.update(T=T, P=P, rho=rho, X=feats_polar(T, P), R=coordenadas_R_theta(T, P)[0])
    return _DADOS


def executar(job):
    """Executa um treino (num processo do Pool). job['tipo'] in {'ann', 'helice', 'hib'}."""
    torch.set_num_threads(1)
    d = dados(); T, P, rho, X = d["T"], d["P"], d["rho"], d["X"]
    t0 = time.time()
    out = dict(id=job["id"])
    if job["tipo"] == "v3":                     # estudo PINN da v3 (definido mais abaixo)
        return executar_v3(job)
    if job["tipo"] == "ann":
        set_seed(SEMENTE)
        ent = ENTRADAS[job["entradas"]]
        Xa = ent(T, P); itr, ite = job["itr"], job["ite"]
        m = ANN(2, job["hidden"], 1, getattr(nn, job["act"]), epochs=EPOCAS, lr=LR)
        m.fit(Xa[itr], rho[itr], Xa[ite], rho[ite], verbose=False)
        sd = float(m.y_sd[0])
        out.update(modelo=m, htr=list(sd * np.sqrt(m.loss_history)), hte=list(sd * np.sqrt(m.test_loss_history)))
    elif job["tipo"] == "helice":
        itr, ite = job["itr"], job["ite"]
        H = Helicoide(job["forma"], beta_fixo=job.get("beta_fixo"))
        htr, hte = treinar_modelo_torch(H, X[itr], rho[itr], X[ite], rho[ite], 4000, 0.03, job["id"])
        out.update(estado=H.state_dict(), htr=htr, hte=hte)
    else:
        itr = job["itr"]
        ite = job.get("ite")
        M, htr, hte = treinar_hibrido(job["cfg"], job["semente"], job["h2"], X[itr].numpy(), rho[itr],
                                      None if ite is None else X[ite].numpy(), None if ite is None else rho[ite])
        out.update(estado=M.state_dict(), htr=htr, hte=hte)
        if "ival" in job:                       # validação cruzada: métricas no fold de validação
            iv = job["ival"]; f = preditor_torch(M); yp = f(T[iv], P[iv])
            perto = d["R"][iv] < R_CRIT
            out.update(rmse_val=rmse(rho[iv], yp), rmse_val_R_menor_0p4=rmse(rho[iv][perto], yp[perto]),
                       pct_viola=pct_violacao(f), erro_sat=erro_saturacao(f))
    out["tempo"] = time.time() - t0
    return out


def rodar(jobs):
    """Roda a lista de trabalhos em paralelo (mais longos primeiro); devolve dict id -> saída."""
    ordem = sorted(jobs, key=lambda j: -j.get("custo", 1))
    if N_PROC > 1:
        with Pool(N_PROC) as pool:
            res = pool.map(executar, ordem, chunksize=1)
    else:
        res = [executar(j) for j in ordem]
    return {r["id"]: r for r in res}


# ===================================================== suavização p/ simulador
def suavizar(f, delta=0.1, eps=1e-4):
    """
    Suavização da v1 (C^0):  rho_s = rho + J/2 [phi(Θ'/delta) - phi((2pi - Θ')/delta)],
    phi(x) = 1 - tanh(x), J(R) = rho(R, 2pi-) - rho(R, 0+). Contínua, mas com "quina"
    (derivada descontínua) no corte, pois rho'(0+) != rho'(2pi-).
    """
    def fs(T, P):
        forma = np.shape(T)
        T, P = np.ravel(T), np.ravel(P)
        R, _, thl = coordenadas_R_theta(T, P)
        J = f(*T_P_de_R_theta(R, np.full_like(R, 2 * np.pi - eps))) - \
            f(*T_P_de_R_theta(R, np.full_like(R, eps)))
        phi = lambda x: 1 - np.tanh(x)
        return (f(T, P) + J / 2 * (phi(thl / delta) - phi((2 * np.pi - thl) / delta))).reshape(forma)
    return fs


def suavizar_cinf(modelos, delta):
    """
    Suavização v2 (C-infinito): mistura os DOIS RAMOS analíticos do modelo através do corte.
    Com psi = ângulo assinado a partir da saturação (psi > 0 vapor, psi < 0 líquido),
        rho_s = S(psi) rho(R, 2pi + psi) + (1 - S(psi)) rho(R, psi),   S = [1 - tanh(psi/delta)]/2,
    onde rho(R, psi < 0) é o ramo do vapor continuado (metaestável) e rho(R, 2pi + psi > 2pi)
    o do líquido. Fórmulas do híbrido são analíticas em Θ' -> rho_s é C-infinito, e longe do
    corte (|psi| >> delta) rho_s = rho. Para psi -> 0 dá a média (rho_l + rho_v)/2.
    """
    def fs(T, P):
        forma = np.shape(T)
        X = feats_polar(np.ravel(T), np.ravel(P), _dtype(modelos[0]))
        psi = torch.where(X[:, 3] < np.pi, X[:, 3], X[:, 3] - 2 * np.pi)
        Xv, Xl = X.clone(), X.clone()
        Xv[:, 3], Xl[:, 3] = psi, psi + 2 * np.pi
        S = 0.5 * (1 - torch.tanh(psi / delta))
        perto = psi.abs() < 20 * delta
        with torch.no_grad():
            z = torch.stack([torch.where(perto, S * M(Xl) + (1 - S) * M(Xv), M(X)) for M in modelos]).mean(0)
        return z.numpy().reshape(forma)
    return fs


# ================================================================ métricas
def densidades_saturadas_SW(T):
    """Equações auxiliares de Span & Wagner (1996) para rho_l e rho_v saturados [kg/m3]."""
    tau = np.clip(1 - np.asarray(T, float) / TC, 0, None)
    rl = RHOC * np.exp(1.9245108 * tau ** 0.34 - 0.62385555 * tau ** 0.5 - 0.32731127 * tau ** (10 / 6)
                       + 0.39245142 * tau ** (11 / 6))
    rv = RHOC * np.exp(-1.7074879 * tau ** 0.34 - 0.8227467 * tau ** 0.5 - 4.6008549 * tau
                       - 10.111178 * tau ** (7 / 3) - 29.742252 * tau ** (14 / 3))
    return rl, rv


def brentq_tsat(P):
    """T_sat(P) por bisseção na equação de Wagner."""
    lo, hi = 280.0, TC
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if psat_wagner(mid) < P else (lo, mid)
    return 0.5 * (lo + hi)


P_SAT_AVAL = np.linspace(7.0e6, 7.35e6, 15)                  # trecho da saturação dentro dos dados
T_SAT_AVAL = np.array([brentq_tsat(p) for p in P_SAT_AVAL])
RL_SW, RV_SW = densidades_saturadas_SW(T_SAT_AVAL)


def erro_saturacao(f, eps=1e-3):
    """RMSE de rho_l(T_sat - eps) e rho_v(T_sat + eps) previstos vs Span & Wagner, 15 pressões."""
    pl, pv = f(T_SAT_AVAL - eps, P_SAT_AVAL), f(T_SAT_AVAL + eps, P_SAT_AVAL)
    return rmse(np.r_[pl, pv], np.r_[RL_SW, RV_SW])


def pct_violacao(f):
    """
    % de pares vizinhos na malha fina 301x301 (0.1 K x 3.3 kPa) com d rho/dT > 0 ou d rho/dP < 0.
    Fisicamente (d rho/dP)_T > 0 (estabilidade mecânica) e (d rho/dT)_P < 0, inclusive ao cruzar
    a saturação; os próprios dados não têm nenhuma violação.
    """
    Tf, Pf = np.meshgrid(np.linspace(288.15, 318.15, 301), np.linspace(7e6, 8e6, 301))
    Z = f(Tf, Pf)
    viol = np.sum(np.diff(Z, axis=1) > 0.01) + np.sum(np.diff(Z, axis=0) < -0.01)
    return float(100.0 * viol / (Z.shape[0] * (Z.shape[1] - 1) * 2))


def rho_no_circulo(f, r0, n=361):
    """rho previsto ao longo de uma volta completa de raio r0 (em Theta' de 0+ a 2pi-)."""
    a = np.linspace(1e-6, 2 * np.pi - 1e-6, n)
    return f(*T_P_de_R_theta(np.full_like(a, r0), a))


def metricas(nome, f, T, P, rho, itr, ite, npar):
    R, _, _ = coordenadas_R_theta(T, P)
    yp = f(T, P)
    perto = ite[R[ite] < R_CRIT]
    Ts = brentq_tsat(7.2e6)
    salto = float(f(np.array([Ts - 1e-3]), np.array([7.2e6]))[0] - f(np.array([Ts + 1e-3]), np.array([7.2e6]))[0])
    # dispersão de rho prevista num círculo minúsculo em torno do ponto crítico (R -> 0):
    # se não tende a zero, o modelo é descontínuo NO ponto crítico (vários valores em R=0)
    zc = rho_no_circulo(f, 1e-4)
    return dict(modelo=nome, n_parametros=npar,
                rmse_treino=rmse(rho[itr], yp[itr]), rmse_teste=rmse(rho[ite], yp[ite]),
                r2_teste=r2(rho[ite], yp[ite]), mae_teste=float(np.mean(abs(rho[ite] - yp[ite]))),
                erro_max_teste=float(np.max(abs(rho[ite] - yp[ite]))),
                rmse_teste_R_menor_0p4=rmse(rho[perto], yp[perto]), n_teste_R_menor_0p4=len(perto),
                pct_viola_monotonia_malha_fina=pct_violacao(f),
                salto_na_sat_7p2MPa=salto,
                erro_rho_saturadas_SW=erro_saturacao(f),
                dispersao_rho_em_R_1em4=float(zc.max() - zc.min()))


def quina_no_corte(f, P0=7.2e6, h=1e-4):
    """
    Salto da derivada d rho/dT ao cruzar T_sat(P0) ("quina"; 0 => C^1) e a maior |d rho/dT| no
    cruzamento (inclinação da rampa de suavização). Diferenças unilaterais D(h) = rho'(+) - rho'(-)
    valem quina + O(h) numa função suave por partes; a extrapolação de Richardson 2 D(h/2) - D(h)
    remove o termo O(h). Use f em float64.
    """
    Ts = brentq_tsat(P0)
    g = lambda T: f(np.array([T], float), np.array([P0]))[0]
    D = lambda h: (g(Ts + 2 * h) - g(Ts + h)) / h - (g(Ts - h) - g(Ts - 2 * h)) / h
    Tz = np.linspace(Ts - 1, Ts + 1, 4001)
    z = f(Tz, np.full_like(Tz, P0))
    return float(abs(2 * D(h / 2) - D(h))), float(np.max(np.abs(np.diff(z) / np.diff(Tz))))
# ================================================================== figuras
def fig_helices_vs_dados(H1, H2, T, P, rho):
    R, _, thl = coordenadas_R_theta(T, P)
    faixas = [(0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 1.25)]
    cores = cm.viridis(np.linspace(0, 0.85, len(faixas)))
    a = np.linspace(1e-3, 2 * np.pi - 1e-3, 500)
    fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, H, nome in [(axs[0], H1, "H1 (rampa)"), (axs[1], H2, "H2 (sigmoide)")]:
        for (r0, r1), c in zip(faixas, cores):
            m = (R >= r0) & (R < r1)
            ax.scatter(np.degrees(thl[m]), rho[m], color=c, s=12, alpha=0.6)
            rm = 0.5 * (r0 + r1)
            Ti, Pi = T_P_de_R_theta(np.full_like(a, rm), a)
            with torch.no_grad():
                z = H(feats_polar(Ti, Pi)).numpy()
            ax.plot(np.degrees(a), z, color=c, lw=2.2, label=f"R ∈ [{r0}, {r1})  (curva em R={rm:.2f})")
        ax.axhline(RHOC, color="k", ls="--", lw=0.7)
        ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 60))
        ax.set_xlabel(r"$\Theta'$ [graus]"); ax.set_title(f"Hélice {nome}: pontos = dados, linhas = função")
    axs[0].set_ylabel(r"$\rho$ [kg/m$^3$]"); axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle(r"Funções helicoidais ajustadas vs dados ($\rho$ vs $\Theta'$ por faixa de R)")
    salvar(fig, "ex4_helices_vs_dados.png")

    # Superfícies helicoidais "puras" num disco R <= 1.2 (giradas em torno do ponto crítico)
    fig = plt.figure(figsize=(14, 5.5))
    rr = np.linspace(1e-3, 1.2, 60)
    aa = np.linspace(1e-3, 2 * np.pi - 1e-3, 241)
    RR, AA = np.meshgrid(rr, aa)
    Ti, Pi = T_P_de_R_theta(RR, AA)
    t, p = adimensionalizar(Ti, Pi)
    for k, (H, nome) in enumerate([(H1, "H1: rampa"), (H2, "H2: sigmoide")]):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        with torch.no_grad():
            Z = H(feats_polar(Ti.ravel(), Pi.ravel())).numpy().reshape(RR.shape)
        ax.plot_surface(t, p, Z, facecolors=cm.hsv(AA / (2 * np.pi)), rstride=4, cstride=2,
                        lw=0, antialiased=False, alpha=0.85, shade=True)
        ts = np.linspace(TC - 25, TC, 200)
        tt, pp = adimensionalizar(ts, psat_wagner(ts)); ok = np.hypot(tt, pp) <= 1.2
        ax.plot(tt[ok], pp[ok], np.full(ok.sum(), 150), "k-", lw=2, label="linha de saturação (corte)")
        ax.set_xlabel("t"); ax.set_ylabel("p"); ax.set_zlabel(r"$\rho$"); ax.set_zlim(150, 950)
        ax.view_init(30, -115)
        ax.set_title(f"Hélice {nome} no disco R ≤ 1.2\n(cor = Θ': sobe girando e desce no corte)", fontsize=10)
        if k == 0:
            ax.legend(fontsize=8, loc="upper left")
    salvar(fig, "ex4_helices_superficie3d.png")


def fig_superficies(preds, T, P, rho):
    Tf, Pf = np.meshgrid(np.linspace(288.15, 318.15, 150), np.linspace(7e6, 8e6, 150))
    nc = int(np.ceil((len(preds) + 1) / 2))
    fig = plt.figure(figsize=(5.6 * nc, 9.5))
    ax = fig.add_subplot(2, nc, 1, projection="3d")
    ax.scatter(T, P / 1e6, rho, c=rho, cmap="viridis", s=6)
    ax.set_title("Dados (400 pontos)")
    lista = [("Dados", None)] + list(preds.items())
    for k, (nome, f) in enumerate(lista):
        if k > 0:
            ax = fig.add_subplot(2, nc, k + 1, projection="3d")
            ax.plot_surface(Tf, Pf / 1e6, f(Tf, Pf), cmap="viridis", vmin=180, vmax=870,
                            rstride=2, cstride=2, lw=0, antialiased=False)
            ax.set_title(nome)
        ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]"); ax.set_zlabel(r"$\rho$")
        ax.set_zlim(150, 900); ax.view_init(22, -130)
    fig.suptitle("Superfícies previstas numa malha fina 150×150 (fora dos pontos de treino)")
    salvar(fig, "ex4_superficies_previstas_3d.png")


def fig_gradiente(preds):
    """log10 |grad rho| em malha fina (t,p): onde a superfície é íngreme ou salta."""
    Tf, Pf = np.meshgrid(np.linspace(288.15, 318.15, 401), np.linspace(7e6, 8e6, 401))
    t, p = adimensionalizar(Tf, Pf)
    nc = int(np.ceil(len(preds) / 2))
    fig, axs = plt.subplots(2, nc, figsize=(4.2 * nc, 8.2), sharey=True, sharex=True)
    axs = axs.ravel()
    for ax in axs[len(preds):]:
        ax.axis("off")
    for ax, (nome, f) in zip(axs, preds.items()):
        Z = f(Tf, Pf)
        gy, gx = np.gradient(Z, p[:, 0], t[0])
        G = np.log10(np.hypot(gx, gy) + 1)
        im = ax.pcolormesh(Tf, Pf / 1e6, G, cmap="magma", vmin=1.5, vmax=5, shading="auto")
        ax.contour(Tf, Pf / 1e6, Z, levels=np.arange(200, 900, 50), colors="w", linewidths=0.4)
        ax.plot(TC, PC / 1e6, "c*", ms=10)
        ax.set_title(nome, fontsize=10); ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]")
    fig.colorbar(im, ax=axs, label=r"$\log_{10}(1+|\nabla_{(t,p)}\rho|)$", shrink=0.9)
    fig.suptitle(r"Suavidade na malha fina 401×401: $|\nabla\rho|$ (faixa clara e fina = salto; "
                 "faixa larga = salto 'borrado'); linhas = isócoras", fontsize=11)
    salvar(fig, "ex4_gradiente_malha_fina.png")


def fig_mapas_erro(preds, T, P, rho, ite):
    Tu, Pu = np.unique(T), np.unique(P)
    nc = int(np.ceil(len(preds) / 2))
    fig, axs = plt.subplots(2, nc, figsize=(4.2 * nc, 8.2), sharey=True, sharex=True)
    axs = axs.ravel()
    norm = colors.LogNorm(1, 300)
    for ax in axs[len(preds):]:
        ax.axis("off")
    for ax, (nome, f) in zip(axs, preds.items()):
        E = np.full((len(Pu), len(Tu)), np.nan)
        E[np.searchsorted(Pu, P), np.searchsorted(Tu, T)] = np.abs(f(T, P) - rho)
        dT, dP = (Tu[1] - Tu[0]) / 2, (Pu[1] - Pu[0]) / 2e6
        im = ax.imshow(np.clip(E, 1, None), origin="lower", norm=norm, cmap="inferno_r", aspect="auto",
                       extent=[Tu[0] - dT, Tu[-1] + dT, Pu[0] / 1e6 - dP, Pu[-1] / 1e6 + dP])
        ax.scatter(T[ite], P[ite] / 1e6, marker="x", c="c", s=10, lw=0.8)
        Ts = np.linspace(301.75, TC, 50); ax.plot(Ts, psat_wagner(Ts) / 1e6, "b-", lw=1.5)
        ax.set_ylim(Pu[0] / 1e6 - dP, Pu[-1] / 1e6 + dP)
        ax.plot(TC, PC / 1e6, "b*", ms=9)
        ax.set_title(nome, fontsize=10); ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]")
    fig.colorbar(im, ax=axs, label=r"|erro| [kg/m$^3$]  (x = pontos de teste)", shrink=0.9)
    fig.suptitle("Mapa do erro absoluto nos 400 pontos (treino e teste)", fontsize=11)
    salvar(fig, "ex4_mapas_erro.png")


def fig_cortes(preds, suaves, T, P, rho):
    Tu, Pu = np.unique(T), np.unique(P)
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    Tf = np.linspace(288.15, 318.15, 1500)
    casos = [(axs[0], 7.2e6, (298, 310)), (axs[1], 7.6e6, (300, 314))]
    for ax, P0, xl in casos:
        j = np.argmin(abs(Pu - P0)); P0 = Pu[j]
        m = np.isclose(P, P0)
        ax.plot(T[m], rho[m], "ko", ms=6, label=f"dados (P={P0/1e6:.3f} MPa)", zorder=5)
        for nome, f in preds.items():
            ax.plot(Tf, f(Tf, np.full_like(Tf, P0)), color=CORES[nome], lw=1.6, label=nome)
        for (nome, f), ls in zip(suaves.items(), ["--", ":"]):
            ax.plot(Tf, f(Tf, np.full_like(Tf, P0)), "m", ls=ls, lw=2, label=nome)
        if P0 < PC:
            ax.axvline(brentq_tsat(P0), color="r", lw=0.8, ls="-.", label=r"$T_{sat}$ (Wagner)")
        ax.set_xlim(*xl); ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
        ax.set_title(f"Corte ρ(T) a P = {P0/1e6:.3f} MPa " + ("(cruza a saturação)" if P0 < PC else "(supercrítico)"))
    axs[0].legend(fontsize=7, loc="upper right")
    # zoom no salto
    ax = axs[2]
    P0 = Pu[np.argmin(abs(Pu - 7.2e6))]; Ts = brentq_tsat(P0)
    Tz = np.linspace(Ts - 1.2, Ts + 1.2, 1500)
    m = np.isclose(P, P0) & (abs(T - Ts) < 1.6)
    ax.plot(T[m], rho[m], "ko", ms=6)
    for nome, f in preds.items():
        ax.plot(Tz, f(Tz, np.full_like(Tz, P0)), color=CORES[nome], lw=1.6)
    for (nome, f), ls in zip(suaves.items(), ["--", ":"]):
        ax.plot(Tz, f(Tz, np.full_like(Tz, P0)), "m", ls=ls, lw=2)
    ax.axvline(Ts, color="r", lw=0.8, ls="-.")
    rl, rv = densidades_saturadas_SW(Ts)
    ax.plot([Ts, Ts], [rl, rv], "r_", ms=22, mew=3, label=r"$\rho_l,\rho_v$ saturados (Span–Wagner)")
    ax.legend(fontsize=7, loc="upper right")
    ax.set_xlabel("T [K]"); ax.set_title("Zoom no salto: modelos R-Θ' saltam exatamente em $T_{sat}$;\n"
                                         "baseline borra; suavizado = rampa contínua", fontsize=9)
    salvar(fig, "ex4_cortes_previstos.png")


def fig_ponto_critico(preds):
    """rho previsto em voltas pequenas em torno do ponto crítico (singularidade de Theta em R=0)."""
    raios = [0.005, 0.05, 0.2]
    a = np.linspace(1e-6, 2 * np.pi - 1e-6, 361)
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.4))
    for ax, r0 in zip(axs, raios):
        for nome, f in preds.items():
            ax.plot(np.degrees(a), rho_no_circulo(f, r0), color=CORES[nome], lw=1.8, label=nome)
        ax.axhline(RHOC, color="k", ls="--", lw=0.8, label=r"$\rho_c$")
        ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 60))
        ax.set_xlabel(r"$\Theta'$ [graus]"); ax.set_ylabel(r"$\rho$ previsto [kg/m$^3$]")
        ax.set_title(f"Volta em R = {r0}  (≈ ±{r0*15:.3g} K, ±{r0*0.5:.3g} MPa)", fontsize=10)
    axs[0].legend(fontsize=7)
    ax = axs[3]
    rr = np.logspace(-7, 0, 36)
    for nome, f in preds.items():
        disp = [np.ptp(rho_no_circulo(f, r)) for r in rr]
        ax.loglog(rr, disp, "o-", ms=3, color=CORES[nome], label=nome)
    ax.loglog(rr, 2 * 100 * rr ** 0.326, "k:", label=r"$\propto R^{0.326}$ (escala crítica)")
    ax.axvline(0.022, color="0.6", lw=0.8); ax.text(0.024, 1e-2, "ponto de dado\nmais próximo", fontsize=7)
    ax.set_xlabel("R"); ax.set_ylabel(r"max $\rho$ − min $\rho$ na volta [kg/m$^3$]")
    ax.set_ylim(1e-3, 2e3); ax.grid(alpha=0.3, which="both")
    ax.set_title("Dispersão angular vs R: → 0 ⇔ contínuo em R=0", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(r"Comportamento em R → 0: a MLP(R,Θ') não sabe que todos os ângulos em R=0 são o MESMO "
                 r"ponto; o fator $R^\beta$ do híbrido/hélices impõe $\rho\to\rho_c$", fontsize=11)
    fig.tight_layout()
    salvar(fig, "ex4_ponto_critico.png")


def fig_perdas(hist):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvline(EPOCAS, color="k", lw=0.8, ls=":")
    ax.text(EPOCAS * 1.01, 4, "v2: início do\nL-BFGS", fontsize=7)
    for nome, (htr, hte) in hist.items():
        ax.plot(htr, color=CORES[nome], lw=1.2, label=f"{nome} – treino")
        ax.plot(hte, color=CORES[nome], lw=1.2, ls="--", label=f"{nome} – teste")
    ax.set_yscale("log"); ax.set_xlabel("época (Adam) / avaliação da função (L-BFGS)"); ax.set_ylabel(r"RMSE [kg/m$^3$]")
    ax.set_title("Curvas de treino (contínua) e teste (tracejada)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3, which="both")
    salvar(fig, "ex4_perdas_treino_teste.png")


def fig_metricas(df):
    nomes = list(df["modelo"])
    cols = [c for n in nomes for c in [CORES.get(n, "m")]]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.3))
    itens = [("rmse_teste", "RMSE teste [kg/m³]", True), ("rmse_teste_R_menor_0p4", "RMSE teste com R<0.4 [kg/m³]", True),
             ("pct_viola_monotonia_malha_fina", "% de pares vizinhos (malha 301²) com\n∂ρ/∂T>0 ou ∂ρ/∂P<0 (não físico)", False),
             ("salto_na_sat_7p2MPa", "salto previsto em T_sat a 7.2 MPa [kg/m³]\n(linha: Span–Wagner, eq. auxiliares)", False),
             ("erro_rho_saturadas_SW", "RMSE de ρ_l, ρ_v saturados previstos vs\nSpan–Wagner (15 pressões, 7–7.35 MPa)", True)]
    for ax, (c, tit, logy) in zip(axs, itens):
        v = df[c].to_numpy()
        ax.bar(range(len(v)), v, color=cols)
        for i, x in enumerate(v):
            ax.text(i, x, f"{x:.3g}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(v))); ax.set_xticklabels(nomes, fontsize=7, rotation=35, ha="right")
        if logy:
            ax.set_yscale("log")
        ax.set_title(tit, fontsize=9)
        if c == "salto_na_sat_7p2MPa":
            rl, rv = densidades_saturadas_SW(brentq_tsat(7.2e6))
            ax.axhline(rl - rv, color="r", ls="--", lw=1)
    fig.suptitle("Comparação dos modelos (menor é melhor, exceto no 4º painel: perto da referência)", y=1.06)
    salvar(fig, "ex4_metricas_modelos.png")


def fig_arquiteturas(dfa):
    fig, axs = plt.subplots(1, 2, figsize=(15, 4.6))
    configs = list(dict.fromkeys(dfa["config"]))
    x = np.arange(len(configs)); w = 0.38
    for ax, col, tit in [(axs[0], "rmse_teste", "RMSE teste"), (axs[1], "rmse_teste_R_menor_0p4", "RMSE teste (R<0.4)")]:
        for k, (ent, c) in enumerate([("(T,P)", "tab:gray"), ("(R,Θ')", "tab:blue")]):
            v = [dfa[(dfa.config == cf) & (dfa.entradas == ent)][col].values[0] for cf in configs]
            ax.bar(x + (k - 0.5) * w, v, w, color=c, label=f"entradas {ent}")
            for xi, vi in zip(x + (k - 0.5) * w, v):
                ax.text(xi, vi, f"{vi:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(configs, fontsize=8, rotation=20)
        ax.set_ylabel(r"[kg/m$^3$]"); ax.set_title(f"{tit} por arquitetura ({EPOCAS} épocas, Adam lr={LR})")
        ax.legend(fontsize=8)
    salvar(fig, "ex4_arquiteturas.png")


def fig_melhorias(dfs, dfens, dfcv, escolhido):
    """Barras média ± desvio: (a) teste, 5 sementes, estratégias em cadeia; (b) CV 5-fold no treino."""
    fig, axs = plt.subplots(2, 4, figsize=(21, 9.2))
    estr = list(dict.fromkeys(dfs["estrategia"]))
    cores_e = ["0.55", "tab:blue", "tab:green", "tab:red"][:len(estr)] + ["tab:red"]
    itens = [("rmse_teste", "RMSE teste [kg/m³]"), ("rmse_teste_R_menor_0p4", "RMSE teste com R<0.4 [kg/m³]"),
             ("pct_viola_monotonia_malha_fina", "% pares da malha 301² com\n∂ρ/∂T>0 ou ∂ρ/∂P<0"),
             ("erro_rho_saturadas_SW", "RMSE ρ_l, ρ_v saturados vs\nSpan–Wagner [kg/m³]")]
    rot = estr + ["ensemble das 5\nredes v2 (final)"]
    for ax, (c, tit) in zip(axs[0], itens):
        g = dfs.groupby("estrategia", sort=False)[c]
        mu, sd = g.mean().reindex(estr).to_numpy(), g.std().reindex(estr).to_numpy()
        x = np.arange(len(estr))
        ax.bar(x, mu, yerr=sd, color=cores_e[:len(estr)], capsize=4, edgecolor="w", lw=2)
        for k, e in enumerate(estr):
            v = dfs[dfs.estrategia == e][c].to_numpy()
            ax.plot(np.full(len(v), k) + np.linspace(-0.15, 0.15, len(v)), v, "k.", ms=5)
            ax.text(k, mu[k] + sd[k], f"{mu[k]:.2f}±{sd[k]:.2f}", ha="center", va="bottom", fontsize=7)
        ve = float(dfens[c])
        ax.bar(len(estr), ve, color="w", edgecolor="tab:red", hatch="//", lw=1.5)
        ax.text(len(estr), ve, f"{ve:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(rot))); ax.set_xticklabels(rot, fontsize=7, rotation=30, ha="right")
        ax.set_title(tit, fontsize=9); ax.set_ylim(0, None); ax.grid(axis="y", alpha=0.3)
    axs[0, 0].set_ylabel(f"TESTE (100 pontos fixos)\nmédia ± desvio, {N_SEMENTES} sementes")
    cfgs = list(dict.fromkeys(dfcv["config"]))
    itens = [("rmse_val", "RMSE validação [kg/m³]"), ("rmse_val_R_menor_0p4", "RMSE validação com R<0.4"),
             ("pct_viola", "% violação de monotonia (malha 301²)"), ("erro_sat", "RMSE ρ saturadas vs Span–Wagner")]
    for ax, (c, tit) in zip(axs[1], itens):
        g = dfcv.groupby("config", sort=False)[c]
        mu, sd = g.mean().reindex(cfgs).to_numpy(), g.std().reindex(cfgs).to_numpy()
        cor = ["tab:red" if cf == escolhido else "0.6" for cf in cfgs]
        ax.bar(range(len(cfgs)), mu, yerr=sd, color=cor, capsize=3, edgecolor="w", lw=2)
        for k in range(len(cfgs)):
            ax.text(k, mu[k] + sd[k], f"{mu[k]:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(cfgs, fontsize=7, rotation=35, ha="right")
        ax.set_title(tit, fontsize=9); ax.set_ylim(0, None); ax.grid(axis="y", alpha=0.3)
    axs[1, 0].set_ylabel(f"VALIDAÇÃO CRUZADA {K_FOLDS}-fold no treino\nmédia ± desvio entre folds")
    fig.suptitle("Estudo de melhorias do híbrido H2 + R^β·MLP.  Linha de cima: estratégias acumuladas avaliadas no "
                 "teste (pontos = sementes).\nLinha de baixo: candidatas comparadas só por CV no treino "
                 f"(vermelho = escolhida: {escolhido}); o teste não foi usado para escolher.", fontsize=11)
    fig.tight_layout()
    salvar(fig, "ex4_melhorias.png")


def fig_ensemble(fens_sd, fmembros, T, P, rho, itr, ite):
    """Banda de incerteza do ensemble (±2 desvios entre as redes) em cortes e mapa do desvio."""
    Tu, Pu = np.unique(T), np.unique(P)
    fig, axs = plt.subplots(1, 4, figsize=(22, 4.8))
    for ax, P0, xl in [(axs[0], 7.2e6, (296, 312)), (axs[1], 7.2e6, None), (axs[2], 7.6e6, (300, 314))]:
        P0 = Pu[np.argmin(abs(Pu - P0))]
        if xl is None:
            Ts = brentq_tsat(P0); xl = (Ts - 1.5, Ts + 1.5)
        Tf = np.linspace(*xl, 1500)
        mu, sd = fens_sd(Tf, np.full_like(Tf, P0))
        for k, f in enumerate(fmembros):
            ax.plot(Tf, f(Tf, np.full_like(Tf, P0)), color="0.6", lw=0.7, label="redes individuais" if k == 0 else None)
        ax.fill_between(Tf, mu - 2 * sd, mu + 2 * sd, color="tab:red", alpha=0.3, label="ensemble ± 2σ")
        ax.plot(Tf, mu, "tab:red", lw=1.5, label="média do ensemble")
        m = np.isclose(P, P0) & (T >= xl[0]) & (T <= xl[1])
        mtr = m & np.isin(np.arange(len(T)), itr)
        ax.plot(T[mtr], rho[mtr], "ko", ms=5, label="treino")
        mte = m & np.isin(np.arange(len(T)), ite)
        ax.plot(T[mte], rho[mte], "bs", ms=6, mfc="none", label="teste")
        if P0 < PC:
            Ts = brentq_tsat(P0); rl, rv = densidades_saturadas_SW(Ts)
            ax.plot([Ts, Ts], [rl, rv], "r_", ms=18, mew=2.5, label="saturadas (Span–Wagner)")
        ax.set_xlim(*xl); ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
        ax.set_title(f"P = {P0/1e6:.3f} MPa" + ("  (zoom no salto)" if ax is axs[1] else ""), fontsize=10)
    axs[0].legend(fontsize=7)
    ax = axs[3]
    Tf, Pf = np.meshgrid(np.linspace(288.15, 318.15, 241), np.linspace(7e6, 8e6, 241))
    _, sd = fens_sd(Tf, Pf)
    im = ax.pcolormesh(Tf, Pf / 1e6, np.clip(sd, 1e-2, None), norm=colors.LogNorm(0.03, 10), cmap="viridis",
                       shading="auto")
    ax.scatter(T[itr], P[itr] / 1e6, s=3, c="w")
    ax.scatter(T[ite], P[ite] / 1e6, s=10, marker="x", c="r", lw=0.8)
    Ts = np.linspace(301.75, TC, 50); ax.plot(Ts, psat_wagner(Ts) / 1e6, "w-", lw=1)
    fig.colorbar(im, ax=ax, label=r"desvio entre as 5 redes [kg/m$^3$]")
    ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]")
    ax.set_title("Incerteza do ensemble (• treino, x teste)", fontsize=10)
    fig.suptitle("v2: ensemble de 5 redes (sementes 0–4). A banda mede a incerteza de inicialização/otimização, "
                 "não o erro em relação aos dados", fontsize=11)
    fig.tight_layout()
    salvar(fig, "ex4_ensemble_incerteza.png")


# ===================================================================== main
CANDIDATAS_CV = {   # todas = v1 + refinamento L-BFGS (500 iterações) + uma mudança
    "(R,Θ')": dict(lbfgs=500),
    "(R^β,Θ')": dict(lbfgs=500, feat="Rb"),
    "(R,cosΘ',sinΘ')": dict(lbfgs=500, feat="cs"),
    "cs + GELU": dict(lbfgs=500, feat="cs", act="gelu"),
    "cs + [64,64]": dict(lbfgs=500, feat="cs", hidden=(64, 64)),
    "cs + peso crítico": dict(lbfgs=500, feat="cs", wcrit=2.0),
    "cs + monotonia λ=0.1": dict(lbfgs=500, feat="cs", lam=0.1),
    "cs + monotonia λ=1": dict(lbfgs=500, feat="cs", lam=1.0),
}
ESTRATEGIAS_TESTE = {   # cadeia de melhorias acumuladas (a última vem da CV)
    "v1 (Adam+cosseno)": {},
    "+ L-BFGS": dict(lbfgs=500),
    "+ entradas (R,cosΘ',sinΘ')": dict(lbfgs=500, feat="cs"),
}


def cfg_de(extra):
    c = dict(CFG_V1); c.update(extra); return c


def main():
    t_ini = time.time()
    T, P, rho = carregar_dados()
    itr, ite = separar_treino_teste(len(T))
    Xp = feats_polar(T, P)
    print(f"treino: {len(itr)}  teste: {len(ite)}   processos: {N_PROC}")
    folds = np.array_split(np.random.default_rng(SEMENTE).permutation(itr), K_FOLDS)
    folds_tr = [np.sort(np.setdiff1d(itr, f)) for f in folds]

    # ---------- A) MLPs (arquiteturas), hélices e H2 de cada fold, em paralelo
    print("\n[A] Arquiteturas (MLP em (T,P) e (R,Θ')), hélices e pré-ajuste de H2 por fold")
    configs = [([16], "Tanh"), ([64], "Tanh"), ([32, 32], "Tanh"), ([64, 64], "Tanh"),
               ([64, 64, 64], "Tanh"), ([32, 32, 32, 32], "Tanh"), ([64, 64, 64], "SiLU"), ([64, 64, 64], "ReLU")]
    jobs = [dict(tipo="ann", id=("ann", e, str(h), a), entradas=e, hidden=h, act=a, itr=itr, ite=ite,
                 custo=sum(h) / 64 + 1) for h, a in configs for e in ENTRADAS]
    jobs += [dict(tipo="helice", id="H1", forma="rampa", itr=itr, ite=ite, custo=2),
             dict(tipo="helice", id="H2", forma="sigmoide", itr=itr, ite=ite, custo=2),
             dict(tipo="helice", id="H2i", forma="sigmoide", beta_fixo=BETA_ISING, itr=itr, ite=ite, custo=2)]
    jobs += [dict(tipo="helice", id=("H2i", k), forma="sigmoide", beta_fixo=BETA_ISING, itr=folds_tr[k],
                  ite=folds[k], custo=2) for k in range(K_FOLDS)]
    resA = rodar(jobs)
    linhas_arq, guardados = [], {}
    R = coordenadas_R_theta(T, P)[0]; perto = ite[R[ite] < R_CRIT]
    for h, a in configs:
        for e, ent in ENTRADAS.items():
            r = resA[("ann", e, str(h), a)]; m = r["modelo"]; f = preditor_ann(m, ent); yp = f(T, P)
            linhas_arq.append(dict(entradas=e, config=f"{h} {a}", n_parametros=count_parameters(m),
                                   rmse_treino=rmse(rho[itr], yp[itr]), rmse_teste=rmse(rho[ite], yp[ite]),
                                   r2_teste=r2(rho[ite], yp[ite]), rmse_teste_R_menor_0p4=rmse(rho[perto], yp[perto])))
            if h == [64, 64, 64] and a == "Tanh":
                guardados[e] = (m, f, r["htr"], r["hte"])
    dfa = pd.DataFrame(linhas_arq)
    dfa.to_csv(os.path.join(AQUI, "resultados_arquiteturas.csv"), index=False)
    print(dfa.round(2).to_string(index=False))
    fig_arquiteturas(dfa)
    hel = {}
    for k, forma, bf in [("H1", "rampa", None), ("H2", "sigmoide", None), ("H2i", "sigmoide", BETA_ISING)]:
        H = Helicoide(forma, beta_fixo=bf); H.load_state_dict(resA[k]["estado"]); hel[k] = H
        print(f"    {k}: a = {torch.exp(H.log_a).item():.1f} kg/m3, beta = {H.beta.item():.3f}, "
              f"k0 = {torch.exp(H.log_k0).item():.2f}, gamma = {2*torch.sigmoid(H.gamma_raw).item():.3f}, "
              f"RMSE teste {resA[k]['hte'][-1]:.2f}")
    fig_helices_vs_dados(hel["H1"], hel["H2"], T, P, rho)

    # ---------- B) híbridos: v1 (beta livre), estratégias no teste (5 sementes) e CV no treino
    print(f"\n[B] Híbridos: estratégias x {N_SEMENTES} sementes (teste) e {len(CANDIDATAS_CV)} candidatas x "
          f"{K_FOLDS} folds (CV no treino)")
    h2 = resA["H2i"]["estado"]
    custo = lambda c: (2 if c.get("hidden") == (64, 64) else 1) + 0.5 * (c.get("lam", 0) > 0)
    jobs = [dict(tipo="hib", id="v1 β livre", cfg=cfg_de(dict(beta_fixo=None)), semente=SEMENTE,
                 h2=resA["H2"]["estado"], itr=itr, ite=ite, custo=1.2)]
    for e, extra in ESTRATEGIAS_TESTE.items():
        for s in range(N_SEMENTES):
            jobs.append(dict(tipo="hib", id=(e, s), cfg=cfg_de(extra), semente=s, h2=h2, itr=itr,
                             ite=ite if s == 0 else None, custo=custo(extra)))
    for nome, extra in CANDIDATAS_CV.items():
        for k in range(K_FOLDS):
            jobs.append(dict(tipo="hib", id=("cv", nome, k), cfg=cfg_de(extra), semente=k,
                             h2=resA[("H2i", k)]["estado"], itr=folds_tr[k], ival=folds[k], custo=custo(extra)))
    resB = rodar(jobs)

    # escolha pela CV: menor RMSE médio de validação; entre as candidatas a até 1 erro-padrão
    # da melhor, fica a de menor violação de monotonia (critério físico, não precisa de rótulo)
    dfcv = pd.DataFrame([dict(config=n, fold=k, **{c: resB[("cv", n, k)][c] for c in
                              ["rmse_val", "rmse_val_R_menor_0p4", "pct_viola", "erro_sat", "tempo"]})
                         for n in CANDIDATAS_CV for k in range(K_FOLDS)])
    resumo_cv = dfcv.groupby("config", sort=False).agg(["mean", "std"])
    print("\nValidação cruzada (média, desvio entre folds):")
    print(resumo_cv.drop(columns="fold").round(3).to_string())
    mu = resumo_cv[("rmse_val", "mean")]
    se = resumo_cv[("rmse_val", "std")] / np.sqrt(K_FOLDS)
    melhor = mu.idxmin()
    aceitaveis = mu[mu <= mu[melhor] + se[melhor]].index
    escolhido = resumo_cv.loc[aceitaveis, ("pct_viola", "mean")].idxmin()
    print(f"  menor RMSE-CV: {melhor};  dentro de 1 erro-padrão: {list(aceitaveis)};  escolhido: {escolhido}")
    cfg_v2 = cfg_de(CANDIDATAS_CV[escolhido])

    # ---------- C) modelo v2 (configuração escolhida) com 5 sementes -> ensemble
    print(f"\n[C] v2 = {escolhido}: {N_SEMENTES} sementes")
    nome_v2s = f"v2: + CV → {escolhido}"
    ja = [e for e, x in ESTRATEGIAS_TESTE.items() if cfg_de(x) == cfg_v2]
    if ja:                                       # a escolha coincide com uma estratégia já treinada
        resC = {(nome_v2s, s): resB[(ja[0], s)] for s in range(N_SEMENTES)}
    else:
        resC = rodar([dict(tipo="hib", id=(nome_v2s, s), cfg=cfg_v2, semente=s, h2=h2, itr=itr,
                           ite=ite if s == 0 else None, custo=custo(cfg_v2)) for s in range(N_SEMENTES)])
    resB.update(resC)

    def carrega(cfg, estado, Xtr=Xp[itr].numpy()):
        M = montar_hibrido(cfg, h2, Xtr); M.load_state_dict(estado); M.eval(); return M

    linhas_s = []
    estrategias = {**{e: cfg_de(x) for e, x in ESTRATEGIAS_TESTE.items()}, nome_v2s: cfg_v2}
    modelos = {}
    for e, cfg in estrategias.items():
        modelos[e] = [carrega(cfg, resB[(e, s)]["estado"]) for s in range(N_SEMENTES)]
        for s, M in enumerate(modelos[e]):
            r = metricas(e, preditor_torch(M), T, P, rho, itr, ite, count_parameters(M))
            linhas_s.append(dict(estrategia=e, semente=s, tempo_treino_s=resB[(e, s)]["tempo"], **r))
    dfs = pd.DataFrame(linhas_s).drop(columns="modelo")
    dfs.to_csv(os.path.join(AQUI, "resultados_melhorias_sementes.csv"), index=False, float_format="%.4g")
    v2 = modelos[nome_v2s]
    f_v2 = preditor_ensemble(v2)
    m_ens = metricas(NOME_V2, f_v2, T, P, rho, itr, ite, sum(count_parameters(M) for M in v2))
    cols = ["rmse_treino", "rmse_teste", "erro_max_teste", "rmse_teste_R_menor_0p4",
            "pct_viola_monotonia_malha_fina", "erro_rho_saturadas_SW", "salto_na_sat_7p2MPa", "tempo_treino_s"]
    agg = dfs.groupby("estrategia", sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{'media' if s == 'mean' else 'desvio'}" for c, s in agg.columns]
    agg = agg.reset_index().assign(avaliacao=f"teste ({N_SEMENTES} sementes)", n=N_SEMENTES)
    ens = dict(avaliacao="teste (ensemble das 5 redes v2)", estrategia=NOME_V2, n=1,
               **{f"{c}_media": m_ens[c] for c in cols if c in m_ens})
    rcv = dfcv.groupby("config", sort=False)[["rmse_val", "rmse_val_R_menor_0p4", "pct_viola", "erro_sat", "tempo"]]
    rcv = rcv.agg(["mean", "std"])
    rcv.columns = [f"{ {'rmse_val': 'rmse_teste', 'rmse_val_R_menor_0p4': 'rmse_teste_R_menor_0p4', 'pct_viola': 'pct_viola_monotonia_malha_fina', 'erro_sat': 'erro_rho_saturadas_SW', 'tempo': 'tempo_treino_s'}[c]}_{'media' if s == 'mean' else 'desvio'}"
                   for c, s in rcv.columns]
    rcv = rcv.reset_index().rename(columns={"config": "estrategia"}).assign(
        avaliacao=f"CV {K_FOLDS}-fold no treino (rmse_teste = RMSE de validação)", n=K_FOLDS)
    rcv["escolhida_pela_cv"] = rcv["estrategia"] == escolhido
    dfm = pd.concat([agg, pd.DataFrame([ens]), rcv], ignore_index=True)
    dfm = dfm[["avaliacao", "estrategia", "n"] + [c for c in dfm.columns if c not in ("avaliacao", "estrategia", "n")]]
    dfm.to_csv(os.path.join(AQUI, "resultados_melhorias.csv"), index=False, float_format="%.4g")
    print("\nEstratégias no teste (média ± desvio entre sementes) e ensemble:")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(dfm.round(3).to_string(index=False))
    fig_melhorias(dfs, m_ens, dfcv, escolhido)
    fig_ensemble(preditor_ensemble(v2, desvio=True), [preditor_torch(M) for M in v2], T, P, rho, itr, ite)

    # ---------- D) suavização para o simulador: delta por critério e checagem de C^1
    print("\n[D] Suavização C-infinito do v2: escolha de delta")
    TOL = 1.0      # kg/m3: a suavização não pode mudar nenhum ponto de TREINO mais que isso (~ erro do v2)
    lin_d = []
    v2_64 = [copy.deepcopy(M).double() for M in v2]          # float64: derivadas numéricas limpas
    f64 = preditor_ensemble(v2_64)
    yv2 = f64(T[itr], P[itr])
    for d in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1]:
        fs = suavizar_cinf(v2_64, d)
        quina, inc = quina_no_corte(fs)
        fs1 = suavizar(f64, d)
        quina1, inc1 = quina_no_corte(fs1)
        lin_d.append(dict(delta_rad=d, max_mudanca_treino=float(np.max(np.abs(fs(T[itr], P[itr]) - yv2))),
                          rmse_teste=rmse(rho[ite], fs(T[ite], P[ite])), pct_viola=pct_violacao(fs),
                          salto_drho_dT_no_corte_Cinf=quina, max_drho_dT_7p2MPa_Cinf=inc,
                          salto_drho_dT_no_corte_metodo_v1=quina1, max_drho_dT_7p2MPa_metodo_v1=inc1))
    dfd = pd.DataFrame(lin_d)
    dfd.to_csv(os.path.join(AQUI, "resultados_suavizacao.csv"), index=False, float_format="%.4g")
    print(dfd.round(3).to_string(index=False))
    ok = dfd[dfd.max_mudanca_treino <= TOL]
    delta_v2 = float(ok.delta_rad.max()) if len(ok) else 0.002
    print(f"  delta escolhido = {delta_v2} rad (maior delta que muda os pontos de treino < {TOL} kg/m3)")

    # ---------- E) tabela geral (mesmas linhas da v1 + v2) e figuras da v1 atualizadas
    print("\n[E] Métricas gerais")
    hb = carrega(cfg_de(dict(beta_fixo=None)), resB["v1 β livre"]["estado"])
    hbi = modelos["v1 (Adam+cosseno)"][0]                     # = modelo final da v1 (semente 0)
    mTP, fTP, htr_tp, hte_tp = guardados["(T,P)"]
    mR, fR, htr_r, hte_r = guardados["(R,Θ')"]
    preds = {"MLP (T,P)": fTP, "MLP (R,Θ')": fR, "Hélice H1 (rampa)": preditor_torch(hel["H1"]),
             "Hélice H2 (sigmoide)": preditor_torch(hel["H2"]), "Híbrido H2 + R^β·MLP": preditor_torch(hb),
             "Híbrido β=0.326 (Ising)": preditor_torch(hbi), NOME_V2: f_v2}
    npar = {"MLP (T,P)": count_parameters(mTP), "MLP (R,Θ')": count_parameters(mR),
            "Hélice H1 (rampa)": 7, "Hélice H2 (sigmoide)": 10, "Híbrido H2 + R^β·MLP": 10 + count_parameters(hb.mlp),
            "Híbrido β=0.326 (Ising)": 9 + count_parameters(hbi.mlp), NOME_V2: m_ens["n_parametros"]}
    linhas = [metricas(n, f, T, P, rho, itr, ite, npar[n]) for n, f in preds.items() if n != NOME_V2]
    linhas.append(metricas("v2: 1 rede (semente 0)", preditor_torch(v2[0]), T, P, rho, itr, ite,
                           count_parameters(v2[0])))
    linhas.append(m_ens)
    suaves = {"v1 suavizado δ=0.03 (C⁰)": suavizar(preds["Híbrido β=0.326 (Ising)"], 0.03),
              f"v2 suavizado C∞ δ={delta_v2}": suavizar_cinf(v2, delta_v2)}
    for n, f in suaves.items():
        linhas.append(metricas(n, f, T, P, rho, itr, ite, npar[NOME_V2] if "v2" in n else npar["Híbrido β=0.326 (Ising)"]))
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(AQUI, "resultados.csv"), index=False, float_format="%.4g")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(df.round(3).to_string(index=False))

    print("\n[F] Figuras")
    hist = {"MLP (T,P)": (htr_tp, hte_tp), "MLP (R,Θ')": (htr_r, hte_r),
            "Hélice H1 (rampa)": (resA["H1"]["htr"], resA["H1"]["hte"]),
            "Hélice H2 (sigmoide)": (resA["H2"]["htr"], resA["H2"]["hte"]),
            "Híbrido H2 + R^β·MLP": (resB["v1 β livre"]["htr"], resB["v1 β livre"]["hte"]),
            "Híbrido β=0.326 (Ising)": (resB[("v1 (Adam+cosseno)", 0)]["htr"], resB[("v1 (Adam+cosseno)", 0)]["hte"]),
            "v2: 1 rede (semente 0)": (resB[(nome_v2s, 0)]["htr"], resB[(nome_v2s, 0)]["hte"])}
    fig_metricas(df[df.modelo.isin(list(preds))])
    fig_perdas(hist)
    fig_superficies(preds, T, P, rho)
    fig_gradiente({**preds, f"v2 suav. C∞ δ={delta_v2}": suaves[f"v2 suavizado C∞ δ={delta_v2}"]})
    fig_mapas_erro(preds, T, P, rho, ite)
    fig_cortes(preds, suaves, T, P, rho)
    fig_ponto_critico(preds)
    print(f"\nTempo total: {time.time() - t_ini:.0f} s")


# =====================================================================================
# v3: PRINCÍPIOS DE PINN  (python ex4_rede_R_theta.py pinn)
# =====================================================================================
# Todas as variantes partem do protocolo v2 (Adam + cosseno 6000 épocas -> L-BFGS 500 it.)
# e mudam UMA coisa: a estrutura do modelo (energia de Gibbs) ou a perda da fase L-BFGS
# (restrições físicas extras, colocação adaptativa, balanceamento dos pesos).
# As variantes que só mudam a fase L-BFGS compartilham o MESMO Adam (mesma semente/fold):
# a comparação entre elas é pareada e o custo cai ~5x.

BETA = BETA_ISING
RAPIDO = os.environ.get("EX4_RAPIDO") == "1"      # teste de fumaça do código (não usar nos resultados)
T_SAT_COL = np.linspace(brentq_tsat(7.0e6), TC - 0.02, 40)   # colocação NA linha de saturação
P_SAT_COL = psat_wagner(T_SAT_COL)                             # (só a parte dentro do domínio)
RL_COL, RV_COL = densidades_saturadas_SW(T_SAT_COL)             # S&W: só para a perda "BC"
DT_LADO = 1e-3                                                  # K: lado líquido/vapor da saturação


class GibbsNet(nn.Module):
    """
    "PINN por construção": a rede aprende a energia de Gibbs específica adimensional
        G(t,p) = g(T,P) * rho_c / DP,       e   rho = rho_c / (dG/dp)   (pois v = dg/dP),
    com
        G = p + fundo(t,p) + R^(1+beta) * MLP(R, cos Θ', sin Θ', φ(Θ')).
    * fundo = polinômio cúbico SEM o termo linear em p -> dG/dp = 1 em R = 0 -> rho(Tc,Pc) = rho_c;
    * R^(1+beta): dG/dp ~ R^beta (lei de escala) e o modelo é contínuo no ponto crítico;
    * modo "duro": φ = Θ'(2π - Θ')/π² vale 0 nos DOIS lados do corte, mas φ'(0) = -φ'(2π):
      G é CONTÍNUA na saturação (g_l = g_v, equilíbrio de fases) por construção e só dG/dp
      (o volume específico) salta;
    * modo "pen": φ = Θ'/π - 1 (não periódica): G pode saltar no corte e a continuidade
      g(0+) = g(2π-) entra como penalidade na perda.
    Relações de Maxwell valem por construção (v = dg/dP, s = -dg/dT de uma única função g);
    estabilidade mecânica = d²g/dP² < 0 <=> d rho/dP > 0 (mesma penalidade de monotonia).
    """

    def __init__(self, Xtr, hidden=(32, 32), modo="duro"):
        super().__init__()
        self.modo = modo
        self.b = nn.Parameter(torch.zeros(8))
        self.mlp = ANN(4, list(hidden), 1, nn.Tanh).model
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)   # começa com rho = rho_c
        F = self._ang(torch.as_tensor(np.asarray(Xtr[:, 2])), torch.as_tensor(np.asarray(Xtr[:, 3])))
        self.register_buffer("mu", F.mean(0).float())
        self.register_buffer("sd", F.std(0).float())

    def _ang(self, R, thl):
        phi = thl * (2 * np.pi - thl) / np.pi ** 2 if self.modo == "duro" else thl / np.pi - 1
        return torch.stack([R, torch.cos(thl), torch.sin(thl), phi], 1)

    def G_tp(self, tp):
        F = feats_torch(tp)
        t, p, R, thl = F[:, 0], F[:, 1], F[:, 2], F[:, 3]
        b = self.b
        fundo = (b[0] * t + b[1] * t ** 2 + b[2] * t * p + b[3] * p ** 2 + b[4] * t ** 3 + b[5] * t ** 2 * p
                 + b[6] * t * p ** 2 + b[7] * p ** 3)
        z = (self._ang(R, thl) - self.mu) / self.sd
        return p + fundo + R ** (1 + BETA) * self.mlp(z.to(self.mlp[0].weight.dtype))[:, 0]

    def forward(self, X):
        cg = torch.is_grad_enabled()
        tp = X[:, :2]
        if not tp.requires_grad:
            tp = tp.detach().requires_grad_(True)
        with torch.enable_grad():
            nu = torch.autograd.grad(self.G_tp(tp).sum(), tp, create_graph=cg)[0][:, 1]   # = rho_c v
        rho = RHOC / nu.clamp_min(0.2)
        return rho if cg else rho.detach()


class HibridoTP(Hibrido):
    """Comparação justa: H2 + R^beta * 100 * MLP(t, p) (esqueleto polar, MLP em coordenadas cartesianas)."""

    def __init__(self, helice, Xtr, hidden=(32, 32)):
        Xn = np.asarray(Xtr[:, :2])
        super().__init__(helice, hidden, (Xn.mean(0), Xn.std(0)), nn.Tanh, feat="tp")

    def forward(self, X):
        R = X[:, 2].clamp_min(0)
        z = (X[:, :2] - self.mu) / self.sd
        return self.helice(X) + R ** self.helice.beta * 100.0 * self.mlp(z)[:, 0]


class MLPTP(nn.Module):
    """Comparação justa: MLP pura em (t, p) padronizados (equivale às entradas (T, P) do baseline)."""

    def __init__(self, Xtr, ytr, hidden=(64, 64, 64)):
        super().__init__()
        self.mlp = ANN(2, list(hidden), 1, nn.Tanh).model
        Xn = np.asarray(Xtr[:, :2])
        for k, v in dict(mu=Xn.mean(0), sd=Xn.std(0), ym=np.mean(ytr), ys=np.std(ytr)).items():
            self.register_buffer(k, torch.tensor(v, dtype=torch.float32))

    def forward(self, X):
        return self.ym + self.ys * self.mlp((X[:, :2] - self.mu) / self.sd)[:, 0]


def construir_v3(grupo, h2, Xtr, ytr):
    m = grupo["modelo"]
    if m == "hib_cs":
        return montar_hibrido(cfg_de(dict(feat="cs")), h2, Xtr)
    if m == "hib_tp":
        H = Helicoide("sigmoide", beta_fixo=BETA_ISING); H.load_state_dict(h2)
        return HibridoTP(H, Xtr)
    if m == "mlp_tp":
        return MLPTP(Xtr, ytr, grupo["hidden"])
    return GibbsNet(Xtr, hidden=grupo.get("hidden", (32, 32)), modo=m.split("_")[1])          # gibbs_duro | gibbs_pen


def tp_lados_sat(dtype=torch.float32):
    """(t,p) logo à esquerda (líquido) e à direita (vapor) de T_sat nos 40 pontos de colocação."""
    p = (P_SAT_COL - PC) / DP
    tl, tv = (T_SAT_COL - DT_LADO - TC) / DT, (T_SAT_COL + DT_LADO - TC) / DT
    return (torch.tensor(np.column_stack([tl, p]), dtype=dtype), torch.tensor(np.column_stack([tv, p]), dtype=dtype))


def perda_diametro(M):
    """
    Lei do diâmetro retilíneo SEM rótulos: d(T) = (rho_l + rho_v)/2 - rho_c deve ser linear em
    x = (Tc - T)/DT. A inclinação A é a de mínimos quadrados (projeção), então a perda é o
    resíduo da reta: mean[((d - A x)/100)^2].
    """
    tl, tv = tp_lados_sat()
    d = 0.5 * (M(feats_torch(tl)) + M(feats_torch(tv))) - RHOC
    x = torch.tensor((TC - T_SAT_COL) / DT, dtype=torch.float32)
    A = (x * d).sum() / (x * x).sum()
    return (((d - A * x) / 100) ** 2).mean()


def perda_bc(M):
    """'Condição de contorno' de fase: rho_l, rho_v nos dois lados do corte = eq. auxiliares de S&W."""
    tl, tv = tp_lados_sat()
    rl = torch.tensor(RL_COL, dtype=torch.float32); rv = torch.tensor(RV_COL, dtype=torch.float32)
    return 0.5 * ((((M(feats_torch(tl)) - rl) / 100) ** 2).mean() + (((M(feats_torch(tv)) - rv) / 100) ** 2).mean())


def perda_continuidade_g(M):
    """Equilíbrio de fases g_l = g_v na saturação: mean[(G(T_sat-) - G(T_sat+))^2] (só GibbsNet)."""
    tl, tv = tp_lados_sat()
    return ((M.G_tp(tl) - M.G_tp(tv)) ** 2).mean()


def violacao_local(M, tp):
    """relu(d rho/dt)^2 + relu(-d rho/dp)^2 por ponto (para a colocação adaptativa RAR)."""
    tp = tp.clone().requires_grad_(True)
    F = feats_torch(tp)
    g = torch.autograd.grad(M(F).sum(), tp)[0] / 100.0
    return ((F[:, 2] > 0.02).float() * (torch.relu(g[:, 0]) ** 2 + torch.relu(-g[:, 1]) ** 2)).detach()


def adam_v3(M, X, y, grupo, semente):
    """Fase 1 (Adam + cosseno). Opcional: curriculum (monotonia em rampa na 2ª metade) e,
    no Gibbs com penalidade, a continuidade de g desde o início."""
    E, lr = (60 if RAPIDO else EPOCAS), 2e-3
    opt = torch.optim.Adam(M.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E, eta_min=lr / 50)
    gen = torch.Generator().manual_seed(2000 + semente)
    tp = pontos_colocacao(1000, gen) if grupo.get("curriculum") else None
    for ep in range(E):
        opt.zero_grad()
        loss = (((M(X) - y) / 100) ** 2).mean()
        if grupo.get("curriculum"):
            rampa = min(max((ep - E / 2) / (E / 4), 0.0), 1.0)   # 0 até E/2, sobe até 3E/4, depois 1
            if rampa > 0:
                loss = loss + rampa * grupo["curriculum"] * penalidade_monotonia(M, tp)
        if grupo["modelo"] == "gibbs_pen":
            loss = loss + grupo.get("lam_g", 1.0) * perda_continuidade_g(M)
        loss.backward(); opt.step(); sched.step()


def lbfgs_v3(M, X, y, var, semente, modelo):
    """
    Fase 2 (L-BFGS, 500 iterações no total) com a perda PINN
        L = L_dados + lam * L_mono + lam_d * L_diam + lam_bc * L_bc (+ lam_g * L_cont no Gibbs-pen).
    var['adapt']: None (pesos fixos), 'wang' (5 blocos de 100 it.; lam <- média móvel de
    max|grad L_dados| / mean|grad L_mono|, Wang, Teng & Perdikaris 2021) ou 'kendall'
    (incerteza homoscedástica: exp(-s_d) L_d + exp(-s_m) L_m + s_d + s_m, s aprendidos).
    var['rar']: colocação adaptativa (residual-based adaptive refinement, Lu et al. 2021):
    250 it., +1000 pontos onde a violação é maior (de 20000 candidatos), mais 250 it.
    """
    gen = torch.Generator().manual_seed(1000 + semente)
    tp = pontos_colocacao(2000 if modelo.startswith("gibbs") else 4000, gen)   # Gibbs: 3ª derivada, mais caro
    lam = float(var.get("lam", 0.0))
    adapt = var.get("adapt")
    blocos = [100] * 5 if adapt == "wang" else ([250, 250] if var.get("rar") else [500])
    if RAPIDO:
        blocos = [5] * len(blocos)
    params = [q for q in M.parameters() if q.requires_grad]
    s_par = []
    if adapt == "kendall":
        with torch.no_grad():
            l0 = (((M(X) - y) / 100) ** 2).mean().item()
        s_par = [torch.tensor(np.log(l0), requires_grad=True), torch.tensor(np.log(l0), requires_grad=True)]
    info = dict(lam_hist=[lam])
    for b, nit in enumerate(blocos):
        if b > 0 and var.get("rar"):
            cand = pontos_colocacao(20000, gen)
            v = violacao_local(M, cand)
            tp = torch.cat([tp, cand[torch.argsort(v, descending=True)[:1000]]])
        if adapt == "wang":
            ld = (((M(X) - y) / 100) ** 2).mean()
            gd = torch.cat([q.reshape(-1) for q in torch.autograd.grad(ld, params)])
            lm = penalidade_monotonia(M, tp)
            gm = torch.autograd.grad(lm, params, allow_unused=True)
            gm = torch.cat([(q if q is not None else torch.zeros_like(p)).reshape(-1) for q, p in zip(gm, params)])
            lam_hat = float(gd.abs().max() / (gm.abs().mean() + 1e-12))
            lam = 0.5 * lam + 0.5 * float(np.clip(lam_hat, 1e-2, 1e4))
            info["lam_hist"].append(lam)
        opt = torch.optim.LBFGS(params + s_par, lr=1, max_iter=nit, history_size=50, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            ld = (((M(X) - y) / 100) ** 2).mean()
            lm = penalidade_monotonia(M, tp) if (lam > 0 or adapt) else 0.0
            if adapt == "kendall":
                sd_, sm_ = s_par[0], s_par[1].clamp_min(-15.0)
                loss = torch.exp(-sd_) * ld + torch.exp(-sm_) * lm + sd_ + sm_
            else:
                loss = ld + lam * lm
            if var.get("lam_d"):
                loss = loss + var["lam_d"] * perda_diametro(M)
            if var.get("lam_bc"):
                loss = loss + var["lam_bc"] * perda_bc(M)
            if modelo == "gibbs_pen":
                loss = loss + var.get("lam_g", 1.0) * perda_continuidade_g(M)
            loss.backward()
            return loss
        opt.step(closure)
    if adapt == "kendall":
        info["lam_hist"].append(float(torch.exp(s_par[0] - s_par[1].clamp_min(-15.0)).detach()))
    return info


def diametro_e_salto(f):
    """
    Ao longo da saturação dentro do domínio (40 T's): resíduo RMS do diâmetro previsto em relação
    à melhor reta rho_c + A (Tc - T), a inclinação A [kg/m3/K] e o expoente efetivo do salto
    (inclinação de log(rho_l - rho_v) vs log(Tc - T)).
    """
    pl = f(T_SAT_COL - DT_LADO, P_SAT_COL); pv = f(T_SAT_COL + DT_LADO, P_SAT_COL)
    x = TC - T_SAT_COL
    d = 0.5 * (pl + pv) - RHOC
    A = float(np.sum(x * d) / np.sum(x * x))
    J = pl - pv
    ok = J > 1
    beta_ef = float(np.polyfit(np.log(x[ok]), np.log(J[ok]), 1)[0]) if ok.sum() > 3 else np.nan
    return float(np.sqrt(np.mean((d - A * x) ** 2))), A, beta_ef


def continuidade_g(M):
    """max |G(T_sat-) - G(T_sat+)| em J/kg (só GibbsNet)."""
    tl, tv = tp_lados_sat()
    with torch.no_grad():
        dG = (M.G_tp(tl) - M.G_tp(tv)).detach().abs().max().item()
    return dG * DP / RHOC


def metricas_v3(nome, f, T, P, rho, itr, ite, M=None):
    m = metricas(nome, f, T, P, rho, itr, ite, 0)
    rd, A, be = diametro_e_salto(f)
    m.update(diametro_residuo_rms=rd, diametro_inclinacao=A, beta_efetivo_salto=be,
             rho_critico_menos_rhoc=float(f(np.array([TC]), np.array([PC]))[0] - RHOC))
    if isinstance(M, GibbsNet):
        m["salto_g_na_sat_J_kg"] = continuidade_g(M)
    return m


def executar_v3(job):
    """Um grupo: Adam uma vez (semente ou fold) e uma fase L-BFGS por variante."""
    torch.set_num_threads(1)
    d = dados(); T, P, rho, X = d["T"], d["P"], d["rho"], d["X"]
    g, s = job["grupo"], job["semente"]
    itr = job["itr"]
    torch.manual_seed(s); np.random.seed(s)
    Xtr, ytr = X[itr], torch.as_tensor(rho[itr], dtype=torch.float32)
    t0 = time.time()
    M0 = construir_v3(g, job["h2"], Xtr.numpy(), rho[itr])
    adam_v3(M0, Xtr, ytr, g, s)
    t_adam = time.time() - t0
    out = dict(id=job["id"], variantes={})
    for nome, var in g["variantes"].items():
        t1 = time.time()
        M = copy.deepcopy(M0)
        info = lbfgs_v3(M, Xtr, ytr, var, s, g["modelo"]) if var is not None else dict(lam_hist=[])
        M.eval()
        f = preditor_torch(M)
        r = dict(estado=M.state_dict(), tempo=t_adam + time.time() - t1, lam_final=info["lam_hist"][-1] if info["lam_hist"] else np.nan)
        if "ival" in job:
            iv = job["ival"]; yp = f(T[iv], P[iv]); perto = d["R"][iv] < R_CRIT
            rd, A, be = diametro_e_salto(f)
            Ts = brentq_tsat(7.2e6)
            r.update(rmse_val=rmse(rho[iv], yp), rmse_val_R_menor_0p4=rmse(rho[iv][perto], yp[perto]),
                     pct_viola=pct_violacao(f), erro_sat=erro_saturacao(f), diametro=rd,
                     salto=float(f(np.array([Ts - 1e-3]), np.array([7.2e6]))[0] - f(np.array([Ts + 1e-3]), np.array([7.2e6]))[0]))
        else:
            r["metricas"] = metricas_v3(nome, f, T, P, rho, itr, job["ite"], M)
        out["variantes"][nome] = r
    out["tempo"] = time.time() - t0
    return out


# ---- variantes da fase L-BFGS do híbrido v2 (mesmo Adam) ----
V2 = dict(lam=1.0)
VARIANTES_HIB = {
    "v2 sem física (λ=0)": dict(lam=0.0),
    "v2: monotonia λ=1": V2,
    "monotonia λ=10": dict(lam=10.0),
    "+ diâmetro retilíneo λd=0.1": dict(V2, lam_d=0.1),
    "+ diâmetro retilíneo λd=1": dict(V2, lam_d=1.0),
    "+ BC Span–Wagner λbc=0.1": dict(V2, lam_bc=0.1),
    "+ BC Span–Wagner λbc=1": dict(V2, lam_bc=1.0),
    "+ colocação adaptativa (RAR)": dict(V2, rar=True),
    "λ adaptativo (Wang)": dict(V2, adapt="wang"),
    "λ por incerteza (Kendall)": dict(V2, adapt="kendall"),
}
GRUPOS_PINN = {   # grupos de candidatas (CV + teste)
    "hib": dict(modelo="hib_cs", variantes=VARIANTES_HIB, custo=8),
    "gibbs_duro": dict(modelo="gibbs_duro", variantes={"Gibbs: g contínua por construção": V2}, custo=4),
    "gibbs_pen": dict(modelo="gibbs_pen", variantes={"Gibbs: continuidade de g penalizada": V2}, custo=4),
    "curr": dict(modelo="hib_cs", curriculum=1.0, variantes={"curriculum: monotonia em rampa no Adam": V2}, custo=2),
}
GRUPOS_JUSTA = {  # comparação justa: só teste (5 sementes), mesmo protocolo, com/sem monotonia
    "mlp64": dict(modelo="mlp_tp", hidden=(64, 64, 64), custo=2.5,
                  variantes={"MLP(T,P) [64,64,64]": dict(lam=0.0), "MLP(T,P) [64,64,64] + monot.": V2}),
    "mlp32": dict(modelo="mlp_tp", hidden=(32, 32), custo=1.5,
                  variantes={"MLP(T,P) [32,32]": dict(lam=0.0), "MLP(T,P) [32,32] + monot.": V2}),
    "hibtp": dict(modelo="hib_tp", custo=1.5,
                  variantes={"H2 + R^β·MLP(t,p)": dict(lam=0.0), "H2 + R^β·MLP(t,p) + monot.": V2}),
}
JUSTA_ORDEM = [("MLP(T,P) [64,64,64]", "MLP(T,P) [64,64,64] + monot."), ("MLP(T,P) [32,32]", "MLP(T,P) [32,32] + monot."),
               ("H2 + R^β·MLP(t,p)", "H2 + R^β·MLP(t,p) + monot."), ("v2 sem física (λ=0)", "v2: monotonia λ=1")]


def fig_pinn_estrategias(dfs, ens, dfcv, escolhido, ordem):
    fig, axs = plt.subplots(2, 6, figsize=(30, 10.5))
    itens = [("rmse_teste", "RMSE teste [kg/m³]", None), ("rmse_teste_R_menor_0p4", "RMSE teste R<0.4 [kg/m³]", None),
             ("pct_viola_monotonia_malha_fina", "% viol. κ_T>0 / α_P>0\n(malha 301²)", None),
             ("salto_na_sat_7p2MPa", "salto em T_sat(7.2 MPa) [kg/m³]\n(linha: S–W = 255)", 255.0),
             ("erro_rho_saturadas_SW", "RMSE ρ_l, ρ_v saturadas vs S–W\n(*: S–W usada no treino)", None),
             ("diametro_residuo_rms", "resíduo do diâmetro retilíneo\n[kg/m³] (S–W: 0.05)", 0.05)]
    x = np.arange(len(ordem))
    cor = ["tab:red" if e == escolhido else ("0.3" if e.startswith("v2") else "tab:blue") for e in ordem]
    for ax, (c, tit, ref) in zip(axs[0], itens):
        g = dfs.groupby("estrategia")[c]
        mu, sd = g.mean().reindex(ordem).to_numpy(), g.std().reindex(ordem).to_numpy()
        ax.bar(x, mu, yerr=sd, color=cor, capsize=3, edgecolor="w", lw=1.5, alpha=0.85)
        ax.plot(x, [ens[e][c] for e in ordem], "kD", ms=5, mfc="w", label="ensemble das 5 redes")
        for k in range(len(ordem)):
            ax.text(k, mu[k] + sd[k], f"{mu[k]:.3g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        if ref is not None:
            ax.axhline(ref, color="r", ls="--", lw=1)
        if c == "salto_na_sat_7p2MPa":
            ax.set_ylim(230, 290)
        else:
            ax.set_ylim(0, None)
        ax.set_xticks(x); ax.set_xticklabels(ordem, fontsize=6.5, rotation=60, ha="right")
        ax.set_title(tit, fontsize=9); ax.grid(axis="y", alpha=0.3)
    axs[0, 0].legend(fontsize=7)
    axs[0, 0].set_ylabel(f"TESTE: média ± desvio ({N_SEMENTES} sementes)\n◇ = ensemble")
    cfgs = [e for e in ordem if e in set(dfcv.config)]
    itens = [("rmse_val", "RMSE validação [kg/m³]"), ("rmse_val_R_menor_0p4", "RMSE validação R<0.4"),
             ("pct_viola", "% violação (malha 301²)"), ("salto", "salto 7.2 MPa (ref. 255)"),
             ("erro_sat", "RMSE ρ saturadas vs S–W"), ("diametro", "resíduo do diâmetro")]
    for ax, (c, tit) in zip(axs[1], itens):
        g = dfcv.groupby("config")[c]
        mu, sd = g.mean().reindex(cfgs).to_numpy(), g.std().reindex(cfgs).to_numpy()
        cr = ["tab:red" if e == escolhido else ("0.3" if e.startswith("v2") else "0.65") for e in cfgs]
        ax.bar(range(len(cfgs)), mu, yerr=sd, color=cr, capsize=3, edgecolor="w", lw=1.5)
        for k in range(len(cfgs)):
            ax.text(k, mu[k] + sd[k], f"{mu[k]:.3g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        if c == "salto":
            ax.axhline(255, color="r", ls="--", lw=1); ax.set_ylim(230, 300)
        else:
            ax.set_ylim(0, None)
        ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(cfgs, fontsize=6.5, rotation=60, ha="right")
        ax.set_title(tit, fontsize=9); ax.grid(axis="y", alpha=0.3)
    axs[1, 0].set_ylabel(f"VALIDAÇÃO CRUZADA {K_FOLDS}-fold no treino\nmédia ± desvio entre folds")
    fig.suptitle("v3 — princípios de PINN sobre o híbrido v2.  Cinza escuro = v2; vermelho = escolhida pela CV "
                 f"({escolhido}).  Linha de cima: teste; de baixo: CV (única usada para escolher).", fontsize=12)
    fig.tight_layout()
    salvar(fig, "ex4_pinn_estrategias.png")


def fig_comparacao_justa(dfs, ens, preds_ens, T, P, rho, itr, ite):
    fig = plt.figure(figsize=(24, 9))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.05])
    itens = [("rmse_teste", "RMSE teste [kg/m³]"), ("rmse_teste_R_menor_0p4", "RMSE teste R<0.4 [kg/m³]"),
             ("pct_viola_monotonia_malha_fina", "% viol. monotonia (malha 301²)"),
             ("erro_rho_saturadas_SW", "RMSE ρ saturadas vs S–W [kg/m³]"), ("salto_na_sat_7p2MPa", "salto 7.2 MPa (ref. 255)")]
    rot = ["MLP(T,P)\n[64,64,64]", "MLP(T,P)\n[32,32]", "H2 + R^β·\nMLP(t,p)", "v2: H2 + R^β·\nMLP(R,cosΘ',sinΘ')"]
    x = np.arange(len(JUSTA_ORDEM)); w = 0.38
    for j, (c, tit) in enumerate(itens):
        ax = fig.add_subplot(gs[0, j])
        for k, (lab, cc) in enumerate([("sem física", "0.6"), ("+ monotonia λ=1", "tab:red")]):
            nomes = [par[k] for par in JUSTA_ORDEM]
            g = dfs.groupby("estrategia")[c]
            mu, sd = g.mean().reindex(nomes).to_numpy(), g.std().reindex(nomes).to_numpy()
            ax.bar(x + (k - 0.5) * w, mu, w, yerr=sd, color=cc, capsize=3, label=lab)
            ax.plot(x + (k - 0.5) * w, [ens[n][c] for n in nomes], "kD", ms=4, mfc="w")
            for xi, m_ in zip(x + (k - 0.5) * w, mu):
                ax.text(xi, m_, f"{m_:.3g}", ha="center", va="bottom", fontsize=6.5, rotation=90)
        if c == "salto_na_sat_7p2MPa":
            ax.axhline(255, color="r", ls="--", lw=1)
        if c in ("rmse_teste", "rmse_teste_R_menor_0p4", "erro_rho_saturadas_SW", "pct_viola_monotonia_malha_fina"):
            ax.set_yscale("log")
        ax.set_xticks(x); ax.set_xticklabels(rot, fontsize=7.5)
        ax.set_title(tit, fontsize=10); ax.grid(axis="y", alpha=0.3, which="both")
        if j == 0:
            ax.legend(fontsize=8, title="◇ = ensemble", title_fontsize=7)
    Pu = np.unique(P)
    cores = ["tab:gray", "tab:brown", "tab:blue", "k"]
    for j, (P0, xl) in enumerate([(7.2e6, None), (7.2e6, (296, 312)), (7.6e6, (300, 314))]):
        ax = fig.add_subplot(gs[1, [slice(0, 2), slice(2, 4), slice(4, 5)][j]])
        P0 = Pu[np.argmin(abs(Pu - P0))]
        if xl is None:
            Ts = brentq_tsat(P0); xl = (Ts - 1.5, Ts + 1.5)
        Tf = np.linspace(*xl, 2000)
        m = np.isclose(P, P0) & (T >= xl[0]) & (T <= xl[1])
        ax.plot(T[m], rho[m], "ko", ms=6, label="dados", zorder=5)
        for (nome, f), cc in zip(preds_ens.items(), cores):
            ax.plot(Tf, f(Tf, np.full_like(Tf, P0)), color=cc, lw=1.6, label=nome)
        if P0 < PC:
            Ts = brentq_tsat(P0); rl, rv = densidades_saturadas_SW(Ts)
            ax.plot([Ts, Ts], [rl, rv], "r_", ms=20, mew=2.5, label="ρ_l, ρ_v (S–W)")
        ax.set_xlim(*xl); ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]")
        ax.set_title(f"ensembles (+ monotonia) em P = {P0/1e6:.3f} MPa" + (" — zoom no salto" if j == 0 else ""), fontsize=10)
        if j == 0:
            ax.legend(fontsize=7)
    fig.suptitle("Comparação justa: MESMO protocolo v2 (Adam+cosseno 6000 ép. → L-BFGS 500 it., 5 sementes, ensemble), "
                 "com e sem penalidade de monotonia — só muda a representação", fontsize=12)
    fig.tight_layout()
    salvar(fig, "ex4_comparacao_justa_TP_vs_Rtheta.png")


def fig_gibbs(Mg, f_v2, T, P, rho, itr, ite):
    """g(T,P) aprendida (Gibbs, modo duro): contínua na saturação, com quina; rho = 1/(dg/dP)."""
    fig, axs = plt.subplots(1, 4, figsize=(23, 4.9))
    Tf, Pf = np.meshgrid(np.linspace(288.15, 318.15, 201), np.linspace(7e6, 8e6, 201))
    X = feats_polar(Tf.ravel(), Pf.ravel())
    with torch.no_grad():
        G = Mg.G_tp(X[:, :2]).numpy().reshape(Tf.shape)
    g = G * DP / RHOC / 1e3                                     # kJ/kg (a menos de uma função de T)
    ax = axs[0]
    im = ax.pcolormesh(Tf, Pf / 1e6, g, cmap="viridis", shading="auto")
    ax.contour(Tf, Pf / 1e6, g, 25, colors="w", linewidths=0.5)
    Ts = np.linspace(301.75, TC, 50); ax.plot(Ts, psat_wagner(Ts) / 1e6, "r-", lw=1.5, label="saturação (Wagner)")
    ax.plot(TC, PC / 1e6, "r*", ms=10); ax.legend(fontsize=8, loc="upper left")
    fig.colorbar(im, ax=ax, label="g [kJ/kg] (definida a menos de f(T))")
    ax.set_xlabel("T [K]"); ax.set_ylabel("P [MPa]")
    ax.set_title("g(T,P) aprendida (isolinhas contínuas na saturação)", fontsize=10)
    for ax, T0 in [(axs[1], 296.15), (axs[2], 303.0)]:
        Pz = np.linspace(7.0e6, 8.0e6, 2000)
        Xz = feats_polar(np.full_like(Pz, T0), Pz)
        with torch.no_grad():
            Gz = Mg.G_tp(Xz[:, :2]).numpy() * DP / RHOC
        ps = psat_wagner(T0)
        lin = np.polyfit(Pz[Pz < ps], Gz[Pz < ps], 1) if (Pz < ps).sum() > 10 else np.polyfit(Pz, Gz, 1)
        ax.plot(Pz / 1e6, Gz - np.polyval(lin, Pz), "b-", lw=1.8, label="g − (reta ajustada no ramo do vapor)")
        ax2 = ax.twinx()
        ax2.plot(Pz / 1e6, preditor_torch(Mg)(np.full_like(Pz, T0), Pz), "g-", lw=1.2, label=r"$\rho=1/(\partial g/\partial P)$")
        m = np.isclose(T, T0, atol=0.2)
        ax2.plot(P[m] / 1e6, rho[m], "ko", ms=4, label="dados")
        if ps < 8e6 and T0 < TC:
            ax.axvline(ps / 1e6, color="r", ls="-.", lw=1, label=r"$P_{sat}$")
        ax.set_xlabel("P [MPa]"); ax.set_ylabel("g − reta [J/kg]", color="b"); ax2.set_ylabel(r"$\rho$ [kg/m$^3$]", color="g")
        ax.set_title(f"isoterma T = {T0:.2f} K: g contínua, ∂g/∂P = v salta", fontsize=10)
        ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="lower right")
    ax = axs[3]
    Tf2 = np.linspace(296, 312, 2000)
    for P0, ls in [(7.2e6, "-"), (7.6e6, "--")]:
        P0 = np.unique(P)[np.argmin(abs(np.unique(P) - P0))]
        ax.plot(Tf2, preditor_torch(Mg)(Tf2, np.full_like(Tf2, P0)), "tab:purple", ls=ls, lw=1.6,
                label=f"Gibbs, P={P0/1e6:.2f}")
        ax.plot(Tf2, f_v2(Tf2, np.full_like(Tf2, P0)), "k", ls=ls, lw=1.0, label=f"v2, P={P0/1e6:.2f}")
        m = np.isclose(P, P0) & (T > 296) & (T < 312)
        ax.plot(T[m], rho[m], "ko", ms=4)
    ax.set_xlabel("T [K]"); ax.set_ylabel(r"$\rho$ [kg/m$^3$]"); ax.legend(fontsize=7)
    ax.set_title("ρ prevista: Gibbs (1 rede, semente 0) vs v2", fontsize=10)
    fig.suptitle("Modelo de Gibbs ('PINN por construção'): a rede aprende g(T,P); ρ = 1/(∂g/∂P) por autograd. "
                 "g é contínua na saturação (g_l = g_v) e só a derivada salta", fontsize=11)
    fig.tight_layout()
    salvar(fig, "ex4_pinn_gibbs.png")


def fig_diametro(preds):
    """Ao longo da saturação: rho_l, rho_v, diâmetro retilíneo e lei de escala do salto."""
    fig, axs = plt.subplots(1, 3, figsize=(19, 4.9))
    Tz = np.linspace(brentq_tsat(7.0e6), TC - 1e-3, 200)
    Pz = psat_wagner(Tz)
    rl, rv = densidades_saturadas_SW(Tz)
    x = TC - Tz
    axs[0].plot(Tz, rl, "r-", lw=3, alpha=0.4, label="Span–Wagner (aux.)"); axs[0].plot(Tz, rv, "r-", lw=3, alpha=0.4)
    axs[1].plot(x, 0.5 * (rl + rv), "r-", lw=3, alpha=0.4, label="Span–Wagner (aux.)")
    axs[2].loglog(x, rl - rv, "r-", lw=3, alpha=0.4, label="Span–Wagner (aux.)")
    for (nome, f), c in zip(preds.items(), ["tab:gray", "k", "tab:blue", "tab:green", "tab:purple", "tab:orange"]):
        pl, pv = f(Tz - DT_LADO, Pz), f(Tz + DT_LADO, Pz)
        axs[0].plot(Tz, pl, color=c, lw=1.3, label=nome); axs[0].plot(Tz, pv, color=c, lw=1.3)
        axs[1].plot(x, 0.5 * (pl + pv), color=c, lw=1.3, label=nome)
        axs[2].loglog(x, np.clip(pl - pv, 1e-1, None), color=c, lw=1.3, label=nome)
    axs[2].loglog(x, 2 * 216 * (x / 15) ** 0.326 * 1.0, "k:", lw=1, label=r"$\propto (T_c-T)^{0.326}$")
    axs[0].set_xlabel("T_sat [K]"); axs[0].set_ylabel(r"$\rho$ [kg/m$^3$]"); axs[0].set_title("ρ_l e ρ_v previstos na saturação", fontsize=10)
    axs[1].axhline(RHOC, color="0.5", lw=0.7)
    axs[1].set_xlabel(r"$T_c - T$ [K]"); axs[1].set_ylabel(r"$(\rho_l+\rho_v)/2$ [kg/m$^3$]")
    axs[1].set_title("diâmetro retilíneo: deveria ser reta por (0, ρ_c)", fontsize=10)
    axs[2].set_xlabel(r"$T_c - T$ [K]"); axs[2].set_ylabel(r"$\rho_l-\rho_v$ [kg/m$^3$]")
    axs[2].set_title("lei de escala do salto (β = 0.326)", fontsize=10)
    for ax in axs:
        ax.legend(fontsize=7); ax.grid(alpha=0.3, which="both")
    fig.suptitle("Física da coexistência ao longo da saturação dentro do domínio (7.0–7.38 MPa); "
                 "Span–Wagner é só referência (exceto na variante BC)", fontsize=11)
    fig.tight_layout()
    salvar(fig, "ex4_pinn_diametro.png")


def main_pinn():
    t_ini = time.time()
    T, P, rho = carregar_dados()
    itr, ite = separar_treino_teste(len(T))
    Xp = feats_polar(T, P)
    folds = np.array_split(np.random.default_rng(SEMENTE).permutation(itr), K_FOLDS)
    folds_tr = [np.sort(np.setdiff1d(itr, f)) for f in folds]
    print(f"[v3/PINN] treino {len(itr)}, teste {len(ite)}, processos {N_PROC}")
    # H2 (beta = 0.326) pré-ajustada no treino completo e em cada fold (como na v2)
    jobs = [dict(tipo="helice", id="H2i", forma="sigmoide", beta_fixo=BETA_ISING, itr=itr, ite=ite, custo=2)]
    jobs += [dict(tipo="helice", id=("H2i", k), forma="sigmoide", beta_fixo=BETA_ISING, itr=folds_tr[k],
                  ite=folds[k], custo=2) for k in range(K_FOLDS)]
    resA = rodar(jobs)
    h2 = resA["H2i"]["estado"]
    jobs = []
    for gn, g in {**GRUPOS_PINN, **GRUPOS_JUSTA}.items():
        for s in range(N_SEMENTES):
            jobs.append(dict(tipo="v3", id=(gn, "teste", s), grupo=g, semente=s, h2=h2, itr=itr, ite=ite, custo=g["custo"]))
        if gn in GRUPOS_PINN:
            for k in range(K_FOLDS):
                jobs.append(dict(tipo="v3", id=(gn, "cv", k), grupo=g, semente=k, h2=resA[("H2i", k)]["estado"],
                                 itr=folds_tr[k], ival=folds[k], custo=g["custo"]))
    print(f"  {len(jobs)} grupos de treino (cada um: 1 Adam + 1 L-BFGS por variante)")
    res = rodar(jobs)
    print(f"  treinos: {time.time() - t_ini:.0f} s")

    # ---------- teste: por semente, agregado e ensemble
    linhas, modelos = [], {}
    for gn, g in {**GRUPOS_PINN, **GRUPOS_JUSTA}.items():
        for nome in g["variantes"]:
            modelos[nome] = []
            for s in range(N_SEMENTES):
                r = res[(gn, "teste", s)]["variantes"][nome]
                M = construir_v3(g, h2, Xp[itr].numpy(), rho[itr]); M.load_state_dict(r["estado"]); M.eval()
                modelos[nome].append(M)
                linhas.append(dict(estrategia=nome, grupo=gn, semente=s, tempo_s=r["tempo"], lam_final=r["lam_final"],
                                   n_parametros=count_parameters(M), **{k: v for k, v in r["metricas"].items() if k not in ("modelo", "n_parametros")}))
    dfs = pd.DataFrame(linhas)
    ens = {}
    for nome, Ms in modelos.items():
        ens[nome] = metricas_v3(nome, preditor_ensemble(Ms), T, P, rho, itr, ite)

    # ---------- CV: escolha (mesma regra da v2)
    dfcv = pd.DataFrame([dict(config=nome, fold=k, **{c: res[(gn, "cv", k)]["variantes"][nome][c] for c in
                              ["rmse_val", "rmse_val_R_menor_0p4", "pct_viola", "erro_sat", "diametro", "salto", "tempo"]})
                         for gn, g in GRUPOS_PINN.items() for nome in g["variantes"] for k in range(K_FOLDS)])
    rcv = dfcv.groupby("config", sort=False).agg(["mean", "std"]).drop(columns="fold")
    mu = rcv[("rmse_val", "mean")]; se = rcv[("rmse_val", "std")] / np.sqrt(K_FOLDS)
    melhor = mu.idxmin()
    aceit = mu[mu <= mu[melhor] + se[melhor]].index
    escolhido = rcv.loc[aceit, ("pct_viola", "mean")].idxmin()
    print("\nCV 5-fold (média, desvio):")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(rcv.round(3).to_string())
    print(f"  menor RMSE-CV: {melhor}; dentro de 1 EP: {list(aceit)}; ESCOLHIDA: {escolhido}")

    # ---------- CSV
    cols = ["rmse_treino", "rmse_teste", "erro_max_teste", "rmse_teste_R_menor_0p4", "pct_viola_monotonia_malha_fina",
            "salto_na_sat_7p2MPa", "erro_rho_saturadas_SW", "diametro_residuo_rms", "diametro_inclinacao",
            "beta_efetivo_salto", "rho_critico_menos_rhoc", "dispersao_rho_em_R_1em4", "salto_g_na_sat_J_kg", "lam_final", "tempo_s"]
    ordem = list(dict.fromkeys(dfs.estrategia))
    agg = dfs.groupby("estrategia", sort=False)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{'media' if s == 'mean' else 'desvio'}" for c, s in agg.columns]
    agg = agg.reset_index().assign(avaliacao=f"teste ({N_SEMENTES} sementes)", n=N_SEMENTES)
    agg["grupo"] = agg.estrategia.map(dfs.groupby("estrategia")["grupo"].first())
    dens = pd.DataFrame([dict(avaliacao="teste (ensemble das 5 redes)", estrategia=n, n=1,
                              grupo=dfs[dfs.estrategia == n].grupo.iloc[0],
                              **{f"{c}_media": m[c] for c in cols if c in m}) for n, m in ens.items()])
    ren = {"rmse_val": "rmse_teste", "rmse_val_R_menor_0p4": "rmse_teste_R_menor_0p4", "pct_viola": "pct_viola_monotonia_malha_fina",
           "erro_sat": "erro_rho_saturadas_SW", "diametro": "diametro_residuo_rms", "salto": "salto_na_sat_7p2MPa", "tempo": "tempo_s"}
    rc = rcv.copy(); rc.columns = [f"{ren[c]}_{'media' if s == 'mean' else 'desvio'}" for c, s in rc.columns]
    rc = rc.reset_index().rename(columns={"config": "estrategia"}).assign(
        avaliacao=f"CV {K_FOLDS}-fold no treino (rmse_teste = RMSE de validação)", n=K_FOLDS)
    rc["escolhida_pela_cv"] = rc.estrategia == escolhido
    dfm = pd.concat([agg, dens, rc], ignore_index=True)
    dfm = dfm[["avaliacao", "estrategia", "grupo", "n"] + [c for c in dfm.columns if c not in ("avaliacao", "estrategia", "grupo", "n")]]
    dfm.to_csv(os.path.join(AQUI, "resultados_pinn.csv"), index=False, float_format="%.4g")
    show = ["rmse_teste", "rmse_teste_R_menor_0p4", "pct_viola_monotonia_malha_fina", "salto_na_sat_7p2MPa",
            "erro_rho_saturadas_SW", "diametro_residuo_rms", "rho_critico_menos_rhoc", "tempo_s"]
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 40):
        print("\nTESTE (média ± desvio em 5 sementes):")
        t = pd.DataFrame({c: [f"{a:.3g} ± {b:.2g}" for a, b in zip(agg[c + "_media"], agg[c + "_desvio"])] for c in show})
        t.insert(0, "estrategia", agg.estrategia); print(t.to_string(index=False))
        print("\nENSEMBLES:")
        print(dens[["estrategia"] + [c + "_media" for c in show[:-1]]].round(3).to_string(index=False))
        print("\nλ final (adaptativos):", dfs[dfs.estrategia.str.contains("Wang|Kendall")][["estrategia", "semente", "lam_final"]].to_string(index=False))

    # ---------- figuras
    ordem_pinn = [n for g in GRUPOS_PINN.values() for n in g["variantes"]]
    fig_pinn_estrategias(dfs, ens, dfcv, escolhido, ordem_pinn)
    preds_justa = {"MLP(T,P) [64,64,64] + monot.": preditor_ensemble(modelos["MLP(T,P) [64,64,64] + monot."]),
                   "MLP(T,P) [32,32] + monot.": preditor_ensemble(modelos["MLP(T,P) [32,32] + monot."]),
                   "H2 + R^β·MLP(t,p) + monot.": preditor_ensemble(modelos["H2 + R^β·MLP(t,p) + monot."]),
                   "v2: H2 + R^β·MLP(R,cos,sin) + monot.": preditor_ensemble(modelos["v2: monotonia λ=1"])}
    fig_comparacao_justa(dfs, ens, preds_justa, T, P, rho, itr, ite)
    fig_gibbs(modelos["Gibbs: g contínua por construção"][0], preditor_ensemble(modelos["v2: monotonia λ=1"]), T, P, rho, itr, ite)
    fig_diametro({"MLP(T,P) [64,64,64] + monot. (ens.)": preds_justa["MLP(T,P) [64,64,64] + monot."],
                  "v2 (ens.)": preditor_ensemble(modelos["v2: monotonia λ=1"]),
                  "+ diâmetro λd=1 (ens.)": preditor_ensemble(modelos["+ diâmetro retilíneo λd=1"]),
                  "+ BC S–W λbc=1 (ens.)": preditor_ensemble(modelos["+ BC Span–Wagner λbc=1"]),
                  "Gibbs contínua (ens.)": preditor_ensemble(modelos["Gibbs: g contínua por construção"]),
                  f"v3 = {escolhido} (ens.)": preditor_ensemble(modelos[escolhido])})
    print(f"\nModelo final v3 = ensemble de '{escolhido}'.  Tempo total: {time.time() - t_ini:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "pinn":
        main_pinn()
    else:
        main()
