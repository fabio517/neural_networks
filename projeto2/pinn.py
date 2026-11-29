"""
pinn.py -- PINN (Physics-Informed Neural Network) para o problema INVERSO de
Buckley-Leverett: estimar M = mu_w/mu_o a partir de observações ruidosas de S(x,t).

    S_t + f(S;M)_x = eps * S_xx,   f(S;M) = S^2 / (S^2 + M (1-S)^2)
    S(x,0) = 0,   S(0,t) = 1,      x em [0,1], t em [0,T]

Rede: MLP (x,t) -> S, entradas normalizadas para [-1,1], saída sigmoide (S em [0,1]).
Parâmetro físico treinável: logM (garante M > 0).
Perda = w_d MSE(dados) + w_r MSE(resíduo) + w_ic MSE(S(x,0)) + w_bc MSE(S(0,t)-1).
Estilo inspirado na classe ANN das aulas (camadas configuráveis, histórico de perda).
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn

# nº de threads (experimentos.py usa 1 thread por processo e 4 processos em paralelo)
torch.set_num_threads(int(os.environ.get("PINN_THREADS", "4")))
# seleção automática de dispositivo (GPU se disponível); PINN_DEVICE força um valor
DEVICE = torch.device(os.environ.get("PINN_DEVICE",
                                     "cuda" if torch.cuda.is_available() else "cpu"))

ATIVACOES = {"tanh": nn.Tanh, "silu": nn.SiLU, "softplus": nn.Softplus, "relu": nn.ReLU}


class Seno(nn.Module):
    """Ativação senoidal sin(z)."""
    def forward(self, z):
        return torch.sin(z)


ATIVACOES["sin"] = Seno


class PINN(nn.Module):
    """MLP (x,t) -> S com parâmetro físico logM treinável."""
    def __init__(self, camadas=(32, 32, 32, 32), ativacao="tanh", M0=1.0, T=0.6):
        super().__init__()
        self.T = T
        tam = [2] + list(camadas) + [1]
        mods = []
        for i in range(len(tam) - 1):
            mods.append(nn.Linear(tam[i], tam[i + 1]))
            if i < len(tam) - 2:                  # ativação só nas ocultas
                mods.append(ATIVACOES[ativacao]())
        self.rede = nn.Sequential(*mods)
        for m in self.rede:                        # inicialização de Xavier
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        self.logM = nn.Parameter(torch.tensor(float(np.log(M0))))

    @property
    def M(self):
        return torch.exp(self.logM)

    def forward(self, x, t):
        z = torch.cat([2 * x - 1, 2 * t / self.T - 1], dim=1)   # normaliza p/ [-1,1]
        return torch.sigmoid(self.rede(z))


def dfluxo_t(S, M):
    """f'(S;M) em torch."""
    D = S**2 + M * (1 - S)**2
    return 2 * M * S * (1 - S) / D**2


def residuo(modelo, x, t, eps, lam_choque=0.0):
    """r = S_t + f'(S;M) S_x - eps S_xx (autograd).
    lam_choque > 0: pondera r por 1/(1 + lam |S_x|) (peso destacado do grafo),
    reduzindo a influência dos pontos sobre o choque, onde o resíduo é enorme."""
    x = x.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    S = modelo(x, t)
    um = torch.ones_like(S)
    S_x, S_t = torch.autograd.grad(S, (x, t), um, create_graph=True)
    r = S_t + dfluxo_t(S, modelo.M) * S_x
    if eps > 0:
        S_xx = torch.autograd.grad(S_x, x, torch.ones_like(S_x), create_graph=True)[0]
        r = r - eps * S_xx
    if lam_choque > 0:
        r = r / (1 + lam_choque * S_x.detach().abs())
    return r


def _col(a):
    return torch.tensor(np.asarray(a, float).reshape(-1, 1), dtype=torch.float32,
                        device=DEVICE)


def treinar(xd, td, sd, camadas=(32, 32, 32, 32), ativacao="tanh", eps=0.0025,
            n_col=2000, w_d=100.0, w_r=1.0, w_ic=1.0, w_bc=1.0, M0=1.0,
            epocas=6000, lr=1e-3, lr_M=3e-3, n_aquec=1500, n_lbfgs=0,
            T=0.6, seed=0, reamostrar=200, lam_choque=10.0, gama_lr=0.1,
            t_min_col=0.05, verbose=False):
    """Treina a PINN e devolve (modelo, historico).

    Valores padrão = desenho final calibrado (ver README.md).
    * n_aquec: épocas iniciais só com dados+CI+CC (aquecimento), M congelado;
    * pontos de colocação aleatórios (uniformes), reamostrados a cada `reamostrar`
      épocas (0 = fixos);
    * lam_choque: ponderação do resíduo perto do choque (ver residuo);
    * t_min_col: colocação só em t >= t_min_col (evita o canto singular (0,0));
    * gama_lr: fator total de decaimento do lr ao longo do treino com física;
    * historico: dict com listas por época ('M', 'total', 'dados', 'res', 'ic', 'bc').
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    modelo = PINN(camadas, ativacao, M0, T).to(DEVICE)
    X, Tt, Y = _col(xd), _col(td), _col(sd)
    n_c = max(100, n_col // 10)
    x_ic = _col(np.linspace(0, 1, n_c)); t_ic = torch.zeros_like(x_ic)
    t_bc = _col(np.linspace(0, T, n_c)); x_bc = torch.zeros_like(t_bc)

    def novos_col():
        return _col(rng.uniform(0, 1, n_col)), _col(rng.uniform(t_min_col, T, n_col))
    xc, tc = novos_col()

    pr = [p for n, p in modelo.named_parameters() if n != "logM"]
    opt = torch.optim.Adam([{"params": pr, "lr": lr},
                            {"params": [modelo.logM], "lr": lr_M}])
    # decaimento exponencial do lr após o aquecimento (gama_lr = fator total)
    sched = torch.optim.lr_scheduler.ExponentialLR(
        opt, gamma=gama_lr ** (1.0 / max(1, epocas - n_aquec)))
    hist = {k: [] for k in ("M", "total", "dados", "res", "ic", "bc")}

    def perdas():
        Ld = ((modelo(X, Tt) - Y)**2).mean()
        Lr = (residuo(modelo, xc, tc, eps, lam_choque)**2).mean()
        Lic = (modelo(x_ic, t_ic)**2).mean()
        Lbc = ((modelo(x_bc, t_bc) - 1)**2).mean()
        return Ld, Lr, Lic, Lbc

    def registrar(*vals):          # guarda tensores (evita sincronizar a GPU a cada época)
        for k, v in zip(("M", "total", "dados", "res", "ic", "bc"), vals):
            hist[k].append(v.detach().reshape(()))

    t0 = time.time()
    for ep in range(epocas):
        if reamostrar and ep > 0 and ep % reamostrar == 0:
            xc, tc = novos_col()
        aquec = ep < n_aquec
        modelo.logM.requires_grad_(not aquec)
        opt.zero_grad()
        Ld, Lr, Lic, Lbc = perdas()
        L = w_d * Ld + w_ic * Lic + w_bc * Lbc + (0.0 if aquec else w_r) * Lr
        L.backward()
        opt.step()
        if not aquec:
            sched.step()
        registrar(modelo.M, L, Ld, Lr, Lic, Lbc)
        if verbose and (ep % 500 == 0 or ep == epocas - 1):
            print(f"ep {ep:5d}  L={L.item():.3e}  Ld={Ld.item():.2e}  "
                  f"Lr={Lr.item():.2e}  M={modelo.M.item():.4f}")

    if n_lbfgs > 0:                               # refino curto com L-BFGS
        modelo.logM.requires_grad_(True)
        lb = torch.optim.LBFGS(modelo.parameters(), lr=0.5, max_iter=n_lbfgs,
                               line_search_fn="strong_wolfe")

        def fechamento():
            lb.zero_grad()
            Ld, Lr, Lic, Lbc = perdas()
            L = w_d * Ld + w_r * Lr + w_ic * Lic + w_bc * Lbc
            L.backward()
            return L
        lb.step(fechamento)
        Ld, Lr, Lic, Lbc = perdas()
        L = w_d * Ld + w_r * Lr + w_ic * Lic + w_bc * Lbc
        registrar(modelo.M, L, Ld, Lr, Lic, Lbc)
    for k in ("M", "total", "dados", "res", "ic", "bc"):
        hist[k] = torch.stack(hist[k]).cpu().numpy().tolist()
    hist["tempo"] = time.time() - t0
    return modelo, hist


def prever(modelo, x, t):
    """S prevista numa malha (x 1D, t 1D) -> array [len(t), len(x)]."""
    Xg, Tg = np.meshgrid(x, t)
    with torch.no_grad():
        S = modelo(_col(Xg.ravel()), _col(Tg.ravel())).cpu().numpy()
    return S.reshape(Xg.shape)
