"""
comum.py -- Utilidades compartilhadas pelos exercícios do Projeto 1.

Baseado na classe ANN vista em aula (aula_3_11/5-beam-fc.ipynb):
  * rede feed-forward totalmente conectada com camadas ocultas configuráveis;
  * treinamento por Adam (full-batch) com histórico da perda de treino E de teste;
  * normalização (z-score) de entradas e saídas, guardada dentro do modelo,
    para que predict() receba e devolva valores em unidades físicas.

Uso típico:
    from comum import ANN, set_seed, count_parameters
    set_seed(0)
    model = ANN(input_dim=1, hidden_layers=[32, 32], output_dim=1,
                activation=nn.Tanh, epochs=5000, lr=1e-3)
    model.fit(x_train, y_train, x_test, y_test)
    y = model.predict(x_novo)            # numpy -> numpy
"""
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed: int = 0):
    """Fixa as sementes (Python, NumPy, PyTorch) para resultados reprodutíveis."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def np_to_th(x):
    """Converte array NumPy (N,) ou (N,d) em tensor float32 de forma (N, d)."""
    x = np.asarray(x, dtype=np.float32)
    return torch.from_numpy(x.reshape(len(x), -1))


def count_parameters(model: nn.Module) -> int:
    """Número de parâmetros treináveis (pesos + vieses)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ANN(nn.Module):
    """
    Rede feed-forward (MLP) com normalização interna.

    Parâmetros
    ----------
    input_dim     : nº de entradas (ex.: 1 para x, 2 para (x1, x2)).
    hidden_layers : lista com o nº de neurônios de cada camada oculta, ex. [32, 32].
    output_dim    : nº de saídas.
    activation    : classe da ativação (nn.ReLU, nn.Tanh, nn.SiLU, ...).
    epochs, lr    : nº de épocas e taxa de aprendizado do Adam.
    weight_decay  : regularização L2 (opcional) aplicada pelo otimizador.
    normalize     : se True, entradas e saídas são padronizadas (média 0, desvio 1).
    """

    def __init__(self, input_dim, hidden_layers, output_dim=1, activation=nn.Tanh,
                 epochs=5000, lr=1e-3, weight_decay=0.0, normalize=True):
        super().__init__()
        self.epochs, self.lr, self.weight_decay = epochs, lr, weight_decay
        self.normalize = normalize

        # Monta as camadas: Linear -> ativação -> ... -> Linear (saída linear)
        sizes = [input_dim] + list(hidden_layers) + [output_dim]
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:          # sem ativação na camada de saída
                layers.append(activation())
        self.model = nn.Sequential(*layers)

        # Estatísticas de normalização (preenchidas em fit)
        self.register_buffer("x_mu", torch.zeros(input_dim))
        self.register_buffer("x_sd", torch.ones(input_dim))
        self.register_buffer("y_mu", torch.zeros(output_dim))
        self.register_buffer("y_sd", torch.ones(output_dim))

        self.loss_history = []       # MSE de treino (escala normalizada)
        self.test_loss_history = []  # MSE de teste  (escala normalizada)

    # ---------------------------------------------------------------- forward
    def forward(self, x_norm):
        """Forward em variáveis normalizadas."""
        return self.model(x_norm)

    # ------------------------------------------------------------ treinamento
    def fit(self, x_train, y_train, x_test=None, y_test=None, verbose=True):
        """Treina com Adam full-batch e MSE. Retorna a perda final de treino."""
        X, Y = np_to_th(x_train), np_to_th(y_train)
        if self.normalize:
            self.x_mu, self.x_sd = X.mean(0), X.std(0) + 1e-12
            self.y_mu, self.y_sd = Y.mean(0), Y.std(0) + 1e-12
        Xn, Yn = (X - self.x_mu) / self.x_sd, (Y - self.y_mu) / self.y_sd
        if x_test is not None:
            Xt = (np_to_th(x_test) - self.x_mu) / self.x_sd
            Yt = (np_to_th(y_test) - self.y_mu) / self.y_sd

        loss_fn = nn.MSELoss()
        opt = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.loss_history, self.test_loss_history = [], []
        for epoch in range(self.epochs):
            self.train()
            opt.zero_grad()
            loss = loss_fn(self.forward(Xn), Yn)    # forward + perda
            loss.backward()                          # backpropagation
            opt.step()                               # atualização dos pesos
            self.loss_history.append(loss.item())
            if x_test is not None:
                with torch.no_grad():
                    self.test_loss_history.append(loss_fn(self.forward(Xt), Yt).item())
            if verbose and (epoch % max(1, self.epochs // 10) == 0 or epoch == self.epochs - 1):
                msg = f"época {epoch + 1:6d}/{self.epochs}  perda treino {loss.item():.3e}"
                if x_test is not None:
                    msg += f"  perda teste {self.test_loss_history[-1]:.3e}"
                print(msg)
        return self.loss_history[-1]

    # --------------------------------------------------------------- predição
    def predict(self, x):
        """Recebe x em unidades físicas (NumPy) e devolve y em unidades físicas."""
        self.eval()
        with torch.no_grad():
            Xn = (np_to_th(x) - self.x_mu) / self.x_sd
            y = self.forward(Xn) * self.y_sd + self.y_mu
        return y.numpy()


def rmse(a, b):
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)))


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    return float(1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))


# =============================================================================
# v2: extensões retrocompatíveis (não alteram a classe ANN acima)
# =============================================================================
class Gauss(nn.Module):
    """Ativação gaussiana exp(-x^2) (suave, localizada; útil para funções tipo 'peaks')."""
    def forward(self, x):
        return torch.exp(-x ** 2)


class Sin(nn.Module):
    """Ativação seno."""
    def forward(self, x):
        return torch.sin(x)


class ANNv2(ANN):
    """
    ANN com treino melhorado e viés indutivo opcional. Continua sendo um MLP feed-forward.

    Treino (genérico): Adam com agendamento de lr (cosseno) + refinamento opcional L-BFGS
    full-batch. Estrutura (usa conhecimento da função; opcional):
      feat   : callable torch (N,d)->(N,k) aplicado a x em unidades físicas (ex.: features de Fourier);
      base   : callable numpy-free torch (N,d)->(N,) somado à saída (modelo híbrido y = base(x)+rede);
      odd    : impõe simetria ímpar  y(x) = g(x) - g(-x)  (apenas entrada 1-D);
      envelope: callable torch (N,d)->(N,) que multiplica a saída da rede (ex.: gaussiana).
    A rede opera sobre x/x_sd (escala, sem deslocar a média, para preservar a simetria em x=0).
    """

    def __init__(self, input_dim, hidden_layers, output_dim=1, activation=nn.Tanh,
                 epochs=3000, lr=3e-3, weight_decay=0.0, sched="cos", lbfgs_iters=0,
                 feat=None, feat_dim=None, base=None, odd=False, envelope=None):
        in_net = feat_dim if feat is not None else input_dim
        super().__init__(in_net, hidden_layers, output_dim, activation, epochs, lr, weight_decay)
        self.d = input_dim
        self.sched, self.lbfgs_iters = sched, lbfgs_iters
        self.feat, self.base, self.odd, self.envelope = feat, base, odd, envelope
        self.x_sc = torch.ones(input_dim)
        self.y_mu0, self.y_sd0 = torch.zeros(1), torch.ones(1)

    def _g(self, xp):
        z = xp / self.x_sc
        if self.feat is not None:
            z = self.feat(xp)
        return self.model(z)

    def _forward_phys(self, xp):
        """xp físico (N,d) -> saída física (N,1)."""
        out = self._g(xp)
        if self.odd:
            out = out - self._g(-xp)
        if self.envelope is not None:
            out = out * self.envelope(xp).reshape(-1, 1)
        y = self.y_mu0 + self.y_sd0 * out
        if self.base is not None:
            y = y + self.base(xp).reshape(-1, 1)
        return y

    def fit(self, x_train, y_train, x_test=None, y_test=None, verbose=False):
        X, Y = np_to_th(x_train), np_to_th(y_train)
        self.x_sc = X.std(0) + 1e-12
        R = Y - (self.base(X).reshape(-1, 1) if self.base is not None else 0.0)
        self.y_mu0 = torch.zeros(1) if self.odd else R.mean(0)
        self.y_sd0 = R.std(0) + 1e-12
        Xt = np_to_th(x_test) if x_test is not None else None
        Yt = np_to_th(y_test) if x_test is not None else None
        sd = self.y_sd0

        def loss_of(Xa, Ya):
            return torch.mean(((self._forward_phys(Xa) - Ya) / sd) ** 2)

        opt = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sch = (optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs, eta_min=self.lr * 1e-3)
               if self.sched == "cos" else None)
        self.loss_history, self.test_loss_history = [], []
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_of(X, Y)
            loss.backward()
            opt.step()
            if sch is not None:
                sch.step()
            self.loss_history.append(loss.item())
            if Xt is not None:
                with torch.no_grad():
                    self.test_loss_history.append(loss_of(Xt, Yt).item())
        if self.lbfgs_iters > 0:
            lb = optim.LBFGS(self.parameters(), lr=1.0, max_iter=self.lbfgs_iters,
                             tolerance_grad=1e-12, tolerance_change=1e-14,
                             history_size=50, line_search_fn="strong_wolfe")

            def closure():
                lb.zero_grad()
                l = loss_of(X, Y)
                l.backward()
                return l
            lb.step(closure)
            with torch.no_grad():
                self.loss_history.append(loss_of(X, Y).item())
                if Xt is not None:
                    self.test_loss_history.append(loss_of(Xt, Yt).item())
        return self.loss_history[-1]

    def predict(self, x):
        self.eval()
        with torch.no_grad():
            return self._forward_phys(np_to_th(x)).numpy()


class Ensemble:
    """Média de modelos já treinados; predict_std devolve também o desvio entre membros."""

    def __init__(self, modelos):
        self.modelos = list(modelos)

    def predict(self, x):
        return np.mean([m.predict(x) for m in self.modelos], axis=0)

    def predict_std(self, x):
        P = np.stack([m.predict(x) for m in self.modelos])
        return P.mean(0), P.std(0)


def kfold_indices(n, k, seed=0):
    """Lista de (idx_treino, idx_val) para k-fold (k=n -> leave-one-out)."""
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]) for i in range(k)]


def avalia_estrategia(modelos, ensemble, avalia_fn, tam=5):
    """
    Agrega métricas de uma estratégia: se ensemble=False, avalia cada rede; se True,
    forma grupos consecutivos de `tam` redes (cada grupo = 1 ensemble). Devolve dict com
    n_rep e, para cada métrica m, m_media e m_desvio (desvio amostral, ddof=1).
    avalia_fn(modelo_ou_ensemble) -> dict de métricas.
    """
    if ensemble:
        unidades = [Ensemble(modelos[i:i + tam]) for i in range(0, len(modelos), tam)]
    else:
        unidades = modelos
    mets = [avalia_fn(u) for u in unidades]
    out = dict(n_rep=len(mets), unidade="ensemble" if ensemble else "rede")
    for k in mets[0]:
        v = np.array([m[k] for m in mets])
        out[k + "_media"], out[k + "_desvio"] = float(v.mean()), float(v.std(ddof=1))
    return out


def barras_melhorias(res, colunas, titulos, caminho, suptitle, dpi=200, log=True):
    """Barras horizontais (média ± desvio) por estratégia; res é um DataFrame com 'estrategia' e 'grupo'."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    cores = {"base": "gray", "generica": "tab:blue", "conhecimento": "tab:orange"}
    fig, ax = plt.subplots(1, len(colunas), figsize=(7 * len(colunas), 5.8), constrained_layout=True)
    ax = np.atleast_1d(ax)
    for a, c, tit in zip(ax, colunas, titulos):
        y = np.arange(len(res))[::-1]
        a.barh(y, res[c + "_media"], xerr=res[c + "_desvio"], capsize=3,
               color=[cores[g] for g in res.grupo])
        a.set_yticks(y)
        a.set_yticklabels(res.estrategia, fontsize=8)
        if log:
            a.set_xscale("log")
        a.set_title(tit)
        a.grid(alpha=0.3, axis="x", which="both")
        a.set_xlabel("RMSE (média ± desvio entre sementes/ensembles)")
    fig.legend(loc="outside lower center", ncol=3, fontsize=9, handles=[Patch(color=cores["base"], label="v1"),
                           Patch(color=cores["generica"], label="genérica (treino/ensemble/CV)"),
                           Patch(color=cores["conhecimento"], label="usa conhecimento da função")])
    fig.suptitle(suptitle)
    fig.savefig(caminho, dpi=dpi)
    plt.close(fig)


# =============================================================================
# v3: princípios de PINN (acréscimos retrocompatíveis; ANN e ANNv2 não mudam)
# =============================================================================
def dgrad(y, x):
    """dy/dx por autograd mantendo o grafo (permite derivadas de ordem superior).
    y: (N,1) ou (N,); x: (N,d) com requires_grad. Devolve (N,d)."""
    return torch.autograd.grad(y.sum(), x, create_graph=True)[0]


class ANNPinn(ANNv2):
    """
    ANNv2 + perdas do tipo PINN (como loss2/loss3/BC da aula de vigas): termos de resíduo
    avaliados por autograd em pontos de colocação SEM rótulo.

    fit(..., phys=[(res_fn, peso, x_colloc), ...])
      res_fn(f, xc) -> tensor de resíduo em unidades físicas de y (ou das derivadas);
        f = rede em unidades físicas (f(x): (N,d)->(N,1)); xc = pontos de colocação (requires_grad).
      A perda total é  MSE_dados(normalizado) + sum_k peso_k * mean((res_k / sd_y)^2).
      Exemplos: EDO  -> res = x*y' - 3*y ;  condição de contorno -> res = f(xc) - valor.
    symm : lista de transformações T (torch x->x); impõe invariância y(x) = média_T g(T x)
           (restrição DURA de simetria, embutida na arquitetura).
    """

    def __init__(self, *a, symm=None, **kw):
        super().__init__(*a, **kw)
        self.symm = symm

    def _g(self, xp):
        if self.symm is None:
            return super()._g(xp)
        return sum(super(ANNPinn, self)._g(T(xp)) for T in self.symm) / len(self.symm)

    def fit(self, x_train, y_train, x_test=None, y_test=None, verbose=False, phys=()):
        X, Y = np_to_th(x_train), np_to_th(y_train)
        self.x_sc = X.std(0) + 1e-12
        R = Y - (self.base(X).reshape(-1, 1) if self.base is not None else 0.0)
        self.y_mu0 = torch.zeros(1) if self.odd else R.mean(0)
        self.y_sd0 = R.std(0) + 1e-12
        sd = self.y_sd0
        termos = [(fn, float(w), np_to_th(xc)) for fn, w, xc in phys if w > 0]

        def loss_of():
            l = torch.mean(((self._forward_phys(X) - Y) / sd) ** 2)
            for fn, w, xc in termos:
                xr = xc.clone().requires_grad_(True)
                r = fn(self._forward_phys, xr)
                l = l + w * torch.mean((r / sd) ** 2)
            return l

        opt = optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sch = (optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs, eta_min=self.lr * 1e-3)
               if self.sched == "cos" else None)
        self.loss_history = []
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_of()
            loss.backward()
            opt.step()
            if sch is not None:
                sch.step()
            self.loss_history.append(loss.item())
        if self.lbfgs_iters > 0:
            lb = optim.LBFGS(self.parameters(), lr=1.0, max_iter=self.lbfgs_iters,
                             tolerance_grad=1e-12, tolerance_change=1e-14,
                             history_size=50, line_search_fn="strong_wolfe")

            def closure():
                lb.zero_grad()
                l = loss_of()
                l.backward()
                return l
            lb.step(closure)
            self.loss_history.append(loss_of().item())
        return self.loss_history[-1]


def barras_pinn(res, colunas, titulos, caminho, suptitle, dpi=200, log=True, refs=None):
    """Barras horizontais (média ± desvio) v2/referências vs. estratégias PINN.
    res: DataFrame com 'estrategia' e 'grupo' em {ref, forte, fraca, estrutural};
    refs: dict {coluna: [(valor, rótulo), ...]} de linhas verticais de referência."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    cores = {"ref": "#7f7f7f", "forte": "#D55E00", "fraca": "#0072B2", "estrutural": "#009E73"}
    nomes = {"ref": "referência (v1/v2, sem PINN)",
             "forte": "PINN forte: EDO/EDP da função (= conhecer a função)",
             "fraca": "PINN fraca: restrição genérica/qualitativa em colocação",
             "estrutural": "restrição dura na arquitetura (não é PINN)"}
    usados = [g for g in cores if g in set(res.grupo)]
    fig, ax = plt.subplots(1, len(colunas), figsize=(7.5 * len(colunas), 0.42 * len(res) + 2.6),
                           constrained_layout=True)
    ax = np.atleast_1d(ax)
    for a, c, tit in zip(ax, colunas, titulos):
        y = np.arange(len(res))[::-1]
        a.barh(y, res[c + "_media"], xerr=res[c + "_desvio"], capsize=3,
               color=[cores[g] for g in res.grupo])
        a.set_yticks(y)
        a.set_yticklabels(res.estrategia, fontsize=8)
        if log:
            a.set_xscale("log")
        for v, rot in (refs or {}).get(c, []):
            a.axvline(v, color="k", ls=":", lw=1)
            a.text(v, 1.0, rot, transform=a.get_xaxis_transform(), fontsize=7, ha="center", va="bottom")
        a.set_title(tit, pad=14 if refs else 6)
        a.grid(alpha=0.3, axis="x", which="both")
        a.set_xlabel("RMSE (média ± desvio entre sementes/ensembles)")
    fig.legend(loc="outside lower center", ncol=2, fontsize=9,
               handles=[Patch(color=cores[g], label=nomes[g]) for g in usados])
    fig.suptitle(suptitle)
    fig.savefig(caminho, dpi=dpi)
    plt.close(fig)
