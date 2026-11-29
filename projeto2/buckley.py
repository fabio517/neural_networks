"""
buckley.py -- Equação de Buckley-Leverett (deslocamento de óleo por água, 1D).

    dS/dt + d f(S)/dx = 0,   x in [0, 1],  t in [0, T]
    f(S) = S^2 / (S^2 + M (1-S)^2)        (Corey quadrático, M = mu_w / mu_o)
    S(x, 0) = 0  (reservatório só com óleo),   S(0, t) = 1  (injeção de água)

Fornece:
  * fluxo f(S; M) e derivada f'(S; M);
  * solução ANALÍTICA (características + construção de Welge);
  * solução NUMÉRICA (volumes finitos, Godunov/upwind, passo CFL).
"""
import numpy as np
from scipy.optimize import brentq


def fluxo(S, M):
    """Fluxo fracionário de água f(S; M)."""
    S = np.asarray(S, dtype=float)
    return S**2 / (S**2 + M * (1.0 - S)**2)


def dfluxo(S, M):
    """Velocidade característica f'(S; M) = 2 M S (1-S) / D^2."""
    S = np.asarray(S, dtype=float)
    D = S**2 + M * (1.0 - S)**2
    return 2.0 * M * S * (1.0 - S) / D**2


def saturacao_frente(M):
    """Saturação na frente de choque (tangente de Welge): f(S)/S = f'(S).
    Para o fluxo quadrático, a solução fechada é S* = sqrt(M / (1 + M))."""
    return np.sqrt(M / (1.0 + M))


def analitica(x, t, M):
    """S(x, t) analítica. Aceita arrays de mesma forma (ou broadcast)."""
    x, t = np.broadcast_arrays(np.asarray(x, float), np.asarray(t, float))
    S = np.zeros_like(x)
    Sf = saturacao_frente(M)
    vf = dfluxo(Sf, M)                       # velocidade do choque = f(S*)/S*
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = np.where(t > 0, x / t, np.inf)  # variável de similaridade x/t
    rare = xi < vf                           # atrás do choque: leque de rarefação
    for idx in np.flatnonzero(rare.ravel()):
        z = xi.flat[idx]
        if z <= 0:
            S.flat[idx] = 1.0
        else:                                # inverte f'(S) = x/t em [S*, 1]
            S.flat[idx] = brentq(lambda s: dfluxo(s, M) - z, Sf, 1.0)
    return S


def numerica(M, nx=400, T=0.6, nt_saida=101, cfl=0.9):
    """Volumes finitos de 1ª ordem (Godunov = upwind, pois f é crescente).
    Retorna x (centros), t (instantes de saída) e S[nt_saida, nx]."""
    dx = 1.0 / nx
    x = (np.arange(nx) + 0.5) * dx
    vmax = dfluxo(np.linspace(0, 1, 2001), M).max()
    dt = cfl * dx / vmax
    t_out = np.linspace(0, T, nt_saida)
    S = np.zeros(nx)
    out = np.zeros((nt_saida, nx))
    t, k = 0.0, 1
    while k < nt_saida:
        h = min(dt, t_out[k] - t)
        F = fluxo(np.concatenate([[1.0], S]), M)       # fluxo nas faces (upwind)
        S = S - h / dx * (F[1:] - F[:-1])
        t += h
        if t >= t_out[k] - 1e-12:
            out[k] = S
            k += 1
    return x, t_out, out


def dados_ruidosos(x, t, S, n, sigma, seed=0):
    """Amostra n pontos (x_i, t_i) da malha e soma ruído gaussiano N(0, sigma^2).
    O ruído é absoluto (S já está em [0, 1]); o resultado não é cortado."""
    rng = np.random.default_rng(seed)
    it = rng.integers(1, len(t), n)          # evita t = 0 (já é condição inicial)
    ix = rng.integers(0, len(x), n)
    s = S[it, ix] + sigma * rng.standard_normal(n)
    return x[ix], t[it], s


if __name__ == "__main__":
    M = 0.5
    print("S* =", saturacao_frente(M))
    x, t, Sn = numerica(M)
    Sa = analitica(x[None, :], t[:, None], M)
    print("RMSE numérica x analítica:", np.sqrt(np.mean((Sn - Sa)**2)))
