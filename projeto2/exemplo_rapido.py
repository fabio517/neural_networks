"""exemplo_rapido.py -- um único treino curto da PINN (~1 min em CPU) para conferir a instalação.

Gera 200 medidas ruidosas (σ = 0,01) da solução numérica com M* = 0,5, treina a PINN
com 3000 épocas (em vez das 6000/12000 dos estudos) e imprime o M estimado.
Uso:  python exemplo_rapido.py
"""
import time
import buckley as bl
import pinn

x, t, S = bl.numerica(0.5, 400, nt_saida=101)              # "verdade" (Godunov)
xd, td, sd = bl.dados_ruidosos(x, t, S, 200, 0.01, seed=0)  # medidas ruidosas
print(f"dispositivo: {pinn.DEVICE}; treinando (3000 épocas, M0 = 1,0)...", flush=True)
t0 = time.time()
modelo, hist = pinn.treinar(xd, td, sd, epocas=3000, seed=0)
M = modelo.M.item()
print(f"M estimado = {M:.3f} (verdadeiro 0,5; erro {abs(M - 0.5) / 0.5:.1%}) em {time.time() - t0:.0f} s")
