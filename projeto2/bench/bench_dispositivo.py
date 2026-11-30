"""bench_dispositivo.py -- tempo de UM treino isolado (12000 épocas) em GPU e CPU.

Uso (um dispositivo por processo; o dispositivo é escolhido ao importar pinn):
    python bench/bench_dispositivo.py <rotulo>        # usa PINN_DEVICE / PINN_THREADS do ambiente
Acrescenta uma linha por configuração em resultados/p2_bench_dispositivo.csv.
"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experimentos as ex, buckley as bl, pinn

rot = sys.argv[1]
CONFIGS = [("4x32, 2000 col. (base)", dict()),
           ("6x64, 2000 col.", dict(camadas=(64,) * 6)),
           ("4x32, 8000 col.", dict(n_col=8000))]
x, t, S = ex.campo("numerica")
xd, td, sd = bl.dados_ruidosos(x, t, S, ex.ND_BASE, ex.SIGMA_BASE, seed=0)
arq = os.path.join(ex.RES, "p2_bench_dispositivo.csv")
novo = not os.path.exists(arq)
with open(arq, "a", newline="") as f:
    w = csv.writer(f)
    if novo:
        w.writerow(["dispositivo", "config", "epocas", "tempo_s", "M_est", "erro_rel_pct"])
    for nome, kw in CONFIGS:
        _, h = pinn.treinar(xd, td, sd, seed=0, epocas=12000, **kw)
        M = h["M"][-1]
        w.writerow([rot, nome, 12000, round(h["tempo"], 1), round(M, 4), round(200 * abs(M - 0.5), 2)])
        f.flush()
        print(rot, nome, f"{h['tempo']:.1f}s M={M:.4f}", flush=True)
