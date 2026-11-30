# Testes para contornar o ruído alto (sigma 0,05 e 0,10), dados numéricos, 5 sementes, 12000 épocas (máquina do lab).
import os, sys, json, time
from pathlib import Path
AQUI = Path(__file__).resolve().parent
CACHE = AQUI / "resultados"; CACHE.mkdir(exist_ok=True)

os.environ["PINN_THREADS"] = "1"
import numpy as np, torch
sys.path.insert(0, os.environ.get("PROJETO2_DIR", str(AQUI.parent)))
import buckley as bl, pinn
from pinn import PINN, residuo, _col, DEVICE
from multiprocessing import Pool

def treinar(xd, td, sd, w_d=100.0, perda="mse", seed=0, epocas=12000, n_aquec=1500, T=0.6):
    torch.set_num_threads(1)
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 1000)
    m = PINN((32,)*4, "tanh", 1.0, T).to(DEVICE)
    X, Tt, Y = _col(xd), _col(td), _col(sd)
    x_ic = _col(np.linspace(0, 1, 200)); t_ic = torch.zeros_like(x_ic)
    t_bc = _col(np.linspace(0, T, 200)); x_bc = torch.zeros_like(t_bc)
    nov = lambda: (_col(rng.uniform(0, 1, 2000)), _col(rng.uniform(0.05, T, 2000)))
    xc, tc = nov()
    pr = [p for n, p in m.named_parameters() if n != "logM"]
    opt = torch.optim.Adam([{"params": pr, "lr": 1e-3}, {"params": [m.logM], "lr": 3e-3}])
    sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1 / (epocas - n_aquec)))
    Ms = []
    for ep in range(epocas):
        if ep > 0 and ep % 200 == 0: xc, tc = nov()
        aq = ep < n_aquec; m.logM.requires_grad_(not aq)
        opt.zero_grad()
        e = m(X, Tt) - Y
        Ld = (e**2).mean() if perda == "mse" else e.abs().mean()
        Lr = (residuo(m, xc, tc, 0.0025, 10.0)**2).mean()
        L = w_d*Ld + (m(x_ic, t_ic)**2).mean() + ((m(x_bc, t_bc) - 1)**2).mean() + (0 if aq else 1.0)*Lr
        L.backward(); opt.step()
        if not aq: sch.step()
        if ep % 50 == 0: Ms.append(m.M.item())
    Ms.append(m.M.item())
    return Ms

x, t, S = bl.numerica(0.5, 400, nt_saida=101)
CFG = {"base (medidas ×100)": dict(w_d=100), "medidas ×10": dict(w_d=10), "medidas ×1": dict(w_d=1),
       "1000 medidas": dict(w_d=100, n=1000), "perda robusta (|erro|)": dict(w_d=10, perda="l1"),
       "perda robusta + 1000 medidas": dict(w_d=10, perda="l1", n=1000)}

def roda(arg):
    nome, sigma, seed = arg
    c = dict(CFG[nome]); n = c.pop("n", 200)
    xd, td, sd = bl.dados_ruidosos(x, t, S, n, sigma, seed=seed)
    t0 = time.time(); Ms = treinar(xd, td, sd, seed=seed, **c)
    r = dict(cfg=nome, sigma=sigma, seed=seed, M=Ms[-1], M_4000=Ms[4000//50], Ms=Ms, tempo=time.time()-t0)
    print(nome, sigma, seed, round(Ms[-1], 3), round(r["tempo"]), flush=True)
    return r

if __name__ == "__main__":
    tarefas = [(n, s, k) for s in (0.05, 0.10) for k in range(int(os.environ.get("N_SEMENTES", "5"))) for n in CFG]
    with Pool(int(os.environ.get("N_PROCS", "12"))) as p: res = p.map(roda, tarefas, chunksize=1)
    json.dump(res, open(CACHE / "ruido_testes_bruto_5sementes.json", "w", encoding="utf-8"))
    print("fim")
