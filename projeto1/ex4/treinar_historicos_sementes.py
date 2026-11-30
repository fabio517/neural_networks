"""Repete treinar_historicos.py com 5 sementes (0..4) por teste do Ex. 4, para curvas de
convergência com média ± desvio. Mesmo protocolo (6000 épocas de Adam + L-BFGS onde houver).

A semente controla a inicialização da rede (e a amostragem dos pontos de colocação, 1000+s),
como em ex4_rede_R_theta.py. As hélices não têm parte aleatória: rodam uma vez e o
esqueleto H2i é o mesmo para todas as sementes dos híbridos (como no script principal).

Saídas (em ex4/apresentacao/):
  historicos_sementes.npz  chaves "<teste>__s<k>__treino|teste" (+ "__n_adam", "__termo_*")
  resumo_sementes.csv      RMSE final de treino/teste (kg/m³): média, desvio, mín., máx. por teste
Uso: python ex4/treinar_historicos_sementes.py   (N_PROCS=10, N_SEMENTES=5 por padrão)
"""
import os, sys, time
import numpy as np
import torch
import torch.nn as nn
from multiprocessing import Pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import ex4_rede_R_theta as m          # noqa: E402
import treinar_historicos as th       # noqa: E402

N_SEMENTES = int(os.environ.get("N_SEMENTES", "5"))
N_PROCS = int(os.environ.get("N_PROCS", "10"))
SAIDA = os.path.join(AQUI, "apresentacao"); os.makedirs(SAIDA, exist_ok=True)


def job_ann(args):
    ent_nome, s = args
    torch.set_num_threads(1)
    d = m.dados(); T, P, rho = d["T"], d["P"], d["rho"]
    itr, ite = th.split()
    m.set_seed(s)
    ent = m.ENTRADAS[ent_nome]
    Xa = ent(T, P)
    mdl = m.ANN(2, [64, 64, 64], 1, nn.Tanh, epochs=m.EPOCAS, lr=m.LR)
    mdl.fit(Xa[itr], rho[itr], Xa[ite], rho[ite], verbose=False)
    sd = float(mdl.y_sd[0])
    return (ent_nome, s), dict(htr=sd * np.sqrt(mdl.loss_history), hte=sd * np.sqrt(mdl.test_loss_history))


def job_hib(args):
    nome, extra, h2, s = args
    torch.set_num_threads(1)
    d = m.dados(); X, rho = d["X"], d["rho"]
    itr, ite = th.split()
    _, htr, hte = m.treinar_hibrido(m.cfg_de(extra), s, h2, X[itr].numpy(), rho[itr], X[ite].numpy(), rho[ite])
    return (nome, s), dict(htr=np.array(htr), hte=np.array(hte), n_adam=m.EPOCAS)


def job_v3(args):
    """Igual a treinar_historicos.job_v3, com a semente s no lugar de 0 (e 1000+s na colocação)."""
    nome, var, h2, s = args
    torch.set_num_threads(1)
    d = m.dados(); X, rho = d["X"], d["rho"]
    itr, ite = th.split()
    torch.manual_seed(s); np.random.seed(s)
    Xtr, ytr = X[itr], torch.as_tensor(rho[itr], dtype=torch.float32)
    Xte, yte = X[ite], torch.as_tensor(rho[ite], dtype=torch.float32)
    M = m.montar_hibrido(m.cfg_de(dict(feat="cs")), h2, Xtr.numpy())

    def rmse_te():
        with torch.no_grad():
            return 100 * (((M(Xte) - yte) / 100) ** 2).mean().item() ** 0.5

    E, lr = m.EPOCAS, 2e-3
    opt = torch.optim.Adam(M.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E, eta_min=lr / 50)
    htr, hte = [], []
    for _ in range(E):
        opt.zero_grad()
        loss = (((M(Xtr) - ytr) / 100) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        htr.append(100 * loss.item() ** 0.5); hte.append(rmse_te())
    gen = torch.Generator().manual_seed(1000 + s)
    tp = m.pontos_colocacao(4000, gen)
    lam = float(var.get("lam", 0.0))
    blocos = [250, 250] if var.get("rar") else [500]
    params = [q for q in M.parameters() if q.requires_grad]
    termos = dict(dados=[], monotonia=[], diametro=[], bc=[])
    for b, nit in enumerate(blocos):
        if b > 0 and var.get("rar"):
            cand = m.pontos_colocacao(20000, gen)
            v = m.violacao_local(M, cand)
            tp = torch.cat([tp, cand[torch.argsort(v, descending=True)[:1000]]])
        opt = torch.optim.LBFGS(params, lr=1, max_iter=nit, history_size=50, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt.zero_grad()
            ld = (((M(Xtr) - ytr) / 100) ** 2).mean()
            lm = m.penalidade_monotonia(M, tp)
            ldi = m.perda_diametro(M)
            lbc = m.perda_bc(M)
            loss = ld + lam * lm
            if var.get("lam_d"):
                loss = loss + var["lam_d"] * ldi
            if var.get("lam_bc"):
                loss = loss + var["lam_bc"] * lbc
            loss.backward()
            htr.append(100 * ld.item() ** 0.5); hte.append(rmse_te())
            for k, v_ in zip(termos, (ld, lm, ldi, lbc)):
                termos[k].append(v_.item())
            return loss
        opt.step(closure)
    return (nome, s), dict(htr=np.array(htr), hte=np.array(hte), n_adam=E,
                           termos={k: np.array(v) for k, v in termos.items()})


def _roda(job):
    tipo, arg = job
    t0 = time.time()
    chave, r = dict(ann=job_ann, hib=job_hib, v3=job_v3)[tipo](arg)
    r["tempo"] = time.time() - t0
    print(f"{chave[0]:8s} s={chave[1]}  teste final {r['hte'][-1]:7.3f}  {r['tempo']:.0f}s", flush=True)
    return chave, r


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    with Pool(3) as pool:
        hel = dict(pool.map(th.job_helice, [("H1", "rampa", None), ("H2", "sigmoide", None),
                                            ("H2i", "sigmoide", m.BETA_ISING)]))
    h2 = hel["H2i"]["estado"]
    for k, r in hel.items():
        r.pop("estado", None); r["tempo"] = np.nan
        res[(k, 0)] = r
    print(f"hélices ok {time.time()-t0:.0f}s", flush=True)
    V2 = dict(lam=1.0)
    jobs = []
    for s in range(N_SEMENTES):
        jobs += [("v3", ("v3_v2", V2, h2, s)), ("v3", ("v3_diam", dict(V2, lam_d=0.1), h2, s)),
                 ("v3", ("v3_bc", dict(V2, lam_bc=0.1), h2, s)), ("v3", ("v3_rar", dict(V2, rar=True), h2, s)),
                 ("hib", ("v1", {}, h2, s)), ("hib", ("lbfgs", dict(lbfgs=500), h2, s)),
                 ("hib", ("cs", dict(lbfgs=500, feat="cs"), h2, s)),
                 ("ann", ("(T,P)", s)), ("ann", ("(R,Θ')", s))]
    with Pool(N_PROCS) as pool:
        res.update(dict(pool.map(_roda, jobs, chunksize=1)))
    flat, linhas = {}, []
    for (k, s), r in sorted(res.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        flat[f"{k}__s{s}__treino"] = r["htr"]; flat[f"{k}__s{s}__teste"] = r["hte"]
        if "n_adam" in r:
            flat[f"{k}__s{s}__n_adam"] = np.array(r["n_adam"])
        for t, v in r.get("termos", {}).items():
            flat[f"{k}__s{s}__termo_{t}"] = v
        linhas.append((k, s, r["htr"][-1], r["hte"][-1], r["tempo"]))
    np.savez(os.path.join(SAIDA, "historicos_sementes.npz"), **flat)
    import pandas as pd
    df = pd.DataFrame(linhas, columns=["teste", "semente", "rmse_treino", "rmse_teste", "tempo_s"])
    df.to_csv(os.path.join(SAIDA, "historicos_sementes_finais.csv"), index=False, float_format="%.4g")
    g = df.groupby("teste").agg(n=("semente", "size"), treino_media=("rmse_treino", "mean"),
                                treino_desvio=("rmse_treino", "std"), teste_media=("rmse_teste", "mean"),
                                teste_desvio=("rmse_teste", "std"), teste_min=("rmse_teste", "min"),
                                teste_max=("rmse_teste", "max"), tempo_medio_s=("tempo_s", "mean"))
    g.to_csv(os.path.join(SAIDA, "resumo_sementes.csv"), float_format="%.4g")
    print(g.round(3).to_string())
    print(f"total {time.time()-t0:.0f}s")
