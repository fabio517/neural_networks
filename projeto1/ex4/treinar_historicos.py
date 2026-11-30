"""Retreina (semente 0) os testes do Ex.4 guardando históricos de erro e instantâneos para GIFs.
Reaproveita as funções de ex4_rede_R_theta.py (importado como módulo)."""
import os, sys, copy, time, pickle
import numpy as np
import torch
import torch.nn as nn
from multiprocessing import Pool

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
AQUI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, AQUI)
sys.path.insert(0, os.path.join(AQUI, ".."))
import ex4_rede_R_theta as m  # noqa: E402

P0 = 7.2105e6                                    # isóbara dos dados mais próxima de 7,2 MPa
TG = np.linspace(288.15, 318.15, 601)
SNAP_ADAM = sorted(set(np.unique(np.round(np.logspace(0, np.log10(6000), 40)).astype(int)).tolist() + [0]))
SNAP_LB = [1, 2, 4, 7, 12, 20, 35, 60, 100, 160, 250, 350, 450, 10**9]   # 10**9 -> última chamada


def split():
    T, P, rho = m.carregar_dados()
    itr, ite = m.separar_treino_teste(len(T))
    return itr, ite


class ANNsnap(m.ANN):
    """ANN do comum.py com instantâneos ρ(T, 7,2 MPa) no início de algumas épocas (via train())."""
    def __init__(self, *a, ent=None, **k):
        super().__init__(*a, **k)
        self._ep, self._ent, self.snaps = 0, ent, {}

    def train(self, mode=True):
        if mode and self._ent is not None and self._ep in SNAP_ADAM:
            with torch.no_grad():
                x = (torch.tensor(self._ent(TG, np.full_like(TG, P0)), dtype=torch.float32) - self.x_mu) / self.x_sd
                self.snaps[self._ep] = (self.model(x)[:, 0] * self.y_sd[0] + self.y_mu[0]).numpy().copy()
        if mode:
            self._ep += 1
        return super().train(mode)


def job_ann(ent_nome):
    torch.set_num_threads(1)
    d = m.dados(); T, P, rho = d["T"], d["P"], d["rho"]
    itr, ite = split()
    m.set_seed(m.SEMENTE)
    ent = m.ENTRADAS[ent_nome]
    Xa = ent(T, P)
    mdl = ANNsnap(2, [64, 64, 64], 1, nn.Tanh, epochs=m.EPOCAS, lr=m.LR, ent=ent)
    mdl.fit(Xa[itr], rho[itr], Xa[ite], rho[ite], verbose=False)
    sd = float(mdl.y_sd[0])
    yp = mdl.predict(ent(TG, np.full_like(TG, P0))).ravel()
    snaps = dict(mdl.snaps); snaps[m.EPOCAS] = yp
    return ent_nome, dict(htr=sd * np.sqrt(mdl.loss_history), hte=sd * np.sqrt(mdl.test_loss_history), snaps=snaps)


def job_helice(args):
    nome, forma, bf = args
    itr, ite = split()
    r = m.executar(dict(tipo="helice", id=nome, forma=forma, beta_fixo=bf, itr=itr, ite=ite))
    return nome, dict(htr=np.array(r["htr"]), hte=np.array(r["hte"]), estado=r["estado"])


def job_hib(args):
    nome, extra, h2 = args
    torch.set_num_threads(1)
    d = m.dados(); X, rho = d["X"], d["rho"]
    itr, ite = split()
    M, htr, hte = m.treinar_hibrido(m.cfg_de(extra), 0, h2, X[itr].numpy(), rho[itr], X[ite].numpy(), rho[ite])
    return nome, dict(htr=np.array(htr), hte=np.array(hte), n_adam=m.EPOCAS)


def job_v3(args):
    """Espelha adam_v3 + lbfgs_v3 (grupo 'hib', semente 0) com registro por chamada do L-BFGS."""
    nome, var, h2, snap = args
    torch.set_num_threads(1)
    d = m.dados(); X, rho = d["X"], d["rho"]
    itr, ite = split()
    torch.manual_seed(0); np.random.seed(0)
    Xtr, ytr = X[itr], torch.as_tensor(rho[itr], dtype=torch.float32)
    Xte, yte = X[ite], torch.as_tensor(rho[ite], dtype=torch.float32)
    M = m.montar_hibrido(m.cfg_de(dict(feat="cs")), h2, Xtr.numpy())
    Fg = m.feats_polar(TG, np.full_like(TG, P0))
    snaps = {}

    def foto(k):
        if snap:
            with torch.no_grad():
                snaps[k] = M(Fg).numpy().copy()

    def rmse_te():
        with torch.no_grad():
            return 100 * (((M(Xte) - yte) / 100) ** 2).mean().item() ** 0.5

    E, lr = m.EPOCAS, 2e-3
    opt = torch.optim.Adam(M.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, E, eta_min=lr / 50)
    htr, hte = [], []
    for ep in range(E):
        if ep in SNAP_ADAM:
            foto(ep)
        opt.zero_grad()
        loss = (((M(Xtr) - ytr) / 100) ** 2).mean()
        loss.backward(); opt.step(); sched.step()
        htr.append(100 * loss.item() ** 0.5); hte.append(rmse_te())
    foto(E)
    # ---- L-BFGS (como lbfgs_v3, pesos fixos)
    gen = torch.Generator().manual_seed(1000)
    tp = m.pontos_colocacao(4000, gen)
    lam = float(var.get("lam", 0.0))
    blocos = [250, 250] if var.get("rar") else [500]
    params = [q for q in M.parameters() if q.requires_grad]
    termos = dict(dados=[], monotonia=[], diametro=[], bc=[])
    cont = [0]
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
            lm = m.penalidade_monotonia(M, tp)            # sempre calculada (para registro)
            ldi = m.perda_diametro(M)
            lbc = m.perda_bc(M)
            loss = ld + lam * lm
            if var.get("lam_d"):
                loss = loss + var["lam_d"] * ldi
            if var.get("lam_bc"):
                loss = loss + var["lam_bc"] * lbc
            loss.backward()
            cont[0] += 1
            htr.append(100 * ld.item() ** 0.5); hte.append(rmse_te())
            for k, v_ in zip(termos, (ld, lm, ldi, lbc)):
                termos[k].append(v_.item())
            if cont[0] in SNAP_LB:
                foto(E + cont[0])
            return loss
        opt.step(closure)
    foto(E + cont[0])
    return nome, dict(htr=np.array(htr), hte=np.array(hte), n_adam=E, termos={k: np.array(v) for k, v in termos.items()},
                      snaps=snaps, var=var)


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    with Pool(4) as pool:
        a = pool.map_async(job_ann, ["(T,P)", "(R,Θ')"])
        h = pool.map_async(job_helice, [("H1", "rampa", None), ("H2", "sigmoide", None),
                                        ("H2i", "sigmoide", m.BETA_ISING)])
        res.update(dict(h.get()))
        h2 = res["H2i"]["estado"]
        print(f"hélices ok {time.time()-t0:.0f}s", flush=True)
        V2 = dict(lam=1.0)
        jv3 = [("v3_v2", V2, h2, False), ("v3_diam", dict(V2, lam_d=0.1), h2, False),
               ("v3_bc", dict(V2, lam_bc=0.1), h2, True), ("v3_rar", dict(V2, rar=True), h2, False)]
        b = pool.map_async(job_v3, jv3, chunksize=1)
        c = pool.map_async(job_hib, [("v1", {}, h2), ("lbfgs", dict(lbfgs=500), h2),
                                     ("cs", dict(lbfgs=500, feat="cs"), h2)], chunksize=1)
        res.update(dict(a.get())); print(f"MLPs ok {time.time()-t0:.0f}s", flush=True)
        res.update(dict(c.get())); print(f"híbridos ok {time.time()-t0:.0f}s", flush=True)
        res.update(dict(b.get())); print(f"v3 ok {time.time()-t0:.0f}s", flush=True)
    for k, r in res.items():
        r.pop("estado", None)
        print(f"{k:10s} treino {r['htr'][-1]:7.3f}  teste {r['hte'][-1]:7.3f}  (n={len(r['hte'])})")
    with open(os.path.join(AQUI, "res.pkl"), "wb") as f:
        pickle.dump(dict(res=res, TG=TG, P0=P0), f)
    flat = {}
    for k, r in res.items():
        flat[f"{k}__treino"] = r["htr"]; flat[f"{k}__teste"] = r["hte"]
        if "n_adam" in r:
            flat[f"{k}__n_adam"] = np.array(r["n_adam"])
        for t, v in r.get("termos", {}).items():
            flat[f"{k}__termo_{t}"] = v
    np.savez(os.path.join(AQUI, "historicos.npz"), **flat)
    print(f"total {time.time()-t0:.0f}s")
