"""Small torch MLP: joint 3-axis regression + per-axis classification head. Standardised inputs."""
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
NC = 11            # classes for offsets -5..5


class Net(nn.Module):
    def __init__(s, d, h=384, drop=0.15):
        super().__init__()
        s.b = nn.Sequential(nn.Linear(d, h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, h), nn.SiLU(), nn.Dropout(drop), nn.Linear(h, h), nn.SiLU())
        s.r = nn.Linear(h, 3); s.c = nn.Linear(h, 3 * NC)

    def forward(s, x):
        z = s.b(x)
        return s.r(z), s.c(z).view(-1, 3, NC)


class MLP:
    def __init__(s, epochs=40, h=384, drop=0.15, lr=2e-3, wd=1e-4, seed=0, noise=0.05, cw=0.5):
        s.kw = dict(epochs=epochs, h=h, drop=drop, lr=lr, wd=wd, seed=seed, noise=noise, cw=cw)

    def _std(s, X):
        return np.clip((np.nan_to_num(X) - s.mu) / s.sd, -6, 6).astype(np.float32)

    def fit(s, X, Y, w=None):
        k = s.kw; torch.manual_seed(k["seed"]); rng = np.random.default_rng(k["seed"])
        X = np.nan_to_num(X); s.mu = X.mean(0); s.sd = X.std(0) + 1e-6
        Xt = torch.from_numpy(s._std(X)); Yt = torch.from_numpy(Y.astype(np.float32))
        Ct = torch.from_numpy(np.clip(np.rint(Y), -5, 5).astype(np.int64) + 5)
        Wt = torch.ones(len(X)) if w is None else torch.from_numpy(w.astype(np.float32))
        s.net = Net(X.shape[1], k["h"], k["drop"])
        opt = torch.optim.AdamW(s.net.parameters(), lr=k["lr"], weight_decay=k["wd"])
        n, bs = len(X), 256
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=k["lr"], total_steps=k["epochs"] * ((n + bs - 1) // bs))
        for ep in range(k["epochs"]):
            s.net.train(); perm = torch.from_numpy(rng.permutation(n))
            for i in range(0, n, bs):
                b = perm[i:i + bs]
                xb = Xt[b] + k["noise"] * torch.randn(len(b), Xt.shape[1])
                r, c = s.net(xb)
                l = (nn.functional.smooth_l1_loss(r, Yt[b], reduction="none").mean(1)
                     + k["cw"] * nn.functional.cross_entropy(c.reshape(-1, NC), Ct[b].reshape(-1), reduction="none").view(-1, 3).mean(1))
                opt.zero_grad(); (l * Wt[b]).mean().backward(); opt.step(); sched.step()
        s.net.eval(); return s

    def predict(s, X):
        """-> (regression (n,3), class probabilities (n,3,NC))"""
        with torch.no_grad():
            r, c = s.net(torch.from_numpy(s._std(X)))
        return r.numpy(), torch.softmax(c, -1).numpy()


class Ens:
    def __init__(s, n=3, **kw): s.ms = [MLP(seed=i, **kw) for i in range(n)]
    def fit(s, X, Y, w=None):
        for m in s.ms: m.fit(X, Y, w)
        return s
    def predict(s, X):
        ps = [m.predict(X) for m in s.ms]
        return np.mean([p[0] for p in ps], 0), np.mean([p[1] for p in ps], 0)
