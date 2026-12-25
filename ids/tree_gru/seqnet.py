##### 공동 연구자 작성 코드 #####
##### 연구 단계: IDS GRU 신경망 #####

# Neural part of the IDS: a GRU over feature vectors sampled on a fixed time grid, one output per attack kind.
#
# A "run" here is a dict  X (n, F) float, y (n,) or (n, K) bool, reset (n,) bool, optionally w (n, K) bool  — one row
# per tick in time order; reset marks the first tick of the run and every tick right after a scene cut (the memory
# starts empty there); w = False where an output is not scored (a tick attacked by another kind).
# Needs torch. Trains on the GPU when there is one; frame-by-frame scoring always runs on the CPU.

##### 기본 라이브러리 #####
import copy
import os
import pickle
import subprocess
import sys
import tempfile
import warnings

##### 외부 라이브러리 #####
import numpy as np
import torch
from torch import nn

##########

##### 신경망 학습과 추론 #####

def average_precision(y, p):
    y = np.asarray(y, bool)
    ys = y[np.argsort(-np.asarray(p, float), kind="stable")]
    if not ys.any():
        return 0.0
    return float((np.cumsum(ys) / np.arange(1, len(ys) + 1) * ys).sum() / ys.sum())


class Net(nn.Module):
    def __init__(self, n_in, hidden, layers, dropout, n_out=1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.out = nn.Linear(hidden, n_out)

    def forward(self, x, h=None):
        y, h = self.gru(self.inp(x), h)
        return self.out(y), h


class SeqModel:
    def __init__(self, hidden=128, layers=2, dropout=0.1, lr=1e-3, epochs=40, window=300, batch=64, seed=0, device=None):
        self.hidden, self.layers, self.dropout, self.lr = hidden, layers, dropout, lr
        self.epochs, self.window, self.batch, self.seed = epochs, window, batch, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = None
        self.h = None

    # ---- inputs: standardised, missing values as 0 plus a "missing" flag
    def _fit_scaler(self, runs):
        X = np.concatenate([r["X"] for r in runs]).astype(np.float64)
        self.nan_cols = np.where(np.isnan(X).any(axis=0))[0]
        with warnings.catch_warnings():  # a column that is always missing gives mean 0, std 1
            warnings.simplefilter("ignore", RuntimeWarning)
            self.mean = np.nan_to_num(np.nanmean(X, axis=0))
            sd = np.nan_to_num(np.nanstd(X, axis=0))
        self.std = np.where(sd > 1e-6, sd, 1.0)

    def _prep(self, X):
        X = np.asarray(X, np.float64)
        Z = np.clip((X - self.mean) / self.std, -6.0, 6.0)
        miss = np.isnan(X[:, self.nan_cols])
        return np.concatenate([np.nan_to_num(Z), miss], axis=1).astype(np.float32)

    @staticmethod
    def _cuts(reset):
        # Start index of every segment (run start and each reset).
        c = np.flatnonzero(reset).tolist()
        return c if c and c[0] == 0 else [0] + c

    def _segments(self, runs):
        out = []
        for r in runs:
            y = np.asarray(r["y"], np.float32)
            y = y[:, None] if y.ndim == 1 else y
            w = np.asarray(r["w"], np.float32) if "w" in r else np.ones_like(y)
            Z = self._prep(r["X"])
            c = self._cuts(np.asarray(r["reset"], bool)) + [len(y)]
            out += [(Z[a:b], y[a:b], w[a:b]) for a, b in zip(c[:-1], c[1:]) if b > a]
        return out

    # ---- training
    def _train(self, runs, epochs, eval_runs=()):
        # Train from scratch for `epochs`; returns, per epoch, the probabilities of every tick of eval_runs.
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.flat = np.asarray(runs[0]["y"]).ndim == 1  # one output given as a plain vector
        self._fit_scaler(runs)
        segs = self._segments(runs)
        K = segs[0][1].shape[1]
        net = Net(segs[0][0].shape[1], self.hidden, self.layers, self.dropout, K).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        per_epoch = []
        for _ in range(epochs):
            net.train()
            pieces = []
            for Z, y, w in segs:  # windows start at a new random offset every epoch
                cuts = list(range(int(rng.integers(0, self.window)) if len(y) > self.window else 0, len(y), self.window))
                cuts = sorted(set([0] + cuts + [len(y)]))
                pieces += [(Z[a:b], y[a:b], w[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
            order = rng.permutation(len(pieces))
            for i in range(0, len(order), self.batch):
                part = [pieces[j] for j in order[i:i + self.batch]]
                L = max(len(y) for _, y, _ in part)
                xb = torch.zeros(len(part), L, part[0][0].shape[1])
                yb = torch.zeros(len(part), L, K)
                mb = torch.zeros(len(part), L, K)
                for k, (Z, y, w) in enumerate(part):
                    xb[k, :len(y)] = torch.from_numpy(Z)
                    yb[k, :len(y)] = torch.from_numpy(y)
                    mb[k, :len(y)] = torch.from_numpy(w)
                xb, yb, mb = xb.to(self.device), yb.to(self.device), mb.to(self.device)
                logit, _ = net(xb)
                loss = (lossf(logit, yb) * mb).sum() / mb.sum().clamp(min=1.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if eval_runs:
                per_epoch.append([self._predict_with(net, self.device, r["X"], r["reset"]) for r in eval_runs])
        self.net = copy.deepcopy(net).to("cpu").eval()
        return per_epoch

    def _params(self):
        return dict(hidden=self.hidden, layers=self.layers, dropout=self.dropout, lr=self.lr, epochs=self.epochs,
                    window=self.window, batch=self.batch, seed=self.seed)

    def _train_folds(self, jobs_, jobs):
        # _train of several folds in separate processes (same result as one after the other; the CPU has few
        # cores per GRU to offer anyway). jobs_: list of (training runs, held-out runs).
        threads = max(1, (os.cpu_count() or 1) // max(1, min(jobs, len(jobs_))))
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        out = [None] * len(jobs_)
        with tempfile.TemporaryDirectory() as tmp:
            waiting = list(range(len(jobs_)))
            running = {}
            while waiting or running:
                while waiting and len(running) < jobs:
                    k = waiting.pop(0)
                    with open(os.path.join(tmp, f"job{k}.pkl"), "wb") as f:
                        pickle.dump({"params": self._params(), "train": jobs_[k][0], "eval": jobs_[k][1], "threads": threads}, f, protocol=4)
                    running[k] = subprocess.Popen([sys.executable, os.path.abspath(__file__), os.path.join(tmp, f"job{k}.pkl"),
                                                   os.path.join(tmp, f"out{k}.pkl")], env=env)
                done = [k for k, p in running.items() if p.poll() is not None]
                for k in done:
                    if running.pop(k).returncode != 0:
                        for p in running.values():
                            p.kill()
                        raise RuntimeError("GRU training in a separate process failed")
                    with open(os.path.join(tmp, f"out{k}.pkl"), "rb") as f:
                        out[k] = pickle.load(f)
                if not done:
                    import time
                    time.sleep(0.5)
        return out

    def fit_cv(self, runs, folds, say=None, eval_runs=None, eval_folds=None, jobs=1):
        # Scores of every tick of eval_runs from a model that did not train on its fold, and the number of epochs
        # that gave the best average precision on those scores (mean over the outputs, scored ticks only).
        # eval_runs default to the training runs; they differ when the model learns from changed copies of the runs
        # (fake scene cuts) but is judged on the runs as logged.
        folds = [str(f) for f in folds]
        eval_runs = runs if eval_runs is None else eval_runs
        eval_folds = folds if eval_folds is None else [str(f) for f in eval_folds]
        per_epoch = [[None] * len(eval_runs) for _ in range(self.epochs)]
        names = sorted(set(eval_folds))
        parts = [([r for r, g in zip(runs, folds) if g != f], [i for i, g in enumerate(eval_folds) if g == f]) for f in names]
        if jobs > 1 and len(names) > 1:
            results = self._train_folds([(tr, [eval_runs[i] for i in te]) for tr, te in parts], jobs)
        else:
            results = []
            for f, (tr, te) in zip(names, parts):
                results.append(self._train(tr, self.epochs, [eval_runs[i] for i in te]))
                if say:
                    say(f"GRU without fold {f} done")
        for (tr, te), res in zip(parts, results):
            for e, probs in enumerate(res):
                for i, p in zip(te, probs):
                    per_epoch[e][i] = p
        y = np.concatenate([np.asarray(r["y"], bool).reshape(len(r["y"]), -1) for r in eval_runs])
        w = np.concatenate([np.asarray(r["w"], bool) if "w" in r else np.ones((len(r["y"]), y.shape[1]), bool) for r in eval_runs])
        ap = []
        for pe in per_epoch:
            p = np.concatenate([q.reshape(len(q), -1) for q in pe])
            ap.append(float(np.mean([average_precision(y[w[:, k], k], p[w[:, k], k]) for k in range(y.shape[1])])))
        best = int(np.argmax(ap)) + 1
        self.cv_ap = ap
        return per_epoch[best - 1], best

    def fit(self, runs, epochs):
        self._train(runs, epochs)
        return self

    # ---- scoring
    def _predict_with(self, net, device, X, reset):
        net.eval()
        Z = self._prep(X)
        c = self._cuts(np.asarray(reset, bool)) + [len(Z)]
        out = np.zeros((len(Z), net.out.out_features), np.float32)
        with torch.no_grad():
            for a, b in zip(c[:-1], c[1:]):
                if b > a:
                    logit, _ = net(torch.from_numpy(Z[a:b]).unsqueeze(0).to(device))
                    out[a:b] = torch.sigmoid(logit[0]).cpu().numpy()
        return out[:, 0] if self.flat else out

    def predict(self, X, reset):
        # Probabilities of the ticks of one whole run: (n,) for one plain output, else (n, K).
        return self._predict_with(self.net, "cpu", X, reset)

    def start(self):
        self.h = None

    def step(self, vec, reset):
        # One tick, keeping the memory of the ticks before it (cleared when reset).
        if reset:
            self.h = None
        with torch.no_grad():
            logit, self.h = self.net(torch.from_numpy(self._prep(np.asarray([vec]))).unsqueeze(0), self.h)
        p = torch.sigmoid(logit[0, 0])
        return float(p[0]) if self.flat else p.numpy()


if __name__ == "__main__":  # one fold of fit_cv in its own process: seqnet.py job.pkl out.pkl
    with open(sys.argv[1], "rb") as f_:
        job = pickle.load(f_)
    torch.set_num_threads(int(job["threads"]))
    model = SeqModel(**job["params"])
    res = model._train(job["train"], model.epochs, job["eval"])
    with open(sys.argv[2], "wb") as f_:
        pickle.dump(res, f_, protocol=4)
