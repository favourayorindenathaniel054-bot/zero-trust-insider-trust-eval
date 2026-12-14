"""Behavioural risk encoders.

Three unsupervised scorers are provided. Each is fitted on an unlabelled
training window and returns a per user-day anomaly score; larger means more
anomalous.

* IForest  : Isolation Forest on the daily feature vector (Liu et al., 2008).
* DenseAE  : feed-forward autoencoder on the daily vector.
* TemporalAE (proposed encoder): a GRU behaviour forecaster over a sliding
  window of the user's last L days. The score of day t is the error of day t
  predicted from the L-1 days that precede it, so a day is judged against the
  user's own rhythm.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from torch import nn


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class IForest:
    name = "IForest"

    def __init__(self, seed=0):
        self.m = IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=-1)

    def fit(self, X, **_):
        self.m.fit(X)
        return self

    def score(self, X, **_):
        return -self.m.score_samples(X)


class _MLP(nn.Module):
    def __init__(self, d, h=64, z=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, z), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(z, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        return self.dec(self.enc(x))


class DenseAE:
    name = "DenseAE"

    def __init__(self, seed=0, epochs=15, lr=1e-3, batch=1024):
        self.seed, self.epochs, self.lr, self.batch = seed, epochs, lr, batch

    def fit(self, X, **_):
        set_seed(self.seed)
        self.net = _MLP(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        T = torch.tensor(X, dtype=torch.float32)
        for _ in range(self.epochs):
            perm = torch.randperm(len(T))
            for i in range(0, len(T), self.batch):
                b = T[perm[i:i + self.batch]]
                loss = ((self.net(b) - b) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def feature_error(self, X):
        T = torch.tensor(X, dtype=torch.float32)
        out = [((self.net(T[i:i + 65536]) - T[i:i + 65536]) ** 2).numpy() for i in range(0, len(T), 65536)]
        return np.vstack(out)

    def score(self, X, **_):
        return self.feature_error(X).mean(1)


class _GRUForecaster(nn.Module):
    def __init__(self, d, h=64):
        super().__init__()
        self.enc = nn.GRU(d, h, batch_first=True)
        self.head = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        self.drop = nn.Dropout(0.1)

    def forward(self, w):
        # w: (B, L, d). The history w[:, :-1] is encoded; today w[:, -1] is predicted.
        _, hT = self.enc(self.drop(w[:, :-1]))
        return self.head(hT[-1])


def make_windows(X, users, L):
    """Index windows: for every row t, indices of the L rows ending at t for
    the same user (left-padded by repeating the user's first row)."""
    idx = np.arange(len(X))
    start = np.zeros(len(X), dtype=np.int64)
    change = np.r_[True, users[1:] != users[:-1]]
    first = np.maximum.accumulate(np.where(change, idx, 0))
    start[:] = first
    offs = np.arange(-L + 1, 1)
    W = idx[:, None] + offs[None, :]
    return np.maximum(W, start[:, None])


class TemporalAE:
    """History-conditioned predictor of today's behaviour. The anomaly score
    is the squared error of today's vector predicted from the preceding L-1
    days of the same user; this is what makes the score sensitive to a break
    in the user's own rhythm rather than to population rarity."""
    name = "TemporalAE"

    def __init__(self, seed=0, L=8, epochs=8, lr=1e-3, batch=512):
        self.seed, self.L, self.epochs, self.lr, self.batch = seed, L, epochs, lr, batch

    def fit(self, X, users=None, **_):
        set_seed(self.seed)
        W = make_windows(X, users, self.L)
        self.net = _GRUForecaster(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        T = torch.tensor(X, dtype=torch.float32)
        Wt = torch.tensor(W)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Wt))
            for i in range(0, len(Wt), self.batch):
                w = T[Wt[perm[i:i + self.batch]]]
                loss = ((self.net(w) - w[:, -1]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def feature_error(self, X, users=None):
        W = torch.tensor(make_windows(X, users, self.L))
        T = torch.tensor(X, dtype=torch.float32)
        out = []
        for i in range(0, len(W), 16384):
            w = T[W[i:i + 16384]]
            out.append(((self.net(w) - w[:, -1]) ** 2).numpy())
        return np.vstack(out)

    def score(self, X, users=None, **_):
        return self.feature_error(X, users).mean(1)


def ecdf_calibrate(train_scores, scores):
    """Map raw scores to [0,1] through the empirical CDF of training scores so
    that heterogeneous encoders share one evidence scale."""
    s = np.sort(train_scores)
    return np.searchsorted(s, scores, side="right") / len(s)
