"""Counter-propagation network (CPN).

Three layers, two propagation directions:

    forward :  x  ->  hidden (generalized Hamming net)  ->  class code
    reverse :  class code -> hidden -> drawn picture

The *same* two weight matrices do both jobs:

  * ``U`` (m x d) — one prototype per hidden unit. Forward it answers
    "which picture is this?", reverse it *draws* the picture:
    x_hat = U^T @ h_rev.
  * ``V`` (k x m) — output weights. Forward they read the hidden activation
    out as a class code; reverse they correlate a desired class code with
    every hidden unit, telling which prototypes belong to that class.

That is what makes the network a *counter*-propagation network: information
travels in both directions through the same connections, so the net can draw
a picture from a class code instead of only recognising pictures.

Two hidden-layer rules
----------------------
``competition="wta"``    classic counter-propagation: the hidden layer is a
                         competitive layer, the winner's unit alone carries
                         the signal; only the winner's output weights are
                         updated by the delta rule.
``competition="graded"`` soft read-out: the hidden layer is still trained by
                         competitive assignment (so the prototypes do not
                         collapse onto the global mean), but the output layer
                         reads a temperature-softened mixture of all
                         prototypes, which smooths the decision boundary.

Learning rules
--------------
forward : output layer — delta rule, V += eta * e (x) h, applied online
          hidden layer — the winner's prototype is pulled towards the
          samples it wins (batch assignment)
reverse : hidden layer — prototypes are pulled so that the picture drawn
          from a class code matches the real pictures of that class
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CPConfig:
    n_hidden: int = 256          # hidden units = prototypes
    n_outputs: int = 26          # class codes
    epochs: int = 30
    lr_hidden: float = 0.05      # alpha: prototype pull (forward)
    lr_out: float = 0.5          # eta: delta rule on the output layer
    lr_reverse: float = 4.0      # gamma: prototype pull (reverse direction)
    competition: str = "graded"  # "graded" | "wta"
    temp_rel: float = 0.25       # softmax temperature, in units of the
                                 # median nearest-prototype squared distance
    reverse_training: bool = True
    seed: int = 0


class CounterPropagation:
    """Counter-propagation network: bidirectional, three layers."""

    def __init__(self, cfg: CPConfig):
        self.cfg = cfg
        self.U = None              # (m, d) hidden prototypes
        self.V = None              # (k, m) output weights
        self.temp2 = None          # softmax temperature, squared
        self.history = []

    # ------------------------------------------------------------------ init
    def _init_prototypes(self, X):
        """Farthest-point initialisation: spread the prototypes over the data."""
        rng = np.random.default_rng(self.cfg.seed)
        m = min(self.cfg.n_hidden, X.shape[0])
        first = int(rng.integers(len(X)))
        idx = [first]
        d = ((X - X[first]) ** 2).sum(1)
        for _ in range(m - 1):
            j = int(np.argmax(d))
            idx.append(j)
            d = np.minimum(d, ((X - X[j]) ** 2).sum(1))
        return X[idx].astype(np.float64).copy()

    # ------------------------------------------------------------- distances
    def _sq_dists(self, X):
        """(n, m) squared distances from every sample to every prototype."""
        X = np.asarray(X, dtype=np.float64)
        xn = (X ** 2).sum(1)
        un = (self.U ** 2).sum(1)
        return xn[:, None] - 2.0 * (X @ self.U.T) + un[None, :]

    # ----------------------------------------------------------- activations
    def _activations(self, d2):
        """Hidden activations for the forward direction (read-out)."""
        winners = d2.argmin(axis=1)
        if self.cfg.competition == "wta":
            H = np.zeros_like(d2)
            H[np.arange(len(d2)), winners] = 1.0
            return H, winners
        z = -d2 / (2.0 * self.temp2)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True), winners

    def _reverse_activations(self, T):
        """(n, m) reverse activations: correlation of a desired class code
        with the output weights of every hidden unit, clipped at zero and
        normalised, so the reconstruction is a convex combination."""
        corr = T @ self.V                      # (n, m)
        H = np.maximum(corr, 0.0)
        s = H.sum(axis=1, keepdims=True)
        s[s == 0.0] = 1.0
        return H / s

    # --------------------------------------------------------------- training
    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        rng = np.random.default_rng(self.cfg.seed)
        n = X.shape[0]
        k = self.cfg.n_outputs
        m = self.cfg.n_hidden

        self.U = self._init_prototypes(X)
        self.V = np.zeros((k, m), dtype=np.float64)
        T = np.eye(k)[y]

        nearest = self._sq_dists(X).min(axis=1)
        self.temp2 = max(float(np.median(nearest)) * self.cfg.temp_rel, 1e-9)

        self.history = []
        for _ in range(self.cfg.epochs):
            order = rng.permutation(n)
            d2 = self._sq_dists(X)
            H, winners = self._activations(d2)

            # --- output layer: delta rule, online (one sample at a time).
            #     With a one-hot h only the winner's output weights move,
            #     which is the classic counter-propagation rule.
            for i in order:
                h = H[i]
                e = T[i] - self.V @ h
                self.V += np.outer(e, h) * self.cfg.lr_out

            # --- hidden layer, forward: every prototype is pulled towards the
            #     centroid of the samples it wins.
            #     U_j <- (1 - alpha) * U_j + alpha * centroid_j
            #     The centroid has to be a *mean*: without the division by the
            #     number of assigned samples the factor (1 - alpha * count)
            #     goes negative and the prototypes blow up.
            A = np.zeros_like(d2)
            A[np.arange(n), winners] = 1.0
            counts = A.sum(0)[:, None]
            centroid = A.T @ X / np.maximum(counts, 1.0)
            self.U += self.cfg.lr_hidden * (centroid - self.U)

            # --- hidden layer, reverse: make the picture drawn from a class
            #     code match the real pictures of that class.
            if self.cfg.reverse_training:
                H_rev = self._reverse_activations(T)
                Xhat = H_rev @ self.U
                self.U += (self.cfg.lr_reverse / n) * (H_rev.T @ (X - Xhat))

            self.history.append(self._epoch_stats(X, y, H))
        return self

    def _epoch_stats(self, X, y, H):
        pred = (H @ self.V.T).argmax(axis=1)
        return {
            "epoch": len(self.history) + 1,
            "train_acc26": float((pred == y).mean()),
        }

    # ------------------------------------------------------------- inference
    def forward_scores(self, X):
        """Class scores for every sample (n, k)."""
        d2 = self._sq_dists(X)
        H, _ = self._activations(d2)
        return H @ self.V.T

    def predict(self, X):
        return self.forward_scores(X).argmax(axis=1)

    def predict_proba(self, X):
        Y = self.forward_scores(X)
        Y = Y - Y.max(axis=1, keepdims=True)
        e = np.exp(Y)
        return e / e.sum(axis=1, keepdims=True)

    def generate(self, class_idx):
        """Reverse pass: draw the picture the network associates with a class.

        The desired class code is correlated with the output weights, the
        hidden units that belong to that class light up, and their prototypes
        are blended into one image.
        """
        v = np.maximum(self.V[int(class_idx)], 0.0)
        if v.sum() <= 0:
            v = np.abs(self.V[int(class_idx)])
        h = v / v.sum()
        return h @ self.U

    # ---------------------------------------------------------------- report
    def describe(self):
        return {
            "n_hidden": int(self.U.shape[0]),
            "n_inputs": int(self.U.shape[1]),
            "n_outputs": int(self.V.shape[0]),
            "params_U": int(self.U.size),
            "params_V": int(self.V.size),
            "params_total": int(self.U.size + self.V.size),
        }
