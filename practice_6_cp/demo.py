"""Demo for practice 6: counter-propagation network on the letters dataset.

A counter-propagation network is *bidirectional*: the same weights carry
information both ways.

  forward  x -> hidden (generalised Hamming net) -> class code
  reverse  class code -> hidden -> drawn picture

Shows:
  1. Forward pass — class accuracy and the "find X" quality.
  2. Reverse pass — the network draws every letter from its class code.
  3. Round trip — picture -> class -> picture again (how much survives).
  4. Sweep over the number of hidden units and the competition rule.
  5. Effect of the reverse-direction learning on the drawn pictures.
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless: no DISPLAY on this box
import matplotlib.pyplot as plt
import numpy as np

from common.letters import build_letters
from common.metrics import binary_scores
from practice_6_cp.cp import CPConfig, CounterPropagation

OUT = Path(__file__).resolve().parents[1] / "outputs"
OUT.mkdir(exist_ok=True)


def draw_quality(net, X, y, n_classes):
    """How close is the drawn picture to the real class?

    Returns the mean Pearson correlation between the picture the network
    draws for a class and the mean picture of that class, plus the mean
    relative L2 error.
    """
    cors, l2 = [], []
    for c in range(n_classes):
        drawn = net.generate(c)
        mean = X[y == c].mean(axis=0)
        a, b = drawn - drawn.mean(), mean - mean.mean()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        cors.append(float(a @ b / denom) if denom > 0 else 0.0)
        l2.append(float(np.linalg.norm(drawn - mean) / np.linalg.norm(mean)))
    return float(np.mean(cors)), float(np.mean(l2))


def train_and_evaluate(cfg, X, y, Xte, yte, split):
    t0 = time.perf_counter()
    net = CounterPropagation(cfg).fit(X, y)
    t = time.perf_counter() - t0
    pred = net.predict(Xte)
    acc = float((pred == yte).mean())
    proba = net.predict_proba(Xte)
    p_x = proba[:, split.target_index]
    dec = (pred == split.target_index).astype(float)
    m = binary_scores(split.binary_targets("test"), p_x, decision=dec)
    return net, t, acc, m


def main():
    print("rendering letters dataset…")
    split = build_letters(seed=0)
    X, y = split.X_train, split.y_train
    Xte, yte = split.X_test, split.y_test
    print(f"letters: {X.shape[0]} samples x {X.shape[1]} features")

    # ---------------------------------------------------------- main model
    cfg = CPConfig(n_hidden=256, epochs=30, competition="graded")
    net, t, acc, m = train_and_evaluate(cfg, X, y, Xte, yte, split)
    corr, rel_l2 = draw_quality(net, X, y, split.n_classes)
    print(f"CP | hidden={net.U.shape[0]} | params={net.describe()['params_total']} "
          f"| t={t:.2f}s | 26-class acc={acc:.3f} | "
          f"bal_acc(X)={m['balanced_accuracy']:.3f} | AUC={m['auc']:.3f} | "
          f"draw_corr={corr:+.3f}")

    # ------------------------------------------------------- reverse pass
    # the network draws every letter from its class code
    letters = split.letters
    n_show = 13
    fig, axes = plt.subplots(3, n_show, figsize=(1.15 * n_show, 4.4))
    for j in range(n_show):
        img = net.generate(j).reshape(28, 28)
        axes[0, j].imshow(img, cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(letters[j], fontsize=9)
        axes[0, j].axis("off")
        # what the network learned to associate with that class
        axes[1, j].imshow(net.U[j].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[1, j].axis("off")
        # mean of the real training pictures of that class
        mean_img = X[y == j].mean(axis=0).reshape(28, 28)
        axes[2, j].imshow(mean_img, cmap="gray", vmin=0, vmax=1)
        axes[2, j].axis("off")
    axes[0, 0].set_ylabel("drawn", fontsize=8)
    axes[1, 0].set_ylabel("prototypes", fontsize=8)
    axes[2, 0].set_ylabel("real mean", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Reverse pass: class code -> drawn picture (top), "
                 "hidden prototypes (middle), real class mean (bottom)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "p6_cp_reverse.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------- round trip
    # picture -> class code -> picture
    idx = [i for i in range(len(yte)) if yte[i] == split.target_index][:6]
    fig, axes = plt.subplots(3, len(idx), figsize=(1.6 * len(idx), 5.2))
    for col, i in enumerate(idx):
        x = Xte[i]
        cls = int(net.predict(x.reshape(1, -1))[0])
        back = net.generate(cls).reshape(28, 28)
        axes[0, col].imshow(x.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[0, col].set_title(f"true {letters[yte[i]]}", fontsize=9)
        axes[1, col].imshow(net.generate(yte[i]).reshape(28, 28), cmap="gray",
                            vmin=0, vmax=1)
        axes[1, col].set_title(f"drawn {letters[yte[i]]}", fontsize=9)
        axes[2, col].imshow(back, cmap="gray", vmin=0, vmax=1)
        axes[2, col].set_title(f"via {letters[cls]}", fontsize=9)
        for row in range(3):
            axes[row, col].axis("off")
    fig.suptitle("Round trip through the counter-propagation network",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "p6_cp_roundtrip.png", dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------- sweep
    rows = []
    for comp in ("graded", "wta"):
        for nh in (64, 128, 256, 512):
            c = CPConfig(n_hidden=nh, epochs=30, competition=comp)
            n2, tt, aa, mm = train_and_evaluate(c, X, y, Xte, yte, split)
            cc, _ = draw_quality(n2, X, y, split.n_classes)
            rows.append((comp, nh, tt, aa, mm["balanced_accuracy"],
                         mm["auc"], cc))
            print(f"  {comp:6s} | hidden={nh:3d} | t={tt:5.2f}s | "
                  f"26-class={aa:.3f} | bal_acc={mm['balanced_accuracy']:.3f} | "
                  f"AUC={mm['auc']:.3f} | draw_corr={cc:+.3f}")

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    labels = [f"{c}\n{n}" for c, n, *_ in rows]
    xx = np.arange(len(rows))
    # 26-class accuracy is the metric with real spread (0.44 … 0.87) — the
    # other three all sit near 1.0 and would hide the difference.
    ax.bar(xx - 0.3, [r[3] for r in rows], width=0.2,
           label="26-class accuracy")
    ax.bar(xx - 0.1, [r[4] for r in rows], width=0.2,
           label="balanced accuracy (find X)")
    ax.bar(xx + 0.1, [r[5] for r in rows], width=0.2, label="ROC-AUC")
    ax.bar(xx + 0.3, [r[6] for r in rows], width=0.2,
           label="drawn-picture correlation")
    ax.set_xticks(xx)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("score")
    ax.legend(fontsize=8)
    ax.set_title("Counter-propagation: hidden-layer size and competition rule")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "p6_cp_sweep.png", dpi=120)
    plt.close(fig)

    # ------------------------------------- what the reverse training buys
    rev_rows = []
    for lr_rev in (0.0, 1.0, 4.0, 8.0):
        c = CPConfig(n_hidden=256, epochs=30, competition="graded",
                     lr_reverse=lr_rev, reverse_training=lr_rev > 0)
        n2, _, aa, mm = train_and_evaluate(c, X, y, Xte, yte, split)
        cc, rl = draw_quality(n2, X, y, split.n_classes)
        rev_rows.append((lr_rev, cc, rl, aa, mm["balanced_accuracy"]))
        print(f"  lr_reverse={lr_rev:4.1f} | draw_corr={cc:+.3f} | "
              f"rel_l2={rl:.3f} | 26-class={aa:.3f} | "
              f"bal_acc={mm['balanced_accuracy']:.3f}")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    xx = np.arange(len(rev_rows))
    ax.bar(xx - 0.2, [r[1] for r in rev_rows], width=0.4,
           label="correlation with the real class")
    ax.bar(xx + 0.2, [r[2] for r in rev_rows], width=0.4,
           label="relative L2 error")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"$\\gamma$={r[0]:g}" for r in rev_rows])
    ax.set_xlabel("reverse-direction learning rate")
    ax.set_ylabel("quality of the drawn picture")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8)
    ax.set_title("What the reverse direction learns")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "p6_cp_reverse_learning.png", dpi=120)
    plt.close(fig)

    # -------------------------------------------- learning curve + accuracy
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    hist = net.history
    axes[0].plot([h["epoch"] for h in hist], [h["train_acc26"] for h in hist],
                 marker="o", ms=3)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("train accuracy, 26 classes")
    axes[0].set_title("Learning curve (forward pass)")
    axes[0].grid(alpha=0.3)

    cm = np.zeros((split.n_classes, split.n_classes), dtype=float)
    pred = net.predict(Xte)
    for a, b in zip(yte, pred):
        cm[a, b] += 1
    cm = cm / cm.sum(axis=1, keepdims=True)
    im = axes[1].imshow(cm, cmap="magma", vmin=0, vmax=1)
    axes[1].set_title("Test confusion matrix (rows = true)")
    axes[1].set_xticks(range(0, split.n_classes, 3))
    axes[1].set_yticks(range(0, split.n_classes, 3))
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "p6_cp_learning.png", dpi=120)
    plt.close(fig)

    print("images: p6_cp_reverse.png, p6_cp_roundtrip.png, p6_cp_sweep.png, "
          "p6_cp_reverse_learning.png, p6_cp_learning.png")


if __name__ == "__main__":
    main()
