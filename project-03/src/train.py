"""Experiments for the baseline CNN (Phase 2): optimizer, learning rate, epochs, final model.

Protocol (every choice is made on the VALIDATION split; the test split is never used)
-------------------------------------------------------------------------------------
Stage 1  ``Compare_Optimizers``    each optimizer gets its own small learning-rate grid; optimizers are
                                   compared at their best learning rate (a fair comparison).
Stage 2  ``Tune_Learning_Rate``    finer learning-rate grid for the winning optimizer, several seeds.
Stage 3  ``Study_Epochs``          one long run with the best optimizer + learning rate; the number of
                                   epochs is read from the validation-loss curve (early-stopping rule).
Final    ``Train_Final_Model``     train with the chosen settings on fresh seeds, save the model.
         ``Evaluate_Final_Model``  confusion matrix, per-class scores, mistakes (validation split).

Fairness rules used throughout
------------------------------
* identical initial weights, data order and augmentation seed for every configuration of a given seed
* configurations are ranked by the mean validation accuracy of the LAST 3 epochs (not the single best
  epoch), so picking the luckiest epoch cannot inflate a result
* with several seeds, mean and standard deviation are reported
* differences smaller than the noise of a 4,050-image validation set (about 0.5 percentage points)
  count as ties; among tied configurations the one with the lower validation loss wins
* finished runs are cached in results/experiments/histories, so an interrupted session can resume

Run from the project root (project-03/)::

    python src/train.py --seeds 42 43
"""

import argparse
import json
import math
import shutil
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from model import Create_Model, keras      # importing model first sets the Keras backend
from config import figures_dir

# ------------------------------------------------------------------ paths
RESULTS_DIR = figures_dir.parent                          # project-03/results
EXP_DIR = RESULTS_DIR / "experiments"                     # tables of the three search stages
HIST_DIR = EXP_DIR / "histories"                          # one CSV per finished run (also the cache)
EXP_FIG_DIR = figures_dir / "experiments"                 # figures of the three search stages
FINAL_DIR = RESULTS_DIR / "final"                         # final models + their histories
FINAL_MODEL_PATH = RESULTS_DIR / "final_model.keras"      # the final model (git-ignored)
FINAL_INFO_PATH = RESULTS_DIR / "final_model_info.json"   # settings and scores of the final model

# ------------------------------------------------------------- constants
SEED = 42
FINAL_SEEDS = (100, 101, 102)      # fresh seeds, never used while searching
LAST_K = 3                         # ranking score = mean of the last K epochs

# Optimizers to compare, each with its own learning-rate grid (steps of x3). The grids differ because
# plain SGD needs a much larger learning rate than Adam-like methods, so one shared value would be unfair.
OPTIMIZERS = [
    {"label": "SGD",          "name": "SGD",     "kwargs": {},                "lr_grid": [0.01, 0.03, 0.1]},
    {"label": "SGD_momentum", "name": "SGD",     "kwargs": {"momentum": 0.9}, "lr_grid": [0.003, 0.01, 0.03]},
    {"label": "RMSprop",      "name": "RMSprop", "kwargs": {},                "lr_grid": [0.0001, 0.0003, 0.001]},
    {"label": "Adagrad",      "name": "Adagrad", "kwargs": {},                "lr_grid": [0.003, 0.01, 0.03]},
    {"label": "Adam",         "name": "Adam",    "kwargs": {},                "lr_grid": [0.0003, 0.001, 0.003]},
    {"label": "AdamW",        "name": "AdamW",   "kwargs": {},                "lr_grid": [0.0003, 0.001, 0.003]},
]


# ================================================================= helpers
def set_seed(seed=SEED):
    """Seed Keras/TensorFlow and, if available, PyTorch (DataLoader shuffling and augmentation)."""
    keras.utils.set_random_seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:                      # torch missing or unusable: the Keras seed is enough
        pass


def _finish(fig, save_path, show):
    """Save a figure, then show it (notebook) or close it (script)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def _to_numpy(t):
    """torch / tf tensor or ndarray -> ndarray."""
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


def _tag(label, lr, seed, epochs):
    return f"{label}__lr{lr:.6g}__s{seed}__e{epochs}"


# ================================================================== data
def get_loaders(batch_size=32):
    """Reuse the Phase 1 pipeline. Returns (train_loader, val_loader, train, val);
    the test split is built but never returned, so it stays untouched."""
    from data_loader import DatasetManager, create_datasets, create_dataloaders
    from preprocessing import Preprocessor

    DatasetManager().download_and_split_data()          # skips the download if data/ is complete
    train_tf, eval_tf = Preprocessor().get_transforms()
    train, val, test = create_datasets(train_tf, eval_tf)
    train_loader, val_loader, _ = create_dataloaders(train, val, test, batch_size=batch_size)
    return train_loader, val_loader, train, val


# ============================================================ one training run
def Train_Model(train_loader, val_loader, optimizer_name="Adam", epochs=10, learning_rate=0.001,
                seed=SEED, label=None, save_model_path=None, **optimizer_kwargs):
    """Train one fresh baseline CNN, validating after every epoch.

    Keras ``fit`` runs the whole loop (forward, loss, backward, optimizer step) and evaluates
    ``val_loader`` at the end of every epoch. No checkpoint is chosen with the validation set:
    the model returned (and saved, if ``save_model_path`` is given) holds the LAST-epoch weights.

    Returns (keras.Model, pandas.DataFrame) - the model and its per-epoch history.
    """
    keras.backend.clear_session()          # reset layer names / free memory between runs
    set_seed(seed)                         # same seed -> same initial weights and same data order
    model, _, _ = Create_Model(optimizer_name, learning_rate, **optimizer_kwargs)

    start = time.time()
    history = model.fit(train_loader, validation_data=val_loader, epochs=epochs, verbose=2)
    seconds = time.time() - start

    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", range(1, len(hist) + 1))   # epochs numbered from 1
    hist["epoch_seconds"] = seconds / len(hist)

    if save_model_path is not None:
        save_model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(save_model_path)
    return model, hist


def Run_Config(train_loader, val_loader, cfg, learning_rate, seed, epochs, force=False):
    """Train (or load from the cache) one configuration. Returns its history table."""
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    path = HIST_DIR / f"{_tag(cfg['label'], learning_rate, seed, epochs)}.csv"
    if path.exists() and not force:
        print(f"[cached] {path.name}")
        return pd.read_csv(path)

    print(f"\n>>> {cfg['label']} | lr={learning_rate:g} | seed={seed} | {epochs} epochs")
    _, hist = Train_Model(train_loader, val_loader, cfg["name"], epochs, learning_rate,
                          seed, cfg["label"], **cfg["kwargs"])
    hist["label"], hist["optimizer"], hist["lr"], hist["seed"] = cfg["label"], cfg["name"], learning_rate, seed
    hist.to_csv(path, index=False)
    return hist


# ====================================================== scoring and selection
def score_run(hist, k=LAST_K):
    """Summarise one run. The ranking score is the mean of the last k epochs: it needs no choice of a
    'best' epoch, so it cannot be inflated by a lucky epoch."""
    tail = hist.tail(k)
    return {
        "val_acc": tail["val_accuracy"].mean(),
        "val_loss": tail["val_loss"].mean(),
        "train_acc": tail["accuracy"].mean(),
        "train_loss": tail["loss"].mean(),
        "best_val_acc": hist["val_accuracy"].max(),       # for information only, never used to rank
        "seconds": hist["epoch_seconds"].sum(),
    }


def _log_row(cfg, lr, seed, epochs, hist):
    return {"label": cfg["label"], "optimizer": cfg["name"], "lr": lr, "seed": seed,
            "epochs": epochs, **score_run(hist)}


def aggregate(log):
    """Mean and standard deviation over seeds, one row per (label, lr)."""
    out = (log.groupby(["label", "lr"])
              .agg(val_acc=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
                   val_loss=("val_loss", "mean"), train_acc=("train_acc", "mean"),
                   best_val_acc=("best_val_acc", "mean"), seeds=("seed", "nunique"),
                   seconds=("seconds", "mean"))
              .reset_index())
    out["val_acc_std"] = out["val_acc_std"].fillna(0.0)     # a single seed has no spread
    return out


def noise_floor(acc, n_val, std=0.0):
    """Smallest accuracy difference worth believing: the sampling error of an accuracy measured on
    n_val images (about 0.5 points for 4,050 images), or the seed-to-seed spread if that is larger."""
    se = math.sqrt(max(acc * (1 - acc), 1e-9) / n_val)
    return max(se, std)


def pick_best(table, n_val):
    """Choose the best row of an aggregated table.

    Rows whose accuracy is within the noise floor of the top row are treated as tied; among them the
    row with the lowest validation loss wins. Returns (index, boolean mask of the tied rows, floor)."""
    top = table.loc[table["val_acc"].idxmax()]
    floor = noise_floor(top["val_acc"], n_val, top["val_acc_std"])
    contenders = table["val_acc"] >= top["val_acc"] - floor
    return table.loc[contenders, "val_loss"].idxmin(), contenders, floor


def mean_history(hists, label, lr):
    """Average the per-epoch history of one (label, lr) over its seeds."""
    frames = [h for (l, r, _), h in hists.items() if l == label and abs(r - lr) < 1e-12]
    cols = ["accuracy", "loss", "val_accuracy", "val_loss"]
    return pd.concat(frames)[["epoch"] + cols].groupby("epoch").mean().reset_index()


# ===================================================== stage 1: optimizers
def Compare_Optimizers(train_loader, val_loader, n_val, optimizers=OPTIMIZERS, seeds=(SEED,),
                       epochs=10, tune_lr=True, default_lr=0.001):
    """Stage 1. Train every optimizer on its own learning-rate grid and compare the optimizers at
    their best learning rate. With ``tune_lr=False`` all use ``default_lr`` (faster, but it favours
    Adam-like optimizers, whose good learning rates are small).

    Returns a dict: log, table (every optimizer/lr), ranking (one row per optimizer), winner, hists.
    """
    rows, hists = [], {}
    for cfg in optimizers:
        grid = cfg["lr_grid"] if tune_lr else [default_lr]
        for lr in grid:
            for seed in seeds:
                h = Run_Config(train_loader, val_loader, cfg, lr, seed, epochs)
                hists[(cfg["label"], lr, seed)] = h
                rows.append(_log_row(cfg, lr, seed, epochs, h))

    log = pd.DataFrame(rows)
    table = aggregate(log)

    # best learning rate of every optimizer
    best_rows = []
    for cfg in optimizers:
        grid = cfg["lr_grid"] if tune_lr else [default_lr]
        sub = table[table["label"] == cfg["label"]]
        idx, _, _ = pick_best(sub, n_val)
        row = table.loc[idx].copy()
        row["grid_edge"] = bool(len(grid) > 1 and row["lr"] in (grid[0], grid[-1]))   # maybe under-tuned
        best_rows.append(row)
    ranking = pd.DataFrame(best_rows).sort_values("val_acc", ascending=False).reset_index(drop=True)

    # winner: top accuracy, ties (within the noise floor) resolved by validation loss
    win_idx, contenders, floor = pick_best(ranking, n_val)
    ranking["tied_with_top"] = contenders
    ranking["is_winner"] = ranking.index == win_idx
    ranking = ranking.sort_values(["is_winner", "val_acc"], ascending=[False, False]).reset_index(drop=True)

    winner_row = ranking.iloc[0]
    winner = {**next(c for c in optimizers if c["label"] == winner_row["label"]),
              "lr": float(winner_row["lr"])}

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(EXP_DIR / "stage1_all_configs.csv", index=False)
    ranking.to_csv(EXP_DIR / "stage1_ranking.csv", index=False)
    return {"log": log, "table": table, "ranking": ranking, "winner": winner,
            "noise_floor": floor, "hists": hists}


# ================================================== stage 2: learning rate
def Tune_Learning_Rate(train_loader, val_loader, n_val, cfg, center_lr, seeds=(SEED, SEED + 1),
                       epochs=10, multipliers=(0.3, 0.5, 1, 2, 3)):
    """Stage 2. Finer learning-rate grid around the stage-1 winner, with several seeds.
    Runs that stage 1 already did (same optimizer, lr, seed, epochs) are loaded from the cache."""
    grid = sorted({float(f"{center_lr * m:.6g}") for m in multipliers})

    rows, hists = [], {}
    for lr in grid:
        for seed in seeds:
            h = Run_Config(train_loader, val_loader, cfg, lr, seed, epochs)
            hists[(cfg["label"], lr, seed)] = h
            rows.append(_log_row(cfg, lr, seed, epochs, h))

    log = pd.DataFrame(rows)
    table = aggregate(log)
    best_idx, contenders, floor = pick_best(table, n_val)
    table["tied_with_top"] = contenders
    best_lr = float(table.loc[best_idx, "lr"])

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(EXP_DIR / "stage2_learning_rate.csv", index=False)
    return {"log": log, "table": table, "best_lr": best_lr, "noise_floor": floor,
            "at_grid_edge": best_lr in (grid[0], grid[-1]), "grid": grid, "hists": hists}


# ====================================================== stage 3: epochs
def Study_Epochs(train_loader, val_loader, cfg, lr, seeds=(SEED, SEED + 1), max_epochs=30, smooth=3):
    """Stage 3. One long run per seed with a constant learning rate. With a constant rate, a run of E
    epochs equals the first E epochs of a longer run, so ONE long run answers 'how many epochs'.
    The best epoch is the one with the lowest (smoothed, seed-averaged) validation loss."""
    hists = [Run_Config(train_loader, val_loader, cfg, lr, s, max_epochs) for s in seeds]
    all_runs = pd.concat(hists)

    cols = ["accuracy", "loss", "val_accuracy", "val_loss"]
    by_epoch = all_runs.groupby("epoch")
    curve = by_epoch[cols].mean().reset_index()
    for c in ("val_accuracy", "val_loss"):
        curve[c + "_std"] = by_epoch[c].std().fillna(0.0).values     # spread over seeds
    curve["val_loss_smooth"] = curve["val_loss"].rolling(smooth, center=True, min_periods=1).mean()
    curve["val_acc_smooth"] = curve["val_accuracy"].rolling(smooth, center=True, min_periods=1).mean()

    best_epoch = int(curve.loc[curve["val_loss_smooth"].idxmin(), "epoch"])
    best_acc_epoch = int(curve.loc[curve["val_acc_smooth"].idxmax(), "epoch"])

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    curve.to_csv(EXP_DIR / "stage3_epoch_curve.csv", index=False)
    return {"curve": curve, "best_epoch": best_epoch, "best_acc_epoch": best_acc_epoch,
            "still_improving": best_epoch >= max_epochs - 1, "max_epochs": max_epochs}


# ============================================================= final model
def Train_Final_Model(train_loader, val_loader, cfg, lr, epochs, seeds=FINAL_SEEDS, force=False):
    """Train the final model(s) with the chosen optimizer, learning rate and number of epochs.

    Each seed gives one model trained for exactly ``epochs`` epochs (last-epoch weights, no checkpoint
    picked on validation). The FIRST seed is the final model (results/final_model.keras); the other
    seeds only measure how much the result depends on luck.
    """
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    hists, rows = {}, []
    for seed in seeds:
        model_path = FINAL_DIR / f"final_model_seed{seed}.keras"
        hist_path = FINAL_DIR / f"final_history_seed{seed}.csv"
        if model_path.exists() and hist_path.exists() and not force:
            print(f"[cached] final model seed {seed}")
            hist = pd.read_csv(hist_path)
        else:
            print(f"\n>>> FINAL | {cfg['label']} | lr={lr:g} | {epochs} epochs | seed={seed}")
            _, hist = Train_Model(train_loader, val_loader, cfg["name"], epochs, lr, seed,
                                  cfg["label"], save_model_path=model_path, **cfg["kwargs"])
            hist.to_csv(hist_path, index=False)
        hists[seed] = hist
        rows.append({"seed": seed, "val_accuracy": float(hist["val_accuracy"].iloc[-1]),
                     "val_loss": float(hist["val_loss"].iloc[-1]),
                     "train_accuracy": float(hist["accuracy"].iloc[-1])})
    per_seed = pd.DataFrame(rows).set_index("seed")

    primary = seeds[0]
    shutil.copy2(FINAL_DIR / f"final_model_seed{primary}.keras", FINAL_MODEL_PATH)
    # files requested by Issue #3, taken from the final (primary) run
    hists[primary].to_csv(RESULTS_DIR / "baseline_history.csv", index=False)
    plot_history(hists[primary], f"Final model ({cfg['label']}, lr={lr:g}, seed {primary})",
                 figures_dir / "baseline_training_curves.png", show=False)

    info = {
        "optimizer_label": cfg["label"], "optimizer": cfg["name"], "optimizer_kwargs": cfg["kwargs"],
        "learning_rate": lr, "epochs": int(epochs), "primary_seed": primary, "seeds": list(seeds),
        "val_accuracy_per_seed": per_seed["val_accuracy"].round(4).to_dict(),
        "val_accuracy_mean": float(per_seed["val_accuracy"].mean()),
        "val_accuracy_std": float(per_seed["val_accuracy"].std()) if len(seeds) > 1 else 0.0,
        "model_path": str(FINAL_MODEL_PATH),
        "note": "Hyper-parameters were chosen on the validation split, so these scores are slightly "
                "optimistic. The unbiased estimate comes from the test split (Phase 5).",
    }
    FINAL_INFO_PATH.write_text(json.dumps(info, indent=2, default=str))
    return {"hists": hists, "per_seed": per_seed, "info": info}


def load_final_model():
    """Reload the final model. Returns (keras.Model, dict). Example::

        model, info = load_final_model()
        probs = model.predict(batch)        # batch: float32, shape [N, 64, 64, 3]
    """
    if not FINAL_MODEL_PATH.exists():
        raise FileNotFoundError(f"{FINAL_MODEL_PATH} not found - run Train_Final_Model first.")
    return keras.models.load_model(FINAL_MODEL_PATH), json.loads(FINAL_INFO_PATH.read_text())


# ================================================================= plotting
def plot_history(hist, title, save_path, show=True):
    """Loss and accuracy curves (train vs validation) of one run."""
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for a, metric, name in ((ax[0], "loss", "Loss"), (ax[1], "accuracy", "Accuracy")):
        a.plot(hist["epoch"], hist[metric], label="Train")
        a.plot(hist["epoch"], hist[f"val_{metric}"], label="Validation")
        a.set_xlabel("Epochs")
        a.set_ylabel(name)
        a.set_title(f"{title} - {name}")
        a.grid(alpha=0.3)
        a.legend()
    return _finish(fig, save_path, show)


def plot_lr_sensitivity(table, title, save_path=None, show=True):
    """Validation accuracy and loss against the learning rate (log axis), one line per optimizer."""
    save_path = save_path or EXP_FIG_DIR / "learning_rate_sensitivity.png"
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for label, sub in table.groupby("label"):
        sub = sub.sort_values("lr")
        ax[0].errorbar(sub["lr"], sub["val_acc"], yerr=sub["val_acc_std"], marker="o", capsize=3, label=label)
        ax[1].plot(sub["lr"], sub["val_loss"], marker="o", label=label)
    for a, ylabel in ((ax[0], f"Validation accuracy (mean of last {LAST_K} epochs)"),
                      (ax[1], f"Validation loss (mean of last {LAST_K} epochs)")):
        a.set_xscale("log")
        a.set_xlabel("Learning rate")
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.grid(alpha=0.3, which="both")
        a.legend()
    return _finish(fig, save_path, show)


def plot_optimizer_comparison(hists, ranking, save_path=None, show=True):
    """Validation curves of every optimizer at its best learning rate + bar chart of the scores."""
    save_path = save_path or EXP_FIG_DIR / "optimizer_comparison.png"
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    for _, r in ranking.iterrows():
        h = mean_history(hists, r["label"], r["lr"])
        name = f"{r['label']} (lr={r['lr']:g})"
        ax[0].plot(h["epoch"], h["val_accuracy"], label=name)
        ax[1].plot(h["epoch"], h["val_loss"], label=name)
    ax[0].set_title("Validation accuracy at each optimizer's best lr")
    ax[1].set_title("Validation loss at each optimizer's best lr")
    for a, yl in ((ax[0], "Accuracy"), (ax[1], "Loss")):
        a.set_xlabel("Epochs")
        a.set_ylabel(yl)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)

    # dot plot with error bars (a truncated axis is fine for dots, but would mislead for bars)
    names = [f"{r['label']}\n(lr={r['lr']:g})" for _, r in ranking.iterrows()]
    ypos = np.arange(len(ranking))
    ax[2].errorbar(ranking["val_acc"], ypos, xerr=ranking["val_acc_std"], fmt="o", color="tab:blue",
                   capsize=4, markersize=8)
    ax[2].set_yticks(ypos)
    ax[2].set_yticklabels(names)
    ax[2].invert_yaxis()                                   # winner on top
    pad = max(0.01, (ranking["val_acc"].max() - ranking["val_acc"].min()) * 0.15)
    ax[2].set_xlim(ranking["val_acc"].min() - pad, ranking["val_acc"].max() + pad)
    ax[2].set_title(f"Validation accuracy (mean of last {LAST_K} epochs, bar = ±1 std)")
    ax[2].grid(alpha=0.3, axis="x")
    for i, v in enumerate(ranking["val_acc"]):
        ax[2].annotate(f"{v:.3f}", (v, i), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9)
    return _finish(fig, save_path, show)


def plot_epoch_study(curve, best_epoch, save_path=None, show=True):
    """Seed-averaged curves of the long run, with the chosen epoch marked."""
    save_path = save_path or EXP_FIG_DIR / "epoch_study.png"
    ep = curve["epoch"]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))

    ax[0].plot(ep, curve["loss"], label="Train")
    ax[0].plot(ep, curve["val_loss"], label="Validation")
    ax[0].fill_between(ep, curve["val_loss"] - curve["val_loss_std"],
                       curve["val_loss"] + curve["val_loss_std"], alpha=0.2, color="tab:orange")
    ax[0].plot(ep, curve["val_loss_smooth"], "--", color="tab:red", label="Validation (smoothed)")

    ax[1].plot(ep, curve["accuracy"], label="Train")
    ax[1].plot(ep, curve["val_accuracy"], label="Validation")
    ax[1].fill_between(ep, curve["val_accuracy"] - curve["val_accuracy_std"],
                       curve["val_accuracy"] + curve["val_accuracy_std"], alpha=0.2, color="tab:orange")

    for a, name in ((ax[0], "Loss"), (ax[1], "Accuracy")):
        a.axvline(best_epoch, color="gray", linestyle="--", label=f"Chosen: epoch {best_epoch}")
        a.set_xlabel("Epochs")
        a.set_ylabel(name)
        a.set_title(f"{name} over a long run (mean of seeds, band = ±1 std)")
        a.grid(alpha=0.3)
        a.legend()
    return _finish(fig, save_path, show)


def plot_final_curves(hists, primary_seed, save_path=None, show=True):
    """Curves of all final seeds (thin) and their mean (thick)."""
    save_path = save_path or figures_dir / "final_training_curves.png"
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for a, metric, name in ((ax[0], "loss", "Loss"), (ax[1], "accuracy", "Accuracy")):
        for seed, h in hists.items():
            a.plot(h["epoch"], h[metric], color="tab:blue", alpha=0.25, linewidth=1)
            a.plot(h["epoch"], h[f"val_{metric}"], color="tab:orange", alpha=0.25, linewidth=1)
        tr = pd.concat(hists.values()).groupby("epoch")[[metric, f"val_{metric}"]].mean()
        a.plot(tr.index, tr[metric], color="tab:blue", linewidth=2.5, label="Train (mean of seeds)")
        a.plot(tr.index, tr[f"val_{metric}"], color="tab:orange", linewidth=2.5, label="Validation (mean of seeds)")
        a.set_xlabel("Epochs")
        a.set_ylabel(name)
        a.set_title(f"Final model - {name} ({len(hists)} seeds)")
        a.grid(alpha=0.3)
        a.legend()
    return _finish(fig, save_path, show)


# ================================================ evaluation (validation only)
def get_predictions(model, loader):
    """Predict a whole loader. Returns (y_true, y_pred).
    The loader must not shuffle, so the order matches ``dataset.samples``."""
    y_true, y_pred = [], []
    for x, y in loader:
        probs = model.predict_on_batch(_to_numpy(x))
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(_to_numpy(y))
    return np.concatenate(y_true), np.concatenate(y_pred)


def plot_generalization_gap(hist, title, save_path=None, show=True):
    """Train/validation gap per epoch (a growing loss gap signals overfitting)."""
    save_path = save_path or figures_dir / "final_generalization_gap.png"
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    ax[0].plot(hist["epoch"], hist["accuracy"] - hist["val_accuracy"], marker="o")
    ax[0].set_title(f"{title} - accuracy gap (train - validation)")
    ax[1].plot(hist["epoch"], hist["val_loss"] - hist["loss"], marker="o", color="tab:red")
    ax[1].set_title(f"{title} - loss gap (validation - train)")
    for a in ax:
        a.axhline(0, color="gray", linestyle="--")
        a.set_xlabel("Epochs")
        a.set_ylabel("Gap")
    return _finish(fig, save_path, show)


def plot_confusion_matrix(y_true, y_pred, class_names,
                          save_path=figures_dir / "final_confusion_matrix.png", show=True):
    """Row-normalised confusion matrix (each row = a true class, sums to 1). Returns raw counts."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Validation confusion matrix (row-normalized)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _finish(fig, save_path, show)
    return cm


def top_confusions(cm, class_names, k=5):
    """The k most frequent mistakes: true class -> class the model predicted."""
    rows = [(class_names[i], class_names[j], int(cm[i, j]), round(cm[i, j] / cm[i].sum(), 3))
            for i in range(len(class_names)) for j in range(len(class_names))
            if i != j and cm[i, j] > 0]
    df = pd.DataFrame(rows, columns=["true", "predicted_as", "count", "share_of_true_class"])
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)


def plot_per_class_metrics(y_true, y_pred, class_names,
                           save_path=figures_dir / "final_per_class_metrics.png", show=True):
    """Precision / recall / F1 per class. Returns the metrics table."""
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    df = pd.DataFrame(report).T.loc[class_names, ["precision", "recall", "f1-score", "support"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    df[["precision", "recall", "f1-score"]].plot(kind="barh", ax=ax)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Score")
    ax.set_title("Validation metrics per class")
    ax.grid(axis="x", alpha=0.3)
    _finish(fig, save_path, show)
    return df.round(3)


def plot_misclassified(dataset, y_true, y_pred, class_names, n=12, seed=SEED,
                       save_path=figures_dir / "final_misclassified.png", show=True):
    """A random sample of validation images the model got wrong (original, un-normalised pixels)."""
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("No misclassified samples.")
        return None
    pick = np.random.default_rng(seed).choice(wrong, size=min(n, len(wrong)), replace=False)

    cols = 6
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, idx in zip(axes, pick):
        path, _ = dataset.samples[idx]                     # ImageFolder keeps each file path
        a.imshow(Image.open(path).convert("RGB"))
        a.set_title(f"true: {class_names[y_true[idx]]}\npred: {class_names[y_pred[idx]]}", fontsize=9)
    fig.tight_layout()
    return _finish(fig, save_path, show)


def Evaluate_Final_Model(val_loader, val_dataset, final, show=True):
    """Evaluate the saved final model on the VALIDATION split (never the test split).

    ``final`` is the dict returned by ``Train_Final_Model``.
    Returns (accuracy, top_confusions_table, per_class_metrics_table).
    """
    model, info = load_final_model()
    class_names = val_dataset.classes
    y_true, y_pred = get_predictions(model, val_loader)
    accuracy = float((y_true == y_pred).mean())

    primary = info["primary_seed"]
    print(f"Final model ({info['optimizer_label']}, lr={info['learning_rate']:g}, {info['epochs']} epochs)")
    print(f"validation accuracy of the saved model : {accuracy:.4f}")
    print(f"validation accuracy over {len(info['seeds'])} seeds    : "
          f"{info['val_accuracy_mean']:.4f} +/- {info['val_accuracy_std']:.4f}")

    plot_final_curves(final["hists"], primary, show=show)
    plot_generalization_gap(final["hists"][primary], f"Final model (seed {primary})", show=show)
    cm = plot_confusion_matrix(y_true, y_pred, class_names, show=show)
    confusions = top_confusions(cm, class_names)
    per_class = plot_per_class_metrics(y_true, y_pred, class_names, show=show)
    plot_misclassified(val_dataset, y_true, y_pred, class_names, show=show)
    return accuracy, confusions, per_class


# ===================================================================== CLI
def main():
    import matplotlib
    matplotlib.use("Agg")                                  # no display when run as a script

    parser = argparse.ArgumentParser(description="Optimizer / learning rate / epochs search + final model.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[SEED, SEED + 1])
    parser.add_argument("--epochs", type=int, default=10, help="epochs of stages 1 and 2")
    parser.add_argument("--max-epochs", type=int, default=30, help="length of the stage 3 run")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-lr-tuning", action="store_true", help="stage 1 at one shared lr (faster, less fair)")
    args = parser.parse_args()

    train_loader, val_loader, _, val = get_loaders(args.batch_size)
    n_val = len(val)

    s1 = Compare_Optimizers(train_loader, val_loader, n_val, seeds=(args.seeds[0],),
                            epochs=args.epochs, tune_lr=not args.no_lr_tuning)
    cfg = s1["winner"]
    print("Stage 1 winner:", cfg["label"], "lr", cfg["lr"])

    s2 = Tune_Learning_Rate(train_loader, val_loader, n_val, cfg, cfg["lr"], tuple(args.seeds), args.epochs)
    print("Stage 2 best learning rate:", s2["best_lr"])

    s3 = Study_Epochs(train_loader, val_loader, cfg, s2["best_lr"], tuple(args.seeds), args.max_epochs)
    print("Stage 3 best epoch:", s3["best_epoch"])

    final = Train_Final_Model(train_loader, val_loader, cfg, s2["best_lr"], s3["best_epoch"])
    Evaluate_Final_Model(val_loader, val, final, show=False)


if __name__ == "__main__":
    main()