import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

from .activations import load
from .plots import plot_probe_accuracy_by_layer

CONTROL_SEED = 0
ALPHAS = np.logspace(-2, 4, 13)
AMOUNT_RULE_BALANCED = 0.8386  # best amount-only rule, amount <= 50 (LOG.md)


# ------------------------------------------------------------
# 1. Probes: fitted on fit rows, scored on held-out rows
# ------------------------------------------------------------

def _scaled(X, fit):
    X = X.astype(np.float32)
    scaler = StandardScaler().fit(X[fit])
    return scaler.transform(X[fit]), scaler.transform(X[~fit])


def regression_probe(X, y, fit):
    # ridge, alpha picked by leave-one-out CV on the fit rows only
    X_fit, X_test = _scaled(X, fit)
    model = RidgeCV(alphas=ALPHAS).fit(X_fit, y[fit])
    return model.predict(X_test), model


def classification_probe(X, y, fit):
    X_fit, X_test = _scaled(X, fit)
    # balanced class weights, so the probe can't win by always saying "can afford"
    model = LogisticRegression(class_weight="balanced", max_iter=2000).fit(X_fit, y[fit])
    return model.predict(X_test), model


def regression_metrics(y, pred):
    return dict(r2=r2_score(y, pred), mae=mean_absolute_error(y, pred))


def recall_metrics(true, pred):
    valid, invalid = pred[true].mean(), (~pred[~true]).mean()
    return dict(valid_recall=valid, invalid_recall=invalid, balanced=(valid + invalid) / 2)


# ------------------------------------------------------------
# 2. Control task (SPEC.md H5)
# ------------------------------------------------------------

def control_targets(acts, seed=CONTROL_SEED):
    rng = np.random.default_rng(seed)
    fit, n_accounts = acts["fit"], acts["balances_after"].shape[1]
    sender_table = rng.choice(acts["balance_before"][fit], size=(n_accounts, 10))
    acct_table = rng.choice(acts["balances_after"][fit].ravel(), size=(n_accounts, acts["k"].max() + 1))
    return sender_table[acts["sender"], acts["amount"] % 10], acct_table[:, acts["k"]].T


# ------------------------------------------------------------
# 3. Every probe at every layer
# ------------------------------------------------------------

def run_layers(acts):
    fit, held = acts["fit"], ~acts["fit"]
    affordable = acts["amount"] <= acts["balance_before"]
    control_sender, control_all = control_targets(acts)
    rows = []

    def add(layer, probe, metrics):
        rows.extend(dict(layer=layer, probe=probe, metric=m, value=float(v)) for m, v in metrics.items())

    for layer in range(acts["h_pre_marker"].shape[0]):
        pre, semi = acts["h_pre_marker"][layer], acts["h_semicolon"][layer]
        for probe, X, y in (("sender_balance", pre, acts["balance_before"]),
                            ("sent_so_far", pre, acts["sent_so_far"]),
                            ("received_so_far", pre, acts["received_so_far"]),
                            ("control_sender", pre, control_sender)):
            add(layer, probe, regression_metrics(y[held], regression_probe(X, y, fit)[0]))

        for probe, y in (("all_balances", acts["balances_after"]), ("control_all", control_all)):
            pred = regression_probe(semi, y, fit)[0]
            per_account = {f"r2_account_{a}": r2_score(y[held, a], pred[:, a]) for a in range(y.shape[1])}
            add(layer, probe, dict(regression_metrics(y[held], pred), **per_account))

        add(layer, "affordability", recall_metrics(affordable[held], classification_probe(pre, affordable, fit)[0]))

    r2 = {(r["layer"], r["probe"]): r["value"] for r in rows if r["metric"] == "r2"}
    for layer in range(acts["h_pre_marker"].shape[0]):
        add(layer, "selectivity_sender", dict(r2=r2[layer, "sender_balance"] - r2[layer, "control_sender"]))
        add(layer, "selectivity_all", dict(r2=r2[layer, "all_balances"] - r2[layer, "control_all"]))
    return rows


def decompose(acts, layer):
    # H4. Weak on its own: balance is exactly 50 + received - sent, so any good balance probe gives about -1, +1
    fit = acts["fit"]
    pred, _ = regression_probe(acts["h_pre_marker"][layer], acts["balance_before"], fit)
    X = np.stack([acts["sent_so_far"][~fit], acts["received_so_far"][~fit]], axis=1)
    reg = LinearRegression().fit(X, pred)
    return dict(layer=layer, coef_sent=reg.coef_[0], coef_received=reg.coef_[1], intercept=reg.intercept_,
                r2=reg.score(X, pred))


# ------------------------------------------------------------
# 4. Command line
# ------------------------------------------------------------

def value(rows, probe, metric):
    return [r["value"] for r in rows if r["probe"] == probe and r["metric"] == metric]


def main():
    p = argparse.ArgumentParser(description="Every probe at every layer, for trained and untrained models")
    p.add_argument("--run", nargs=2, action="append", required=True, metavar=("NAME", "DIR"),
                   help="model name and a folder holding acts_trained.npz and acts_untrained.npz; repeatable")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table, results, h4 = [], {}, {}
    for name, folder in args.run:
        for trained in (True, False):
            acts = load(Path(folder) / f"acts_{'trained' if trained else 'untrained'}.npz")
            rows = run_layers(acts)
            results[name, trained] = rows
            table.extend(dict(model=name, trained=trained, **r) for r in rows)
            if trained:
                best = int(np.argmax(value(rows, "sender_balance", "r2")))
                h4[name] = {k: float(v) for k, v in decompose(acts, best).items()}

    with open(out / "probes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "trained", "layer", "probe", "metric", "value"])
        w.writeheader()
        w.writerows(table)
    (out / "h4.json").write_text(json.dumps(h4, indent=2))

    names = [n for n, _ in args.run]
    plot_probe_accuracy_by_layer({f"{n} sender balance": value(results[n, True], "sender_balance", "r2") for n in names},
                                 out / "balance_r2_by_layer.png", ylabel="R² on held-out sequences",
                                 baseline=dict([(f"{n} untrained", value(results[n, False], "sender_balance", "r2")) for n in names]
                                               + [(f"{n} control task", value(results[n, True], "control_sender", "r2")) for n in names]))
    plot_probe_accuracy_by_layer({f"{n} affordability": value(results[n, True], "affordability", "balanced") for n in names},
                                 out / "affordability_by_layer.png", ylabel="balanced accuracy",
                                 baseline={"amount <= 50 rule": [AMOUNT_RULE_BALANCED] * max(
                                     len(value(results[n, True], "affordability", "balanced")) for n in names)})

    for n in names:
        t, u = results[n, True], results[n, False]
        cols = [("sender R²", value(t, "sender_balance", "r2")), ("MAE", value(t, "sender_balance", "mae")),
                ("all R²", value(t, "all_balances", "r2")), ("sent R²", value(t, "sent_so_far", "r2")),
                ("recv R²", value(t, "received_so_far", "r2")), ("ctrl R²", value(t, "control_sender", "r2")),
                ("select", value(t, "selectivity_sender", "r2")), ("afford", value(t, "affordability", "balanced")),
                ("untr R²", value(u, "sender_balance", "r2"))]
        print(f"== {n}\n{'layer':>5} " + " ".join(f"{c:>9}" for c, _ in cols))
        for layer in range(len(cols[0][1])):
            print(f"{layer:>5} " + " ".join(f"{v[layer]:>9.3f}" for _, v in cols))
        d = h4[n]
        print(f"H4 at layer {d['layer']}: pred = {d['intercept']:.1f} {d['coef_sent']:+.2f} * sent "
              f"{d['coef_received']:+.2f} * received")


if __name__ == "__main__":
    main()
