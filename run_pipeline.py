"""Run the FD001 pipeline end to end from the command line.

Usage:  .venv\\Scripts\\python run_pipeline.py
Writes plots and CSVs to outputs/.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

sys.path.insert(0, str(Path(__file__).parent / "src"))
import fd001_pipeline as P  # noqa: E402

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)


def print_metrics(m, label):
    print(f"\n--- {label}  (threshold = {m['threshold']:.2f}) ---")
    print(f"Precision : {m['precision']:.4f}")
    print(f"Recall    : {m['recall']:.4f}")
    print(f"F1        : {m['f1']:.4f}")
    print(f"ROC-AUC   : {m['roc_auc']:.4f}")
    print("\nClassification report:\n" + m["report"])
    print("Confusion matrix [rows=actual, cols=predicted]:")
    print("                 pred 0   pred 1")
    print(f"   actual 0  {m['tn']:>8} {m['fp']:>8}")
    print(f"   actual 1  {m['fn']:>8} {m['tp']:>8}")
    print(f"TN={m['tn']}  FP(false alarms)={m['fp']}  FN(missed)={m['fn']}  TP={m['tp']}")


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


def main():
    r = P.run()
    df = r.df

    banner("1. DATA")
    print(f"File            : {P.TRAIN_PATH}")
    print(f"Rows x cols     : {df[P.COLUMNS].shape}")
    print(f"Engines         : {df['engine_id'].nunique()}")
    life = df.groupby("engine_id")["max_cycle"].first()
    print(f"Engine life     : min {life.min()}, max {life.max()}, mean {life.mean():.1f} cycles")
    print(f"Missing values  : {int(df[P.COLUMNS].isna().sum().sum())}")

    banner("2. TARGET  (RUL = max_cycle - cycle ; failure_within_30 = RUL <= 30)")
    print(df.loc[df.engine_id == 1, ["engine_id", "cycle", "max_cycle", "RUL", "failure_within_30"]]
          .iloc[[0, 1, 2, 160, 161, 162, 190, 191]].to_string(index=False))
    vc = df["failure_within_30"].value_counts().sort_index()
    print(f"\nClass 0 (normal)       : {vc[0]:>6}  ({vc[0]/len(df):.2%})")
    print(f"Class 1 (fail <= 30)   : {vc[1]:>6}  ({vc[1]/len(df):.2%})")

    banner("3. ACTIVE SENSORS  (std > 1e-6)")
    stds = r.sensor_stds
    dropped = [c for c in P.SENSOR_COLS if c not in r.sensors]
    print(f"Active  ({len(r.sensors)}): {r.sensors}")
    print(f"Dropped ({len(dropped)}): " + ", ".join(f"{c} (std={stds[c]:.2e})" for c in dropped))

    banner(f"4. FEATURES  (rolling window = {P.ROLLING_WINDOW}, mean + std per engine)")
    print(f"Feature count   : {len(r.feature_cols)}  "
          f"= {len(r.sensors)} raw + {len(r.sensors)} mean + {len(r.sensors)} std")
    print(df.loc[df.engine_id == 1, ["cycle", "sensor_11", "sensor_11_mean_5", "sensor_11_std_5"]]
          .head(7).round(4).to_string(index=False))

    banner("5. SPLIT  (GroupShuffleSplit by engine_id, test_size=0.20, random_state=42)")
    tr_eng = sorted(df.loc[r.train_idx, "engine_id"].unique())
    va_eng = sorted(int(e) for e in df.loc[r.val_idx, "engine_id"].unique())
    print(f"Train rows / engines : {len(r.train_idx):>6} / {len(tr_eng)}")
    print(f"Val   rows / engines : {len(r.val_idx):>6} / {len(va_eng)}")
    print(f"Engine overlap       : {len(set(tr_eng) & set(va_eng))}")
    print(f"Validation engines   : {va_eng}")
    print(f"Val positive rate    : {r.y_val.mean():.2%}")

    banner("6. MODEL")
    print(f"RandomForestClassifier({', '.join(f'{k}={v}' for k, v in P.RF_PARAMS.items())})")

    banner("7. EVALUATION ON HELD-OUT ENGINES")
    for name, m in r.metrics.items():
        print_metrics(m, f"VALIDATION {name}")

    banner("8. TOP 10 FEATURE IMPORTANCES")
    imp = sorted(zip(r.feature_cols, r.model.feature_importances_), key=lambda t: -t[1])[:10]
    for f, v in imp:
        print(f"{f:<22} {v:.4f}")

    banner(f"9. ALERT MONITOR SNAPSHOT, VALIDATION  (threshold = {P.ALERT_THRESHOLD}, "
           f"YELLOW >= {P.ALERT_THRESHOLD * P.WARNING_FACTOR:.2f})")
    v = r.validation
    print("Alert level distribution over all validation cycles:")
    print(v["alert"].value_counts().reindex(["GREEN", "YELLOW", "RED"]).to_string())
    print("\nAlert level vs. truth (rows: failure_within_30):")
    print(v.pivot_table(index="failure_within_30", columns="alert", values="cycle",
                        aggfunc="count", fill_value=0)[["GREEN", "YELLOW", "RED"]].to_string())
    first_red = (v[v.alert == "RED"].groupby("engine_id")["RUL"].max()
                 .reindex(va_eng).rename("RUL_at_first_RED"))
    print("\nPer validation engine: RUL remaining when the first RED alert fired")
    print(first_red.to_frame().T.to_string())
    print(f"Median lead time: {first_red.median():.0f} cycles")

    banner("10. TEST SET EVALUATION  (test_FD001.txt + RUL_FD001.txt, same trained model)")
    t, tl = r.test, r.test_latest
    a = P.ALERT_THRESHOLD
    print(f"Test rows x cols    : {t.shape[0]} x {len(P.COLUMNS)} | engines: {t.engine_id.nunique()}")
    print("True RUL per row    = RUL_FD001[engine] + (last_test_cycle - cycle)")
    print(f"Observed cycles     : min {tl.cycle.min()}, max {tl.cycle.max()}, "
          f"mean {tl.cycle.mean():.1f} per engine")
    print(f"True RUL at last cyc: min {tl.RUL.min()}, max {tl.RUL.max()}, mean {tl.RUL.mean():.1f}")
    print(f"Positives, last cyc : {int(tl.failure_within_30.sum())} / {len(tl)} engines")
    print(f"Positives, all rows : {int(t.failure_within_30.sum())} / {len(t)} cycles "
          f"({t.failure_within_30.mean():.2%})")
    print("\nSample - first 8 test engines at their last observed cycle:")
    print(tl.head(8).round(3).to_string(index=False))

    print("\n>>> A. LAST CYCLE PER ENGINE (standard C-MAPSS benchmark, 100 samples)")
    for th in (0.50, a):
        print_metrics(r.test_metrics[f"last_cycle@{th:.2f}"], "TEST last cycle")
    print(f"\n>>> B. ALL TEST CYCLES ({len(t):,} rows)")
    for th in (0.50, a):
        print_metrics(r.test_metrics[f"all_cycles@{th:.2f}"], "TEST all cycles")

    wrong = tl[tl.predicted_failure != tl.failure_within_30]
    print(f"\nTest engines misclassified at their last cycle (threshold {a}):")
    print(wrong.round(3).to_string(index=False) if len(wrong) else "none")
    print("\nTest alert levels at last cycle:",
          tl.alert.value_counts().reindex(["GREEN", "YELLOW", "RED"], fill_value=0).to_dict())

    banner("11. SUMMARY")
    rows = [(f"validation (rows)", m) for m in r.metrics.values()] + \
           [(f"test {k.split('@')[0].replace('_', ' ')}", m) for k, m in r.test_metrics.items()]
    print(f"{'set':<20}{'thr':>6}{'prec':>8}{'recall':>8}{'F1':>8}{'AUC':>8}{'TN':>7}{'FP':>6}{'FN':>6}{'TP':>6}")
    for name, m in rows:
        print(f"{name:<20}{m['threshold']:>6.2f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
              f"{m['f1']:>8.4f}{m['roc_auc']:>8.4f}{m['tn']:>7}{m['fp']:>6}{m['fn']:>6}{m['tp']:>6}")

    # ---- Save artefacts --------------------------------------------------
    v.to_csv(OUT / "validation_predictions.csv", index=False)
    t.to_csv(OUT / "test_predictions_all_cycles.csv", index=False)
    tl.to_csv(OUT / "test_predictions_last_cycle.csv", index=False)
    pd.DataFrame([{"set": n, **{k: m[k] for k in ["threshold", "precision", "recall", "f1",
                                                  "roc_auc", "tn", "fp", "fn", "tp"]}}
                  for n, m in rows]).round(4).to_csv(OUT / "metrics_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, key in zip(axes[:2], [f"last_cycle@{a:.2f}", f"all_cycles@{a:.2f}"]):
        ConfusionMatrixDisplay(r.test_metrics[key]["confusion_matrix"],
                               display_labels=["Normal", "Fail<=30"]).plot(
            ax=ax, colorbar=False, cmap="Oranges")
        ax.set_title(f"TEST {key.split('@')[0].replace('_', ' ')} @ {a:.2f}")
    for frame, key, label in [(tl, "last_cycle@0.50", "last cycle"), (t, "all_cycles@0.50", "all cycles")]:
        RocCurveDisplay.from_predictions(frame.failure_within_30, frame.failure_probability, ax=axes[2],
                                         name=f"{label} (AUC {r.test_metrics[key]['roc_auc']:.4f})")
    axes[2].set_title("TEST ROC")
    fig.tight_layout()
    fig.savefig(OUT / "test_evaluation.png", dpi=110)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (name, m) in zip(axes[:2], r.metrics.items()):
        ConfusionMatrixDisplay(m["confusion_matrix"], display_labels=["Normal", "Fail<=30"]).plot(
            ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"Confusion matrix @ {m['threshold']:.2f}")
    RocCurveDisplay.from_predictions(r.y_val, r.y_prob, ax=axes[2])
    axes[2].set_title(f"ROC (AUC = {r.metrics['default_0.50']['roc_auc']:.4f})")
    fig.tight_layout()
    fig.savefig(OUT / "evaluation.png", dpi=110)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for e in va_eng[:6]:
        h = v[v.engine_id == e]
        ax.plot(h["RUL"], h["failure_probability"], label=f"engine {e}")
    ax.axhline(P.ALERT_THRESHOLD, ls="--", c="red", label="RED threshold 0.30")
    ax.axhline(P.ALERT_THRESHOLD * P.WARNING_FACTOR, ls=":", c="orange", label="YELLOW 0.18")
    ax.axvline(30, c="grey", lw=0.8)
    ax.invert_xaxis()
    ax.set_xlabel("Remaining useful life (cycles)  →  failure")
    ax.set_ylabel("P(failure within 30)")
    ax.set_title("Failure probability for validation engines")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "risk_trajectories.png", dpi=110)
    print(f"\nSaved to {OUT}:")
    for f in sorted(OUT.iterdir()):
        print("  ", f.name)


if __name__ == "__main__":
    main()
