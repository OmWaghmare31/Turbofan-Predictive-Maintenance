"""Generate FD001_Pipeline.ipynb (clean, local, runnable top to bottom)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# NASA C-MAPSS FD001 — Predictive Maintenance Pipeline\n\n"
       "Predict whether an engine fails within the next **30 cycles**.\n\n"
       "Load `train_FD001.txt` → `RUL = max_cycle - cycle`, `failure_within_30 = RUL <= 30` → "
       "rolling-5 mean/std on active sensors (std > 1e-6) → GroupShuffleSplit by `engine_id` "
       "(test_size=0.20, random_state=42) → RandomForest → validation metrics → test_FD001 evaluation "
       "→ ipywidgets alert monitor "
       "(threshold 0.30).\n\nThe logic lives in `src/fd001_pipeline.py`."),
    code("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd() / 'src'))\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from IPython.display import display\n"
         "import fd001_pipeline as P\n"
         "pd.set_option('display.width', 140)"),
    md("## 1. Load data and build targets"),
    code("df = P.add_targets(P.load_data())\n"
         "print('Shape:', df[P.COLUMNS].shape, '| engines:', df.engine_id.nunique(), "
         "'| missing:', int(df.isna().sum().sum()))\n"
         "display(df.loc[df.engine_id == 1, ['engine_id','cycle','max_cycle','RUL','failure_within_30']].tail(33).head(5))\n"
         "print(df.failure_within_30.value_counts().rename({0:'normal',1:'fail<=30'}))"),
    md("## 2. Active sensors (std > 1e-6) and rolling-window features"),
    code("sensors, stds = P.active_sensors(df)\n"
         "print('Active sensors:', sensors)\n"
         "print('Dropped:', {c: f'{stds[c]:.1e}' for c in P.SENSOR_COLS if c not in sensors})\n"
         "df, rolling_cols = P.add_rolling_features(df, sensors)\n"
         "feature_cols = sensors + rolling_cols\n"
         "print('Features:', len(feature_cols))\n"
         "df.loc[df.engine_id == 1, ['cycle','sensor_11','sensor_11_mean_5','sensor_11_std_5']].head(6)"),
    md("## 3. Split by engine, train RandomForest"),
    code("train_idx, val_idx = P.split_by_engine(df, feature_cols)\n"
         "tr_e, va_e = set(df.loc[train_idx,'engine_id']), set(df.loc[val_idx,'engine_id'])\n"
         "print(f'Train: {len(train_idx)} rows / {len(tr_e)} engines | Val: {len(val_idx)} rows / {len(va_e)} engines | overlap: {len(tr_e & va_e)}')\n"
         "from sklearn.ensemble import RandomForestClassifier\n"
         "model = RandomForestClassifier(**P.RF_PARAMS).fit(df.loc[train_idx, feature_cols], df.loc[train_idx, 'failure_within_30'])\n"
         "y_val = df.loc[val_idx, 'failure_within_30']\n"
         "y_prob = model.predict_proba(df.loc[val_idx, feature_cols])[:, 1]\n"
         "model"),
    md("## 4. Evaluation (held-out engines)"),
    code("from sklearn.metrics import ConfusionMatrixDisplay\n"
         "rows = []\n"
         "fig, axes = plt.subplots(1, 2, figsize=(10, 4))\n"
         "for ax, t in zip(axes, [0.50, P.ALERT_THRESHOLD]):\n"
         "    m = P.evaluate(y_val, y_prob, t)\n"
         "    rows.append({k: m[k] for k in ['threshold','precision','recall','f1','roc_auc','tn','fp','fn','tp']})\n"
         "    print(f'===== threshold {t:.2f} =====')\n"
         "    print(m['report'])\n"
         "    print('Confusion matrix:\\n', m['confusion_matrix'], '\\n')\n"
         "    ConfusionMatrixDisplay(m['confusion_matrix'], display_labels=['Normal','Fail<=30']).plot(ax=ax, colorbar=False, cmap='Blues')\n"
         "    ax.set_title(f'Threshold {t:.2f}')\n"
         "plt.tight_layout(); plt.show()\n"
         "pd.DataFrame(rows).round(4)"),
    md("## 5. Test-set evaluation (test_FD001.txt + RUL_FD001.txt)\n\n"
       "Test engines stop before failure. `RUL_FD001.txt` line *i* is engine *i*'s true RUL at its last "
       "observed cycle, so for every test row: **RUL = RUL_FD001[engine] + (last_test_cycle − cycle)**, "
       "and `failure_within_30 = RUL <= 30`. The same trained model, sensor list and rolling features are used.\n\n"
       "Two views: **last cycle per engine** (standard C-MAPSS benchmark, 100 samples) and **all test cycles**."),
    code("test_all, test_last, test_metrics = P.evaluate_test(model, sensors, feature_cols)\n"
         "print(f'Test rows: {len(test_all)} | engines: {test_all.engine_id.nunique()}')\n"
         "print(f'Positives at last cycle: {test_last.failure_within_30.sum()} / {len(test_last)} engines')\n"
         "print(f'Positives over all cycles: {test_all.failure_within_30.sum()} / {len(test_all)} rows')\n"
         "test_last.head(8).round(3)"),
    code("fig, axes = plt.subplots(1, 4, figsize=(18, 4))\n"
         "rows = []\n"
         "for ax, key in zip(axes, ['last_cycle@0.50', 'last_cycle@0.30', 'all_cycles@0.50', 'all_cycles@0.30']):\n"
         "    m = test_metrics[key]\n"
         "    rows.append({'view': key.split('@')[0], **{k: m[k] for k in ['threshold','precision','recall','f1','roc_auc','tn','fp','fn','tp']}})\n"
         "    print(f'===== TEST {key} =====')\n"
         "    print(m['report'])\n"
         "    print('Confusion matrix:\\n', m['confusion_matrix'], '\\n')\n"
         "    ConfusionMatrixDisplay(m['confusion_matrix'], display_labels=['Normal','Fail<=30']).plot(ax=ax, colorbar=False, cmap='Oranges')\n"
         "    ax.set_title(f\"TEST {key.replace('_', ' ')}\")\n"
         "plt.tight_layout(); plt.show()\n"
         "pd.DataFrame(rows).round(4)"),
    code("print('Test engines misclassified at their last cycle (threshold 0.30):')\n"
         "test_last[test_last.predicted_failure != test_last.failure_within_30].round(3)"),
    md("## 6. Alert monitor (ipywidgets, threshold = 0.30)\n\n"
       "🔴 RED: p ≥ 0.30 · 🟡 YELLOW: 0.18 ≤ p < 0.30 · 🟢 GREEN: p < 0.18. "
       "Choose the validation or test engines, pick an engine, and move the cycle slider to replay its sensor stream."),
    code("""import ipywidgets as widgets
from IPython.display import HTML, clear_output

THRESHOLD = P.ALERT_THRESHOLD
val = df.loc[val_idx, ['engine_id', 'cycle', 'RUL', 'failure_within_30']].copy()
val['p'] = y_prob
val['alert'] = val['p'].map(lambda p: P.alert_level(p, THRESHOLD))
tst = test_all.rename(columns={'failure_probability': 'p'})
SOURCES = {'Validation (train_FD001 held-out)': val, 'Test (test_FD001)': tst}
COLORS = {'GREEN': '#2e7d32', 'YELLOW': '#f9a825', 'RED': '#c62828'}
ACTION = {'GREEN': 'Continue normal operation.',
          'YELLOW': 'Monitor closely; inspect at next maintenance window.',
          'RED': 'Schedule preventive maintenance now.'}

source_tb = widgets.ToggleButtons(options=list(SOURCES), description='Data:')
engine_dd = widgets.Dropdown(options=sorted(val.engine_id.unique()), description='Engine:')
cycle_sl = widgets.IntSlider(description='Cycle:', continuous_update=False, layout=widgets.Layout(width='500px'))
out = widgets.Output()

def frame():
    return SOURCES[source_tb.value]

def sync_engines(*_):
    # The engine id may stay the same across sources (both lists contain engine 1),
    # in which case the dropdown fires no change event: resync and redraw explicitly.
    engine_dd.unobserve(on_engine, names='value')
    engine_dd.options = sorted(frame().engine_id.unique())
    engine_dd.observe(on_engine, names='value')
    on_engine()

def on_engine(*_):
    sync_slider(); render()

def sync_slider(*_):
    h = frame()[frame().engine_id == engine_dd.value]
    cycle_sl.unobserve(render, names='value')   # avoid redraws while min/max/value change
    cycle_sl.max = max(int(h.cycle.max()), cycle_sl.min)
    cycle_sl.min = int(h.cycle.min())
    cycle_sl.value = int(h.cycle.max())
    cycle_sl.observe(render, names='value')

def render(*_):
    h = frame()[frame().engine_id == engine_dd.value]
    row = h[h.cycle <= cycle_sl.value].iloc[-1]   # latest observed cycle at/below slider
    with out:
        clear_output(wait=True)
        a = row.alert
        display(HTML(
            f"<div style='font-family:sans-serif;border-left:8px solid {COLORS[a]};padding:8px 14px'>"
            f"<b>{source_tb.value.split()[0]} engine {int(row.engine_id)}</b> · cycle {int(row.cycle)} · "
            f"failure risk <b>{row.p:.1%}</b> (threshold {THRESHOLD:.0%})<br>"
            f"<span style='color:{COLORS[a]};font-size:1.3em;font-weight:bold'>{a}</span> — {ACTION[a]}<br>"
            f"<small>Ground truth: RUL = {int(row.RUL)} → failure_within_30 = {int(row.failure_within_30)}</small></div>"))
        fig, ax = plt.subplots(figsize=(9, 3))
        ax.plot(h.cycle, h.p, color='k', lw=1)
        ax.scatter(h.cycle, h.p, c=h.alert.map(COLORS), s=8)
        ax.axhline(THRESHOLD, ls='--', c=COLORS['RED']); ax.axhline(THRESHOLD * P.WARNING_FACTOR, ls=':', c=COLORS['YELLOW'])
        ax.axvline(h.cycle.max() + h.RUL.min() - 30, c='grey', lw=0.8, label='true RUL = 30')
        ax.axvline(cycle_sl.value, c='blue', lw=1.5, label='selected cycle')
        ax.set_xlabel('cycle'); ax.set_ylabel('P(fail ≤ 30)'); ax.set_ylim(-0.02, 1.02); ax.legend(loc='upper left', fontsize=8)
        plt.show()

source_tb.observe(sync_engines, names='value')
engine_dd.observe(on_engine, names='value')
cycle_sl.observe(render, names='value')
on_engine()
display(widgets.VBox([widgets.HTML('<h3>🏭 FD001 Predictive Maintenance Alert Monitor</h3>'),
                      source_tb, widgets.HBox([engine_dd, cycle_sl]), out]))"""),
    md("### Fleet snapshots\n\nLatest cycle of every engine, plus the true RUL when the first RED alert fired."),
    code("def fleet(frame):\n"
         "    latest = frame.sort_values('cycle').groupby('engine_id').tail(1).set_index('engine_id')\n"
         "    first_red = frame[frame.alert == 'RED'].groupby('engine_id').RUL.max().rename('RUL_at_first_RED')\n"
         "    snap = latest[['cycle','RUL','failure_within_30','p','alert']].join(first_red)\n"
         "    return snap.style.format({'p': '{:.1%}', 'RUL_at_first_RED': '{:.0f}'}, na_rep='-').map(\n"
         "        lambda a: f'background-color:{COLORS[a]};color:white' if a in COLORS else '', subset=['alert'])\n"
         "print('Validation engines (run to failure):')\n"
         "fleet(val)"),
    code("print('Test engines at their last observed cycle:', tst.groupby('engine_id').tail(1).alert.value_counts().to_dict())\n"
         "fleet(tst)"),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).resolve().parents[1] / "FD001_Pipeline.ipynb"
nbf.write(nb, out)
print("Wrote", out)
