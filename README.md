# Turbofan Predictive Maintenance (NASA C-MAPSS FD001)

Predict whether a turbofan engine will **fail within the next 30 operating cycles** from its sensor history, and turn that prediction into a simple **GREEN / YELLOW / RED maintenance alert**.

The project uses the NASA C-MAPSS **FD001** dataset (100 run-to-failure training engines, 100 test engines), rolling-window sensor features and a **Random Forest classifier**. Results are checked on held-out training engines and on the official test set (`test_FD001.txt` + `RUL_FD001.txt`). An interactive **ipywidgets alert monitor** lets you replay any engine cycle by cycle.

| | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Test set, last cycle per engine @ 0.30 alert threshold** | 0.750 | **0.960** | 0.842 | 0.980 |
| Validation (20 held-out engines) @ 0.30 | 0.667 | 0.976 | 0.792 | 0.992 |

---

## Contents
1. [How it works](#how-it-works)
2. [Results](#results)
3. [Key findings and trade-offs](#key-findings-and-trade-offs)
4. [Quick start](#quick-start)
5. [Interactive alert monitor](#interactive-alert-monitor)
6. [Repository structure](#repository-structure)
7. [Limitations and next steps](#limitations-and-next-steps)
8. [Data source](#data-source)

---

## How it works

### 1. Data and target
Each row of `train_FD001.txt` is one operating cycle of one engine: `engine_id`, `cycle`, 3 operational settings and 21 sensor readings. Training engines run until they fail, so for every row:

```
RUL               = max_cycle(engine) - cycle         # remaining useful life
failure_within_30 = 1 if RUL <= 30 else 0             # binary target
```

20,631 rows from 100 engines. 15.0% of rows are positive (within 30 cycles of failure).

### 2. Feature engineering
- **Active sensors.** Sensors with standard deviation `<= 1e-6` carry no information and are dropped. 6 are dropped (`sensor_1, 5, 10, 16, 18, 19`) and **15 are kept**: sensors 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21.
- **Rolling window = 5.** For each engine separately, a trailing 5-cycle **mean** and **std** is computed for every active sensor. The window only looks at the current and earlier cycles, so there is no look-ahead. The first cycle's std is set to 0.
- **Model inputs:** 45 features (15 raw readings + 15 rolling means + 15 rolling stds).

### 3. Engine-grouped splitting
Rows from the same engine are strongly correlated. A random row split would leak each engine's degradation pattern into validation. Instead the split is **by engine** with `GroupShuffleSplit(test_size=0.20, random_state=42)`:

- train: 80 engines / 16,561 rows
- validation: 20 engines / 4,070 rows
- engine overlap: 0

### 4. Model
```python
RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=3,
                       class_weight="balanced", random_state=42, n_jobs=-1)
```
`class_weight="balanced"` compensates for the 85 / 15 class imbalance.

### 5. Test-set evaluation
Test engines stop **before** failure. Line *i* of `RUL_FD001.txt` is the true RUL of engine *i* at its last recorded cycle, so the true label of every test row is:

```
RUL = RUL_FD001[engine] + (last_test_cycle(engine) - cycle)
failure_within_30 = RUL <= 30
```

The model is scored two ways:
- **Last cycle per engine** (100 samples). This is the standard C-MAPSS benchmark question: "given everything seen so far, is this engine within 30 cycles of failure?"
- **All test cycles** (13,096 rows). This scores every cycle of every test engine; only 2.5% of rows are positive.

### 6. Alert threshold = 0.30
The model outputs a probability of failure within 30 cycles. Missing a failure is far more costly than an extra inspection, so the alert threshold is lowered from the default 0.50 to **0.30**:

| Alert | Risk | Action |
|---|---|---|
| 🟢 GREEN | p < 0.18 | Continue normal operation |
| 🟡 YELLOW | 0.18 ≤ p < 0.30 | Monitor closely, inspect at next maintenance window |
| 🔴 RED | p ≥ 0.30 | Schedule preventive maintenance now |

The YELLOW band starts at `0.6 × threshold`.

---

## Results

All numbers come from `python run_pipeline.py` and are saved in [`outputs/metrics_summary.csv`](outputs/metrics_summary.csv). FP = false alarms, FN = missed failures.

| Evaluation set | Threshold | Precision | Recall | F1 | ROC-AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| Validation (rows) | 0.50 | 0.7806 | 0.9581 | 0.8602 | 0.9918 | 3283 | 167 | 26 | 594 |
| Validation (rows) | **0.30** | 0.6670 | 0.9758 | 0.7924 | 0.9918 | 3148 | 302 | 15 | 605 |
| Test, last cycle per engine | 0.50 | 0.9524 | 0.8000 | 0.8696 | 0.9803 | 74 | 1 | 5 | 20 |
| Test, last cycle per engine | **0.30** | 0.7500 | 0.9600 | 0.8421 | 0.9803 | 67 | 8 | 1 | 24 |
| Test, all cycles | 0.50 | 0.6450 | 0.7771 | 0.7049 | 0.9915 | 12622 | 142 | 74 | 258 |
| Test, all cycles | **0.30** | 0.4991 | 0.8795 | 0.6369 | 0.9915 | 12471 | 293 | 40 | 292 |

**Validation:** confusion matrices at 0.50 and 0.30, and the ROC curve.
![Validation evaluation](outputs/evaluation.png)

**Test set:** confusion matrices at 0.30 (last cycle / all cycles) and ROC curves.
![Test evaluation](outputs/test_evaluation.png)

**Failure risk over time** for six validation engines, plotted against remaining life.
![Risk trajectories](outputs/risk_trajectories.png)

---

## Key findings and trade-offs

- **The model generalises to unseen engines.** Test ROC-AUC is 0.98 to 0.99, the same level as validation.
- **0.30 trades extra inspections for fewer missed failures.** On the test set (last cycle), lowering the threshold from 0.50 to 0.30 cuts missed failures from **5 to 1** and catches 24 of 25 engines that are close to failure. The cost is false alarms rising from 1 to 8.
- **Many false alarms are near misses.** Of the 8 test false alarms at 0.30, 3 engines are only 34 to 38 cycles from failure. That is a few cycles outside the 30-cycle window, which is useful early warning rather than noise.
- **Confidence separates real alarms from false ones.** Engines within about 10 cycles of failure score 0.99 to 1.00. The 5 clear false alarms (RUL > 40) all score only 0.32 to 0.46. A single higher threshold would not fix this, though, because some genuine alerts also score around 0.32 to 0.43.
- **Typical warning lead time is about 40 cycles.** On validation engines the first RED alert fires a median of 40 cycles before failure.
- **The model relies on trends.** The most important features are rolling means (sensors 4, 11, 3, 20, 15), not single raw readings.
- **Precision is lower on the all-cycles view** (about 0.50 at 0.30). Positives are rare there (2.5%), so the same false-alarm rate costs more precision.

---

## Quick start

Requires **Python 3.10+** (tested with 3.12). Commands are for Windows PowerShell; on macOS/Linux use `source .venv/bin/activate` and `python3`.

```powershell
git clone https://github.com/OmWaghmare31/Turbofan-Predictive-Maintenance.git
cd Turbofan-Predictive-Maintenance

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run the full pipeline
```powershell
python run_pipeline.py
```
This prints every stage: data checks, target counts, active sensors, features, split, validation metrics, feature importances, the alert snapshot, test-set metrics and a summary table. It writes to `outputs/`:

| File | Content |
|---|---|
| `metrics_summary.csv` | All metrics in the results table |
| `evaluation.png`, `test_evaluation.png`, `risk_trajectories.png` | Charts shown above |
| `validation_predictions.csv`, `test_predictions_last_cycle.csv`, `test_predictions_all_cycles.csv` | Per-row probabilities and alerts (regenerated each run, not committed) |

Results are deterministic (`random_state=42`).

### Open the notebook
```powershell
jupyter notebook FD001_Pipeline.ipynb
```
Run all cells from the repository root. A read-only copy with all outputs is in [`outputs/FD001_Pipeline.html`](outputs/FD001_Pipeline.html).

To regenerate the notebook and its HTML export:
```powershell
python tools/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.store_widget_state=True FD001_Pipeline.ipynb
jupyter nbconvert --to html FD001_Pipeline.ipynb --output-dir outputs
```

---

## Interactive alert monitor

The last section of `FD001_Pipeline.ipynb` is an ipywidgets dashboard:

- **Data toggle:** *Validation* (20 held-out training engines, run to failure) or *Test* (100 engines from `test_FD001.txt`).
- **Engine dropdown** and **cycle slider:** replay any engine's sensor stream cycle by cycle.
- **Alert card:** failure risk, GREEN / YELLOW / RED status, recommended action and the ground truth (true RUL and label).
- **Risk chart:** the engine's risk over time with the RED (0.30) and YELLOW (0.18) lines, the true RUL = 30 point and the selected cycle.

Example: validation engine 1 shows GREEN at cycle 50 (risk 0.0%, true RUL 142) and RED at cycle 185 (risk 100%, true RUL 7).

> The widgets need a running Jupyter kernel. On GitHub and in the HTML export they appear as a static snapshot.

---

## Repository structure

```
Turbofan-Predictive-Maintenance/
├── README.md
├── requirements.txt
├── .gitignore
├── run_pipeline.py           # end-to-end run: prints all results, writes outputs/
├── FD001_Pipeline.ipynb      # step-by-step notebook + interactive alert monitor
├── src/
│   └── fd001_pipeline.py     # loading, targets, features, split, model, evaluation, alerts
├── tools/
│   └── build_notebook.py     # regenerates FD001_Pipeline.ipynb from source
├── data/
│   ├── train_FD001.txt       # 100 run-to-failure training engines
│   ├── test_FD001.txt        # 100 test engines (stop before failure)
│   ├── RUL_FD001.txt         # true RUL at each test engine's last cycle
│   └── readme.txt            # NASA's original dataset description
└── outputs/
    ├── metrics_summary.csv
    ├── evaluation.png
    ├── test_evaluation.png
    ├── risk_trajectories.png
    └── FD001_Pipeline.html   # executed notebook, viewable without Jupyter
```

---

## Limitations and next steps

- The data is simulated (C-MAPSS) and covers a single operating condition and fault mode (FD001). FD002 to FD004 add more operating conditions and fault modes.
- The 30-cycle horizon and the 0.30 threshold are fixed design choices. A cost-based threshold would need real maintenance and failure costs.
- Risk can flicker around the threshold from cycle to cycle. Requiring 2 to 3 consecutive RED readings, or smoothing the risk, would likely reduce isolated false alarms.
- The model is trained on 80 engines so that validation stays honest. For deployment it could be retrained on all 100 training engines.
- Only Random Forest is used. Gradient boosting, or a regression model on RUL, would be natural comparisons.

---

## Data source

NASA Prognostics Center of Excellence: **Turbofan Engine Degradation Simulation Data Set (C-MAPSS)**, subset FD001.
A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", *PHM 2008*.
The files in `data/` are unchanged copies from NASA's `CMAPSSData.zip` (https://data.nasa.gov/docs/legacy/CMAPSSData.zip).
