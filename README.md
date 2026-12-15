# SIEVE: Windows Security Event Log Intrusion Detection Using Session-Aware Machine Learning and Explainable AI

Final Year Project, BSc (Hons) Computer Science (Cybersecurity), Asia Pacific University of Technology & Innovation (APU)
Author: Chin Bo Ze (TP071139). Supervisor: Dr. Julia Juremi.

SIEVE rebuilds Windows host logs (Sysmon and Security events) into process-tree sessions, scores every session with
two Random Forest models (the session model B and the per-process model M6, combined as AND-M6), explains each alert
with SHAP and MITRE ATT&CK, ranks alerts from P1 to P4, and shows them in a Streamlit web interface.

This folder holds the **final version** of the code only: the data pipeline, the final models, the final evaluation
and the SIEVE interface with its trained model bundle.

---

## 1. Dataset

**AInception SL300** (variants 2, 4, 5, 6, 7, 8, 9 and 10, files `SL300_variant_<n>.zip`, about 111 GB in total)

- Link: **https://doi.org/10.5281/zenodo.17659656** (Zenodo record https://zenodo.org/records/17659656)
- Citation: The AInception Consortium (2025). *The AInception Dataset* (Version 1). Zenodo. https://doi.org/10.5281/zenodo.17659656
- Licence: CC BY 4.0

The dataset is not included because of its size. To download it and check every file against the MD5 published on Zenodo:

```
python 01_dataset_analysis/get_dataset.py                 # all eight variants (about 111 GB)
python 01_dataset_analysis/get_dataset.py --variants 10    # variant 10 only (about 15 GB)
python 01_dataset_analysis/get_dataset.py --check          # check files already downloaded
```

The files are saved to the folder named in the environment variable `AINCEPTION_DIR`, otherwise to a folder named
`AInception` next to this project folder. Set `AINCEPTION_DIR` to the same folder before running the pipeline.

**The dataset is not needed to run the interface** (section 2). It is only needed to rebuild the models (section 3)
and for the REPLAY view.

---

## 2. Running the SIEVE interface

Requirements: Windows 10/11 (also works on Linux and macOS), **Python 3.12**, about 1 GB of free disk space.
The trained models are already included (`06_models/gui/bundle/demo_bundle_D.joblib`), so nothing is trained here.

**Windows PowerShell** (run from this folder):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_gui.txt
cd 06_models
..\.venv\Scripts\python.exe -m streamlit run gui\app.py
```

**Linux / macOS**:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements_gui.txt
cd 06_models
../.venv/bin/python -m streamlit run gui/app.py
```

The interface opens in the web browser at `http://localhost:8501`. Stop it with Ctrl + C in the terminal.
Everything runs on the local machine. The interface must be started from the `06_models` folder.

### Using the interface

1. **Import Logs** page: enter the folder that holds the Winlogbeat export (`.ndjson` / `.json`, Sysmon and Security
   events, ECS format) or upload the files, then enter the **warm-up end date and time**. Sessions that start before this
   time are treated as the machine's normal activity and never raise an alert. Press **Run detection**.
2. **Alert Console**: alerts ranked from P1 to P4 with their confidence tier (HIGH = both models, MEDIUM = session
   model only, LOW = process model only) and ATT&CK severity. Click an alert to open its **evidence card**
   (process tree, SHAP reasons, ATT&CK tactics, AI-assisted summary, analyst decision, JSON export).
3. **Host Timeline**: every alert of one host in time order, to follow a multi-stage attack.
4. **Model Card**: how the models were built, their evaluation results, the severity table and the priority matrix.

### Sample log for a quick test

`sample_logs/demo_attack12/winlogbeat-20261119.ndjson` (74 MB) is the Winlogbeat export of the Windows 10 VM used for
the system demonstration in the report. It contains three malicious scenarios run after the warm-up period
(discovery, PowerShell execution with stealth flags, and defence impairment).

1. Open **Import Logs** and enter the folder `sample_logs/demo_attack12` (full path), or upload the file.
2. Set the warm-up end to **10/12/2026** at **17:23** (UTC+8).
3. Press **Run detection**, then **Open Alert Console**.

Expected result: 35,542 events read, 950 sessions (938 warm-up) and 3 alerts, which are
P1 HIGH Stealth and Execution (B 0.450, M6 0.420), P1 HIGH Defense Impairment (B 0.480, M6 0.580) and
P3 MEDIUM Discovery (B 0.500, M6 0.010).

The **REPLAY** view (held-out test data of the dataset) needs `SL300_variant_10.zip` and the pipeline cache
`06_models/cache/pt.pkl` from section 3. Without them the interface shows a message and all other pages still work.

### AI-assisted summary (optional)

The summary uses Google Gemini when the environment variable `GEMINI_API_KEY` is set. Without a key, the evidence card
shows a fixed text summary built from the same facts, so the interface works fully offline. Only placeholder facts are
sent (no host, account, process or command text). No key is included with this code. A free key can be created in
Google AI Studio (https://aistudio.google.com/apikey). To set a key for one session without showing it on screen:

```powershell
$s = Read-Host "Paste Gemini key" -AsSecureString; $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s)); Remove-Variable s
# ... start the interface ...
Remove-Item Env:GEMINI_API_KEY
```

The key is read only from the environment and is never written to a file.

---

## 3. Rebuilding the models from the dataset (optional)

Needs the full dataset, Python 3.12, `pip install -r requirements_pipeline.txt`, about 16 GB of RAM and many hours.
Set `AINCEPTION_DIR` first. Run the steps in this order, for every variant v in 2 4 5 6 7 8 9 10.

| Step | Command | Output |
|---|---|---|
| 1. Extraction | `python 02_extract/extract_v9.py <v> benign` and `python 02_extract/extract_v9.py <v> attack` | `03_tables/v<v>/` |
| 2. Labels and sessions | `python 04_labels/label_v9.py <v>` | `04_labels/out/v<v>/` |
| 3. Session features | `python 05_features/features_v9.py <v>` | `05_features/out/v<v>/` |
| 4. Model inputs | in `06_models`: `python events_v9.py <v>` and `python train_r18.py build <v>`, then once `python exposure_windows.py` | `06_models/cache/` |
| 5. Inner-fold model fits | in `06_models`: `python train_r8.py fit` (session model B), `python train_r15.py fit` (process model M6), `python train_r18.py fit` (per-event baseline). Each call works for a time budget, so repeat it until `status` reports nothing left | `06_models/runs/pt/` |
| 6. Final thresholds | `python t1_freeze.py` | `runs/pt/t1/frozen_thresholds.json` |
| 7. Final evaluation (leave-one-group-out, four held-out user groups) | `python t1_test.py` | `review/t1/` |
| 8. Interface model bundle | `python gui/build_bundle.py` | `gui/bundle/` |

Each script describes its inputs and outputs at the top of the file. Every script also has a `--smoke` option where
available, which runs a very small code test without producing results.

`P3_SHA256.txt` lists the SHA-256 of the frozen inputs and results. The scripts and the interface check these values
before they use a file (for example, `t1_test.py` refuses to run if `frozen_thresholds.json` does not match).

Note on file names: the training scripts keep the numbers of the development rounds in which they were written
(`train_r8.py`, `train_r15.py` and so on). The final steps import the functions of the earlier scripts in a fixed
chain (`train_v9.py` → `train_r7.py` → … → `train_r23.py`), so all files of that chain are needed even where only
some of their functions are used by the final model.

---

## 4. Folder contents

| Folder / file | Contents |
|---|---|
| `01_dataset_analysis/get_dataset.py` | downloads the dataset from Zenodo and checks the MD5 values |
| `02_extract/extract_v9.py` | extracts process, activity and logon records from each dataset variant |
| `04_labels/label_v9.py` | evidence-based labels and process-tree sessions |
| `05_features/features_v9.py` | session features |
| `06_models/v9data.py`, `v9enc.py`, `v9mask.py`, `v9kind.py`, `events_v9.py`, `exposure_windows.py` | data loading, encoding and model inputs |
| `06_models/train_v9.py`, `train_r*.py` | model training engine and the final training chain |
| `06_models/t1_freeze.py`, `t1_test.py` | final thresholds and final evaluation |
| `06_models/review/` | final evaluation results read by the Model Card (T1 metrics, SHAP feature-group shares, feature glossary) |
| `06_models/gui/` | the SIEVE interface (`app.py` and `app_*.py`), log importer (`importer.py`), explanations and priorities (`explain.py`, `attack_map.py`, `indicator_ref.json`), AI-assisted summary (`llm_*.py`, prompts, `llm_config.json`) |
| `06_models/gui/bundle/` | the trained model bundle used by the interface (models, thresholds, calibrator) |
| `06_models/gui/static/fonts/` | interface fonts (SIL Open Font Licence, see the licence files) |
| `06_models/P3_SHA256.txt` | SHA-256 of the frozen files |
| `sample_logs/demo_attack12/` | sample Winlogbeat log of the demonstration VM (section 2) |
| `requirements_gui.txt` | package versions for the interface |
| `requirements_pipeline.txt` | package versions for the pipeline (section 3) |

Folders created when the code runs (not included): `03_tables/`, `04_labels/out/`, `05_features/out/`,
`06_models/cache/`, `06_models/runs/`, `06_models/gui/cache/` (imported logs) and `06_models/gui/demo_state/`
(analyst decisions).
