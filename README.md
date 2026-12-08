# Continuing-Education Contact Scoring

Predictive contact scoring for seminar and congress marketing — a supply-chain
view of demand. The app scores an entire contact database against a new event,
ranks contacts by booking probability, segments them into ABC tiers, and shows
what drives each score.

This repository is the consolidated, repaired version of the two earlier
implementations (seminar-marketing agent and supply-chain revision). Both
original failures are fixed at the root, and the two codebases are now one.

---

## 1. What was broken — and why

| Symptom | Root cause | Fix |
|---|---|---|
| `Training failed: 'contact_id'` when training the marketing version | `pipeline/data_loader.py` built its column map backwards: `CONTACT_COLUMNS = {"id": "contact_id"}` renamed the contacts' ID column **to `id`**, while `model/trainer.py` merged on `contact_id`. The column no longer existed, so pandas raised `KeyError: 'contact_id'`. It was never a problem with your data. | One canonical schema (`pipeline/schema.py`). Every table is normalised so that the ID column is always called `contact_id`; the join key is a separate, stable `id_key`. Both files are mapped through the same schema, so a rename cannot disconnect them. |
| Uploading the new data still produced a useless model | The uploaded contacts (`C001…C010`) and bookings (`C0001…C0500`) share **no literal IDs**. A plain join returned zero rows, features became `NaN`, and any error surfaced as a cryptic pandas message. | IDs are compared through a normalised key (`C001` → `C1`, `C0001` → `C1`). Before training, the app reports how many booking rows actually link. Below 50 % coverage training stops with an explanation instead of producing a junk model. |
| `ModuleNotFoundError: No module named 'config'` on **Train / Evaluate** in the supply-chain version | That repository contained **no `config.py` at all**, while `app/pages/3_Evaluate_Model.py` did `from config import MODEL_PATH, COST_PER_CONTACT_EUR` at import time. The page crashed before rendering anything — which is why it failed "without even uploading data". | `config.py` exists, holds every constant the pages import, and each page bootstraps the repository root on `sys.path` before importing. |
| Other latent failures in the second version | `BUFFER_PERCENT`, `RECENCY_MAX_DAYS`, `EVAL_K_FRACTIONS`, `ABC_THRESHOLDS`, `FEATURES` were referenced but never defined; `feature_engineer` had an operator-precedence bug that made `topic_overlap` constant `1`; `report['positive_rate']` was consumed by the UI but never produced; SHAP was a hard dependency. | All constants defined; feature logic rewritten and unit-tested; every UI metric produced by the trainer; exact TreeSHAP is read straight from the booster, so `shap` is optional. |

Verified locally on the bundled data: **2,553 booking rows, 500 contacts,
holdout AUC 0.719, PR-AUC 0.367** (RFM baseline 0.534, recency rule 0.565).

---

## 2. Quick start

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Open <http://localhost:8501>. On first use the app trains a baseline model from
the bundled sample data (≈2 s), so page ① is immediately usable.

Command line, without Streamlit:

```bash
python scripts/train_cli.py                      # train on data/synthetic_*.csv
python scripts/smoke_test.py                     # end-to-end check (exit code 0/1)
python scripts/smoke_test.py --contacts my_c.csv --bookings my_b.csv
```

### Deploy on Streamlit Community Cloud

1. Push this folder to a public GitHub repository.
2. <https://share.streamlit.io> → **New app** → select the repo.
3. Main file: `app/streamlit_app.py`.
4. Optional: **Advanced settings → Secrets** → `ANTHROPIC_API_KEY = "sk-ant-…"`.
5. Deploy. Python is detected from the code; no `runtime.txt` needed.

The trained artefact lives in `artifacts/model.pkl` (git-ignored). On Streamlit
Cloud the container filesystem is writable but ephemeral, so after a reboot the
app simply retrains the baseline on first use. If the folder is read-only the
artefact falls back to the system temp directory automatically.

---

## 3. Data you need

**Contacts** — one row per person (only `contact_id` is strictly required):

```
contact_id, name, email, job_title, industry, location,
last_booking_date, booking_count_12m, avg_booking_price
```

**Historical bookings** — one row per contact × event:

```
contact_id, event_topic, event_format, event_price, booked
```

Optional booking columns: `event_date`, `event_location`.

Rules enforced by the loader:

- `booked` accepts `1/0`, `yes/no`, `true/false`, `ja/nein`, `attended`; invalid
  rows are dropped and counted.
- Dates are parsed with `errors="coerce"`; prices and counts coerced to numbers.
- Duplicate contact IDs and rows without an ID are reported and removed.
- Column names are detected automatically (English, German and common CRM
  variants such as `Kundennummer`, `Branche`, `teilgenommen`). A manual override
  is available in `config.py` → `CONTACT_COLUMNS` / `BOOKING_COLUMNS`.
- **Both files must refer to the same people.** IDs are matched after
  normalisation (`C001` = `C0001` = `c-1`), not by fuzzy name matching.

> **A note on your uploaded pair.** `contacts_example new 1.csv` contains
> `top 10` contacts (`C001…C010`) while `synthetic_bookings new 1.csv` covers
> `C0001…C0500`. Only ~58 booking rows can be linked, so training now stops with
> a clear message instead of a `KeyError`. Either upload the contact database
> that covers all 500 bookers, or train on the bundled sample data first and then
> score the 10-contact file on page ① — scoring does not require overlap.

---

## 4. How the model works

Training rows are booking rows. Nine features, each an SCM concept:

| Feature | SCM analogue | Computed at training | Computed at scoring |
|---|---|---|---|
| `days_since_last_booking` | demand-signal recency | contact master + history | contact master (+ history fallback) |
| `booking_count_12m` | demand velocity | contact master | contact master |
| `price_distance_norm` | price-tier alignment | \|avg price − event price\| / event price | same |
| `topic_affinity` | product-family affinity | share of the contact's **other** bookings on this topic | share of the contact's history on this topic |
| `format_affinity` | channel familiarity | share of other bookings in this format | share of history in this format |
| `hist_booked_rate` | historical fill rate | conversion over the contact's **other** bookings | conversion over the stored history |
| `hist_n_bookings` | relationship depth | prior bookings (excluding this one) | bookings in stored history |
| `industry_match` | target-segment fit | audience ∩ industry (0 when unknown) | audience ∩ industry |
| `location_match` | geographic fit | 0 unless `event_location` is present | contact city = event city |

History features are **leave-one-out at training time**: a row never sees its own
outcome, so the holdout AUC is not inflated by target leakage. The per-contact
history table is stored inside the artefact and re-used at scoring time, which is
how a brand-new event can be scored for contacts the model knows.

Model: XGBoost (default) or LightGBM, `scale_pos_weight` set from the training
prevalence, stratified 80/20 holdout, fixed `random_state=42`. The artefact is a
`ModelBundle` (estimator + feature order + history + global rate + metrics), so
scoring can never silently reorder features.

**ABC tiers**: A = top 20 % of scores, B = next 30 %, C = bottom 50 %.
**Buffer**: the exported list is `TOP_N × 1.10` contacts.
**Explanations**: exact TreeSHAP via `booster.predict(pred_contribs=True)` /
`pred_contrib=True`; a labelled approximation is used only if both fail.

---

## 5. The three pages

| Page | What it does |
|---|---|
| 🏠 **Home** | Status of the model and data, the SCM-to-feature map, deployment notes, one-click baseline training. |
| 📊 **Upload & score** | Upload contacts, describe the event (form or free text), score, inspect ABC split and score distribution, download the ranked CSV, expand per-contact SHAP reasons. |
| 🧠 **Train model** | Upload contacts + bookings (or use the sample), see the join/column-mapping report **before** training, pick algorithm and holdout size, train, view AUC and feature importance. |
| 📈 **Evaluate model** | Retrains on a holdout split and compares against RFM and recency: cumulative-gain curve, ROC, precision@K, cost per booking, ABC split. |

---

## 6. Troubleshooting

| Message | Meaning | What to do |
|---|---|---|
| *Only N of M booking rows (x %) could be linked…* | The contacts file does not cover the booking IDs. | Upload the contact master that matches the bookings, or use the bundled sample. |
| *Only N booking rows link to the contact file — at least 40 are needed.* | Same cause, smaller file. | As above. |
| *The training data has X positive and Y negative rows.* | One outcome class is (nearly) absent. | Upload history with both attended and not-attended rows. |
| *Could not find the required column(s): …* | Headers were not recognised. | Rename the header to a documented name, or map it in `config.py`. The error lists the columns it saw. |
| *No model found* | Nothing trained yet. | Press **Train baseline model** on the home page, or train on page ②. Training on page ② replaces the artefact immediately. |
| *Column 'x' not found — using …* | Optional column missing. | Harmless; features that depend on it are weaker. |
| `ModuleNotFoundError: config` | Only possible if the app is started from outside the repository. | Run `streamlit run app/streamlit_app.py` from the repository root, or deploy with that path as the main file. |

---

## 7. Structure

```
seminar-contact-scoring/
├── app/
│   ├── streamlit_app.py            # home
│   ├── ui.py                       # upload reading, tables, status helpers
│   └── pages/
│       ├── 1_Upload_and_Score.py
│       ├── 2_Train_Model.py
│       └── 3_Evaluate_Model.py
├── agent/
│   └── llm_client.py               # optional Claude parsing + rule-based fallback
├── pipeline/
│   ├── schema.py                   # canonical schema, aliases, ID normalisation
│   ├── data_loader.py              # read → clean → validate (+ join diagnostics)
│   ├── history.py                  # per-contact booking history
│   ├── feature_engineer.py         # 9 features, identical in train & score
│   ├── scorer.py                   # scoring, ranking, ABC
│   ├── explainer.py                # exact TreeSHAP contributions
│   └── artifacts.py                # ModelBundle save/load/bootstrap
├── model/
│   ├── dataset.py                  # join + leave-one-out history features
│   ├── trainer.py                  # split, fit, holdout metrics
│   └── evaluator.py                # model vs RFM vs recency, lift, ROI
├── data/
│   ├── synthetic_contacts.csv      # 500 contacts (bundled demo)
│   ├── synthetic_bookings.csv      # 2,553 booking rows
│   └── events_example.json
├── scripts/
│   ├── train_cli.py
│   └── smoke_test.py
├── config.py
├── requirements.txt
└── .streamlit/config.toml
```

---

## 8. Tests performed before delivery

- `scripts/smoke_test.py`: loading, join, training, scoring, ABC, ranking,
  explanations and evaluation — all pass on the bundled data.
- Streamlit pages executed headlessly (`streamlit.testing.v1.AppTest`):
  all four render without exceptions; **Train model** and **Run evaluation**
  buttons were clicked and produced AUC 0.719 with populated tables.
- German / messy headers (`Kundennummer`, `Position`, `Branche`, `teilgenommen`,
  `C0001` vs `C001`) load and join correctly.
- The previously failing pairing (10 contacts vs 500-contact booking file) now
  raises an explanatory `DataError` instead of `KeyError`.

---

## 9. Honest limitations

- The bundled data is **synthetic**. AUC 0.719 reflects a latent per-contact
  propensity in the generator; real exports typically land between 0.65 and 0.80.
  Do not read business value into the sample numbers.
- Evaluation uses a single random holdout, not time-based cross-validation. With
  bookings that span years, a rolling-origin backtest is the stronger test and is
  the natural next step.
- One model per deployment: the event is encoded as features, not as a separate
  model per event. That keeps one artefact for all events, at the cost of not
  modelling event-specific interactions.
- `industry_match` and `location_match` are only as good as the audience/location
  you type on the score page, and the contact file's `industry`/`location` fields.
- Free-text parsing without `ANTHROPIC_API_KEY` is rule-based: it recognises the
  formats, prices and cities in the usual phrasings, not arbitrary prose.
