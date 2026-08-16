# Emerging Topic Detection (v0.5)

An unsupervised, multi-channel pipeline that detects **accelerating enterprise
topics** before they go mainstream, synthesises them into decision-grade briefs
with an LLM, and surfaces them in a **stateful Streamlit triage dashboard** for
analysts.

- **Cadence:** weekly batch job
- **Window:** 90-day rolling ($T-90 \rightarrow T-0$)
- **Partitioning:** processed in isolation per **Role** (CIO vs. CFO)
- **Channels (late fusion):** Inquiries, Gartner.com Search, Blogs & News, Social

---

## Architecture

```
load_corpus ─► time-bin ─► cluster PER CHANNEL ─► fuse topics across channels
                                                          │
                                                          ▼
                          12 weekly bins ─► per-channel Z-score ─► intent-weighted
                                        Global Signal Score ─► trigger (ceiling + EMA spike)
                                                          │
                                            triggered ────┤
                                                          ▼
                                   top-10 docs ─► LLM Signal Brief ─► SQLite ledger
                                                          │
                                                          ▼
                                            Streamlit triage dashboard
```

| Step | Module | What it does |
|------|--------|--------------|
| 1 | `emerging_topics/clustering.py` | **Late-fusion clustering.** BERTopic runs independently per `(role, channel)`; cluster centroids are matched across channels by cosine similarity. |
| 2 | `emerging_topics/signal_math.py` | **Signal math.** 12 weekly bins → per-channel z-score vs the trailing 11-week baseline → intent-weighted Global Signal Score → trigger. |
| 3 | `emerging_topics/llm_synthesis.py` | **LLM Signal Brief.** Forces a JSON brief from the top-10 representative docs. |
| 4 | `emerging_topics/ledger.py` | **Stateful ledger.** SQLite inbox + `check_trajectory()` (Sustained / Faded). |
| 5 | `app.py` | **Streamlit dashboard.** Filter, inbox/Kanban, brief cards, z-score charts, state actions. |

`emerging_topics/pipeline.py` orchestrates Steps 1–4; `emerging_topics/config.py`
holds every tunable in one auditable place; `emerging_topics/data.py` provides
ingestion + a synthetic corpus generator for local dev / the demo.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1) Run the weekly batch (lite mode — no heavy ML deps, no API key needed).
#    --simulate-followup appends a later run so trajectory badges populate.
python -m emerging_topics.pipeline --no-llm --simulate-followup

# 2) Launch the analyst dashboard.
streamlit run app.py
```

The dashboard also has a **“Run pipeline (demo)”** button in the sidebar, so you
can populate the ledger without touching the terminal.

### Running the strict BERTopic path

Install the optional heavy stack (see the commented block in `requirements.txt`),
then:

```bash
python -m emerging_topics.pipeline --bertopic
```

This uses the exact spec configuration:

- **Embeddings:** `BAAI/bge-m3` (or `Snowflake/arctic-embed-l-v2.0`)
- **UMAP:** `n_neighbors=10, n_components=5, min_dist=0.0, metric="cosine"`
- **HDBSCAN:** `min_cluster_size=10, min_samples=5, cluster_selection_method="leaf", metric="euclidean"`
- **Representation:** `CountVectorizer(ngram_range=(1,3))` + Maximal Marginal Relevance

---

## Signal math

**Z-score (channel normalisation):**

$$Z_{c,j} = \frac{x_{c,j} - \mu_{c,j}}{\sigma_{c,j}}$$

where $\mu_{c,j}, \sigma_{c,j}$ are the mean/std of the **previous 11 weeks** for
channel $c$, topic $j$.

**Global Signal Score (intent weighting):**

$$\text{GSS}_j = \sum_c w_c \cdot \max(Z_{c,j}, 0)$$

with $w$ = { Inquiries `1.0`, Gartner.com Search `0.6`, Blogs & News `0.3`, Social `0.1` }.

**Trigger** — flagged only if **both**:
1. current-week volume `<` **Mainstream Ceiling** (a share of the role's weekly volume), and
2. GSS spikes **> 200 %** over its historical **EMA**.

---

## `##KK` — inputs you must provide

Search the code for `##KK`. These mark the spots that need your input before a
production run:

- **`config.EMBEDDING_MODEL`** — the encoder to host (first run downloads weights).
- **`ANTHROPIC_API_KEY`** — env var enabling the live LLM Signal Brief (Step 3).
  Without it the pipeline emits a deterministic offline brief.
- **`config.LEDGER_DB_PATH`** — where the SQLite ledger lives (default: `data/`).
- **`data.load_corpus`** — replace the synthetic generator with your warehouse
  query returning `doc_id, role, channel, timestamp, text`.

---

## Ledger schema

`ledger` table (the triage inbox):

| Column | Notes |
|--------|-------|
| `Topic_ID` | primary key |
| `Detection_Date` | run date the topic first triggered |
| `LLM_Signal_Brief` | JSON payload |
| `Status` | `Unreviewed` (default) · `Tracking` · `Graduated` · `Dismissed` |

`trajectory` table stores per-run weekly volume / z-score samples so
`check_trajectory()` can return **🟢 Sustained** or **🔴 Faded** for items older
than a week.

---

## Tests

```bash
python tests/test_pipeline.py        # or: python -m pytest tests/ -q
```

Covers the z-score math, end-to-end triggering (emerging topics fire, mainstream
& noise don't), and the ledger round-trip + trajectory badge.
