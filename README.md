# DataInsight AI

**Turn Raw Data Into Intelligent Decisions.**

DataInsight AI is an AI-powered analytics web app built with Streamlit. Upload a CSV or Excel file and it will profile and clean the data, build interactive dashboards, answer plain-English questions with a Groq-hosted Llama model, run forecasting and anomaly detection, and produce a PDF business report.

| Page | What it does |
|---|---|
| **Overview** | KPIs with month-over-month change, revenue trend, share by category, region ranking, top products, profit by sub-category, computed insights. Date/category/region/segment filters. Adapts to whatever columns exist. |
| **Data Upload & Cleaning** | CSV/XLSX/XLS upload (encoding + delimiter detection, sheet picker), preview, column profile, quality score, format validation, missing values, duplicates, IQR outliers, editable column-role mapping, **approve-before-apply** cleaning with before/after previews, CSV/Excel/log export. |
| **AI Data Analyst** | Chat with your data. Follow-up questions, charts, and a "How this was calculated" panel showing the exact SQL that ran. |
| **Advanced Analytics** | Forecasting (holdout metrics vs. a naive baseline), Isolation Forest anomaly detection (records and time periods), trend analysis and seasonality, outliers (IQR / z-score), category and regional comparisons. |
| **Report Generator** | PDF with dataset overview, KPIs, data quality, charts, insights, anomalies, forecast and AI recommendations. Includes the generation date and dataset name. |

## How the AI stays honest

The LLM never sees raw rows and never writes code.

1. **Plan:** the model receives only a schema summary (column names, types, min/max/sum, top category values) and returns a JSON plan built from 7 whitelisted operations (`aggregate`, `describe`, `correlation`, `trend`, `forecast`, `anomalies`, `overview`).  
2. **Validate and execute:** [`modules/query_engine.py`](modules/query_engine.py) checks every column, aggregation, operator and time grain against the dataset and whitelists. It then builds **parameterised DuckDB SQL** itself, with identifiers quoted and values bound as parameters. Invalid specs are rejected with a clear reason.
3. **Answer:** the model receives only the computed results and is told to use those numbers alone. When the data can't answer a question, it says so.

## Quick start

Requires Python 3.10+.

```bash
cd data-insight-ai
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
# then edit .env and set GROQ_API_KEY (free key: https://console.groq.com/keys)

streamlit run app.py
```

Open http://localhost:8501 and click **Explore sample dataset**, or upload your own file.
`http://localhost:8501/?demo=sample` opens the app with the sample data already loaded.

Everything except the AI chat and the report's AI recommendations works without an API key. The key can also be pasted on the AI Data Analyst page; it is kept in that browser session only.

### Configuration

| Setting | Where | Default |
|---|---|---|
| `GROQ_API_KEY` | `.env`, environment variable, or `.streamlit/secrets.toml` | none |
| `GROQ_MODEL` | `.env` / environment variable | `llama-3.3-70b-versatile` |
| Upload limit | `.streamlit/config.toml` (`maxUploadSize`) and `modules/config.py` (`MAX_FILE_MB`) | 50 MB |
| Currency symbol | Data Upload & Cleaning → Column mapping | `$` |

If Groq retires the default model, set `GROQ_MODEL` to a current model from https://console.groq.com/docs/models.

## Tests

```bash
pytest -q
```

The 36 tests cover file loading and validation, type inference, role detection, every cleaning operation, KPI correctness against pandas, filters, trend analysis, forecasting, Isolation Forest, query-engine accuracy, SQL-injection and unsafe-spec rejection, and PDF generation.

## Deploying to Streamlit Community Cloud

1. Push this folder to a GitHub repository. `.env` and `.streamlit/secrets.toml` are git-ignored.
2. At https://share.streamlit.io, create an app with main file `app.py`.
3. Under **App settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
4. Deploy. PDF charts use ReportLab's own graphics, so no browser or system packages are needed.

Other hosts (Docker, Render, Azure and so on) work the same way: `pip install -r requirements.txt`, set `GROQ_API_KEY`, and run `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.

## Project structure

```
data-insight-ai/
├── app.py                      # entry point: page config, theme, sidebar, navigation
├── requirements.txt
├── .env.example
├── .streamlit/
│   ├── config.toml             # theme (indigo/lavender), upload limit
│   └── secrets.toml.example
├── pages/
│   ├── 1_Overview.py
│   ├── 2_Data_Cleaning.py
│   ├── 3_AI_Analyst.py
│   ├── 4_Advanced_Analytics.py
│   └── 5_Reports.py
├── modules/
│   ├── config.py               # constants, brand colours, API-key resolution
│   ├── state.py                # per-session state (isolates each user's data)
│   ├── ui.py                   # design-system components (cards, KPIs, sidebar)
│   ├── data_loader.py          # upload validation, parsing, lossless type inference
│   ├── data_profiler.py        # column roles, profiling, quality score, outliers
│   ├── data_cleaner.py         # cleaning recommendations + pure operations
│   ├── analytics.py            # KPIs, filters, aggregation, trends, insights
│   ├── visualization.py        # Plotly theme and chart builders
│   ├── query_engine.py         # validated query specs -> parameterised DuckDB SQL
│   ├── ai_analyst.py           # Groq plan -> execute -> answer pipeline
│   ├── forecasting.py          # scikit-learn forecasting with holdout evaluation
│   ├── anomaly_detection.py    # Isolation Forest (records and time series)
│   └── report_generator.py     # ReportLab PDF
├── assets/styles.css
├── sample_data/sample_superstore.csv
├── scripts/generate_sample_data.py
└── tests/
```

## Sample data

`sample_data/sample_superstore.csv` is **synthetic**: it was generated by `scripts/generate_sample_data.py` with a fixed seed and covers 8,505 order lines from 2022 to 2025. It deliberately includes 18 duplicate rows, 60 missing values, inconsistent text (`west`, `Consumer `) and 6 extreme sales outliers, so the cleaning and anomaly features have something to find.

## Security notes

- API keys come from environment variables or Streamlit secrets and are never written into code or to disk.
- Uploads are checked for extension, size, emptiness and row count, and parse errors produce a readable message.
- Each browser session has its own data, cleaning history and chat (`st.session_state`).
- The LLM receives schema summaries and aggregated results only, never the dataset.
- No LLM-generated SQL or Python is executed.
- Markdown from the LLM is rendered without HTML.
