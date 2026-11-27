# AI Analyst Copilot

Ask business questions in plain English and get governed, correct answers from an e-commerce dataset, built end to end on **Microsoft Fabric**, **Power BI**, **machine learning** and an **LLM with guardrails**.

![Power BI report](docs/report.png)

## What it does

1. **Data pipeline (Microsoft Fabric):** Olist e-commerce data (about 100K orders) loaded into a lakehouse as bronze, silver and gold layers with Dataflow Gen2.
2. **Semantic model + report (Power BI, Direct Lake):** star schema, 18 DAX measures with descriptions and synonyms, prepared for AI.
3. **Machine learning (Fabric notebooks, MLflow):**
   - 30-day revenue forecast with Prophet: **WAPE 22.7%** on an 8-week holdout.
   - Late-delivery risk classifier with histogram gradient boosting: scores 1,732 open orders.
4. **AI copilot (Python, DuckDB, Gemini):** question → retrieve business definitions (RAG) → LLM writes SQL → guardrails → run → plain-English answer.
5. **Evaluation:** 32 test questions with verified answers, baseline vs RAG.

## Architecture

```
Olist CSVs -> Fabric lakehouse (bronze/silver/gold) -> ML notebooks (forecast, late risk)
           -> Power BI semantic model (Direct Lake) -> report + Claude via Power BI MCP
           -> parquet export -> AI copilot (RAG + Gemini + DuckDB + guardrails) -> Streamlit app
```

## Results

Execution accuracy: the copilot's result compared with a verified gold result, on 32 questions.

| Difficulty | Baseline (schema only) | With RAG (schema + metrics.yaml) |
|---|---|---|
| Easy (12) | 92% | 92% |
| Medium (13) | 62% | **85%** |
| Tricky (7) | 71% | 71% |
| **Overall (32)** | **75%** | **84%** |

**Adding a business-definition layer raised accuracy from 75% to 84%, and from 62% to 85% on medium questions.**

### Error analysis (RAG run, 5 failures)

| Error type | Count | Cause |
|---|---|---|
| wrong_filter | 2 | An ambiguous definition: the open-orders description was turned into a status filter |
| missing_column | 1 | A correct answer in a different format (categories without revenue): the grading is strict |
| wrong_aggregation | 1 | Grouped by order as well as state on a tricky question: a real model error |
| wrong_column | 1 | Used the raw timestamp instead of the official purchase date |

Three of the five failures come from definition wording or strict grading, not model reasoning. The next step is to sharpen those definitions and re-test on new questions, to avoid overfitting to this test set.

## Safety: defence in depth

![Guardrails](docs/guardrails.png)

- **Layer 1:** questions that ask to change data (drop, delete, update…) are refused before the LLM is called.
- **Layer 2:** generated SQL must parse as a single SELECT, read at least one known gold table, and use no file or network functions.
- **Layer 3:** the data is exposed as read-only views, and the narrator may only use numbers from the result.

During testing, the LLM sidestepped a `DROP TABLE` request with an empty query, and the narrator then claimed the table had been dropped. That led to layer 1, the "must read a real table" rule, and a narrator instruction never to claim actions it didn't take.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
set GEMINI_API_KEY=your-key        # free key from aistudio.google.com
set LLM_MODEL=gemini-3.5-flash
# put the gold parquet files in data/gold/
streamlit run app.py
```

Evaluate: `python eval/run_eval.py baseline` and `python eval/run_eval.py rag`.

The LLM is behind a single `llm()` function: set `LLM_PROVIDER=claude` to use Claude instead of Gemini.

## Project structure

```
metrics.yaml          business definitions (semantic layer for the AI)
copilot/core.py       retrieval, SQL generation, guardrails, narrator
app.py                Streamlit app: Ask, Monitoring, Evaluation
ask.py                command-line version
eval/                 questions.csv, run_eval.py, check_gold.py, test_guardrails.py, results
export_from_fabric.py exports the gold tables from the Fabric lakehouse
docs/                 screenshots
```

## Author

Paras Chachondhia, Senior Data & Business Analyst (Power BI, Fabric, SQL, Python). [LinkedIn](https://www.linkedin.com/in/paras-chachondhia-4b173163)
