"""Step 8: run the copilot on every question twice (baseline without RAG, then with RAG)
and compare its RESULT with the gold result. Writes eval/results_rag_False.csv and _True.csv."""
import os, sys, time, numbers
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copilot.core as core

PAUSE = 8   # seconds between questions, to stay inside the Gemini free tier limits
qs = pd.read_csv(os.path.join(os.path.dirname(__file__), "questions.csv"))


def norm(df):
    """Order-free comparison of values: ignores column names, row order and tiny rounding."""
    rows = []
    for row in df.itertuples(index=False):
        rows.append(tuple(round(float(v), 2) if isinstance(v, numbers.Number) and not isinstance(v, bool)
                          and pd.notna(v) else str(v) for v in row))
    return sorted(rows)


def run(use_rag):
    core.USE_RAG = use_rag
    res = []
    for r in qs.itertuples():
        try:
            sql, df = core.answer(r.question)
            ok = norm(df) == norm(core.con.execute(r.gold_sql).df())
            err = ""
        except Exception as e:
            sql, ok, err = "", False, str(e)[:120]
        res.append(dict(question=r.question, difficulty=r.difficulty, ok=ok, error=err, sql=sql,
                        error_type=""))   # fill in by hand: wrong_join, wrong_definition, wrong_filter, wrong_column, syntax, extra_column
        print(("OK  " if ok else "FAIL"), r.question)
        time.sleep(PAUSE)
    out = pd.DataFrame(res)
    out.to_csv(os.path.join(os.path.dirname(__file__), f"results_rag_{use_rag}.csv"), index=False)
    print(f"\nRAG = {use_rag}")
    print(out.groupby("difficulty").ok.mean().round(2))
    print("Overall:", round(out.ok.mean(), 2))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("baseline", "both"):
        run(False)
    if mode in ("rag", "both"):
        run(True)
