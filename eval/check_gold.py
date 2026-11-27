"""Step 7: run every gold SQL and print its answer, so you can verify it against Power BI
BEFORE evaluating the copilot. A wrong gold answer makes the whole evaluation worthless."""
import glob, os, duckdb, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
con = duckdb.connect()
for f in glob.glob(os.path.join(ROOT, "data", "gold", "*.parquet")):
    con.execute(f"CREATE VIEW {os.path.basename(f)[:-8]} AS SELECT * FROM read_parquet('{f.replace(os.sep, '/')}')")
qs = pd.read_csv(os.path.join(ROOT, "eval", "questions.csv"))
for i, r in qs.iterrows():
    df = con.execute(r.gold_sql).df()
    print(f"\n[{i+1}] ({r.difficulty}) {r.question}")
    print(df.head(6).to_string(index=False))
