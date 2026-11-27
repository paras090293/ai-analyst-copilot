"""Ask the copilot one question from the terminal:  python ask.py "Total revenue in 2017?" """
import sys, json, datetime, os
from copilot.core import answer, narrate

q = " ".join(sys.argv[1:]) or input("Question: ")
sql, df = answer(q)
print("\n--- SQL ---\n" + sql)
print("\n--- RESULT ---\n" + df.head(20).to_string(index=False))
print("\n--- ANSWER ---\n" + narrate(q, sql, df))

os.makedirs("logs", exist_ok=True)
with open("logs/queries.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"ts": str(datetime.datetime.now()), "question": q, "sql": sql, "rows": len(df)}) + "\n")
