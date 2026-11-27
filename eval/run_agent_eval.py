"""Evaluate the agent team on investigation goals with known answers.
A goal passes if the final report mentions every required item.
must_mention: ';' separates required items, '|' separates accepted alternatives for one item.
Writes eval/agent_results.csv.  Run:  python eval/run_agent_eval.py
"""
import os, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.graph import team

PAUSE = 20   # seconds between goals (free tier)
goals = pd.read_csv(os.path.join(os.path.dirname(__file__), "agent_goals.csv"))
rows = []
for r in goals.itertuples():
    start = time.time()
    try:
        out = team.invoke({"goal": r.goal})
        report = out.get("report", "")
        missing = [item for item in r.must_mention.split(";")
                   if not any(alt.lower() in report.lower() for alt in item.split("|"))]
        rows.append(dict(goal=r.goal, passed=not missing, missing=";".join(missing),
                         tool_calls=len(out.get("evidence", [])), revisions=out.get("revisions"),
                         approved=out.get("critique", {}).get("approved"),
                         seconds=round(time.time() - start), report=report))
    except Exception as e:
        rows.append(dict(goal=r.goal, passed=False, missing=f"error: {str(e)[:100]}"))
    print(("PASS" if rows[-1]["passed"] else "FAIL"), r.goal)
    time.sleep(PAUSE)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(os.path.dirname(__file__), "agent_results.csv"), index=False)
print(f"\nPassed {int(res.passed.sum())} of {len(res)} goals")
print(res[["passed", "tool_calls", "revisions", "approved", "seconds"]].to_string())
