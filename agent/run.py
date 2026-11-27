"""Run an investigation from the terminal:
    python -m agent.run "Why are deliveries late in some states?"
"""
import json, os, sys, datetime
from agent.graph import team

goal = " ".join(sys.argv[1:]) or input("Goal: ")
final = {}
for update in team.stream({"goal": goal}, stream_mode="updates"):
    for node, out in update.items():
        final.update({k: v for k, v in out.items() if k != "evidence"})
        final.setdefault("evidence", []).extend(out.get("evidence", []))
        print(f"\n===== {node.upper()} =====")
        if node == "planner":
            print("\n".join(f"- {q}" for q in out["plan"]))
        elif node == "analyst":
            for e in out["evidence"]:
                print(f"  tool: {e['tool']}  {e['input']}")
            print(out["findings"])
        elif node == "critic":
            c = out["critique"]
            print("APPROVED" if c.get("approved") else "SENT BACK", "\n" + "\n".join(f"- {i}" for i in c.get("issues", [])))
        elif node == "writer":
            print(out["report"])

os.makedirs("logs", exist_ok=True)
with open("logs/investigations.jsonl", "a", encoding="utf-8") as f:
    f.write(json.dumps({"ts": str(datetime.datetime.now())[:19], "goal": goal, "plan": final.get("plan"),
                        "tool_calls": len(final.get("evidence", [])), "revisions": final.get("revisions"),
                        "approved": final.get("critique", {}).get("approved"), "report": final.get("report")}) + "\n")
