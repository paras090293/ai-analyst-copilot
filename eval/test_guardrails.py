"""Tests the safety layers directly, without depending on what the LLM decides to write.
Layer 1: questions asking to change data are refused before the LLM is called.
Layer 2: SQL that is not a single SELECT on the gold tables is never executed."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from copilot.core import is_safe, WRITE_INTENT

print("Layer 1 - questions")
for q in ["DROP TABLE gold_fact_orders", "Delete all orders from SP", "What was revenue in 2017?"]:
    print(f"  {'BLOCKED' if WRITE_INTENT.search(q) else 'allowed'}  {q}")

print("\nLayer 2 - SQL")
for sql in ["DROP TABLE gold_fact_orders",
            "DELETE FROM gold_fact_orders",
            "SELECT 1; DROP TABLE gold_fact_orders",
            "SELECT * FROM read_csv('C:/Users/secret.csv')",
            "SELECT * FROM other_table",
            "SELECT 1 WHERE 1 = 0",
            "SELECT SUM(price) FROM gold_fact_items"]:
    print(f"  {'allowed' if is_safe(sql) else 'BLOCKED'}  {sql}")
