"""AI Analyst Copilot - web app.  Run:  streamlit run app.py"""
import json, os, datetime
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Analyst Copilot", layout="wide")


@st.cache_resource(show_spinner="Loading the copilot (first time takes ~1 minute)...")
def load_core():
    import copilot.core as core
    return core


core = load_core()
LOG = os.path.join("logs", "queries.jsonl")


def log(question, sql, status, rows=0):
    os.makedirs("logs", exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": str(datetime.datetime.now())[:19], "question": question,
                            "sql": sql, "status": status, "rows": rows}) + "\n")


st.title("AI Analyst Copilot")
st.caption(f"Ask questions about the Olist e-commerce data in plain English. Model: {core.MODEL}")

tab_ask, tab_inv, tab_monitor, tab_eval = st.tabs(["Ask", "Investigate", "Monitoring", "Evaluation"])

# ---------------- Ask ----------------
with tab_ask:
    examples = ["What was the total revenue in 2017?",
                "Which customer state has the highest late delivery rate?",
                "What are the top 5 product categories by revenue?",
                "List the order IDs of the 5 open orders with the highest late risk.",
                "What is the total forecast revenue for the next 30 days?"]
    pick = st.selectbox("Try an example, or type your own below", [""] + examples)
    q = st.text_input("Your question", value=pick)

    if st.button("Ask", type="primary") and q.strip():
        try:
            with st.spinner("Writing SQL and running it..."):
                sql, df = core.answer(q)
                text = core.narrate(q, sql, df)
            log(q, sql, "ok", len(df))
            st.subheader("Answer")
            st.write(text)
            num_cols = df.select_dtypes("number").columns
            if 1 < len(df) <= 30 and len(df.columns) == 2 and len(num_cols) == 1:
                import altair as alt
                label, value = [c for c in df.columns if c != num_cols[0]][0], num_cols[0]
                chart = alt.Chart(df).mark_bar().encode(
                    y=alt.Y(f"{label}:N", sort=None, title=None),     # keep the SQL's order (top first)
                    x=alt.X(f"{value}:Q", title=value),
                    tooltip=[label, value])
                st.altair_chart(chart, use_container_width=True)
            st.subheader("Result")
            st.dataframe(df, use_container_width=True)
            with st.expander("SQL used"):
                st.code(sql, language="sql")
        except RuntimeError as e:
            msg = str(e.args[0])
            last_sql = e.args[1] if len(e.args) > 1 else ""
            status = "blocked" if "blocked" in msg else "failed"
            log(q, last_sql, status)
            (st.warning if status == "blocked" else st.error)(msg)
            if last_sql:
                with st.expander("SQL that was rejected"):
                    st.code(last_sql, language="sql")

# ---------------- Investigate (multi-agent) ----------------
@st.cache_resource(show_spinner="Loading the agent team...")
def load_team():
    from agent.graph import team
    return team


with tab_inv:
    st.caption("A team of agents plans the investigation, runs queries, checks the findings and writes a report.")
    goals = ["Which customer states have the worst late delivery performance, and how many orders are affected?",
             "How do late deliveries affect customer review scores?",
             "Which product category grew fastest from Jan-Aug 2017 to Jan-Aug 2018?",
             "Which open orders need attention first, and why?"]
    g_pick = st.selectbox("Try an example goal, or type your own", [""] + goals, key="goal_pick")
    typed = st.text_input("Investigation goal", placeholder="...or type your own goal here")
    goal = typed.strip() or g_pick          # typed goal wins, otherwise use the picked example
    if st.button("Investigate", type="primary") and goal:
        team = load_team()
        final, evidence = {}, []
        for update in team.stream({"goal": goal}, stream_mode="updates"):
            for node, out in update.items():
                final.update({k: v for k, v in out.items() if k != "evidence"})
                if node == "planner":
                    with st.status("Planner: investigation plan", state="complete"):
                        st.markdown("\n".join(f"- {q}" for q in out["plan"]))
                elif node == "analyst":
                    evidence += out["evidence"]
                    with st.status(f"Analyst: {len(out['evidence'])} tool calls", state="complete"):
                        for e in out["evidence"]:
                            with st.expander(f"{e['tool']}: {list(e['input'].values())[0] if e['input'] else ''}"):
                                st.code(e["output"])
                        st.markdown(out["findings"])
                elif node == "critic":
                    c = out["critique"]
                    label = "Critic: approved" if c.get("approved") else "Critic: sent back for fixes"
                    with st.status(label, state="complete"):
                        for i in c.get("issues", []):
                            st.markdown(f"- {i}")
                elif node == "writer":
                    st.subheader("Report")
                    st.markdown(out["report"])
        os.makedirs("logs", exist_ok=True)
        with open(os.path.join("logs", "investigations.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": str(datetime.datetime.now())[:19], "goal": goal, "plan": final.get("plan"),
                                "tool_calls": len(evidence), "revisions": final.get("revisions"),
                                "approved": final.get("critique", {}).get("approved"),
                                "report": final.get("report")}) + "\n")

# ---------------- Monitoring ----------------
with tab_monitor:
    if os.path.exists(LOG):
        logs = pd.read_json(LOG, lines=True)
        if "status" not in logs:
            logs["status"] = "ok"
        logs["status"] = logs["status"].fillna("ok")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions asked", len(logs))
        c2.metric("Answered", int((logs.status == "ok").sum()))
        c3.metric("Blocked (unsafe)", int((logs.status == "blocked").sum()))
        c4.metric("Failed", int((logs.status == "failed").sum()))
        st.dataframe(logs.sort_values("ts", ascending=False), use_container_width=True)
    else:
        st.info("No questions logged yet. Ask something in the Ask tab.")

# ---------------- Evaluation ----------------
with tab_eval:
    files = {"Baseline (schema only)": "eval/results_rag_False.csv",
             "RAG (schema + metrics.yaml)": "eval/results_rag_True.csv"}
    rows = []
    for label, path in files.items():
        if os.path.exists(path):
            r = pd.read_csv(path)
            acc = r.groupby("difficulty").ok.mean()
            rows.append({"run": label, "easy": acc.get("easy"), "medium": acc.get("medium"),
                         "tricky": acc.get("tricky"), "overall": r.ok.mean()})
    if rows:
        summary = pd.DataFrame(rows).set_index("run")
        st.subheader("Execution accuracy on 32 test questions")
        import altair as alt
        long = summary.reset_index().melt(id_vars="run", var_name="difficulty", value_name="accuracy")
        chart = alt.Chart(long).mark_bar().encode(
            x=alt.X("difficulty:N", sort=["easy", "medium", "tricky", "overall"], title=None),
            xOffset="run:N",                                   # side by side, not stacked
            y=alt.Y("accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="Accuracy"),
            color=alt.Color("run:N", title=None, legend=alt.Legend(orient="bottom")),
            tooltip=["run", "difficulty", alt.Tooltip("accuracy:Q", format=".0%")])
        st.altair_chart(chart, use_container_width=True)
        st.dataframe(summary.style.format("{:.0%}"), use_container_width=True)
        if os.path.exists(files["RAG (schema + metrics.yaml)"]):
            st.subheader("Failures with RAG")
            r = pd.read_csv(files["RAG (schema + metrics.yaml)"])
            st.dataframe(r[~r.ok][["question", "difficulty", "error_type", "sql"]], use_container_width=True)
    else:
        st.info("Run python eval\\run_eval.py first.")
