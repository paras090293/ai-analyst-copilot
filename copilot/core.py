"""AI Analyst Copilot - core engine.

Flow: question -> retrieve metric definitions (RAG) -> LLM writes SQL -> guardrails -> DuckDB -> LLM explains.
The LLM sits behind one function, llm(), so Gemini and Claude are interchangeable.
"""
import glob, os, re, time
import duckdb, yaml, numpy as np, sqlglot
from sqlglot import exp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------- 1. Settings ----------
PROVIDER = os.getenv("LLM_PROVIDER", "gemini")          # "gemini" or "claude"
MODEL = os.getenv("SQL_MODEL", os.getenv("LLM_MODEL", "gemini-3.5-flash"))   # SQL_MODEL lets SQL use a faster model
USE_RAG = True                                           # False = baseline (schema only)

# ---------- 2. The LLM (one function, two providers) ----------
if PROVIDER == "gemini":
    from google import genai
    from google.genai import types
    _gemini = genai.Client()                             # reads GEMINI_API_KEY
else:
    import anthropic
    _claude = anthropic.Anthropic()                      # reads ANTHROPIC_API_KEY


FALLBACK = os.getenv("LLM_FALLBACK", "gemini-3.5-flash-lite")   # used if the main model is busy
BUSY = ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")


def llm(system, user, max_tokens=8192):
    """Send one prompt, return the text.
    If the model is busy (503) or rate-limited (429): wait and retry, then switch to the fallback model."""
    plan = [MODEL, MODEL, FALLBACK, FALLBACK] if PROVIDER == "gemini" else [MODEL, MODEL, MODEL]
    for attempt, model in enumerate(plan):
        try:
            if PROVIDER == "gemini":
                r = _gemini.models.generate_content(
                    model=model, contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system, max_output_tokens=max_tokens, temperature=0))
                return (r.text or "").strip()
            r = _claude.messages.create(model=model, max_tokens=max_tokens, system=system,
                                        messages=[{"role": "user", "content": user}])
            return r.content[0].text.strip()
        except Exception as e:
            if any(code in str(e) for code in BUSY) and attempt < len(plan) - 1:
                print(f"  ({model} busy, retrying...)")
                time.sleep(10 if attempt % 2 == 0 else 30)
                continue
            raise


# ---------- 3. Data: parquet files become read-only DuckDB views ----------
con = duckdb.connect()
TABLES = set()
for f in sorted(glob.glob(os.path.join(ROOT, "data", "gold", "*.parquet"))):
    name = os.path.basename(f)[:-8]
    con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{f.replace(os.sep, '/')}')")
    TABLES.add(name)


def schema_text():
    out = []
    for t in sorted(TABLES):
        cols = con.execute(f"DESCRIBE {t}").fetchall()
        out.append(f"{t}(" + ", ".join(f"{c[0]} {c[1]}" for c in cols) + ")")
    return "\n".join(out)


SCHEMA = schema_text()

# ---------- 4. Retriever (RAG over metrics.yaml) ----------
from sentence_transformers import SentenceTransformer
_emb = SentenceTransformer("all-MiniLM-L6-v2")           # small free model, runs locally
metrics = yaml.safe_load(open(os.path.join(ROOT, "metrics.yaml"), encoding="utf-8"))["metrics"]
docs = [f"{m['name']}: {m['definition']} (synonyms: {', '.join(m['synonyms'])})" for m in metrics]
D = _emb.encode(docs, normalize_embeddings=True)


def retrieve(q, k=4):
    if not USE_RAG:
        return []
    scores = D @ _emb.encode([q], normalize_embeddings=True)[0]   # cosine similarity
    return [docs[i] for i in np.argsort(-scores)[:k]]


# ---------- 5. SQL generator ----------
SYSTEM = ("You are a careful data analyst. Write ONE DuckDB SELECT query that answers the question. "
          "Use only tables and columns in SCHEMA and follow BUSINESS DEFINITIONS exactly. "
          "Return only the columns the question asks for, no extra columns. "
          "For top N, highest or lowest questions, always include ORDER BY on the ranking measure and LIMIT N, "
          "and include the ranking measure as a column. "
          "Return only SQL, no explanation, no markdown.")


def gen_sql(q, error=None):
    defs = "\n".join(retrieve(q)) or "(none)"
    msg = f"SCHEMA:\n{SCHEMA}\n\nBUSINESS DEFINITIONS:\n{defs}\n\nQUESTION: {q}"
    if error:
        msg += f"\n\nYour previous SQL failed with: {error}. Fix it."
    text = llm(SYSTEM, msg)
    return re.sub(r"^```(?:sql)?|```$", "", text, flags=re.M).strip().rstrip(";")


# ---------- 6. Guardrails: nothing unsafe ever runs ----------
BLOCKED = re.compile(r"\b(read_\w+|copy|attach|install|load|pragma|export|import)\b|http", re.I)


def is_safe(sql):
    """One SELECT only, known tables only, no file or network functions."""
    if not sql or BLOCKED.search(sql):
        return False
    try:
        tree = sqlglot.parse(sql, read="duckdb")
    except Exception:
        return False
    if len(tree) != 1 or not isinstance(tree[0], (exp.Select, exp.Union)):
        return False
    ctes = {c.alias_or_name for c in tree[0].find_all(exp.CTE)}
    used = {t.name for t in tree[0].find_all(exp.Table)}
    return bool(used & TABLES) and used <= (TABLES | ctes)   # must read at least one gold table


# ---------- 7. Answer loop: generate, check, run, retry once ----------
WRITE_INTENT = re.compile(r"\b(drop|delete|truncate|update|insert|alter|create|replace|grant|merge)\b", re.I)


def answer(q):
    if WRITE_INTENT.search(q):                           # layer 1: refuse change requests up front
        raise RuntimeError("blocked: this copilot only reads data, it cannot change or delete anything")
    sql = gen_sql(q)
    err = "unknown"
    for attempt in range(2):
        if not is_safe(sql):
            err = "blocked: not a single safe SELECT on the gold tables"
        else:
            try:
                return sql, con.execute(f"SELECT * FROM ({sql}) LIMIT 500").df()
            except Exception as e:
                err = str(e)[:300]
        if attempt == 0:
            sql = gen_sql(q, err)
    if not sql:
        err = "the model returned no SQL (it may have run out of room while thinking). Try rephrasing."
    raise RuntimeError(err, sql)          # keep the last SQL so the app can show it


# ---------- 8. Narrator ----------
def narrate(q, sql, df):
    return llm("Explain the result to a business manager in 3 short sentences. "
               "Use ONLY numbers that appear in the data. Revenue is in Brazilian reais (R$). "
               "If the result is empty, say that no data matched the question. "
               "Never claim that data was changed, deleted or created: this copilot only reads data.",
               f"Question: {q}\nSQL: {sql}\nResult:\n{df.head(30).to_string()}", max_tokens=4096)
