"""Step 2 check: lists the Flash models your Gemini key can use, then makes one test call."""
from google import genai
client = genai.Client()   # reads GEMINI_API_KEY
for m in client.models.list():
    if "flash" in m.name:
        print(m.name)
r = client.models.generate_content(model="gemini-flash-latest",
    contents="Write a DuckDB SQL query that counts rows in a table called orders. Return only SQL.")
print("\nTest call:", r.text)
