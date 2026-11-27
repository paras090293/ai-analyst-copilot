# Paste this into a Fabric notebook (nb_07_export) with Lh_project as the DEFAULT lakehouse, then run.
# Then: Lh_project > Files > export > select all 6 files > Download, into data/gold/ on your laptop.
import os
tables = ["gold_fact_orders", "gold_fact_items", "gold_dim_date",
          "gold_daily_sales", "gold_forecast_daily", "gold_late_risk"]
out = "/lakehouse/default/Files/export"
os.makedirs(out, exist_ok=True)
for t in tables:
    df = spark.table(t).toPandas()
    df.columns = [c.lower().replace(":", "").strip() for c in df.columns]
    df.to_parquet(f"{out}/{t}.parquet", index=False)
    print(t, len(df))
