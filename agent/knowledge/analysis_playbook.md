# Analysis playbook
Rules an analyst follows before trusting a number. The Critic agent retrieves these with RAG.

## Small base effect
Growth rates from a small starting value are misleading. A category growing from R$ 500 to R$ 250,000 shows +49,900% growth but is not a real trend. When ranking growth, only include items with a meaningful base, for example at least R$ 50,000 revenue or 100 orders in the earlier period.

## Partial periods
The data covers Sep to Dec 2016, all of 2017, and Jan to Aug 2018 only. Never compare full years directly. Compare the same months across years, for example Jan to Aug 2017 against Jan to Aug 2018.

## Incomplete recent data
The fact tables hold delivered orders only. Orders placed in the last weeks of the data (after about 15 Aug 2018) were mostly not delivered yet, so recent revenue and order counts look artificially low. Treat any drop after mid-August 2018 as a data artefact, not a business decline.

## Ratios must be shown as percentages
A growth of 4.8 means +480%. A late rate of 0.081 means 8.1%. Always state ratios as percentages in findings and reports.

## Rates need volumes
A late rate or review score for a group with very few orders is unreliable. Always report the number of orders behind a rate, and treat groups with fewer than 100 orders as low confidence.

## Correlation is not cause
If late states also have long estimated delivery times, distance may explain both. State relationships as associations unless a comparison controls for the other factor.

## Late risk scores are a ranking
The late-risk model used balanced class weights, so its scores are inflated (average about 41% while about 8% of orders are actually late). Use late_risk to rank and prioritise open orders, not as a literal probability.

## Forecast range
The forecast range for a 30-day total is the sum of daily 80% intervals, which is wider than the true range of the total. Report the point forecast with that caveat.

## Open orders
Open orders are in gold_late_risk, not in gold_fact_orders. gold_late_risk holds open (not yet delivered) orders only: every row is an open order, so count them with COUNT(*) and no status filter. Never join gold_late_risk to gold_fact_orders to count or average open orders: gold_fact_orders holds delivered orders only, so the join drops almost every open order. Reference values: 1,732 open orders, 529 with late_risk of 0.5 or more. Open orders bought months ago that still show as shipped are probably already late or lost, which is an operational issue, not a prediction.

## Every number needs a source
Every number in a finding must come from a query result in this investigation. Never estimate, round up for effect, or carry numbers from memory.
