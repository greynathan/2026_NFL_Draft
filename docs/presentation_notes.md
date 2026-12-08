# Presentation notes (10 minutes)

**Before class:** run `docker compose up --build` and open http://localhost:8050 (use `APP_PORT=8051` if 8050 is busy). Keep `reports/query_demos.md` open in a second tab as a backup.

## 1. Introduction (2 min)
- The problem: draft evaluation data is scattered across combine sheets, PFF exports, RAS and my own model outputs. I wanted one place to search and compare prospects across positions and classes.
- What's in it: 5,779 prospects (2010–2026), 114,072 PFF player-seasons and 3,473 draft picks, about 123k documents in total.
- Why MongoDB: production stats differ completely by position (pass-rush win rate vs yards per route run), so they go in a nested `production` document, and fields that were never measured are simply absent. Cassandra would need a new table for every new filter combination, and it has no ad hoc aggregation or join.

## 2. Demo (6 min)
1. **Search:** type "Nabers" and click the row. The profile opens: one prospect document joined via `$lookup` to his 3 PFF seasons (Q8). His grade climbs from 69.6 to 93.1.
2. Open **View MongoDB query** to show the pipeline.
3. **Measurables:** EDGE players at 240–275 lb, 4.40–4.65 s and RAS 8+ (Q2, range on nested fields).
4. **Rankings:** top RAS by position (Q3), the 2026 board sorted by predicted round (Q7), and the EDGE pass-rush slider (Q5).
5. **Trends:** average 40 and weight by class (Q4, `$group`/`$avg`) and the count heatmap (Q6).
6. **Model check:** the `$lookup` from draft_results to prospects grades the model. EDGE is most accurate (MAE 1.11 rounds) and OT least (1.82). Then the school rankings (Q10).

## 3. Challenges and discoveries (2 min)
- **Entity resolution:** PFF writes "NWESTERN" and "S JOSE ST". I reused my school normalizers and matched on name, season window and school, linking 3,606 of 4,135 prospects.
- **The validator found real bugs:** the first load rejected 450 documents because the model data encodes "undrafted" as round 8, plus a 2-lb wide receiver. Fix: map round 8 to undrafted and quarantine out-of-range values on the document instead of dropping the player.
- **Design trade-off:** draft outcome is embedded in prospects for fast filters, with draft_results kept as the canonical log for joins.
- **Next step:** feed the prospects collection back into versioned model retraining.
