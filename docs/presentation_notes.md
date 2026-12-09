# Presentation notes (10 minutes)

**Before class:** start Docker Desktop, run `docker compose up --build` and open http://localhost:8050 (use `APP_PORT=8051` if 8050 is busy). Keep `reports/query_demos.md` open in a second tab as a backup.

## 1. Introduction (2 min)
- The problem: draft evaluation data is scattered across combine sheets, PFF exports, RAS and my own model outputs. I wanted one place to search and compare prospects across positions and classes.
- What's in it: 5,779 prospects (2010–2026), 114,072 PFF player-seasons and 3,473 draft picks, about 123k documents in total.
- Why MongoDB: production stats differ completely by position (pass-rush win rate vs yards per route run), so they go in a nested `production` document, and fields that were never measured are simply absent. Cassandra would need a new table for every new filter combination, and it has no ad hoc aggregation or join.

## 2. Demo (6 min)
1. **Big Board, 2026 class.** It is ranked by my model's board rank. Click **EDGE**: the overall rank (#) stays fixed and Pos Rk renumbers. Open **MongoDB query** under the filters to show the `find` that ran (compound `{draft_year, pos_group}` index).
2. **Search "Texas"** in the search box. One regex `$or` matches the name or the school.
3. **Open David Bailey (EDGE2) and turn on "Show MongoDB queries"** (top right). Every chart now shows the query that built it. Measurables strip: every number carries a percentile tier against all 424 EDGE prospects since 2010. His 4.50 40 is 96th; his 251 lb is 22nd. Those tiers are computed in MongoDB: one `$group` pass counts how many EDGEs are below or equal to each of his numbers. Then point out projected round 1.0 and RAS 9.66.
4. **College career:** a `$lookup` from his prospect document into `player_seasons` returns 4 PFF seasons (Stanford to Texas Tech), and his pass-rush grade climbs to 93.8. The grade chart is a plain `find` on player_seasons with a projection of just the grade fields; the season table is the `$lookup`.
5. **Athletic comps:** scored entirely in MongoDB: a `$group` gets the mean and SD of each test, then an aggregation computes z-score distances, sorts and limits to 6. Demeioun Robinson, Abdul Carter, Jared Verse and Will Anderson Jr. were all first-rounders.
6. **Switch the class to 2024** and open a drafted player. The draft-result box turns green, gray or red depending on whether he went earlier than, on, or later than the projection.
7. **Model Evaluation** (top nav). Every drafted 2024–25 prospect: predicted round (y) against actual round (x), with the dashed perfect-prediction line. Switch **All → EDGE → QB**: one `aggregate` with `$match` on position and `$project` of the nested prediction and draft fields reruns each time (open the query panel). EDGE averages 1.11 rounds of error, QB 1.80.
8. If time allows, flip to `reports/query_demos.md` for the range queries and the model-accuracy `$lookup` join.

## 3. Challenges and discoveries (2 min)
- **Entity resolution:** PFF writes "NWESTERN" and "S JOSE ST". I reused my school normalizers and matched on name, season window and school, linking 3,606 of 4,135 prospects.
- **The validator found real bugs:** the first load rejected 450 documents because the model data encodes "undrafted" as round 8, plus a 2-lb wide receiver. Fix: map round 8 to undrafted and quarantine out-of-range values on the document instead of dropping the player.
- **Design trade-off:** draft outcome is embedded in prospects for fast filters, with draft_results kept as the canonical log for joins.
- **Next step:** feed the prospects collection back into versioned model retraining.
