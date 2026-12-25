# Plan, decisions and results

**Who it is for:** owners of small shops who have sales data (a till export, a CSV, an Excel file) and don't write SQL.
**Goal:** ask "Which products sold less than last month?" in plain words and get the right number, with the query and the rows it came from. The data never leaves the laptop.

## Steps

1. Build shop databases from open data, with checked questions and answers.
2. Measure the untouched model.
3. Supervised training (LoRA): shown right queries for 14 kinds of question, and refusals.
4. Reinforcement learning (GRPO): 7 more kinds of question whose queries are never shown. The model only learns whether its result was right.
5. Score the final tests once.
6. App, zip, write-up.

## Rules for the final test, written on 22 December 2026 before any trained model was scored

- An answer is right when its **result** is right, not its wording: same rows, numbers equal after rounding, at most 2 extra columns, and also right on a second copy of the shop with changed numbers.
- Three models are scored on the same questions: before, after supervised training, after GRPO. One answer per question, the model's surest one. No voting in this comparison.
- Everything is chosen on `dev` (a coffee vending machine shop used in no training). The final sets are scored once.
- Final sets:

| Set | Questions | What it tests | Written by |
|---|---|---|---|
| `test_seen` | 576 | fresh versions of the training shops, with wordings and kinds kept out of training | templates |
| `test_unseen` | 310 | two shops never used in training (coffee shop, bakery) | templates |
| `test_hand` | 94 | free wording on the coffee shop, the bakery and a film rental shop (Sakila) | Claude, before any model answer was seen |
| `test_spider` | 300 | a sample of the public Spider dev questions on databases not trained on | Spider's authors |

- 6 kinds of question (best per group, bought together, new customers, percent change, above average, days above) are in no training set at all.
- Ranges are 95% and drawn over shop-and-kind cells, because questions of one kind are alike.

## Data

| Source | Used for | Licence | Size |
|---|---|---|---|
| UCI Online Retail II | gift shop (training) | CC BY 4.0 | 45 MB |
| Chinook | music shop (training) | MIT | 1 MB |
| Northwind (jpwhite3/northwind-SQLite3) | food wholesaler (training) | MIT | 25 MB |
| AdventureWorks (Microsoft sql-server-samples) | bike shop (training) | MIT | 17 MB |
| Kaggle ihelon/coffee-sales | vending machine (dev) | CC0 | small |
| Kaggle agungpambudi/trends-product-coffee-shop-sales (Maven, a made-up shop) | coffee shop (test, app example) | CC0 | 14 MB |
| Kaggle mittalvasu95/the-bread-basket (a real bakery in Edinburgh) | bakery (test) | CC0 | small |
| Sakila (bradleygrant/sakila-sqlite3) | film rental (test) | BSD | 6 MB |
| Spider (xlangai/spider, databases from prem-research/spider) | extra training, test sample | CC BY-SA 4.0 | about 1 GB |
| Qwen3-1.7B | the model | Apache 2.0 | 4.1 GB |

Left out: a French bakery set, Olist and BikeStores, because their licences are missing or don't allow this use.

## Decisions

- **Real sales, random schemas.** Each real shop is turned into many databases with different table layouts and column names, so the model has to read the tables instead of remembering them.
- **Every answer is computed twice,** in pandas and in SQL. A question is kept only when both agree. This found real faults in Chinook (songs sharing a name) and Northwind (missing cities).
- **A twin database** has the same tables and changed numbers. A query that copies the answer or gets lucky fails there. Questions whose single answer is the same on both are dropped.
- **GRPO is written out here,** not taken from a library: one 6 GB card must write and learn in turn, and reading a shop's tables once for all tries saves most of the work.
- **The advantage is not divided by the group's spread and there is no KL term.** Later papers (Dr. GRPO, DAPO) found the first biased and the second unneeded at a low learning rate.
- **No paraphrases by another model.** The download of a larger Qwen was too slow on this network. Instead the last two wordings of every kind are kept for the tests, and reinforcement learning uses hurried typing (no capitals, slips).
- **Qwen3-1.7B was chosen without a contest.** Qwen2.5-Coder-1.5B was meant to be tried next to it, but the shared network gave about 0.1 MB/s for a 3 GB file. Qwen3-1.7B was already on the laptop, fits in 16 bit with room to train, and its licence allows sharing the result.
- **12 more training shops shaped like till exports,** added after the first supervised run. The practice shop showed the gap: 31 of its 90 shown-type questions still failed, and none of the 3,040 training queries came from a shop where a row is simply one thing sold, with no quantity and no order number. The final test sets were already fixed and were not changed or looked at.
- **GRPO practises where there is something to learn.** Four tries at a sample of 480 questions show how often each kind goes right; questions that go right about half the time are drawn most. Trying all 3,457 questions was stopped at 54% after 46 minutes, because three other projects were waiting for the card.
- **GRPO is planned at 240 steps,** 64 tries a step, in turns of 25 minutes with the card handed over in between. The checkpoint with the best dev score is kept.
- **The trained add-on and the example shop are in the zip, not in Git,** because the project rules allow no weights or raw datasets there. The example file (a public CC0 dataset, 1.3 MB) was committed by mistake at first. It is out of the current version but still in the older history of this private repo.
- **Libraries are kept offline** (`HF_HUB_OFFLINE`). Transformers tried to fetch optional code from the internet while training, which hung the first run and would have broken the promise that nothing leaves the laptop.

## Results

Filled in below as they arrive.

- Before training, dev (149 questions, first version): 38.9%. Typical mistakes: MySQL date functions, percent of the rest instead of percent of the whole, and refusing questions the data can answer.
- After the first supervised run (424 steps, 45 minutes), dev (140 questions): 70.7%. Shown kinds 59 of 90, never-shown kinds 10 of 20, refusals 30 of 30.
- After the top-up with till exports (94 steps, 7 minutes), dev: 85.0%. Shown kinds 79 of 90, never-shown kinds 10 of 20, refusals 30 of 30. **This is the "after supervised training" model.**
- GRPO, 240 steps, 15,360 tries (dev, 140 questions, measured every 40 steps):

| Step | Dev | Shown kinds (90) | Rewarded only (20) | Refusals (30) |
|---|---|---|---|---|
| 0 | 85.0% | 79 | 10 | 30 |
| 40 | 87.1% | 73 | 19 | 30 |
| 80 | 90.0% | 77 | 19 | 30 |
| **120** | **95.7%** | 84 | 20 | 30 |
| 160 | 90.0% | 76 | 20 | 30 |
| 200 | 87.9% | 73 | 20 | 30 |
| 240 | 90.0% | 76 | 20 | 30 |

  Step 120 is kept, by the rule above. Its 95.7% is flattering: it is the best of six looks at the same 140 questions, and its neighbours scored about 90%. The fair number is the final test.

### Final test, scored once on 24 December 2026

One answer per question, no voting. "sft" is after supervised training. Ranges are 95%.

| | Questions | base | sft | grpo | grpo minus sft |
|---|---|---|---|---|---|
| Kinds shown in supervised training | 250 | 21.6% (16 to 28) | 87.6% (82 to 93) | 85.2% (79 to 91) | -2.4 (-6.5 to +1.3) |
| Kinds only rewarded in RL | 245 | 8.2% (3 to 15) | 35.9% (25 to 46) | 66.9% (56 to 77) | +31.0 (+22.5 to +40.3) |
| Kinds never trained on | 257 | 1.2% (0 to 3) | 0.8% (0 to 2) | 1.2% (0 to 3) | +0.4 (-0.8 to +1.9) |
| All answerable, shops never seen | 240 | 14.6% (8 to 23) | 46.7% (33 to 62) | 58.8% (44 to 74) | +12.1 (+4.2 to +21.1) |
| All answerable, fresh versions of the training shops | 512 | 8.2% (5 to 11) | 38.5% (32 to 46) | 46.7% (39 to 54) | +8.2 (+4.0 to +12.7) |
| Hand-written, answerable, shops never seen | 68 | 27.9% (18 to 40) | 51.5% (40 to 63) | 57.4% (46 to 69) | +5.9 (-2.9 to +14.7) |
| Can't be answered, correctly refused | 160 | 43.1% (27 to 50) | 90.6% (79 to 95) | 81.9% (70 to 87) | -8.8 (-13.4 to -5.6) |
| Can't be answered, hand-written | 26 | 50.0% (31 to 69) | 73.1% (54 to 88) | 53.8% (35 to 73) | -19.2 (-34.6 to -3.8) |
| Spider dev sample | 300 | 54.7% (49 to 60) | 59.7% (54 to 65) | 60.7% (55 to 66) | +1.0 (-2.7 to +5.0) |
| All shop questions | 980 | 16.8% (12 to 22) | 49.9% (42 to 58) | 56.1% (49 to 63) | +6.2 (+2.7 to +10.3) |

What it says:

- **GRPO did what it was rewarded for.** The seven kinds whose queries were never shown went from 36% to 67%.
- **It did not generalise.** Six kinds in no training set stayed near 0% for all three models.
- **It cost refusals.** Questions the data can't answer were refused 91% of the time before GRPO and 82% after; on the 26 hand-written ones 73% and 54%. The dev set (30 of 30 throughout) did not show this. A stronger penalty for made-up answers is the first thing to try next.
- **On hand-written questions the gain is within the noise** (+5.9, range -2.9 to +14.7).
- **The dev score of 95.7% was flattering,** as expected: the dev shop is simple and has none of the untrained kinds.
- The model was not trained further after this, because the misses have now been seen.

### The app's vote

Fixed before measuring it on the test shops: 12 extra tries, and an answer with under 70% agreement is marked "not sure". Dev could not choose this number (it had 6 misses, and only 2 answers fell under 70%).

| 404 questions, shops never seen | Right |
|---|---|
| One answer, the surest | 64.4% (260) |
| Winner of the vote | 65.8% (266) |
| Vote winner, 70% or more agree (333) | 75.4% |
| Vote winner, under 70% agree, marked "not sure" (71) | 21.1% |

- The vote was measured with the surest answer and the 12 tries written in two passes. The app now writes them in one pass, which is the same draw but quicker.
- The example button "Which products sold less than last month?" gave a weak vote on the example shop, so the button now says "sold less this month than last month?". The first wording stays in the hand-written test, where it was scored wrong.

### The finished app

- **Demo on the example shop:** 29 of its 42 hand-written questions came out right. Of the 13 misses, 5 were marked "not sure", 1 gave no answer and 7 were not marked. An earlier run with two passes got 30 of 42; the tries are drawn at random, so runs differ a little. The shipped `handoff/demo.json` is the last run.
- **Speed:** 2.2 seconds per answer (median, RTX 4050 laptop, measured inside the queue). It was 11.2 before the surest answer and the 12 tries were written in one pass. The two runs were on different nights and the card's speed varied, so part of the gap may come from that.
- **Checked in a browser** at 1600x1000 and 375x812, running from the unpacked zip: the example shop, all six examples, a refusal, a "not sure", and an own CSV file (a made-up flower shop, 1,107 sales with day-first dates). Its four example questions matched totals worked out separately in pandas.
- **First start from an empty folder** worked in 12 minutes. The two large model files were copied in instead of downloaded, so the full 4.1 GB download has not been tried.
