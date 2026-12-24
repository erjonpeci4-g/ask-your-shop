# Skills shown here

Scores are from the final test, run once on 980 shop questions (see `PLAN.md`), unless a line says otherwise.

| Skill | Where | What it did |
|---|---|---|
| Post-training with reinforcement learning (GRPO, written out in PyTorch) | `train/grpo.py`, `train/pack.py` | 49.9% to 56.1% overall (+6.2, range +2.7 to +10.3). Kinds of question that were only rewarded, never shown: 35.9% to 66.9% |
| Supervised fine-tuning with LoRA (written out) | `train/sft.py`, `shop/lora.py` | 16.8% to 49.9%. The add-on is 33 MB |
| Reward design against reward hacking | `train/reward.py`, `train/hacks.py`, `HACKS.md` | 334 of 15,360 tries (2.2%) were wrong but would have been paid in full by a simpler reward |
| Evaluation by running the query, with ranges | `evals/run.py`, `evals/score.py`, `make/families.py` | Answers count by result, on the shop and on a twin with changed numbers |
| Training on a 6 GB card | `shop/tree.py`, `train/common.py` | A shop's tables are read once for all tries at its questions. GRPO peaked at 5.0 GB |
| Running model-written SQL safely | `shop/guard.py`, `tests/test_guard.py` | Read-only file, parsed and allow-listed queries, limits on time and rows. All 37 attacks in the tests are stopped |
| Voting to spot shaky answers | `shop/answer.py`, `evals/votes.py` | On the 404 questions about unseen shops, accuracy barely moved (64.4% to 65.8%). The warning helps more: answers marked "not sure" were right 21% of the time (15 of 71), the others 75% (251 of 333) |

## What did not work

- **Refusals got worse with GRPO.** Questions the data can't answer: 90.6% refused before it, 81.9% after.
- **No carry-over to new kinds of question.** Six kinds in no training set stayed near 0% (1.2% after GRPO).
- **On 68 hand-written questions the GRPO gain could be chance:** +5.9, range -2.9 to +14.7.
- **The practice shop was too easy.** It said 95.7% and did not show the drop in refusals.

## Not done

- A second GRPO run with the simple reward, to see the hacking grow. The 2.2% comes from checking logged tries, not from training on the simple reward.
- A contest between base models, and wordings from a larger model: the downloads were too slow.
