# Ask Your Shop

**Purpose:** Shop owners ask about their sales in plain words and get the number, with the query and the rows behind it, on their own laptop.

**Three numbers**

- **17% → 56% right** on 980 shop questions kept out of training, scored once: 17% before training, 50% after supervised training, 56% after reinforcement learning. An answer counts only if running its query gives the right result, also on a second copy of the shop with changed numbers. 886 questions came from templates and 94 were written by Claude before any model was tested.
- **36% → 67% right** on the 245 questions of kinds the model was only rewarded for and never shown an answer to. This is the gain from reinforcement learning. On 257 questions of kinds in no training at all it stayed at 1%.
- **75% against 21%**: how often an answer is right without and with the app's "not sure" mark, on 404 questions about shops the model had never seen. One in four unmarked answers is still wrong.

**What got worse:** after reinforcement learning it correctly refused 82% of questions the data can't answer, down from 91%.

**In the app:** 29 of 42 hand-written questions about the example coffee shop came out right, with a typical wait of 2.2 seconds on an RTX 4050 laptop. Of the 13 misses, 5 were marked "not sure", 1 gave no answer and 7 were not marked. All 42 are in `demo.json`, after the six examples from the page.

**Built with:** Qwen3-1.7B, PyTorch, LoRA and GRPO written by hand, SQLite, sqlglot, pandas, FastAPI.

**Download:** the zip is 29 MB. The first start downloads about 3 GB of packages and 4.1 GB of model. An NVIDIA card with 6 GB is recommended.

**Screenshots:** `shots/`, 1600x1000. The best three are `2-one-number.png`, `6-sold-less.png` and `7-cannot.png`.
