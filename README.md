# Ask Your Shop

For small shop owners who have sales data but don't write SQL. Ask "What sells best in Astoria?" in plain words and get the number, the query and the rows it came from. It runs on your own laptop, so the sales data never leaves it.

It is a small open model, Qwen3-1.7B, that I trained in two steps: first on right queries, then with reinforcement learning (GRPO), where it was only told whether its result was right.

## Results

Scored once on 980 shop questions kept out of training. An answer counts only if running its query gives the right result.

| | Before training | After supervised training | After GRPO |
|---|---|---|---|
| All shop questions (980) | 17% | 50% | **56%** |
| Kinds only rewarded, never shown (245) | 8% | 36% | **67%** |
| Kinds in no training at all (257) | 1% | 1% | 1% |
| Hand-written, answerable (68) | 28% | 51% | **57%** |
| Correctly refused, because the data can't answer (160) | 43% | **91%** | 82% |

**What this means:** it is good at common questions (totals, best sellers, comparing months) and poor at kinds it never practised, such as "the best product per shop" or "percent change". It sometimes makes up an answer when it should say no, so check the query and the rows. 886 of the 980 questions came from templates and 94 were written by Claude before any model was tested.

## How it works

- **Asking:** the model reads the table layout and writes a query 13 times. The most common result wins, and an answer with under 70% agreement is marked "not sure". On shops it had never seen, answers with that mark were right 21% of the time and the others 75%.
- **Safety:** the file is opened read-only, and only single, checked read queries run, with limits on time and rows.
- **Training:** four real or sample shops, rebuilt with many table layouts so the model has to read the tables. Every answer was computed twice, in pandas and in SQL.
- **Honest rewards:** each answer is also checked on a twin shop with changed numbers, so a lucky query earns nothing. Examples are in `HACKS.md`.

## Run it

You need Python 3.11 or newer. An NVIDIA card with 6 GB is recommended: an answer then takes about 2 seconds.

```
python start.py
```

Run it from the zip: the trained add-on and the example shop are not in Git. The first start installs the packages (about 3 GB) and downloads Qwen3-1.7B (4.1 GB). After that nothing goes online. The page opens at http://127.0.0.1:8021.

## Credits

- Model: [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Apache 2.0.
- Example shop: Coffee Shop Sales (Maven, a made-up shop), CC0.
- Training data: UCI Online Retail II (CC BY 4.0), Chinook, Northwind and AdventureWorks (MIT), Spider (CC BY-SA 4.0). The full list is in `PLAN.md`.
