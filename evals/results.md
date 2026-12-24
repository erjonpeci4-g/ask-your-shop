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

base answerable: {'right': 96, 'wrong': 342, 'twin': 8, 'failed': 350, 'refused': 1, 'cannot': 23} | refused as unsafe anywhere: 2
sft answerable: {'right': 344, 'wrong': 375, 'twin': 4, 'failed': 78, 'refused': 0, 'cannot': 19} | refused as unsafe anywhere: 0
grpo answerable: {'right': 419, 'wrong': 310, 'twin': 3, 'failed': 86, 'refused': 0, 'cannot': 2} | refused as unsafe anywhere: 1
cannot  cannot             134     42%     94%     87%
result  busiest_date        47      2%     40%     64%
result  change              29      3%     21%     86%
result  items_per_order     42     14%     76%     86%
result  not_sold            29      0%      7%     38%
result  repeat_customers    19      0%      0%      0%
result  share               55      4%     15%     73%
result  top_within          24     42%     88%     92%
shown   avg_order           17      6%     94%     88%
shown   best_day            19      0%     79%     63%
shown   best_one            23     30%     91%     96%
shown   bottom_n             8     38%     88%    100%
shown   by_dim              16     12%     69%     75%
shown   by_month            21      5%     95%     81%
shown   compare_drop        23      0%     87%     87%
shown   count_distinct      14     43%     71%     71%
shown   last_sale            6     50%    100%     83%
shown   low_stock            7     29%    100%    100%
shown   one_value           31     48%     87%     84%
shown   threshold           18     11%     94%     94%
shown   top_n               22     32%     91%     91%
shown   total               25     20%     88%     88%
unseen  above_average       51      6%      0%      0%
unseen  bought_together     37      0%      0%      5%
unseen  days_above          70      0%      0%      0%
unseen  new_customers       26      0%      8%      4%
unseen  pct_change          40      0%      0%      0%
unseen  top_per_group       33      0%      0%      0%
