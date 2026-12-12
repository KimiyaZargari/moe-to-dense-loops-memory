# Screening: teacher vs math_distill_100M

Accuracy in % +- binomial SE. Multiple choice: acc_norm (raw acc in brackets where lm_eval reports it); bAbI: exact match. 5-shot, except BBH (3-shot: the tasks ship 3 exemplars). bf16.

| task | n | chance | floor | teacher | math_distill_100M |
|---|---|---|---|---|---|
| arc_challenge | 1172 | 25.0 | 26.5 | 38.4 +- 1.4 (36.3) | 29.2 +- 1.3 (26.3) |
| babi_qa1 | 1000 | 16.7 | 18.7 | 63.9 +- 1.5 | 45.6 +- 1.6 |
| babi_qa2 | 1000 | 16.7 | 18.7 | 32.2 +- 1.5 | 22.4 +- 1.3 |
| babi_qa3 | 1000 | 16.7 | 21.5 | 24.9 +- 1.4 | 16.8 +- 1.2 |
| leaderboard_bbh_tracking_shuffled_objects_three_objects | 250 | 33.3 | 35.2 | 33.6 +- 3.0 | 32.8 +- 3.0 |
| leaderboard_bbh_tracking_shuffled_objects_five_objects | 250 | 20.0 | 21.6 | 16.8 +- 2.4 | 21.2 +- 2.6 |
| leaderboard_bbh_tracking_shuffled_objects_seven_objects | 250 | 14.3 | 15.6 | 13.6 +- 2.2 | 14.4 +- 2.2 |
| leaderboard_bbh_logical_deduction_three_objects | 250 | 33.3 | 34.4 | 36.8 +- 3.1 | 30.4 +- 2.9 |
| leaderboard_bbh_logical_deduction_five_objects | 250 | 20.0 | 22.4 | 23.2 +- 2.7 | 22.4 +- 2.6 |
| leaderboard_bbh_logical_deduction_seven_objects | 250 | 14.3 | 15.2 | 13.6 +- 2.2 | 15.2 +- 2.3 |
| leaderboard_bbh_boolean_expressions | 250 | 50.0 | 54.0 | 70.8 +- 2.9 | 52.0 +- 3.2 |
| piqa | 1838 | 50.0 | 50.5 | 75.6 +- 1.0 (75.8) | 65.8 +- 1.1 (66.0) |
