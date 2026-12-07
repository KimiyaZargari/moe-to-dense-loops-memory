# Pruned-teacher check (bf16; KL is against the full teacher, T=1)

| variant | gsm8k KL / NLL / ppl | finemath KL / NLL / ppl | fineweb KL / NLL / ppl |
|---|---|---|---|
| full | 0.0000 / 0.6690 / 1.952 | 0.0000 / 1.4636 / 4.322 | 0.0000 / 2.1107 / 8.254 |
| pruned | 8.2724 / 8.9271 / 7533.383 | 6.7644 / 8.2245 / 3731.092 | 5.6347 / 7.7459 / 2311.989 |
| pruned_uniform | 8.4600 / 9.1038 / 8989.346 | 7.4352 / 8.8952 / 7296.812 | 6.0732 / 8.1847 / 3585.506 |
