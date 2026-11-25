# EvidenceQuest Leaderboard 🏆

Performance of models evaluated on [EvidenceQuest](../README.md).

## Pass@3 Local

Three tries per task, with the agent's tools served from a local, frozen snapshot of the web sources. **Main result.**

| Model | Answer accuracy | Answer accuracy SE | Pass@3 | Pass@3 SE | Tasks solved (≥ 1) | Max steps | Avg tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V4.1-Flash | 99.17% | 0.48% | 100.00% | 0.00% | 120 | 0.83% | 47,112 |
| Qwen3.8-27B | 99.17% | 0.83% | 99.17% | 0.83% | 119 | 0.83% | 44,750 |
| GLM-5.3-Flash | 97.22% | 0.93% | 100.00% | 0.00% | 120 | 0.28% | 38,111 |
| GPT-6-Luna | 94.72% | 1.18% | 100.00% | 0.00% | 120 | 1.11% | 41,961 |
| Qwen3.6-35B-A3B | 94.17% | 2.15% | 94.17% | 2.15% | 113 | 4.17% | 90,574 |
| Mistral-Small-1126 | 81.39% | 2.92% | 90.83% | 2.65% | 109 | 4.17% | 83,344 |
| Qwen3.5-4B | 78.33% | 3.78% | 78.33% | 3.78% | 94 | 8.33% | 113,428 |
| Tucano3-35B-A3B-Think | 76.67% | 3.84% | 77.50% | 3.83% | 93 | 12.50% | 101,542 |
| S5-Nano | 75.00% | 3.91% | 76.67% | 3.88% | 92 | 21.39% | 149,995 |
| Tucano3-35B-A3B-Instruct | 67.50% | 4.26% | 68.33% | 4.26% | 82 | 23.33% | 129,100 |
| GPT-5.4-Nano | 53.61% | 2.99% | 86.67% | 3.12% | 104 | 4.44% | 58,529 |
| LFM2.5-24B-A2B | 48.61% | 4.56% | 49.17% | 4.58% | 59 | 35.28% | 166,495 |
| Tucano3-4B-Instruct | 34.44% | 3.88% | 45.00% | 4.56% | 54 | 59.44% | 250,629 |
| Qwen3-4B | 33.61% | 4.11% | 38.33% | 4.46% | 46 | 33.33% | 157,503 |
| Tucano3-4B-Think | 21.11% | 3.23% | 30.83% | 4.23% | 37 | 60.28% | 325,004 |
| Qwen3.5-2B | 17.50% | 3.48% | 17.50% | 3.48% | 21 | 73.33% | 754,477 |
| lumi-4B | 15.83% | 3.35% | 15.83% | 3.35% | 19 | 68.61% | 699,752 |
| Qwen3-1.7B | 12.50% | 2.71% | 18.33% | 3.55% | 22 | 42.22% | 196,688 |
| Tucano3-1.5B-Instruct | 5.28% | 1.76% | 8.33% | 2.53% | 10 | 84.72% | 333,035 |
| Qwen3.5-0.8B | 5.00% | 2.00% | 5.00% | 2.00% | 6 | 85.83% | 748,796 |
| Tucano3-1.5B-Think | 3.61% | 1.30% | 7.50% | 2.41% | 9 | 61.67% | 319,535 |
| AMALIA-9B-0626-DPO | 1.67% | 0.87% | 3.33% | 1.65% | 4 | 78.33% | 374,234 |
| Tucano3-0.5B-Instruct | 0.83% | 0.62% | 1.67% | 1.17% | 2 | 83.61% | 329,706 |
| Qwen3-0.6B | 0.28% | 0.28% | 0.83% | 0.83% | 1 | 66.94% | 166,908 |
| Gemma-3-Gaia-PT-BR-4b-it | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 75.83% | 320,523 |
| Tucano3-0.5B-Think | 0.00% | 0.00% | 0.00% | 0.00% | 0 | 86.67% | 546,942 |

## Pass@1 Live

One try per task, with the agent's tools calling the live web.

| Model | Answer accuracy | Answer accuracy SE | Max steps | Avg tokens |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 99.17% | 0.83% | 0.83% | 54,274 |
| Qwen3.6-35B-A3B | 94.17% | 2.15% | 2.50% | 61,792 |
| S5-Nano | 79.17% | 3.72% | 20.83% | 148,297 |
| Qwen3.5-4B | 65.00% | 4.37% | 24.17% | 221,275 |
| LFM2.5-24B-A2B | 50.00% | 4.58% | 35.00% | 194,061 |
| Qwen3-4B | 35.83% | 4.40% | 34.17% | 160,527 |
| Tucano3-4B-Instruct | 28.33% | 4.13% | 65.83% | 217,229 |
| AMALIA-9B-0626-DPO | 5.00% | 2.00% | 70.83% | 342,379 |
| Gemma-3-Gaia-PT-BR-4b-it | 0.00% | 0.00% | 75.83% | 389,579 |
| lumi-4B | 0.00% | 0.00% | 85.83% | 691,261 |

## Closed Book

One try per task with no tools (`--no-tools`): the model can only answer from its own knowledge.

| Model | Answer accuracy | Answer accuracy SE | Max steps | Avg tokens |
| --- | ---: | ---: | ---: | ---: |
| GPT-6.1-Sol | 13.33% | 3.12% | 0.00% | 3,167 |
| GPT-6-Luna | 12.50% | 3.03% | 10.00% | 25,287 |
| DeepSeek-V4-Pro | 7.50% | 2.41% | 2.50% | 19,448 |
| DeepSeek-V4.1-Flash | 0.83% | 0.83% | 10.00% | 30,666 |
| GPT-6.1-Terra | 0.83% | 0.83% | 0.00% | 3,985 |
| GPT-5.4-Nano | 0.00% | 0.00% | 53.33% | 70,674 |
| LFM2.5-24B-A2B | 0.00% | 0.00% | 6.67% | 92,357 |
| Mistral-Medium-1126 | 0.00% | 0.00% | 2.50% | 38,540 |
| Mistral-Small-1126 | 0.00% | 0.00% | 0.00% | 14,713 |
| Qwen3-4B | 0.00% | 0.00% | 4.17% | 19,678 |
| Qwen3.5-4B | 0.00% | 0.00% | 51.67% | 479,355 |
| Qwen3.6-35B-A3B | 0.00% | 0.00% | 27.50% | 365,296 |
| Qwen3.8-27B | 0.00% | 0.00% | 25.83% | 135,107 |

## Pass@1 Local — Think ON vs. OFF

One try per task on local tools, comparing hybrid models (the same model with thinking enabled vs. disabled). Sorted by Think ON accuracy.

| Model | Think OFF accuracy | Think ON accuracy | Δ accuracy | Think OFF max steps | Think ON max steps | Think OFF avg tokens | Think ON avg tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8-27B | 98.33% ± 1.17% | 97.50% ± 1.43% | -0.83 pp | 1.67% | 0.00% | 46,571 | 57,988 |
| Qwen3.6-35B-A3B | 99.17% ± 0.83% | 92.50% ± 2.41% | -6.67 pp | 0.00% | 5.00% | 48,280 | 165,811 |
| Qwen3.5-4B | 80.00% ± 3.67% | 82.50% ± 3.48% | +2.50 pp | 11.67% | 10.83% | 116,261 | 137,364 |
| S5-Nano | 78.33% ± 3.78% | 46.67% ± 4.57% | -31.66 pp | 19.17% | 35.00% | 162,469 | 712,409 |
| Qwen3-4B | 38.33% ± 4.46% | 31.67% ± 4.26% | -6.66 pp | 29.17% | 25.00% | 139,606 | 152,651 |
| Qwen3.5-2B | 16.67% ± 3.42% | 5.83% ± 2.15% | -10.84 pp | 75.83% | 92.50% | 682,666 | 2,408,646 |
| Qwen3-1.7B | 10.00% ± 2.75% | 1.67% ± 1.17% | -8.33 pp | 49.17% | 42.50% | 234,041 | 151,758 |
| Qwen3.5-0.8B | 3.33% ± 1.65% | 0.00% ± 0.00% | -3.33 pp | 90.00% | 100.00% | 869,426 | 4,022,987 |

### Legend

Every model was evaluated on the same 120 tasks.

- **Model:** Identifier of the evaluated model.
- **Answer accuracy:** Mean over tasks of the per-task answer rate. For each task, an attempt counts whenever its recorded final answer matches the gold answer, even if the run did not finish cleanly (e.g. a forced answer after reaching `max_steps`); the column averages those rates over all tasks.
- **Answer accuracy SE:** Standard error of *Answer accuracy* across tasks (`std / √num_tasks`): the uncertainty of that average.
- **Pass@3:** *Secondary metric* (Pass@3 table only). Share of tasks solved in at least one of their 3 attempts.
- **Pass@3 SE:** Standard error of *Pass@3* across tasks (`std / √num_tasks`).
- **Tasks solved (≥ 1):** Number of tasks solved at least once out of the 120 evaluated; equals *Pass@3* × 120 (up to rounding).
- **Max steps:** Share of attempts that ran out of the `--max-steps` budget without producing an answer.
- **Avg tokens:** Mean total tokens per attempt (prompt + generated), averaged over all recorded traces.
- **Think OFF / ON accuracy:** *Answer accuracy* (± its SE) of the same hybrid model with thinking disabled / enabled; **Δ accuracy** is ON minus OFF, in percentage points.

> Regenerated with `python create_leaderboard.py`.
