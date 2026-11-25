# Thinking On vs. Off: Does Reasoning Help the Agent?

We ran twelve model pairs on the 120 tasks in the local environment, once with reasoning ("thinking") off and once with it on. Nine are hybrid models where one checkpoint toggles reasoning through `enable_thinking`: three Qwen3, three Qwen3.5, `qwen3.6-35b-a3b`, `qwen3.8-27b` and `s5-nano`. Tucano3 has no hybrid checkpoint, so each `Tucano3-<size>-Instruct` (off) is paired with its sibling `Tucano3-<size>-Think` (on), which always reasons. All other settings are the same within a pair (20 steps, planning on, same snapshot), except the per-step generation budget: the six models with a 262,144-token window ran with 16,384 tokens per step instead of 8,192. Qwen3 (40,960) and Tucano3 (32,768) kept 4,096. All numbers come from [`tools/analyze_think_on_off.py`](../tools/analyze_think_on_off.py). Accuracy is the leaderboard's *answer accuracy*: an attempt counts whenever its recorded answer matches the gold (`answer_match`).

## Verdict

**Reasoning makes the agent worse on EvidenceQuest, and the loss comes from broken actions, not from worse reasoning.**

- **Accuracy drops.** Pooled over the nine hybrid models, accuracy falls from 47.1% to 39.8% (−7.3 pp; 127 tasks lost vs. 48 gained; McNemar p < 10⁻⁸). Eleven of twelve pairs lose or tie. Only `qwen3.5-4b` gains (+2.5 pp, not significant), and only `s5-nano` changes significantly after Holm correction (−31.7 pp).
- **The reasoning itself is not the problem.** On the 597 hybrid tasks where the thinking attempt never produced a broken step, off and on solve almost the same number of tasks (348 vs. 338; p = 0.35).
- **Broken steps are the problem.** With thinking on, 1–95% of agent steps contain no executable `<code>` block, against ≤ 2% with thinking off (14–18% for `qwen3.5-0.8b` and `Tucano3-0.5B`). The step is wasted, and attempts run into the 20-step limit.
- **Doubling the budget rarely helps.** A step that goes past 8,192 tokens almost always runs on to 16,384 without finishing (344 of 363 steps). Only 8 of the 383 successful attempts in the traced doubled runs needed such a step.
- **It is expensive.** Total agent time rises from 39 h to 254 h (6.5×) and output tokens from 11.9M to 85.9M (7×).

## Results

**Table 1. Accuracy and step health per pair (120 tasks each; off / on).**

| Pair | Budget/step | Off % | On % | Δ pp | Holm p | No-code steps % | Time/attempt (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen3.6-35b-a3b` | 8,192 / 16,384 | 99.2 | 92.5 | −6.7 | 0.193 | 0 / 21 | 19 / 148 |
| `qwen3.8-27b` | 8,192 / 16,384 | 98.3 | 97.5 | −0.8 | 1.000 | 0 / 2 | 39 / 56 |
| `qwen3.5-4b` | 8,192 / 16,384 | 80.0 | 82.5 | +2.5 | 1.000 | 2 / 1 | 95 / 162 |
| `s5-nano` | 8,192 / 16,384 | 78.3 | 46.7 | −31.7 | < 0.001 | 0 / 25 | 84 / 1,368 |
| `qwen3-4b` | 4,096 / 4,096 | 38.3 | 31.7 | −6.7 | 1.000 | 0 / 44 | 56 / 335 |
| `Tucano3-4B` | 4,096 / 4,096 | 33.3 | 24.2 | −9.2 | 0.692 | 1 / 18 | 83 / 346 |
| `qwen3.5-2b` | 8,192 / 16,384 | 16.7 | 5.8 | −10.8 | 0.146 | 2 / 49 | 285 / 2,282 |
| `qwen3-1.7b` | 4,096 / 4,096 | 10.0 | 1.7 | −8.3 | 0.070 | 1 / 60 | 41 / 103 |
| `Tucano3-1.5B` | 4,096 / 4,096 | 7.5 | 1.7 | −5.8 | 0.523 | 2 / 15 | 67 / 166 |
| `qwen3.5-0.8b` | 8,192 / 16,384 | 3.3 | 0.0 | −3.3 | 0.750 | 18 / 95 | 292 / 1,823 |
| `Tucano3-0.5B` | 4,096 / 4,096 | 0.8 | 0.8 | 0.0 | 1.000 | 14 / 93 | 96 / 601 |
| `qwen3-0.6b` | 4,096 / 4,096 | 0.0 | 0.0 | 0.0 | 1.000 | 1 / 43 | 19 / 242 |

*No-code steps* are agent steps whose output held no executable `<code>` block (agent steps minus logged tool calls). The harness answers them with a parsing error and the step is lost.

Above the floor, accuracy loss tracks the no-code rate. The two models that keep it at 1–2% with thinking on (`qwen3.5-4b`, `qwen3.8-27b`) are the two that do not lose accuracy; `s5-nano` wastes a quarter of its steps and loses 32 pp.

## Why thinking steps break

The traces show three ways a thinking step ends without code (Table 2):

1. **The reasoning exhausts the budget.** The model is still reasoning when it reaches the per-step token limit, so no answer is emitted. This dominates for `s5-nano`, `Tucano3`, `qwen3-0.6b` and `qwen3-4b`. `Tucano3-0.5B-Think` hits its 4,096-token limit on 83% of its steps. The two Qwen3.5 runs too large to trace (`0.8b`, `2b`) average 15.2k and 8.8k output tokens per step against a 16,384 budget, so the same failure is likely the cause.
2. **The reasoning closes but the `<code>` opener is missing.** After `</think>` the model writes its action or answer without opening the code block: `35366</code>` (`qwen3.6-35b-a3b`), `final_answer(17923)</code>` (`qwen3-4b`). This is the main failure of `qwen3-1.7b` (55% of its steps) and of `qwen3.6-35b-a3b`. In 18 failed attempts, such an unparsed output already contained the correct answer.
3. **Generation stops inside the reasoning** below the budget, before `</think>`. This is less frequent, except for the smallest models.

**Table 2. Thinking-on steps without code, by cause (runs whose traces could be read).**

| Pair | Action steps | No-code | Budget exhausted | Closed, no `<code>` | Stopped in reasoning |
|---|---:|---:|---:|---:|---:|
| `qwen3.6-35b-a3b` | 715 | 146 | 44 | 101 | 1 |
| `qwen3.8-27b` | 537 | 13 | 2 | 1 | 10 |
| `qwen3.5-4b` | 837 | 12 | 12 | 0 | 0 |
| `s5-nano` | 1,406 | 343 | 243 | 48 | 52 |
| `qwen3-4b` | 1,035 | 440 | 188 | 225 | 27 |
| `Tucano3-4B-Think` | 1,833 | 325 | 270 | 38 | 17 |
| `qwen3-1.7b` | 1,350 | 782 | 23 | 736 | 23 |
| `Tucano3-1.5B-Think` | 1,887 | 270 | 191 | 71 | 8 |
| `Tucano3-0.5B-Think` | 2,209 | 1,959 | 1,740 | 38 | 181 |
| `qwen3-0.6b` | 1,561 | 643 | 433 | 55 | 155 |

## The doubled budget

For runs that received double the token budget, 363 of 3,495 action steps used more than 8,192 tokens, and 344 of those ran all the way to 16,384. Only 8 of 383 successful attempts (4 for `qwen3.6-35b-a3b`, 3 for `s5-nano`, 1 for `qwen3.8-27b`) contained a step that the old 8,192 budget would have truncated. Reasoning that does not conclude within ~8k tokens rarely concludes at all, so the extra budget mostly doubles the cost of runaway steps, without actually increasing the number of successful reasoning completions. `s5-nano` is the clearest case: 258 of its steps hit 16,384, and its attempts take 16× longer than with thinking off.

## Takeaway

On a multi-step, tool-heavy benchmark, reasoning mode hurts small and mid-sized hybrid models and does not help large ones. The loss is a format and budget failure: when the thinking step yields valid code, it is as good as the non-thinking step.
