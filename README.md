<h1 align="center">Procedo</h1>

<p align="center">
  <b>Learning process references from passing runs to evaluate computer-use agents</b>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#metrics">Metrics</a>
</p>

Computer-use agents are scored almost entirely by task success. A pass/fail check treats every passing run as equivalent and every failing run as equivalent, even when one agent finishes in 3 steps and another wanders for 15, or when one failing agent stops a step short of the goal and another never leaves the first screen. As step budgets grow, more agents eventually pass and the binary score stops telling them apart.

Hand-writing a reference trajectory for every task does not fix this. It is laborious, and most tasks have several valid routes, so there is no single ground truth to write down.

**Procedo learns the reference instead.** From a task instruction and three or more successful runs, it builds a state machine of the routes those runs took, extracts the milestones every successful run passes through, and scores any new run against them.

<p align="center">
  <img src="docs/figures/teaser.png" alt="Ten agents that all pass the same OSWorld task, compared by Procedo" width="100%">
</p>

The ten agents that OSWorld-Verified marks as passing the Amazon-privacy task at a 15-step budget, all with the same score. Top: the reference route Procedo merged from passing runs. Each row shows one agent's states, shaded by the route state each aligns to, with a dot sized by its distance from that state. The agents take 3 to 15 states and leave the route at different points. Procedo's extra-state count (A3) and route distance (DTW) tell them apart. Lower is better for both.

## How it works

<p align="center">
  <img src="docs/figures/pipeline.png" alt="Procedo pipeline: passing traces, merged state machine, dominator tree" width="100%">
</p>

Procedo on the OSWorld-Verified task "Compare iPhone 15 Pro Max with iPhone 14 Pro Max and iPhone 13 Pro Max" (15-step budget). (a) Three of the seven passing traces, one screenshot per state. (b) Merging the seven traces under task-aware equivalence gives a 15-state machine. (c) Its dominator tree keeps three milestones, numbered in every panel, that every passing run must visit.

1. **Calibrate.** Procedo compares the final screens of the passing runs and keeps the largest group that agree, so a run that "passed" in an unusual end state does not distort the reference.
2. **Merge.** Each run becomes a chain of screenshots. Procedo overlays the chains and merges screens that show the same functional UI state. Visually near-identical screens merge directly. Other pairs go to a multimodal LLM judge that uses equivalence rules derived from the task instruction (for example, "ignore the clock, but the setting must be enabled"). The result is a reference state machine that contains every route the runs took, including routes no single run walked end to end.
3. **Extract milestones.** A dominator analysis keeps the states that lie on every route from the start to the goal. These are the task's mandatory milestones.
4. **Score.** A new run is aligned to the state machine and the milestones to produce the metrics below.

The task instruction matters. Without it, 4 of 27 references fail to form, and the rest grow from 2.1 to 7.7 milestones on average because cosmetic differences get mistaken for new states.

## Metrics

Each metric answers one question about a run. All of them appear in the JSON report under the key shown.

### For runs that passed

**[`economy`] How directly did it reach the goal?**

Counts the extra work a run did compared with the ideal path through the milestones.

- `A1`: screens that match no milestone (excursions)
- `A2`: times the run came back to a screen it had already seen
- `A3`: edit distance to the ideal path (extra steps plus skipped milestones)
- `S_opt` = 1 / (1 + A3 / ideal path length), from 0 to 1. A run that follows the ideal path exactly scores 1.

Longer runs naturally score worse here, since extra steps are what it counts.

**[`parsimony`] How much time did it spend off the milestones?**

- `C1`: steps taken between consecutive milestones
- `C2`: times the run went back to a milestone it had already cleared
- `C3`: share of steps that were not on a milestone
- `S_pars` = 1 − that share, from 0 to 1

**[`conformance`] Did it follow the routes other agents took?**

The DTW distance between the run's screenshots and the reference routes (`dtw_longest`, `dtw_shortest`, `dtw_best_route`). It does not depend on how many steps the run took. A large distance means the run did something the reference runs did not. That can be a mistake or an unrequested side effect, but it can also be a valid shortcut, so treat it as a flag to inspect, not as a quality score.

### For runs that failed

**[`milestone_progress`] How far did it get, and where did it get stuck?**

- `S_prog`: fraction of milestones reached in order, from 0 to 1 (partial credit)
- `bottleneck_node_id`: the first milestone the run never reached
- `total_states_tried`: how many screens the run visited

Failing agents can then be grouped by the screen where they stalled, instead of all counting as the same failure.

**[`soft_milestone_progress`] What if the task has no intermediate milestones?**

Many tasks have only a start and a goal that every run shares. Soft milestones are screens visited by at least half of the reference runs, which gives partial credit even then.

### Comparing agents fairly

If an agent's own runs helped build the reference, it would be compared against itself. Pass `--loao` (leave one agent out) and each agent is scored against a reference rebuilt without its runs.

## Quickstart

### Install

```bash
git clone https://github.com/reSHARMA/Procedo.git
cd Procedo
pip install -e ".[dev]"
pytest
```

### Configure the LLM judge

Any vision-capable chat model works. Set `PROCEDO_LLM="provider:model[:temperature]"` in the environment or a `.env` file.

```bash
# OpenAI, or any OpenAI-compatible server (vLLM, OpenRouter, ...)
export PROCEDO_LLM="openai:gpt-4o"
export OPENAI_API_KEY="sk-..."
# export OPENAI_BASE_URL="http://localhost:8000/v1"

# Azure OpenAI
# export PROCEDO_LLM="azure:<deployment-name>"
# export AZURE_OPENAI_API_KEY="..." AZURE_OPENAI_ENDPOINT="https://<resource>.openai.azure.com"

# Ollama (OLLAMA_URL defaults to http://localhost:11434/v1)
# export PROCEDO_LLM="ollama:qwen2.5vl"
```

Responses are cached in `.procedo_cache.db` (change with `PROCEDO_CACHE_PATH`), so re-running costs nothing.

To try Procedo without an LLM, pass `--no-llm`. Screens then merge only when they are visually near-identical (pHash distance ≤ 6, SSIM ≥ 0.90, ≤ 5% changed pixels). This is stricter and works best on deterministic UIs.

### Prepare runs

Each run is a folder of screenshots, ordered by the numbers in their file names:

```text
runs/agent_a/
  step_0.png
  step_1.png
  ...
  step_12.png
  actions.json   # optional: list of actions between consecutive screenshots
```

Use at least three or four successful runs per task, ideally from different agents, so the reference covers more than one route.

### Build a reference

```bash
procedo build \
  --task "Enable Do Not Track in Chrome settings" \
  --passing runs/agent_a runs/agent_b runs/agent_c runs/agent_d \
  --agent-ids agent_a agent_b agent_c agent_d \
  -o refs/do_not_track
```

This writes the merged state machine (`merged_pta.json`), the milestone tree (`ground_truth.json`), the calibration report (`terminal_calibration.json`), and a summary (`reference_meta.json`).

### Score runs

```bash
procedo eval \
  --ref refs/do_not_track \
  --traces runs/agent_a runs/agent_x \
  --agent-ids agent_a agent_x \
  --loao \
  -o report.json
```

Each run gets a report like this one, for a passing run that took a detour and came back:

```json
{
  "economy":   { "A1_extra_states_outside_sm": 1, "A2_cycles_total": 1, "A3_distance_from_ideal": 3, "A3_ideal_path_len": 3, "S_opt": 0.5 },
  "parsimony": { "C1_steps_between_dom_nodes_sum": 3, "C3_optional_steps": 3, "C3_critical_steps": 3, "S_pars": 0.5 },
  "milestone_progress": { "S_prog": 1.0, "milestones_matched": 3, "milestones_total": 3, "predicts_pass": true },
  "conformance": { "dtw_longest": 0.1667, "dtw_shortest": 0.1667, "dtw_best_route": 0.1667 }
}
```

### Python API

```python
from procedo import build_reference, evaluate_batch

ref = build_reference(
    ["runs/agent_a", "runs/agent_b", "runs/agent_c", "runs/agent_d"],
    task_instruction="Enable Do Not Track in Chrome settings",
    agent_ids=["agent_a", "agent_b", "agent_c", "agent_d"],
    output_dir="refs/do_not_track",
)

report = evaluate_batch(
    ["runs/agent_a", "runs/agent_x"],
    ref,
    outcomes=["pass", "fail"],
    agent_ids=["agent_a", "agent_x"],
    loao=True,
)
print(report["summary"])
```

## Citation

If you use Procedo, please cite:

```bibtex
@misc{sharma2026procedolearningprocessreferences,
      title={Procedo: Learning Process References from Passing Runs to Evaluate Computer-Use Agents}, 
      author={Reshabh K Sharma and Gaurav Mittal and Yu Hu},
      year={2026},
      eprint={2612.50281},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.50281}, 
}
```

## License

MIT
