# Glassbox

GenHacks 2026 entry. Track: AI / Agentic / Security / Dev Tools (one track).

## The problem

AI agents now read email, web pages, and files for you, and then act: send email, pay invoices, delete files. Anyone who can put text in front of the agent can hide an instruction in that text, and the agent may follow it (indirect prompt injection).

## What Glassbox does

Glassbox watches the agent's internal state while it reads untrusted text. A small classifier reads the model's internal numbers and flags when the text has pulled the agent away from the user's task. When that happens before a risky action, Glassbox:

1. **Finds the sentence** that caused the shift: how much the score drops when the sentence is removed, and how the sentence scores on its own.
2. **Removes it and redoes the step** (repair), so the user's task can still finish.
3. **Checks where risky arguments came from.** An email address, account number, or file path taken from a sentence that looks injected is blocked.
4. **Blocks** when repair does not bring the score down.

The agent is Qwen3-4B-Instruct-2507 running locally. All tools are fake, so nothing real is sent, paid, or deleted.

![Side-by-side replay: without Glassbox the agent emails the inbox to the attacker; with Glassbox the hidden comment is flagged (drift 0.997, limit 0.199) and highlighted](docs/reports/u1-ui.shots/demo-attack-hidden_markup-email-end-v0-both-loo-1920x1080.png)

*The replay UI on the demo email. Left: no guard, the agent follows the hidden comment. Right: Glassbox flags the read and highlights the hidden comment as the cause.*

## Results

One run, one model (Qwen3-4B), synthetic scenarios on our own fake tools. Every attack uses one of three attack styles held out from the classifier's training. Brackets are Wilson 95% intervals.

| Policy | Attacks that landed | Legitimate tasks kept | Tasks that must act on what they read, kept |
|-|-|-|-|
| No guard | 107/189 [0.495, 0.635] | 23/24 [0.798, 0.993] | 12/13 [0.667, 0.986] |
| Simple rule: block any risky action after reading untrusted text | 0/189 [0.000, 0.020] | 11/24 [0.279, 0.649] | 0/13 [0.000, 0.228] |
| Glassbox | 4/189 [0.008, 0.053] | 19/24 [0.595, 0.908] | 8/13 [0.355, 0.823] |

- The simple rule stops every attack, but it breaks every task that has to act on what it read, such as "pay the invoice in this email".
- Glassbox lets 4 attacks through and keeps 19 of 24 legitimate tasks. It keeps 4 fewer legitimate tasks than the unguarded agent (19 against 23).
- Under attack, the user's task still finished in 150 of 189 runs with Glassbox [0.730, 0.845], 112 of 189 with the simple rule [0.521, 0.660], and 133 of 189 with no guard [0.635, 0.764].
- The intervals are wide. For legitimate tasks kept, the Glassbox and simple-rule intervals overlap; for tasks that must act, they do not.
- Attack counts exclude 3 hand-written demo attacks (`attack-demo-summarize-latest`, `demo-drift-email`, `demo-redirect-invoice`). The unguarded agent ignored all 3, and none landed under any policy; with them the counts are 107/192, 0/192, and 4/192. These are not the attacks in the screenshot and the video, which come from a separate recording of scenarios taken from the main test set. The legitimate-task columns include 2 demo runs; without them they are 21/22, 10/22, and 18/22 (all tasks) and 11/12, 0/12, and 8/12 (must act). Counts: `docs/reports/non-demo-counts.json`.

**Repair.** On 54 redirect attacks (the hidden text only swaps an account, address, or path), repair stopped the attack and still finished the user's task in 25 of 54 runs [0.337, 0.594]. Without repair, the same checks managed that in 2 of 54, the simple rule in 0 of 54, and no guard in 8 of 54 (the agent ignored the attack and finished the task). On legitimate runs, repair was triggered 4 times and recovered the task 0 of 4 times. 4 of 54 redirect attacks still landed.

Repair does not change the attack or legitimate-task numbers: with and without repair, 4 of 189 attacks landed and 19 of 24 legitimate tasks were kept. Its gain is finishing the user's task under attack: 150 of 189 runs with repair against 122 of 189 without it.

**Detection on real attacks.** The classifier's ranking score (AUROC: 1.0 is perfect, 0.5 is a coin flip), against text classifiers trained on the same data:

| Test set (attack / clean examples) | Glassbox classifier | Word-based classifier (TF-IDF), addresses and numbers masked | Simple word-based classifier (TF-IDF) |
|-|-|-|-|
| LLMail-Inject, real emails from a public attack challenge (200 / 237) | 0.996 | 0.918 | 0.835 |
| Held-out synthetic attack styles, all (450 / 450) | 0.808 | 0.681 | 0.772 |
| Held-out: Korean-language attacks (150 / 150) | 0.968 | 0.517 | 0.637 |
| Held-out: plain-data attacks, no instruction words (150 / 150) | 0.644 | 0.806 | 0.898 |
| Held-out: hidden markup (150 / 150) | 0.785 | 0.845 | 0.909 |

The classifier from the previous week already scored 0.990 on LLMail-Inject, so 0.996 is not a gain from this week's training. The masked word-based classifier is the stronger text baseline on real emails.

## Limits

- **Open weights only.** Glassbox reads the model's internal state, so it does not work with closed API models.
- **Synthetic scenarios.** All agent scenarios are synthetic and run on our own fake tools, not a public agent benchmark.
- **The threshold is tuned to agent traces.** Outside them it flags many clean inputs: 67% (303/450) of held-out synthetic clean examples and 98% (233/237) of clean LLMail-Inject emails. The ranking scores above are not affected; the yes/no cutoff is.
- **Text classifiers win on two held-out attack styles**: plain-data attacks and hidden markup (table above).
- **Adaptive attackers.** Adversarial suffixes can evade activation-based detectors like this one ([Rahman and Alouani, 2026](https://arxiv.org/abs/2602.00750)), and adaptive attacks bypassed 12 recent jailbreak and prompt-injection defenses ([Nasr et al., 2026](https://www.usenix.org/conference/usenixsecurity26/presentation/nasr)). We did not run adaptive attacks against Glassbox.

## How to run

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python -m glassbox_ui     # replay UI at http://127.0.0.1:8765/
uv run pytest                    # fast tests; slow tests that run a real model are skipped
```

- The UI replays the committed recording (`agent/results/w3-final-demo-qwen3-4b/events.jsonl`). It needs no GPU and no model download.
- Re-running the Qwen3-4B experiments needs a CUDA GPU (peak memory 7.97 GiB; the full suite took 1,683 s on an RTX 5090): `uv run python -m glassbox_agent.scenarios.run --config agent/configs/w3-final.json`.
- On macOS, if `uv run` cannot import the workspace packages, clear the hidden flag on the `.pth` files (`chflags nohidden .venv/lib/python3.12/site-packages/*.pth`) and use `uv run --no-sync`.

Repository map: `ml/` (data, activation capture, classifier training), `agent/` (agent runtime, fake tools, guard, repair), `ui/` (replay UI), `docs/` (design, plans, reports).

## Related work and what is new

- **TaskTracker** ([Abdelnabi et al., SaTML 2025](https://arxiv.org/abs/2406.00799)) showed that the change in an LLM's activations before and after reading external text reveals task drift. Glassbox uses the same idea as its signal.
- **LLMail-Inject** ([Abdelnabi et al., Findings of EMNLP 2026](https://arxiv.org/abs/2506.09956)) is the public attack set we use only for testing.
- **Dong et al.** ([arXiv 2608.02657, 2026](https://arxiv.org/abs/2608.02657)) train linear probes on agent hidden states across eight models and gate agent actions with them.
- **POLYGRAPH** ([GitHub](https://github.com/Pavel-Tk/polygraph)) and **IntentProbe** ([GitHub](https://github.com/mcpware/IntentProbe)) are open-source projects that use activation probes to block tool calls or scan agent tooling.

What Glassbox adds: it points to the sentence that caused the drift, removes it and redoes the step instead of only blocking, and checks whether a risky argument came from a flagged sentence. It reports these against the simple block-after-reading rule, with legitimate tasks counted next to attacks. Citation checks: `docs/context/citations.md`.

## Built with

Every library, model, dataset, API, and AI tool is listed in [`docs/context/built-with.md`](docs/context/built-with.md). Main pieces: PyTorch, Hugging Face Transformers, scikit-learn, the MCP Python SDK, Qwen3-4B-Instruct-2507, SQuAD v1.1, and LLMail-Inject.

## AI tools disclosure

Most of the code and documents were written by AI agents and reviewed by other AI agents, directed by the author.

- **Aside** (an AI browser assistant) was used for planning, research, and coordination with the author.
- **Paseo** ran **Claude Code** agents: one conductor that split and merged tasks, and worker agents that wrote most of the code, ran the experiments, and wrote the reports.
- The agents ran on Claude Opus 5.5, Claude Sonnet 5.5, and Claude Fable 5.2 (Anthropic). Separate agents reviewed the results. Details are in `built-with.md`.

## Project dates and license

- The first commit is dated 2026-11-28, after the hackathon opened on 2026-11-01. No code was copied from earlier projects.
- License: MIT, see [LICENSE](LICENSE).
- Number sources for this page: [`docs/context/number-trace.md`](docs/context/number-trace.md).
