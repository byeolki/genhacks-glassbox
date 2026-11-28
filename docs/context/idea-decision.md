# GenHacks: Project Decision (tentative, 2026-11-28)

## Pick: Glassbox (AI / Agentic / Security / Dev Tools track)

A local open-weight agent (Qwen/Llama ~8B on RTX 5090) uses MCP tools to browse and read email/files.
A linear probe on the residual stream detects the moment the model's task gets hijacked by injected text.
Glassbox then:

1. **Detects** the hijack before the tool call is executed.
2. **Localizes** which span of the tool output caused it (token-level heatmap).
3. **Repairs** instead of only blocking: masks or quarantines the culprit span and lets the agent finish the original task.

## Why this over the alternatives

- The original A/B/C ideas (MCP taint firewall, agent replay debugger, bisect agent) all have close existing tools
  (taintmcp, LangGraph time travel, agent-replay, Copilot CI autofix). Creativity would score low.
- Stroke screening apps (healthcare backup) are a common hackathon theme: StrokeShield (Devpost), StrokeSense (HackMIT 2026),
  CerebroAegis, NeuqoSight. Not a differentiated backup.
- Glassbox matches the builder's interpretability research strength, and the "brain scan catches the attack" demo is
  understandable to generalist judges in under 3 minutes.

## Prior work to cite and differentiate against

| Work | What it does | Our difference |
|-|-|-|
| Microsoft TaskTracker | Activation-delta probe for task drift (research) | Live agent integration, localization, repair |
| POLYGRAPH (hackathon build) | TaskTracker-style probe + conformance monitor on AgentDojo banking, blocks calls | Repair instead of block, visual localization |
| IntentProbe | Activation probe scanning MCP tool descriptions before install | Runtime, on tool outputs during execution |
| ICME preflight-instruments | Probe + Prompt Guard ensemble with ZK proof | Agent runtime + repair, not proof |
| arXiv 2608.02657, 2610.04575 | Probes encode IPI exposure; alarm-policy validity on AgentDojo | Cite as evidence; report utility, not just AUROC |

Known weakness to address honestly: adversarial suffixes can evade probe detectors (arXiv 2602.00750).
Report both attack success rate and utility, and include an unseen-attack split.

## Plan (solo, part-time)

| Week | Dates | Goal |
|-|-|-|
| 1 | 11/30 - 12/6 | New repo, first commit. Agent + MCP tools on local model, activation hooks, dataset generation, per-layer probe |
| 2 | 12/7 - 12/13 | Live detection before tool calls, span localization |
| 3 | 12/14 - 12/20 | Repair step, AgentDojo subset eval (ASR + utility) vs Prompt Guard baseline |
| 4 | 12/21 - 12/24 | Heatmap UI, unseen-attack eval, polish |
| - | 12/25 - 12/26 | 3-min demo video, Devpost page, user approves submission |

## Open items

- Confirm with the user before submitting anything.
- Check whether the same project could also be submitted to Arbiter Hacks (not decided).
