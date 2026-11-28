# Glassbox

Entry for GenHacks 2026 (Devpost), AI / Agentic / Security / Dev Tools track. Deadline 2026-12-26 17:00 ET (2026-12-27 07:00 KST).

Glassbox watches an LLM agent's internal activations while it reads untrusted tool output. A linear probe on the residual stream detects when injected text hijacks the agent's task, localizes the culprit span, and repairs the run instead of only blocking it.

- Contest context: `docs/context/`
- Plans and reports: `docs/plans/`, `docs/reports/`
- Agent roles and rules: `CLAUDE.md`
