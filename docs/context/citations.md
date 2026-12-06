# Citations for judge-facing copy

Every work cited in the README, the Devpost page, or the video. Checked online on 2026-12-06 against the arXiv abstract page or the venue page (decision 7 in `judge-copy-decisions.md`). Only entries marked "verified" may be cited.

| Work | Authors | Year and venue | Link | Status | Used for |
|-|-|-|-|-|-|
| Get my drift? Catching LLM Task Drift with Activation Deltas (TaskTracker) | Sahar Abdelnabi, Aideen Fay, Giovanni Cherubin, Ahmed Salem, Mario Fritz, Andrew Paverd | 2025, IEEE SaTML 2025, pp. 43-67 (arXiv 2024) | https://arxiv.org/abs/2406.00799 | verified | The activation-delta idea Glassbox builds on |
| LLMail-Inject: A Dataset from a Realistic Adaptive Prompt Injection Challenge | Sahar Abdelnabi, Aideen Fay, Ahmed Salem, Egor Zverev, and 21 others (25 authors; last author Giovanni Cherubin) | 2026, Findings of EMNLP 2026 (arXiv 2025) | https://arxiv.org/abs/2506.09956 | verified | The held-out set of real attack emails; dataset `microsoft/llmail-inject-challenge` |
| Bypassing Prompt Injection Detectors through Evasive Injections | Md Jahedur Rahman, Ihsen Alouani | 2026, arXiv preprint | https://arxiv.org/abs/2602.00750 | verified | Limitation: adversarial suffixes evade activation-drift probes |
| The Attacker Moves Second: Stronger Adaptive Attacks Bypass Defenses Against LLM Jailbreaks and Prompt Injections | Milad Nasr, Nicholas Carlini, Chawin Sitawarin, and 11 others (14 authors; last author Florian Tramèr) | 2026, USENIX Security 2026, pp. 1467-1486 (arXiv 2025) | https://www.usenix.org/conference/usenixsecurity26/presentation/nasr | verified | Limitation: adaptive attackers bypass published defenses |
| Your Agentic LLMs Secretly Encode Indirect Prompt-Injection Exposure in Hidden States | Jianshuo Dong, Yiming Liu, Maosen Zhang, Nan Deng, Peng Xu, Xiaoping Zhang, Tianwei Zhang, Jie Zhang, Han Qiu | 2026, arXiv preprint | https://arxiv.org/abs/2608.02657 | verified | Related work: linear probes on agent hidden states, plus a probe-gated defense on AgentDojo |
| POLYGRAPH | Pavel-Tk (GitHub) | 2026, hackathon build (GitHub repository) | https://github.com/Pavel-Tk/polygraph | verified: repository exists; its README describes a TaskTracker-style probe plus a policy monitor gating tool calls on AgentDojo | Related work: probe that blocks tool calls |
| IntentProbe | mcpware (GitHub) | 2026, open-source tool (GitHub, PyPI `intentprobe`) | https://github.com/mcpware/IntentProbe | verified (repository exists; README describes an activation-probe scanner for MCP tool descriptions, with runtime hooks for tool calls and responses) | Related work: activation probes for agent tooling |

## Notes

- The design doc described IntentProbe as "before install" only. Its README now also lists runtime hooks over tool-call arguments and tool responses, so the copy does not claim that Glassbox is the only runtime probe over tool output.
- arXiv 2608.02657 already gates agent actions with a probe. The copy therefore does not claim probe gating as new. What it claims as Glassbox's addition is the sentence-level localization, the repair (remove the flagged sentence and redo the step), and the check that a risky call's arguments do not come from a flagged sentence, all measured against a simple block-after-untrusted-read rule.
- Nothing was cut: every work the copy names was found. The two GitHub projects are software, not papers, and are cited by repository link.
- Datasets and models credited in `built-with.md` (SQuAD v1.1, Qwen3) are credits, not claims, and are not cited as papers.
