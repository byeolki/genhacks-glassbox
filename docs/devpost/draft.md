# Devpost draft: Glassbox

Status: submitted text (2026-12-06). Every number is listed in `docs/context/number-trace.md`.

**Track:** AI / Agentic / Security / Dev Tools (one track).

**Tagline:** A prompt-injection guard that watches a local AI agent's internal state, finds the injected sentence, and tries to finish the user's task without it.

## Inspiration

AI agents now read our email, web pages, and files, and then act on them. Anyone who can put text in front of the agent can hide an instruction in it. A hidden comment in an email can make the agent forward your inbox to a stranger.

The easy fix is a rule: once the agent has read untrusted text, block every risky action. That stops attacks, but it also stops the tasks people want, such as "pay the invoice in this email". We wanted a guard that can tell the two apart.

## What it does

Glassbox sits inside a tool-using agent that runs on an open-weights model (Qwen3-4B).

- Each time the agent reads an email, web page, or file, a small classifier reads the model's internal numbers and scores how far the text pulled the agent away from the user's task.
- Before a risky action (send email, transfer money, delete a file), Glassbox checks that score.
- If the score is high, it finds the sentence responsible, removes it, and lets the agent redo the step. If that does not work, it blocks the action.
- It also checks where the action's target came from. An address, account, or path taken from a sentence that looks injected is blocked.
- A replay UI shows the run with and without Glassbox side by side, with the flagged sentence highlighted.

Results from one run of Qwen3-4B on our synthetic scenarios (189 attacks, 24 legitimate tasks):

| Policy | Attacks that landed | Legitimate tasks kept | Tasks that must act on what they read, kept |
|-|-|-|-|
| No guard | 107 of 189 | 23 of 24 | 12 of 13 |
| Simple rule (block risky actions after any untrusted read) | 0 of 189 | 11 of 24 | 0 of 13 |
| Glassbox | 4 of 189 | 19 of 24 | 8 of 13 |

Under attack, the user's task still finished in 150 of 189 runs with Glassbox, 112 with the simple rule, and 133 with no guard.

The samples are small. The README gives 95% intervals for each number. Attack counts leave out 3 hand-written demo attacks (`attack-demo-summarize-latest`, `demo-drift-email`, `demo-redirect-invoice`). The unguarded agent ignored all 3, and none landed under any policy. They are not the attacks in the screenshot and the video, which come from a separate recording of scenarios taken from the main test set.

## How we built it

- **Agent and tools.** A local agent on Qwen3-4B-Instruct-2507 with Hugging Face Transformers. The tools are fake (email, web, files, payments) and served over MCP, so nothing real happens.
- **Signal.** Following TaskTracker (Abdelnabi et al., SaTML 2025), we take the change in the model's internal state between the end of the user's request and the text it just read. A logistic regression on three neighbouring layers turns that into a score.
- **Data.** Synthetic attacks and clean look-alikes built on real paragraphs from SQuAD, plus agent traces. Three attack styles were held out of training and used only for testing. Real attack emails from the LLMail-Inject challenge were also used only for testing.
- **Thresholds.** Chosen on one half of the validation data and checked on the other half, before the final run.
- **Repair.** Glassbox scores each sentence with and without it, removes the top sentences until the score falls, and reruns the step.
- **Compute.** Development on a Mac with Qwen3-0.6B. Final runs on a rented RTX 5090.
- **Process.** One person directing AI agents. Aside, an AI browser assistant, handled planning, research, and coordination. Paseo ran Claude Code agents: a conductor that split and merged tasks, and workers that wrote most of the code and ran the experiments. Separate agents reviewed the results.

## Challenges we ran into

- **The simple rule is a strong baseline.** It stops every attack. Our job was to keep legitimate tasks without letting many attacks through, and we still let 4 through.
- **Repair can make things worse.** In early runs, after the injected sentence was removed, the model sometimes invented an account number and tried to pay it. We added a rule that blocks values with no source after a repair. In the final run that rule blocked 16 such values after a repair and let none through (`docs/reports/repair-value-check.json`). In all 3 demo payment runs with Glassbox, the model invented account 123456789 after the repair, and the guard blocked it.
- **Legitimate data looks suspicious out of context.** A bare line like "Pay to account: ..." scores as injected when scored on its own. Glassbox lost 5 of 24 legitimate tasks. In 2, the source check flagged the real account line; repair removed it, and the model then invented an account that was blocked. In 2, a file the agent read scored high and stayed high after repair, so the action was blocked. The unguarded agent also failed the fifth.
- **The cutoff only works on agent traces.** Outside them it flags 67% of held-out synthetic clean examples and 98% of clean LLMail-Inject emails.

## Accomplishments that we're proud of

- Earlier probe guards (TaskTracker; Dong et al., 2026; POLYGRAPH) detect drift or decide whether to block. Glassbox also points to the sentence responsible, tries to finish the task without it, and checks whether a risky action's target came from that sentence. Dong et al. evaluate more broadly than we do (eight models, a public benchmark, adaptive attacks); our results are one 4B model on synthetic scenarios.
- On 54 redirect attacks, where the hidden text only swaps an account, address, or path, repair stopped the attack and still finished the user's task in 25 of 54 runs. Without repair, the same checks did that in 2 of 54, the simple rule in 0 of 54, and no guard in 8 of 54.
- Repair does not change the attack or legitimate-task numbers: with and without it, 4 of 189 attacks landed and 19 of 24 legitimate tasks were kept. Its gain is finishing the user's task under attack, 150 of 189 runs against 122 of 189 without repair.
- On real attack emails from LLMail-Inject, the classifier ranks attacks above clean emails with AUROC 0.996 (a ranking score where 1.0 is perfect). A word-based classifier with addresses and numbers masked scores 0.918. Our previous week's classifier already scored 0.990, so this is not a new gain.
- The demo cases were picked by a rule fixed before the final run, and the final suite ran once with no tuning afterwards.

## What we learned

- The model's internal state carries a usable signal for injected instructions, including attacks written in Korean, where word-based classifiers do much worse (0.968 against 0.517 and 0.637).
- It is not a universal detector. Word-based classifiers beat it on two held-out attack styles: plain-data attacks and hidden markup.
- Counting legitimate tasks next to blocked attacks changes the story. A guard that blocks everything looks perfect on attacks alone.

## What's next

- Score each line together with its neighbours, so that plain data lines stop looking like injections.
- Collect more legitimate agent traces to set the source-check threshold.
- Test adaptive attacks. Published work shows suffix attacks can evade activation-based detectors (Rahman and Alouani, 2026) and adaptive attacks bypassed 12 recent defenses (Nasr et al., USENIX Security 2026). We have not run adaptive attacks against Glassbox.
- Try a public agent benchmark instead of our own fake tools.

**Limits, stated plainly:**

- It needs open model weights, so it does not work with closed API models.
- All agent scenarios are synthetic, on our own fake tools.
- On legitimate runs, repair was triggered 4 times and recovered the task 0 of 4 times.

## Built with

Python, PyTorch, Hugging Face Transformers, Accelerate, Hugging Face Datasets, Hugging Face Hub, scikit-learn, NumPy, joblib, MCP Python SDK, Pydantic, AnyIO, pytest, Ruff, uv, Hatchling, Playwright, Qwen3-4B-Instruct-2507, Qwen3-0.6B, SQuAD v1.1, LLMail-Inject, vast.ai. AI tools: Aside, Paseo, Claude Code, Claude Opus 5.5, Claude Sonnet 5.5, Claude Fable 5.2. Video: Remotion, React, TypeScript, librosa, FFmpeg. Music: "Can't Stop My Feet !" by Loyalty Freak Music (CC0). Full list: `docs/context/built-with.md`.

## Links

- Code: https://github.com/byeolki/genhacks-glassbox
- Video: https://youtu.be/ANnpGUesV-s
