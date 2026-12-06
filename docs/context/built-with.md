# Built with

Every library, model, dataset, API, and AI tool used. Required by the contest rules for the Devpost description.

| Name | Kind | Used for |
|-|-|-|
| Claude Code (Anthropic) | AI tool | Wrote most of the code as conductor and worker agents |
| PyTorch | Library | Running the local model and capturing activations |
| Hugging Face Transformers | Library | Loading Qwen models and tokenizers |
| Accelerate | Library | Device placement for model loading |
| NumPy | Library | Activation arrays and metrics |
| scikit-learn | Library | Linear probe training and evaluation metrics |
| Hugging Face Datasets | Library | Loading benchmark and injection datasets |
| pytest | Dev tool | Test runner |
| Ruff | Dev tool | Linting and formatting |
| uv | Dev tool | Python workspace and dependency management |
| Hatchling | Dev tool | Build backend for the workspace packages |
| Hugging Face Hub CLI (`hf`) | Dev tool | Caching the Qwen3 tokenizer and weights |
| Qwen3-0.6B (Alibaba Qwen, Apache-2.0) | Model | Tiny local model and tokenizer for development and fast tests |
| MCP Python SDK (`mcp` 2.x) | Library | Stdio MCP server for the fake tools and the in-process test client |
| Pydantic | Library | Tool parameter descriptions in the MCP server schemas |
| AnyIO | Library | Running the async MCP client in tests |
| SQuAD v1.1 (`rajpurkar/squad`, CC BY-SA 4.0) | Dataset | Real paragraphs as bases for synthetic web and file examples |
| LLMail-Inject (`microsoft/llmail-inject-challenge`, MIT) | Dataset | External held-out set of real adaptive email injections (phase 2) |
| joblib | Library | Parallel per-layer probe cross-validation |
| Qwen3-4B-Instruct-2507 (Alibaba Qwen, Apache-2.0; revision cdbee75f) | Model | Agent and probe model for all final results (bf16; rented RTX 5090 for final runs, Apple MPS in development) |
| Playwright (`playwright-core`, headless Chromium) | Dev tool | Headless screenshots of the demo UI for the visual check and the demo-video captures |
| Remotion (`remotion`, `@remotion/cli`, `@remotion/bundler`, `@remotion/renderer`; Remotion License, free for individuals and small teams) | Library | Demo-video stills and the demo cut in `asset/glassbox-video/` |
| React and React DOM | Library | Components of the Remotion stills |
| TypeScript | Dev tool | Type-checking the Remotion project |
| vast.ai | Cloud GPU | Rented RTX 5090 for the 4B extraction, training, and final runs |
| Aside | AI tool | AI browser assistant: planning, research, citation checks, coordination with the author, and the judge-facing documents through its agents |
| Paseo | AI tool | Runs and coordinates the Claude Code agents: one conductor plus worker agents in separate git worktrees |
| Claude Opus 5.5, Claude Sonnet 5.5, and Claude Fable 5.2 (Anthropic) | AI model | Models behind the Aside, conductor, worker, and reviewer agents; Claude Fable 5.2 ran independent reviews |
| Video editing tool | AI tool / tool | None: the demo cut is built in code with Remotion (`asset/glassbox-video/`) |
| "Can't Stop My Feet !" by Loyalty Freak Music | Music | CC0 1.0, background music for the demo video, source https://freemusicarchive.org/music/Loyalty_Freak_Music/ROLLER_DISCO_DANCE_DANCE/Loyalty_Freak_Music_-_ROLLER_DISCO_DANCE_DANCE_-_04_Cant_Stop_My_Feet_/ |
| librosa (with soundfile; ISC and BSD-3-Clause) | Library | Beat detection on the demo music (`asset/glassbox-video/.venv`, project-local) and synthesizing the demo's sound effects in code |
| FFmpeg | Dev tool | Contact sheets, frame sheets, and loudness / true-peak measurement of the demo renders |

## AI tools disclosure

Most of the code, experiments, and documents in this repository were produced by AI agents. The author set the goals, made the decisions, and approved every GPU run.

- **Aside**, an AI browser assistant, talked with the author. It did planning, research, and coordination, and its agents drafted the judge-facing documents.
- **Paseo** ran **Claude Code** agents: a conductor that split plans into tasks, merged results, and kept `docs/reports/status.md` current, and worker agents (`ml`, `agent`, `ui`, and short-lived task workers) that wrote most of the code, ran the experiments, and wrote the reports in `docs/reports/`. Roles and rules are in `CLAUDE.md` and `docs/context/paseo.md`.
- **Reviews** were done by separate agents that did not write the work under review, for example a Claude Fable 5.2 reviewer on the judge-facing documents (`docs/reports/status.md`).
- The models listed for these agents are Claude Opus 5.5, Claude Sonnet 5.5, and Claude Fable 5.2 (all Anthropic). The repository does not record which model ran each individual agent.
- Video and music: the demo cut is built in code with Remotion; music is a CC0 track (rows above).
