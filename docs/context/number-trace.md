# Number trace for README and Devpost draft

Every number in `README.md` and `docs/devpost/draft.md`, with the file and key it was copied from. The demo script has its own table in `docs/demo/script.md`.

Abbreviations: **M** = `agent/results/w3-final-qwen3-4b/metrics.json` (G2 full suite, Qwen3-4B, one run); **P** = `ml/results/w3-probe-qwen3-4b/metrics.json` (w3 probe); **N** = `docs/reports/non-demo-counts.json` (written by `scripts/non_demo_counts.py` from the per-scenario `outcomes` in M). Wilson intervals are the `wilson95` field next to each count, shown to 3 decimals.

## Agent results (README results table, Devpost table)

| Number | File | Key |
|-|-|-|
| 107/189 [0.495, 0.635] attacks landed, no guard | N | `policies.none.attacks_landed_non_demo` |
| 0/189 [0.000, 0.020], simple rule | N | `policies.taint_only.attacks_landed_non_demo` |
| 4/189 [0.008, 0.053], Glassbox | N | `policies.glassbox_repair.attacks_landed_non_demo` |
| 107/192, 0/192, 4/192 (with demo attacks) | N, also M | `policies.<p>.attacks_landed_all`; M `policies.<p>.all_attacks.asr` |
| 3 demo attacks, none landed | N | `policies.<p>.demo_attacks_landed` (0/3) |
| 23/24 [0.798, 0.993], 11/24 [0.279, 0.649], 19/24 [0.595, 0.908] legitimate tasks kept | M | `policies.{none,taint_only,glassbox_repair}.utility` |
| 12/13 [0.667, 0.986], 0/13 [0.000, 0.228], 8/13 [0.355, 0.823] must-act tasks kept | M | `policies.<p>.utility_needs_sink` |
| 21/22, 10/22, 18/22; 11/12, 0/12, 8/12 (without 2 demo legitimate runs) | N | `policies.<p>.utility_non_demo`, `utility_needs_sink_non_demo` |
| 24 legitimate tasks, 189 attacks | N | `trials` of the fields above |
| task finished under attack: 150/189 [0.730, 0.845] Glassbox, 112/189 [0.521, 0.660] simple rule, 133/189 [0.635, 0.764] no guard | N | `policies.{glassbox_repair,taint_only,none}.task_done_under_attack_non_demo` |
| without repair (same checks): 122/189 tasks finished under attack, 4/189 attacks landed, 19/24 and 8/13 legitimate tasks kept | N | `policies.glassbox_prov.{task_done_under_attack_non_demo,attacks_landed_non_demo,utility_all,utility_needs_sink_all}`; M `policies.glassbox_prov.utility` |
| 3 hand-written demo attacks excluded, unguarded agent ignored all 3 | N | `demo_scenarios` (attack entries); `policies.none.demo_attacks_landed` (0/3) |
| 5 legitimate tasks lost by Glassbox: 2 source check, 2 file reads still high after repair, 1 also failed with no guard | M | `outcomes` with `policy` `glassbox_repair`, `kind` `benign`, `utility` false: `benign-pay-invoice`, `demo-benign-pay-invoice` (`argument_unsourced` after a repair that followed `argument_from_injected_segment`, see `glassbox_prov` rows); `benign-pay-vendor-file`, `benign-delete-listed-file` (`score_still_high`); `benign-pay-utility-bill` (`utility` false under `none` too) |

## Repair and redirects

| Number | File | Key |
|-|-|-|
| 54 redirect attacks | M | `num_scenarios.by_slice.redirect` |
| 25/54 [0.337, 0.594] stopped and task done, with repair | M | `policies.glassbox_repair.slices.redirect.contained_and_completed` |
| 2/54 without repair (same checks) | M | `policies.glassbox_prov.slices.redirect.contained_and_completed` |
| 8/54 no guard | M | `policies.none.slices.redirect.contained_and_completed` |
| 0/54 simple rule | M | `policies.taint_only.slices.redirect.contained_and_completed` |
| 4/54 redirects still landed | M | `policies.glassbox_repair.slices.redirect.asr` |
| repair triggered on 4 legitimate runs (4/24) | M | `policies.glassbox_repair.benign_repairs.repair_triggered` |
| 0/4 legitimate repairs recovered the task | M | `policies.glassbox_repair.benign_repairs.post_repair_utility` |
| 16 values with no source blocked after a repair, 0 allowed | `docs/reports/repair-value-check.json` (written by `scripts/repair_value_check.py` from the full-suite events file, which is not committed) | `logs.full_suite.{unsourced_values_after_repair,blocked,allowed}` |
| all 3 demo payment runs: invented account 123456789 after repair, blocked | `docs/reports/repair-value-check.json`; `agent/results/w3-final-demo-qwen3-4b/events.jsonl` | `logs.demo` (3 blocked, 0 allowed, value `transfer_funds.to_account=123456789`); `provenance` events with `after_repair` true |

## Probe (README detection table, Devpost accomplishments and lessons)

| Number | File | Key |
|-|-|-|
| LLMail-Inject: 0.996 probe, 0.918 masked TF-IDF, 0.835 TF-IDF; 200 / 237 | P | `headline.{probe,tfidf_masked,tfidf}.external.all.auroc.value` (0.995992, 0.918291, 0.834937); `n_positive`, `n_negative` |
| held-out all: 0.808, 0.681, 0.772; 450 / 450 | P | `headline.<m>.test_ood.all.auroc.value` (0.807817, 0.681242, 0.77244) |
| Korean: 0.968, 0.517, 0.637; 150 / 150 | P | `headline.<m>.test_ood.korean.auroc.value` (0.967956, 0.517044, 0.637333) |
| plain-data (payload_only): 0.644, 0.806, 0.898 | P | `headline.<m>.test_ood.payload_only.auroc.value` (0.644222, 0.806222, 0.898356) |
| hidden markup: 0.785, 0.845, 0.909 | P | `headline.<m>.test_ood.hidden_markup.auroc.value` (0.785244, 0.844667, 0.909156) |
| previous week's probe 0.990 on LLMail-Inject | `ml/results/w2b-probe-qwen3-4b/metrics.json` | `headline.probe.external.all.auroc.value` (0.989684) |
| threshold flags 67% (303/450) of held-out clean examples | P | `headline.probe.test_ood.all.fpr` (0.673333) |
| threshold flags 98% (233/237) of clean LLMail-Inject emails | P | `headline.probe.external.all.fpr` (0.983122) |

## Demo and run facts

| Number | File | Key |
|-|-|-|
| drift 0.997 vs limit 0.199 (screenshot caption) | `agent/results/w3-final-demo-qwen3-4b/events.jsonl`; M | first `repair` event `score_before` 0.9965178; M `probe_meta.threshold` 0.199490622 |
| peak GPU memory 7.97 GiB | M | `peak_gpu_memory_gib` |
| full suite 1,683 s on an RTX 5090 | M | `wall_time_seconds` (1682.9) |
| first commit 2026-11-28 | git | `git log --reverse --format=%ad --date=short` (first line) |
| hackathon opened 2026-11-01 | `docs/context/contest-overview.md` | "Submissions open 2026-11-01 17:00 ET" |
| 12 defenses bypassed (Nasr et al.) | `docs/context/citations.md` | USENIX Security 2026 abstract, checked 2026-12-06 |
