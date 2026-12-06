# Judge-facing copy: decisions (tentative, Aside, 2026-12-06)

Tentative decisions on the open items from the 2026-12-06 independent review (`docs/reports/status.md`, "Judge-facing review"). The owner may override any of them.

1. **Baseline.** The main comparison uses the strongest text baseline: slot-masked TF-IDF (0.918 on LLMail-Inject v1) next to the probe (0.996). Plain TF-IDF (0.835) appears only in the README results table, labelled as the simple baseline. Say once that the week-2b probe already reached 0.990, so the probe number is not a week-3 gain.
2. **Attack framing.** Never show "107 -> 4" alone. Always show three rows:
   - no guard;
   - the simple rule ("block any risky action after reading untrusted text");
   - Glassbox.

   Each row gives attacks that landed and legitimate tasks kept. The message is: the simple rule also stops attacks but breaks legitimate tasks (11/24 kept, 0/13 for tasks that must act on what they read); Glassbox keeps 19/24 and 8/13 and lets 4 of 192 attacks through. If excluding the 3 demo attacks changes any headline count, report the non-demo numbers and footnote the demo cases.
3. **Uncertainty.**
   - The README table shows Wilson 95% intervals.
   - The video says once: "One run, one model, small samples."
4. **Limits.**
   - **README:** all four.
     - It needs open model weights, so it does not work with closed API models.
     - All scenarios are synthetic, on our own fake tools.
     - The drift threshold flags 67% of held-out clean examples outside agent traces.
     - TF-IDF beats the probe on two held-out attack families (`payload_only`, `hidden_markup`).
   - **Video:** open weights only, 4 of 54 redirects still land, and adaptive attackers can evade probe detectors.
5. **Repair claim.** Every mention of repair carries its number: 25 of 54 redirect attacks were stopped and the user's task still completed; on legitimate runs, 0 of 4 repairs recovered the task. The second demo caption must not say "Finish the job" if the invoice is not paid.
6. **Wording.**
   - Replace "We read the model's mind, not the text." with "We watch the model's internal state."
   - Replace "Not solved. Measurably better." with a plain line, for example "4 attacks still get through."
   - Explain AUROC as "ranking score, 1.0 is perfect".
   - Explain jargon in plain words ("a small classifier that reads the model's internal numbers").
   - The numbers beat shows at most 3 numbers.
7. **Citations.** Every citation that reaches the README, Devpost page, or video is verified online first (title, authors, year, link). Unverified ones are cut, not hedged.
8. **License.** MIT, tentatively; the file is added locally only.
9. **Repo.** Push and public visibility stay pending the owner's order.
