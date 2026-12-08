# Addendum 3 to BASELINE_PROTOCOL_2026-09-28 — 2026-09-29

## Disclosure

This amendment was made **after** held-out results under the original rule were
available. The original rule's results are retained and reported as a sensitivity
analysis. Selection still uses development folds only; the held-out set is never
used to choose depth.

## A. Depth-selection rule (replaces the rule in the protocol)

Primary rule: **highest mean development-fold balanced accuracy, ties to the
shallower depth.** Depths within 0.005 of the best mean development BA (equal at the
two-decimal reporting precision) are ties; the shallowest tied depth is selected.

Reason for the change: balanced accuracy is the primary endpoint; the original
rule (BA within 0.01, then lowest AURC) could select a depth with lower BA, and the
new rule is simpler and favours fewer unfrozen blocks.

The original rule (BA within 0.01 → lowest AURC → fold s.d. → shallower) and a
"shallowest within 0.01" rule are reported as sensitivity analyses.

## B. Depth grid completed to full fine-tuning

Replaces the stepping rule of addendum 1 section A for the depth analysis: every
backbone is probed at every even depth from 0 to its full depth (…, 20, 22, 24, …,
full). 49 probes were added. If a probe exceeds GPU memory at micro-batch 32 it is
rerun at micro-batch 8 × 16 accumulation (effective batch 128, addendum 2 §B), and the
micro-batch is recorded per result.

## C. Scope of the depth analysis

Depth figures and tables (Figure 5, Tables S2/S7) include only the 11 pathology
foundation models and the natural-image ViTs that serve as their backbone
references (MAE ViT-B/16, ViT-L/16, ViT-H/14; DINOv2 ViT-g/14). ViT-Ti/16 and the
supervised ViT-B/H are excluded from the depth analysis; ViT-Ti/16 remains in the
ranking with its depth chosen by the same rule.
