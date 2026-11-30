# B4-A production geometry gate

B3 source/build base: dbb7c5c4c9b9a11134c9a97e759166fdfa5f8539. Reported B3 output directory: /tmp/nextgen-b3-bridge-build.vkNFf3.

The existing V2 Score kernel clips every task to the pair's VisibleEnd regardless of the planner's model mode. Local and Global use per-row visible limits. The current control ABI does not carry a model clip flag. Therefore Count mode=0 cost features (physical work) are not a prediction of the actual clipped staged Count path. B4-A reports both quantities without modifying the frozen planner.

The test uses the actual PIC object and uniform physical key lengths H with variable logical causal bounds. Physical coverage must remain complete; zero-visible rows retain task placeholders. Expected 11+3 accepted fixtures and 3 expected rejects. Shape rc is reported separately, not a requirement for CPU acceptance. H=512K still fails the retained RuntimeShape cap (210944); B1 also admits only H=131072. No NPU execution or full-forward claim.

Next B4-B: shared device plan and stage controls, reuse existing query_ends device pointer, no changes to Context/legacy forwards; candidate slot indexed by task id and lane; Score QScale release lifetime must retain the B2 isolated patch. Device completion must be explicit before final publication. This test does not implement those changes.
