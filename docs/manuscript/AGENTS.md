# AlphaCOGANT manuscript maintenance

Use the [manuscript index](README.md) and the [documentation guide](../AGENTS.md).
Keep the numbered sections and explicit reference labels stable. Check changes
to the model narrative against the [authored GNN](../../models/alphafund_ewm.md)
and the [engine specification](../../src/alphacogant/SPEC.md). Keep one-step
negative-EFE action values distinct from the separate paired synthetic t-RSI
diagnostic. Use the [claim boundaries](../claim_boundaries.md) and
[limitations](09_limitations.md) when interpreting results from the fixed
model and its synthetic observations.

Use the [figure generator](../../scripts/y_generate_figures.py) and the
[variables generator](../../scripts/z_generate_manuscript_variables.py) in that
order. Use the variables generator's `--check` after regeneration. Keep
model-result numerics sourced from the generator and preserve the single
registered graphical abstract at the end of the [abstract](00_abstract.md).
Every Markdown file here is scanned for tokens and figure syntax. Keep
placeholders and sample figure embeds out of maintainer notes.

Follow the [contained render and inspection recipe](../rendering_and_validation.md)
for standalone releases. Retain the producer and render receipts with the
generated PDF and HTML. Inspect both formats and the registered figures under
the [artifact guidance](../figures_and_artifacts.md). Saved token and hash
consistency checks cover generated artifacts. Use a current producer run and
inspect the rendered content when making reproducibility claims.
