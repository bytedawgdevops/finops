# Reference data shipped in the image (guide step 20)

Used by the pipeline when `$FINOPS_DATA` has no file of the same name.

- `ptu_specs.csv`: Microsoft Learn "Determine PTU sizing for a workload", checked 2026-12-24.
- `model_deployments.csv`: where models run by deployment type and region (Microsoft Learn region availability,
  checked 2026-12-24), with Australia East prices from the Azure Retail Prices API on the same date.

`python -m finops.sources.azure_prices --region <region>` keeps the prices current in `$FINOPS_DATA`.
Regenerate these files from `finops/synth.py` (`PTU_SPECS`, `MODEL_DEPLOYMENTS`) when you update them.
- `model_lifecycle.csv`: Microsoft Learn "Model retirement schedule" and lifecycle policy, checked 2026-12-24 (Deprecated = existing customers only).
