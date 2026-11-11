# PostSim maintenance

- Keep the formal GRPO path and current profiling tools separate from historical diagnostics. Do not restore removed compatibility or calibration-only interfaces.
- Select tests by the changed behavior using `tests/README.md`. Documentation and record-only edits need no simulator run. Small code changes need only the affected module's checks.
- Cost collection and native experiment drivers live outside this package in `../.artifacts/cost_collection` and `../.artifacts/validation_tools`; their checks are not simulator regressions.
- Run the complete compact suite only for changes spanning core contracts or multiple execution components; do not routinely run vendor-wide regressions or GPU measurements.
- Preserve source measurements, held-out data, and research conclusions. Old CPU simulation graphs and intermediate files can be regenerated; do not retain a new milestone report for every test run.
