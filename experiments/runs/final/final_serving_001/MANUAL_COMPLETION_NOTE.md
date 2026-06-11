# Final Serving Run Completion Note

This run root was produced on the remote Linux runner after the final serving
smoke gate passed.

The suite-produced tasks in `status.csv` completed the main Q2 runs, Top-L
sweep, non-Q2 diagnostics, 10K serving frontier runs, and frontier report.

The Q2 uncertainty support task was rerun manually in the same run root after
the serving-path list was narrowed to the final package scope:

```text
scan_factor_only, exact_index, materialized_index
```

The final package was then rebuilt from this same run root:

```text
experiments/artifact_package_final
experiments/paper_package_final
```

The final display package intentionally excludes ANN/HNSW paths.
