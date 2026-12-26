# Results

Committed metrics (JSON) and figures go here, each saved with its configuration.
`data_checks.json` and `figures/` come from `make check-data`. `baselines_tuning.*`
comes from `make baselines` and covers tuning subjects 1-5 only, so it is not a held-out result.
`parameter_search.json` comes from `make tune`, and `classical_tuning.*` from `make classical`.
`cnn_estimates.npz` holds the network's estimates from `make train-cnn`; `cnn_comparison.*`,
`cnn_controls.json` and `speed.json` come from the matching `make` commands.
`demo.json` comes from `make demo-files`, and `c_port.json` comes from `make c-report`.
`classical_heldout.*` covers subjects 6-15 with frozen parameters.
