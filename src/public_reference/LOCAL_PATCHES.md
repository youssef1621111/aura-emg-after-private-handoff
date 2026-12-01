# Local compliance patches

This folder is based on the public Apache-2.0 `aura-emg-batch-csp-source` release. The upstream `aura_io.prepare` cached all `train_*.xlsx` files, and `prepare_clean.build` iterated all cached `train_*.parquet` files. This local copy adds explicit `train_23` exclusion in both places following the host's overlap announcement. `manifest.json` was refreshed to verify the sanitized files; its `code_version` labels the local patch. All other source files remain from the Apache-2.0 release.
