# Smoke-Test LMDB Subset (40 complexes)

`data.mdb` (35.5 MB) is not included in this repository; it is archived in
Zenodo (`02_GuestGeneration/Training_LMDB_subset/`). Download and unpack the
Zenodo archive, set `ZENODO_DATA_DIR` to the unpacked directory, then run
`bash scripts/fetch_zenodo_assets.sh` to link or copy `data.mdb` here.
Alternatively, generate a fresh 1-complex LMDB via
`bash scripts/01_prepare_training_data.sh all`.
