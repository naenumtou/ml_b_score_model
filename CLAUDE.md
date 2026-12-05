# Data access

- Data is stored in the Cloudflare R2 bucket `ds-data`, not in this repository.
- Load data with `get_connection()` and `load_data()` from `src/data_io.py`.
- Raw datasets: `raw/application_data`, `raw/loan_transaction`, `raw/recovery_transaction`, `raw/usedcar_transaction`.
- Write outputs only to `processed/` using `save_data()`. Never write to or delete anything under `raw/`.
- R2 has no recycle bin. Deleted or overwritten files cannot be recovered.
