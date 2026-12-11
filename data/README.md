# Data: PesaPap extended (synthetic)

## Source, licence and date accessed
- **Source:** synthetic data created by `src/generate_data.py` (random seed 2028). It is modelled on a Kenyan mobile-money start-up; no real company or person is involved.
- **Licence:** released under CC0 (public domain): free to reuse.
- **Date generated and accessed:** 10 December 2026.
- **How to get the data:** the raw files are not committed. Run `python src/generate_data.py` from the repository root to create `data/raw/users.csv` and `data/raw/transactions.csv` (about 3 MB in total).

## Tables and grain
| Table | Grain (one row per...) | Rows (raw) | Fields |
|---|---|---|---|
| `users` | registered user | 6,040 | user_id, full_name, phone, national_id, county, acquisition_channel, device_type, signup_date |
| `transactions` | payment attempt | 42,904 | txn_id, user_id, txn_date, product, amount (KES), fee (KES), status |

`transactions.user_id` refers to `users.user_id`. Signups run from 1 July 2025 to 30 June 2026, and the extract date is 30 June 2026.

## Fields used in the analysis
user_key (pseudonymised), county, acquisition_channel, device_type, signup_date, txn_id, txn_date, product, amount, fee, status. The fields full_name, phone and national_id are never used.

## Data quality
The raw files contain deliberate problems (duplicates, mixed date formats, future-dated records, malformed identifiers, inconsistent spellings, impossible amounts, orphan user IDs and transactions dated before signup). They are audited against six quality dimensions and handled in `notebooks/01_cleaning.ipynb` and `src/cleaning.py`; every rule is recorded in `reports/cleaning_log.csv`.

## Ethics and Privacy Statement
This statement applies the principles of the Kenya Data Protection Act 2019 (lawful and fair processing, purpose limitation, data minimisation, accuracy, storage limitation and security).

**Personal or sensitive fields.**
- *Direct identifiers:* `full_name`, `phone` and `national_id` (a sensitive identification number).
- *Linking identifier:* `user_id`, which ties every transaction to one person.
- *Quasi-identifiers:* `county`, `device_type`, `signup_date` and a user's transaction history can identify someone when combined.
- All values here are fictional (names, phone numbers and ID numbers are random), but they are handled exactly as real data would be.

**What was removed or pseudonymised.**
- `full_name`, `phone` and `national_id` are dropped at the start of cleaning, because the analysis does not need them (data minimisation). They never appear in any notebook output.
- `user_id` is replaced by `user_key`, a salted SHA-256 hash truncated to 12 characters. It keeps users distinguishable (needed for cohorts and RFM) without revealing who they are.
- The salt is read from the `CAPSTONE_SALT` environment variable. The repository only contains a demo default so that results are reproducible; in real work the salt is secret and never committed.
- Pseudonymised data can still be personal data if someone holds the salt and the original IDs, so the original raw files and the salt would be stored securely and separately.

**Why published outputs cannot identify individuals.**
- Everything in `reports/` and the dashboard is aggregated (by channel, county, month or segment). No row-level table and no `user_key` is published.
- Groups smaller than 5 users are suppressed before publishing (`suppress_small_groups` in `src/cleaning.py`).
- Raw data stays out of GitHub: `data/raw/` and `data/processed/` are listed in `.gitignore`, and no raw customer file is ever emailed or uploaded.

**Limits.** This is a learning project on synthetic data. On a real employer's data the first steps would be checking the organisation's data-protection policy, the lawful basis for the analysis and the retention period.
