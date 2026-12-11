"""Reusable data-quality audit and cleaning pipeline for the PesaPap extract (Track B capstone).

    audit_raw(users, transactions)            -> DataFrame listing every issue found, by quality dimension
    clean_data(users, transactions)           -> (clean_tables, cleaning_log)
    suppress_small_groups(df, count_col)      -> hides groups smaller than MIN_GROUP_SIZE before publishing

Every rule is applied in code (no hard-coded row numbers, no manual edits). Personal fields are removed and
user_id is replaced by a salted SHA-256 key (Kenya Data Protection Act 2019: data minimisation and security).
"""
import hashlib
import os

import numpy as np
import pandas as pd

COUNTIES = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Turkana"]
DEVICES = ["Android", "iPhone", "Feature phone"]
PRODUCTS = ["Send Money", "Airtime", "Bill Pay", "Merchant Pay", "Cash Out"]
EXTRACT_DATE = pd.Timestamp("2026-06-30")      # no record can be dated after the extract date
MIN_GROUP_SIZE = 5                             # smallest group allowed in published outputs
DEFAULT_SALT = "plp-capstone-demo-salt"        # demo value; real salts are secret and kept outside the repository


def get_salt():
    """Read the salt from the CAPSTONE_SALT environment variable, falling back to the demo value."""
    return os.environ.get("CAPSTONE_SALT", DEFAULT_SALT)


def parse_dates(series):
    """Parse YYYY-MM-DD dates and DD/MM/YYYY dates (Kenyan day-first convention); anything else becomes NaT."""
    s = series.astype(str).str.strip()
    iso = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    dmy = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return iso.fillna(dmy)


def pseudonymise(ids, salt=None):
    """Replace identifiers with a salted SHA-256 key (first 12 hex characters); missing ids stay missing."""
    salt = get_salt() if salt is None else salt
    return ids.map(lambda x: hashlib.sha256((salt + str(x)).encode()).hexdigest()[:12] if pd.notna(x) else np.nan)


def suppress_small_groups(df, count_col, min_n=MIN_GROUP_SIZE):
    """Return df with rows whose count_col is below min_n removed, so tiny groups cannot identify people."""
    return df[df[count_col] >= min_n].copy()


def _amount_fence(amounts, products, k=3.0):
    """Upper fence per product: Q3 + k * IQR of log(amount), computed on positive amounts only."""
    logs = np.log(amounts.where(amounts > 0))
    grp = logs.groupby(products)
    q1, q3 = grp.transform(lambda s: s.quantile(0.25)), grp.transform(lambda s: s.quantile(0.75))
    return np.exp(q3 + k * (q3 - q1))


def audit_raw(users, transactions, extract_date=EXTRACT_DATE):
    """Audit the raw tables against the six quality dimensions. Returns one row per issue checked."""
    rows = []

    def add(table, issue, dimension, column, n):
        rows.append({"table": table, "issue": issue, "dimension": dimension, "column": column, "rows_affected": int(n)})

    phone = users["phone"].dropna().astype(str)
    nid = users["national_id"].dropna().astype(str)
    signup = parse_dates(users["signup_date"])
    add("users", "Duplicate user_id", "Uniqueness", "user_id", users["user_id"].duplicated().sum())
    add("users", "Missing phone number", "Completeness", "phone", users["phone"].isna().sum())
    add("users", "Missing national ID", "Completeness", "national_id", users["national_id"].isna().sum())
    add("users", "Phone not in 07XXXXXXXX format", "Consistency", "phone", (~phone.str.fullmatch(r"07\d{8}")).sum())
    add("users", "County spelling, case or spacing variants", "Consistency", "county", (~users["county"].isin(COUNTIES)).sum())
    add("users", "Device type spelling or case variants", "Consistency", "device_type", (~users["device_type"].isin(DEVICES)).sum())
    add("users", "National ID not 7 or 8 digits", "Validity", "national_id", (~nid.str.fullmatch(r"\d{7,8}")).sum())
    add("users", "Signup date written as DD/MM/YYYY", "Validity", "signup_date", users["signup_date"].astype(str).str.contains("/").sum())
    add("users", "Signup date that cannot be parsed", "Validity", "signup_date", signup.isna().sum())
    add("users", "Signup date after the extract date", "Timeliness", "signup_date", (signup > extract_date).sum())

    dates = parse_dates(transactions["txn_date"])
    product = transactions["product"].astype(str).str.strip().str.title()
    amounts = pd.to_numeric(transactions["amount"], errors="coerce")
    add("transactions", "Duplicate txn_id", "Uniqueness", "txn_id", transactions["txn_id"].duplicated().sum())
    add("transactions", "Date written as DD/MM/YYYY", "Validity", "txn_date", transactions["txn_date"].astype(str).str.contains("/").sum())
    add("transactions", "Date that cannot be parsed", "Validity", "txn_date", dates.isna().sum())
    add("transactions", "Transaction dated after the extract date", "Timeliness", "txn_date", (dates > extract_date).sum())
    add("transactions", "Product spelling, case or spacing variants", "Consistency", "product", (~transactions["product"].isin(PRODUCTS)).sum())
    add("transactions", "user_id not found in users", "Consistency", "user_id", (~transactions["user_id"].isin(users["user_id"])).sum())
    add("transactions", "Missing amount", "Completeness", "amount", amounts.isna().sum())
    add("transactions", "Amount zero or negative", "Validity", "amount", (amounts <= 0).sum())
    add("transactions", "Amount far above the normal range for its product", "Accuracy", "amount", (amounts > _amount_fence(amounts, product)).sum())
    signup_map = dict(zip(users["user_id"], signup))
    user_signup = transactions["user_id"].map(signup_map)
    add("transactions", "Transaction dated before the user's signup date", "Accuracy", "txn_date",
        ((dates < user_signup) & (user_signup <= extract_date)).sum())
    return pd.DataFrame(rows)


def clean_data(users, transactions, salt=None, extract_date=EXTRACT_DATE):
    """Clean the raw tables, remove or pseudonymise personal data, and return (clean_tables, cleaning_log).

    clean_tables is a dict with users, transactions and quarantine (records set aside with a reason instead of
    being silently deleted). cleaning_log is a DataFrame with one row per rule: table, rule, dimension,
    rows_affected, action and justification.
    """
    salt = get_salt() if salt is None else salt
    log, quarantine = [], []

    def record(table, rule, dimension, n, action, why):
        log.append({"step": len(log) + 1, "table": table, "rule": rule, "dimension": dimension,
                    "rows_affected": int(n), "action": action, "justification": why})

    def set_aside(ids, reason):
        quarantine.append(pd.DataFrame({"table_name": "transactions", "record_id": list(ids), "reason": reason}))

    # ---------------- users ----------------
    u = users.copy()
    dup = u["user_id"].duplicated()
    record("users", "Duplicate user_id", "Uniqueness", dup.sum(), "Removed, first row kept",
           "Repeated users would be double-counted in every user metric.")
    u = u[~dup].copy()
    fixed = (u["county"] != u["county"].str.strip().str.title())
    u["county"] = u["county"].str.strip().str.title()
    record("users", "County spelling, case or spacing", "Consistency", fixed.sum(), "Trimmed and title-cased",
           "One county written several ways would split every county summary.")
    mapped = u["device_type"].str.strip().str.lower().map({"android": "Android", "iphone": "iPhone", "feature phone": "Feature phone"})
    fixed = (u["device_type"] != mapped)
    u["device_type"] = mapped
    record("users", "Device type spelling or case", "Consistency", fixed.sum(), "Mapped to Android, iPhone, Feature phone",
           "Same reason as county.")
    slash = u["signup_date"].astype(str).str.contains("/")
    u["signup_date"] = parse_dates(u["signup_date"])
    record("users", "Signup dates written as DD/MM/YYYY", "Validity", slash.sum(), "Converted to real dates",
           "Day-first is the Kenyan convention and some dates have a day above 12, so month-first is impossible; all parsed.")
    future = u["signup_date"] > extract_date
    u.loc[future, "signup_date"] = pd.NaT
    record("users", "Signup date after the extract date", "Timeliness", future.sum(), "Signup date set to missing; user kept",
           "A signup cannot be in the future, but the user's transactions prove the account exists, so only the date is untrustworthy.")
    ids_bad = (~u["national_id"].dropna().astype(str).str.fullmatch(r"\d{7,8}")).sum()
    n_removed = u[["full_name", "phone", "national_id"]].notna().sum().sum()
    u["user_key"] = pseudonymise(u["user_id"], salt)
    record("users", "Personal identifiers removed (full_name, phone, national_id); user_id pseudonymised", "Privacy",
           len(u), "Dropped full_name, phone, national_id and user_id; kept a salted SHA-256 user_key",
           f"Data minimisation: the analysis needs none of them. {n_removed:,} personal values removed; the {ids_bad} malformed "
           "national IDs and all missing or oddly formatted phones therefore need no repair. The key keeps each user distinguishable.")
    key_of = dict(zip(u["user_id"], u["user_key"]))
    signup_of = dict(zip(u["user_id"], u["signup_date"]))
    valid_ids = set(u["user_id"])

    # ---------------- transactions ----------------
    t = transactions.copy()
    dup = t["txn_id"].duplicated()
    record("transactions", "Duplicate txn_id", "Uniqueness", dup.sum(), "Removed, first row kept",
           "Repeated transactions would inflate volume and revenue.")
    t = t[~dup].copy()
    slash = t["txn_date"].astype(str).str.contains("/")
    t["txn_date"] = parse_dates(t["txn_date"])
    record("transactions", "Dates written as DD/MM/YYYY", "Validity", slash.sum(), "Converted to real dates", "Same reason as signup dates.")
    fixed = ~t["product"].isin(PRODUCTS)
    t["product"] = t["product"].astype(str).str.strip().str.title()
    record("transactions", "Product spelling, case or spacing", "Consistency", fixed.sum(), "Trimmed and title-cased",
           "'send money' and 'Send Money' must be one product.")
    nodate = t["txn_date"].isna()
    set_aside(t.loc[nodate, "txn_id"], "Date missing or unparseable")
    record("transactions", "Date missing or unparseable", "Validity", nodate.sum(), "Set aside in quarantine",
           "A transaction without a valid date cannot be placed in any period, cohort or trend.")
    t = t[~nodate].copy()
    future = t["txn_date"] > extract_date
    set_aside(t.loc[future, "txn_id"], "Transaction dated after the extract date")
    record("transactions", "Transactions dated after the extract date", "Timeliness", future.sum(), "Set aside in quarantine",
           "They cannot have happened yet; held for the data owner, not deleted.")
    t = t[~future].copy()
    orphan = ~t["user_id"].isin(valid_ids)
    set_aside(t.loc[orphan, "txn_id"], "user_id not found in users")
    record("transactions", "user_id not found in users", "Consistency", orphan.sum(), "Set aside in quarantine",
           "Without a user the transaction cannot be assigned to a channel, county or cohort.")
    t = t[~orphan].copy()
    t["amount"] = pd.to_numeric(t["amount"], errors="coerce")
    missing = t["amount"].isna()
    set_aside(t.loc[missing, "txn_id"], "Missing amount")
    record("transactions", "Missing amount", "Completeness", missing.sum(), "Set aside in quarantine",
           "Amount is the core field, and imputing money values would invent revenue.")
    t = t[~missing].copy()
    nonpos = t["amount"] <= 0
    set_aside(t.loc[nonpos, "txn_id"], "Amount zero or negative")
    record("transactions", "Amount zero or negative", "Validity", nonpos.sum(), "Set aside in quarantine",
           "A payment cannot be zero or negative.")
    t = t[~nonpos].copy()
    extreme = t["amount"] > _amount_fence(t["amount"], t["product"])
    set_aside(t.loc[extreme, "txn_id"], "Amount far above the normal range for its product (possible decimal slip)")
    record("transactions", "Amount far above the normal range for its product", "Accuracy", extreme.sum(), "Set aside in quarantine",
           "Outside Q3 + 3 x IQR of log(amount) within the product; the true value is unknown, so it is held for review, not guessed.")
    t = t[~extreme].copy()
    signup = t["user_id"].map(signup_of)
    before = (t["txn_date"] < signup)
    set_aside(t.loc[before, "txn_id"], "Transaction dated before the user's signup date")
    record("transactions", "Transaction dated before the user's signup date", "Accuracy", before.sum(), "Set aside in quarantine",
           "A user cannot transact before signing up; either date may be wrong, so these are held for the data owner.")
    t = t[~before].copy()
    t["user_key"] = t["user_id"].map(key_of)

    q = pd.concat(quarantine, ignore_index=True) if quarantine else pd.DataFrame(columns=["table_name", "record_id", "reason"])
    clean = {
        "users": u[["user_key", "county", "acquisition_channel", "device_type", "signup_date"]].reset_index(drop=True),
        "transactions": t[["txn_id", "user_key", "txn_date", "product", "amount", "fee", "status"]].reset_index(drop=True),
        "quarantine": q,
    }
    return clean, pd.DataFrame(log)
