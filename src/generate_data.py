"""Synthetic mobile-money data for the PLP capstone (Track B): PesaPap extended.

All people are fictional (names, phone numbers and ID numbers are random). The script writes two raw
CSV files to data/raw/ (users, transactions) with deliberate data-quality problems and personal
identifiers, so the cleaning pipeline has real work to do. Run from the repository root:

    python src/generate_data.py
"""
import os
import numpy as np
import pandas as pd

SEED = 2028
OUT_DIR = os.path.join("data", "raw")
START, END = pd.Timestamp("2025-07-01"), pd.Timestamp("2026-06-30")   # signup window; END is also the extract date
N_USERS = 6000
COUNTIES = ["Nairobi", "Mombasa", "Kisumu", "Nakuru", "Eldoret", "Turkana"]
CHANNELS = ["Referral", "Social", "Agent", "Search"]
DEVICES = ["Android", "iPhone", "Feature phone"]
PRODUCTS = ["Send Money", "Airtime", "Bill Pay", "Merchant Pay", "Cash Out"]
FEE_RATE = {"Send Money": 0.015, "Airtime": 0.025, "Bill Pay": 0.010, "Merchant Pay": 0.007, "Cash Out": 0.020}
LOG_MEAN = {"Send Money": 7.0, "Airtime": 5.3, "Bill Pay": 7.4, "Merchant Pay": 6.5, "Cash Out": 7.2}


def build_users(rng):
    first = ["Amina", "Brian", "Cynthia", "Daniel", "Esther", "Felix", "Grace", "Hassan", "Irene", "James",
             "Kevin", "Lucy", "Mercy", "Nathan", "Olivia", "Peter", "Queen", "Robert", "Sarah", "Tom"]
    last = ["Otieno", "Wanjiku", "Mwangi", "Achieng", "Kamau", "Njeri", "Odhiambo", "Kiplagat", "Mutua", "Hussein",
            "Wafula", "Chebet", "Karanja", "Atieno", "Maina", "Barasa", "Kariuki", "Omondi", "Wekesa", "Ndungu"]
    n = N_USERS
    days = (END - START).days + 1
    w = 1 + 0.04 * np.arange(days) / 30.0                       # sign-ups grow about 4% a month
    signup = START + pd.to_timedelta(rng.choice(days, n, p=w / w.sum()), unit="D")
    digits = rng.integers(10_000_000, 99_999_999, n)
    style = rng.choice(["local", "plus", "intl"], n, p=[0.70, 0.20, 0.10])
    phone = np.where(style == "local", [f"07{d}" for d in digits],
                     np.where(style == "plus", [f"+2547{d}"[:13] for d in digits], [f"2547{d}"[:12] for d in digits]))
    return pd.DataFrame({
        "user_id": [f"U{i:05d}" for i in range(1, n + 1)],
        "full_name": [f"{a} {b}" for a, b in zip(rng.choice(first, n), rng.choice(last, n))],
        "phone": phone,
        "national_id": [str(x) for x in rng.integers(10_000_000, 39_999_999, n)],
        "county": rng.choice(COUNTIES, n, p=[0.30, 0.18, 0.14, 0.14, 0.14, 0.10]),
        "acquisition_channel": rng.choice(CHANNELS, n, p=[0.22, 0.30, 0.20, 0.28]),
        "device_type": rng.choice(DEVICES, n, p=[0.62, 0.12, 0.26]),
        "signup_date": signup,
    })


def build_transactions(rng, users):
    n = len(users)
    ch, co, dev = users["acquisition_channel"], users["county"], users["device_type"]
    p_active = ch.map({"Referral": 0.96, "Agent": 0.97, "Search": 0.93, "Social": 0.88}).to_numpy() - np.where(dev == "Feature phone", 0.03, 0)
    active = rng.random(n) < p_active
    life_mult = (ch.map({"Referral": 1.3, "Agent": 1.4, "Search": 0.9, "Social": 0.6}).to_numpy()
                 * co.map({"Nairobi": 1.1, "Mombasa": 1.0, "Kisumu": 0.9, "Nakuru": 1.0, "Eldoret": 1.0, "Turkana": 0.75}).to_numpy()
                 * np.where(dev == "Feature phone", 0.8, 1.0))
    lifetime = rng.exponential(240 * life_mult)                 # days a user stays active after signup
    rate_mult = (ch.map({"Referral": 1.2, "Agent": 1.1, "Search": 0.9, "Social": 0.8}).to_numpy()
                 * co.map({"Nairobi": 1.1, "Turkana": 0.8}).fillna(1.0).to_numpy())
    monthly = rng.gamma(2.0, 1.0, n) * rate_mult                # transactions per active month
    value_mult = ch.map({"Agent": 1.3, "Referral": 1.1, "Search": 1.0, "Social": 0.85}).to_numpy() * np.where(dev == "iPhone", 1.2, 1.0)

    signup = users["signup_date"].to_numpy()
    first_gap = rng.integers(0, 8, n)
    last_day = np.minimum(lifetime, (END - users["signup_date"]).dt.days.to_numpy())
    span = np.maximum(last_day - first_gap, 0)
    counts = np.where(active, 1 + rng.poisson(monthly * span / 30.0), 0)
    uid = np.repeat(np.arange(n), counts)
    start_idx = np.repeat(np.cumsum(counts) - counts, counts)
    pos = np.arange(counts.sum()) - start_idx                   # 0 for each user's first transaction
    day = first_gap[uid] + np.where(pos == 0, 0, np.floor(rng.random(len(uid)) * (span[uid] + 1))).astype(int)
    txn_date = pd.to_datetime(signup[uid]) + pd.to_timedelta(day, unit="D")
    prod_p = np.array([0.35, 0.25, 0.12, 0.18, 0.10])
    agent_p = np.array([0.28, 0.20, 0.10, 0.22, 0.20])
    is_agent = (ch.to_numpy()[uid] == "Agent")
    u = rng.random(len(uid))
    cum = np.where(is_agent[:, None], np.cumsum(agent_p), np.cumsum(prod_p))
    prod_idx = (u[:, None] > cum).sum(axis=1).clip(0, 4)
    product = np.array(PRODUCTS)[prod_idx]
    mu = np.array([LOG_MEAN[p] for p in product])
    amount = np.round(rng.lognormal(mu, 0.9) * value_mult[uid], 0)
    status = np.where(rng.random(len(uid)) < 0.96, "Success", "Failed")
    fee = np.where(status == "Success", np.maximum(1, np.round(amount * np.array([FEE_RATE[p] for p in product]))), 0)
    tx = pd.DataFrame({"user_id": users["user_id"].to_numpy()[uid], "txn_date": txn_date, "product": product,
                       "amount": amount, "fee": fee, "status": status})
    tx = tx[tx["txn_date"] <= END].sort_values("txn_date", kind="stable").reset_index(drop=True)
    tx.insert(0, "txn_id", [f"T{i:06d}" for i in range(1, len(tx) + 1)])
    return tx


def inject_problems(rng, users, tx):
    users = users.copy()
    users["signup_date"] = users["signup_date"].dt.strftime("%Y-%m-%d")
    idx = rng.choice(len(users), 120, replace=False)
    users.loc[idx, "signup_date"] = pd.to_datetime(users.loc[idx, "signup_date"]).dt.strftime("%d/%m/%Y")
    users.loc[rng.choice(len(users), 20, replace=False), "signup_date"] = "2026-09-15"
    users.loc[rng.choice(len(users), 120, replace=False), "phone"] = np.nan
    idx = rng.choice(len(users), 145, replace=False)
    users.loc[idx[:45], "national_id"] = users.loc[idx[:45], "national_id"].str[:5]
    users.loc[idx[45:], "national_id"] = np.nan
    idx = rng.choice(len(users), 150, replace=False)
    users.loc[idx[:75], "county"] = users.loc[idx[:75], "county"].str.lower()
    users.loc[idx[75:], "county"] = users.loc[idx[75:], "county"].str.upper() + " "
    idx = rng.choice(len(users), 120, replace=False)
    users.loc[idx[:60], "device_type"] = users.loc[idx[:60], "device_type"].str.lower()
    users.loc[idx[60:], "device_type"] = "Feature Phone"
    users = pd.concat([users, users.sample(40, random_state=1)], ignore_index=True)

    tx = tx.copy()
    tx["txn_date"] = tx["txn_date"].dt.strftime("%Y-%m-%d")
    signup = pd.to_datetime(tx["user_id"].map(dict(zip(users["user_id"], pd.to_datetime(users["signup_date"], errors="coerce")))))
    idx = rng.choice(len(tx), 600, replace=False)
    shift = pd.to_timedelta(rng.integers(1, 61, 600), unit="D")
    tx.loc[idx, "txn_date"] = (signup.iloc[idx].reset_index(drop=True) - shift).dt.strftime("%Y-%m-%d").to_numpy()
    idx = rng.choice(len(tx), 300, replace=False)
    tx.loc[idx, "txn_date"] = pd.to_datetime(tx.loc[idx, "txn_date"]).dt.strftime("%d/%m/%Y")
    tx.loc[rng.choice(len(tx), 30, replace=False), "txn_date"] = "2026-08-20"
    idx = rng.choice(len(tx), 95, replace=False)
    tx.loc[idx[:30], "amount"] = rng.choice([0, -500], 30)
    tx.loc[idx[30:55], "amount"] = tx.loc[idx[30:55], "amount"] * 100
    tx.loc[idx[55:], "amount"] = np.nan
    idx = rng.choice(len(tx), 150, replace=False)
    tx.loc[idx[:75], "product"] = tx.loc[idx[:75], "product"].str.lower()
    tx.loc[idx[75:], "product"] = tx.loc[idx[75:], "product"].str.upper() + " "
    tx.loc[rng.choice(len(tx), 50, replace=False), "user_id"] = [f"U99{i:03d}" for i in range(50)]
    tx = pd.concat([tx, tx.sample(200, random_state=2)], ignore_index=True)
    return users, tx


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    users = build_users(rng)
    tx = build_transactions(rng, users)
    users, tx = inject_problems(rng, users, tx)
    for name, df in [("users", users), ("transactions", tx)]:
        df.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)
        print(f"{name}.csv: {len(df):,} rows")


if __name__ == "__main__":
    main()
