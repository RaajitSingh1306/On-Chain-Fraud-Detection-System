"""Schema and maturity check for the Lending Club accepted-loans file.
Prints what we need to fix the target, the split and the leakage rules before modelling.
  python lc_schema_check.py data/raw/accepted_2007_to_2018Q4.csv.gz
"""
import sys
import pandas as pd

ORIG = ["loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade", "emp_length", "home_ownership",
        "annual_inc", "verification_status", "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line",
        "fico_range_low", "fico_range_high", "inq_last_6mths", "mths_since_last_delinq", "open_acc", "pub_rec",
        "revol_bal", "revol_util", "total_acc", "initial_list_status", "application_type", "mort_acc",
        "pub_rec_bankruptcies"]
KEYS = ["id", "issue_d", "loan_status"]
LEAK_HINTS = ("pymnt", "rec_", "recover", "out_prncp", "last_", "next_", "collection", "hardship", "settlement",
              "funded_amnt", "total_rec", "chargeoff", "deferral", "payment_plan")

path = sys.argv[1]
head = pd.read_csv(path, nrows=0)
cols = list(head.columns)
print("columns in file:", len(cols))
want = [c for c in KEYS + ORIG if c in cols]
df = pd.read_csv(path, usecols=want, low_memory=False)
df = df[df["loan_status"].notna() & df["issue_d"].notna()].copy()
df["issue_dt"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
print("rows (non-footer):", len(df), " issue_d:", df.issue_dt.min().date(), "->", df.issue_dt.max().date())
print("\nloan_status counts:")
print(df.loan_status.value_counts().to_string())

bad = df.loan_status.isin(["Charged Off", "Default", "Does not meet the credit policy. Status:Charged Off"])
good = df.loan_status.isin(["Fully Paid", "Does not meet the credit policy. Status:Fully Paid"])
df["resolved"] = bad | good
df["y"] = bad.astype(int)
df["year"] = df.issue_dt.dt.year
t = df.groupby(["year", "term"]).agg(n=("y", "size"), resolved=("resolved", "mean"),
                                       default_rate_resolved=("y", lambda s: s[df.loc[s.index, "resolved"]].mean()))
print("\nby issue year x term (resolved = share with a final outcome; default rate among resolved):")
print(t.round(3).to_string())

print("\norigination-time candidate columns: present / null share")
for c in ORIG:
    print(f"  {c:24s}", "MISSING" if c not in cols else f"{df[c].isna().mean():.3f}")
print("\ncolumns in file matching leakage hints (exclude by rule):")
print("  " + ", ".join(sorted(c for c in cols if any(h in c for h in LEAK_HINTS))))
