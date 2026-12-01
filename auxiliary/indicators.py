"""SHED 2023 constraints; questionnaire skips are explicit, unknowns stay NaN."""

import numpy as np
import pandas as pd

LABELS = {
    "denied_or_less_credit": "Denied credit or received less",
    "alternative_credit": "Used alternative credit",
    "spending_exceeded_income": "Spending exceeded income",
    "overdraft_fee": "Paid an overdraft fee",
    "unpaid_bills": "Did not pay bills in full",
    "credit_card_balance": "Regularly carried credit card balance",
    "cannot_cover_3months": "Cannot cover three months of expenses",
    "cannot_cover_400": "Cannot cover $400 with cash or equivalent",
    "skipped_medical_care": "Skipped needed medical care",
    "medical_debt": "Medical debt",
    "government_assistance": "Government assistance",
}
SOURCES = {
    "denied_or_less_credit": ["A0", "A1_a", "A1_b"],
    "alternative_credit": ["BK2_c", "BK2_d", "BK2_e"],
    "spending_exceeded_income": ["I20"],
    "overdraft_fee": ["BK1", "BK2_f"],
    "unpaid_bills": ["EF5C"],
    "credit_card_balance": ["C2A", "C4A"],
    "cannot_cover_3months": ["EF1", "EF2"],
    "cannot_cover_400": ["EF3_a", "EF3_c"],
    "skipped_medical_care": ["E1_" + x for x in "abcde"],
    "medical_debt": ["E2B"],
    "government_assistance": ["I0_d", "I41_b", "I41_c", "I41_d", "I41_e", "L0_b"],
}


def binary(s):
    return s.map({"Yes": 1.0, "No": 0.0})


def any_yes(frame):
    """One observed yes suffices; zero requires all components observed as no."""
    b = frame.apply(binary)
    return pd.Series(
        np.where(b.eq(1).any(axis=1), 1.0, np.where(b.eq(0).all(axis=1), 0.0, np.nan)),
        index=frame.index,
    )


def build(raw):
    required = set(sum(SOURCES.values(), []) + ["BNPL1", "BNPL3", "weight"])
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing raw columns: {sorted(missing)}")
    d = raw.copy()
    d["bnpl_user"] = binary(d.BNPL1)
    d["bnpl_late"] = binary(d.BNPL3).where(d.bnpl_user.eq(1))
    d["denied_or_less_credit"] = any_yes(d[["A1_a", "A1_b"]]).mask(d.A0.eq("No"), 0.0)
    d["alternative_credit"] = any_yes(d[["BK2_c", "BK2_d", "BK2_e"]])
    d["spending_exceeded_income"] = d.I20.map(
        {
            "More than your income": 1.0,
            "Less than your income": 0.0,
            "The same as your income": 0.0,
        }
    )
    d["overdraft_fee"] = binary(d.BK2_f).mask(d.BK1.eq("No"), 0.0)
    d["unpaid_bills"] = 1 - binary(d.EF5C)
    d["credit_card_balance"] = d.C4A.map(
        {
            "Most or all of the time": 1.0,
            "Some of the time": 0.0,
            "Once": 0.0,
            "Never carried an unpaid balance (always pay in full)": 0.0,
        }
    ).mask(d.C2A.eq("No"), 0.0)
    d["cannot_cover_3months"] = pd.Series(np.nan, index=d.index)
    d.loc[d.EF1.eq("Yes") | d.EF2.eq("Yes"), "cannot_cover_3months"] = 0.0
    d.loc[d.EF1.eq("No") & d.EF2.eq("No"), "cannot_cover_3months"] = 1.0
    emergency = pd.DataFrame(
        {
            "card": d.EF3_a.map(
                {
                    "No, did not do this": "No",
                    "Put it on my credit card and pay it off in full at the next statement": "Yes",
                }
            ),
            "cash": d.EF3_c.map(
                {
                    "No, did not do this": "No",
                    "With the money currently in my checking/savings account or with cash": "Yes",
                }
            ),
        }
    )
    d["cannot_cover_400"] = 1 - any_yes(emergency)
    d["skipped_medical_care"] = any_yes(d[["E1_" + x for x in "abcde"]])
    d["medical_debt"] = binary(d.E2B)
    assistance = d[["I0_d", "I41_b", "I41_c", "I41_d", "I41_e"]].copy()
    assistance.loc[d.L0_b.eq("No"), "I41_e"] = "No"
    d["government_assistance"] = any_yes(assistance)
    d["constraint_index"] = d[list(LABELS)].sum(axis=1, min_count=11)
    return d
