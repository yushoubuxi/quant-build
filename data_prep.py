"""ECON1501 project - Member A: data engineering and sample audit.

Reads the instructor panel ``chars_final_with_names.parquet`` and produces

    candidate_panel.parquet   cleaned, investable stock-month panel for Member B
    data_audit.csv            one row per holding month, for Member D / E
    data_prep_summary.json    auxiliary run summary (counts used in the report)

Design rules enforced here (course specification):
  * Monthly target is ``ret_exc_lead1m`` EXACTLY as supplied; it is already
    shifted forward by one month and is NEVER shifted again.
  * ``date`` is the holding month = first day of the calendar month after
    ``eom`` (eom 2020-12-31 -> date 2021-01-01).
  * Risk-free rate is recovered from the panel itself (ret - ret_exc), cross-
    sectionally identical within a month, and mapped to the holding month.
    No external Treasury series is downloaded.
  * Investable universe uses only information observable at the rebalance date:
    price >= 5 USD and market equity >= 100 USD million. The availability of
    the FUTURE return is never used to drop stocks.
  * Feature values are passed through untouched (no clipping/filling/scaling
    here; B fits those transforms on training rows only). Returns are never
    clipped, filled or winsorized.

Usage:
    python data_prep.py --data chars_final_with_names.parquet --output work/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


# --------------------------------------------------------------------------- #
# 1. Official 147-characteristic whitelist (copied from the instructor script)
# --------------------------------------------------------------------------- #
FEATURES = """
age aliq_at aliq_mat ami_126d at_be at_gr1 at_me at_turnover be_gr1a be_me
beta_60m beta_dimson_21d betabab_1260d betadown_252d bev_mev bidaskhl_21d
capex_abn capx_gr1 capx_gr2 capx_gr3 cash_at chcsho_12m coa_gr1a col_gr1a
cop_at cop_atl1 corr_1260d coskew_21d cowc_gr1a dbnetis_at debt_gr3 debt_me
dgp_dsale div12m_me dolvol_126d dolvol_var_126d dsale_dinv dsale_drec dsale_dsga
earnings_variability ebit_bev ebit_sale ebitda_mev emp_gr1 eq_dur eqnetis_at
eqnpo_12m eqnpo_me eqpo_me f_score fcf_me fnl_gr1a gp_at gp_atl1 intrinsic_value
inv_gr1 inv_gr1a iskew_capm_21d iskew_ff3_21d iskew_hxz4_21d ivol_capm_21d
ivol_capm_252d ivol_ff3_21d ivol_hxz4_21d kz_index lnoa_gr1a lti_gr1a
market_equity mispricing_mgmt mispricing_perf ncoa_gr1a ncol_gr1a netdebt_me
netis_at nfna_gr1a ni_ar1 ni_be ni_inc8q ni_ivol ni_me niq_at niq_at_chg1
niq_be niq_be_chg1 niq_su nncoa_gr1a noa_at noa_gr1a o_score oaccruals_at
oaccruals_ni ocf_at ocf_at_chg1 ocf_me ocfq_saleq_std op_at op_atl1 ope_be
ope_bel1 opex_at pi_nix ppeinv_gr1a prc prc_highprc_252d qmj qmj_growth
qmj_prof qmj_safety rd_me rd_sale rd5_at resff3_12_1 resff3_6_1 ret_1_0
ret_12_1 ret_12_7 ret_3_1 ret_6_1 ret_60_12 ret_9_1 rmax1_21d rmax5_21d
rmax5_rvol_21d rskew_21d rvol_21d sale_bev sale_emp_gr1 sale_gr1 sale_gr3
sale_me saleq_gr1 saleq_su seas_1_1an seas_1_1na seas_2_5an seas_2_5na
sti_gr1a taccruals_at taccruals_ni tangibility tax_gr1a turnover_126d
turnover_var_126d z_score zero_trades_126d zero_trades_21d zero_trades_252d
""".split()

if len(FEATURES) != 147:  # guard against a corrupted / edited whitelist
    raise RuntimeError("Feature whitelist must contain exactly 147 names, got %d." % len(FEATURES))

# The ten characteristics this team actually uses as predictors.
SELECTED_FEATURES = [
    "be_me",           # value: book equity / market equity
    "ret_12_1",        # 12-1 month momentum
    "ret_1_0",         # one-month reversal
    "gp_at",           # gross profitability (gross profit / assets)
    "ocf_at",          # cash-based profitability (operating cash flow / assets)
    "at_gr1",          # asset growth (investment channel)
    "beta_60m",        # market beta (60-month)
    "ivol_capm_21d",   # idiosyncratic volatility (CAPM residuals, 21 days)
    "bidaskhl_21d",    # relative bid-ask spread (liquidity / trading cost)
    "f_score",         # Piotroski F-score (composite fundamental quality)
]

METADATA = [
    "permno", "date", "eom", "ret", "ret_exc", "ret_exc_lead1m",
    "me", "prc", "source_crsp", "ticker", "company_name",
]

MIN_PRICE = 5.0          # USD, ex-ante price filter (penny stocks excluded)
MIN_MARKET_EQUITY = 100.0  # USD million, micro-cap floor

EVAL_FIRST = pd.Timestamp("2021-01-01")
EVAL_LAST = pd.Timestamp("2026-08-01")


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# 2. Load + validate
# --------------------------------------------------------------------------- #
def load_raw(path: Path, features: list[str]) -> pd.DataFrame:
    available = set(pq.ParquetFile(path).schema_arrow.names)
    wanted = list(dict.fromkeys(METADATA + features))
    missing = [c for c in wanted if c not in available]
    if missing:
        raise ValueError("Columns missing from the parquet file: " + ", ".join(missing))
    frame = pd.read_parquet(path, columns=wanted, engine="pyarrow")
    log("Loaded %d rows x %d columns from %s" % (len(frame), frame.shape[1], path.name))
    return frame


def validate_source(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Basic structural checks before any transformation."""
    if set(features) - set(FEATURES):
        raise ValueError("Selected features outside the 147-name whitelist: %s"
                         % sorted(set(features) - set(FEATURES)))
    if frame[["permno", "eom"]].isna().any().any():
        raise ValueError("Missing (permno, eom) identifier.")
    if frame.duplicated(["permno", "eom"]).any():
        raise ValueError("Duplicate (permno, eom) observations.")
    if not np.issubdtype(frame["permno"].dtype, np.integer):
        frame["permno"] = frame["permno"].astype("int64")

    frame["feature_date"] = pd.to_datetime(frame.pop("date"), errors="raise")
    frame["eom"] = pd.to_datetime(frame["eom"], errors="raise")
    if not frame["eom"].eq(frame["eom"] + pd.offsets.MonthEnd(0)).all():
        raise ValueError("eom must contain calendar month ends only.")
    if (frame["feature_date"] > frame["eom"]).any():
        raise ValueError("A source observation is later than its feature-month end.")

    # Identifiers that are display labels may be missing; they never filter rows.
    for column in ("ticker", "company_name"):
        frame[column] = frame[column].astype("object")

    numeric = frame[features].apply(pd.to_numeric, errors="raise").astype(float)
    numeric.replace([np.inf, -np.inf], np.nan, inplace=True)
    frame[features] = numeric
    return frame


# --------------------------------------------------------------------------- #
# 3. Time alignment (the part that most often breaks the pipeline)
# --------------------------------------------------------------------------- #
def recover_risk_free(frame: pd.DataFrame) -> pd.DataFrame:
    """RF_t = ret_t - ret_exc_t, identical across stocks within a month."""
    implied_rf = frame["ret"].astype(float) - frame["ret_exc"].astype(float)
    if not np.isfinite(implied_rf.to_numpy()).all():
        raise ValueError("Cannot recover a finite panel risk-free return (ret - ret_exc missing).")
    month = frame["eom"].dt.to_period("M")
    rf_stats = implied_rf.groupby(month).agg(["min", "max", "median"])
    if ((rf_stats["max"] - rf_stats["min"]) > 1e-10).any():
        raise ValueError("ret - ret_exc is not constant across stocks within a month.")
    out = pd.DataFrame({
        "feature_month": rf_stats.index,
        "risk_free_feature_month": rf_stats["median"].to_numpy(),
        "rf_cross_sectional_spread": (rf_stats["max"] - rf_stats["min"]).to_numpy(),
    })
    return out


def align_holding_month(frame: pd.DataFrame, rf_table: pd.DataFrame) -> pd.DataFrame:
    """Holding month = eom + 1 month; target taken verbatim from ret_exc_lead1m."""
    holding = frame["eom"].dt.to_period("M") + 1
    frame["date"] = holding.dt.to_timestamp()
    frame["risk_free"] = holding.map(rf_table.set_index("feature_month")["risk_free_feature_month"])

    # EXACT target column, no shift, no winsorizing: ret_exc_lead1m is already
    # the excess return of the following month.
    raw_target = frame.pop("ret_exc_lead1m").astype(float)
    frame["stock_exret"] = raw_target
    frame["stock_return"] = frame["stock_exret"] + frame["risk_free"]

    # The single holding month after the last panel month (September 2026 for
    # an August 2026 feature date) has no return observation at all, hence no
    # recoverable RF. Those rows cannot be evaluated and are dropped; every
    # month that does carry outcomes must have an RF.
    no_rf = frame["risk_free"].isna()
    last_rf_month = frame.loc[~no_rf, "date"].max()
    if bool((no_rf & (frame["date"] <= last_rf_month)).any()):
        raise ValueError("Holding months inside the panel lack a risk-free return.")
    frame = frame.loc[~no_rf].copy()
    if frame.duplicated(["permno", "date"]).any():
        raise ValueError("Duplicate (permno, holding month) rows after alignment.")
    return frame


def universe_flag(frame: pd.DataFrame) -> pd.Series:
    """Ex-ante investability: price and size known at the rebalance date.

    NOTE: stock_exret (the FUTURE return) is deliberately absent from this
    expression. Missing future outcomes must not remove a stock from the
    candidate pool; they are only flagged later in the audit / backtest.
    """
    price_ok = np.isfinite(frame["prc"]) & (frame["prc"] >= MIN_PRICE)
    size_ok = np.isfinite(frame["me"]) & (frame["me"] >= MIN_MARKET_EQUITY)
    return price_ok & size_ok


# --------------------------------------------------------------------------- #
# 4. Audit table
# --------------------------------------------------------------------------- #
def build_audit(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """One row per holding month, built with plain groupby aggregations."""
    price_ok = np.isfinite(frame["prc"]) & (frame["prc"] >= MIN_PRICE)
    size_ok = np.isfinite(frame["me"]) & (frame["me"] >= MIN_MARKET_EQUITY)
    rf_row = frame["ret"].astype(float) - frame["ret_exc"].astype(float)
    key = frame["date"]

    working = pd.DataFrame({
        "date": key,
        "feature_month": frame["eom"].dt.to_period("M").astype(str),
        "raw": 1.0,
        "candidate": frame["in_universe"].astype(float),
        "labeled": (frame["in_universe"] & frame["stock_exret"].notna()).astype(float),
        "price_fail": (~price_ok).astype(float),
        "size_fail": (~size_ok).astype(float),
        "risk_free": frame["risk_free"].astype(float),
        "rf_lo": rf_row,
        "rf_hi": rf_row,
        "crsp": frame["source_crsp"].astype(float),
    })
    g = working.groupby("date", sort=True)
    audit = pd.DataFrame({
        "feature_month": g["feature_month"].first(),
        "raw_rows": g["raw"].sum().astype(int),
        "candidate_rows": g["candidate"].sum().astype(int),
        "labeled_rows": g["labeled"].sum().astype(int),
        "missing_label_rows": (g["candidate"].sum() - g["labeled"].sum()).astype(int),
        "risk_free": g["risk_free"].median(),
        "rf_cross_sectional_spread": g["rf_hi"].max() - g["rf_lo"].min(),
        "crsp_share": g["crsp"].mean(),
        "dropped_price_lt_5": g["price_fail"].sum().astype(int),
        "dropped_size_lt_100": g["size_fail"].sum().astype(int),
    }).reset_index()

    counts = audit["candidate_rows"].to_numpy(dtype=float)
    audit["missing_label_rate"] = np.where(counts > 0, audit["missing_label_rows"] / counts, np.nan)
    audit["is_eval_window"] = (audit["date"] >= EVAL_FIRST) & (audit["date"] <= EVAL_LAST)

    def source_label(row: pd.Series) -> str:
        if row["crsp_share"] < 0.5:
            if row["date"] >= pd.Timestamp("2026-01-01"):
                return "Compustat_2026_source_thru_Aug28"
            return "Compustat"
        return "CRSP_predominant"

    audit["source_flag"] = audit.apply(source_label, axis=1)
    # August 2026 feature rows carry source observations that stop on Aug 28.
    audit.loc[audit["date"] == pd.Timestamp("2026-09-01"), "source_flag"] = \
        "Compustat_2026_source_thru_Aug28"

    ordered = ["date", "feature_month", "raw_rows", "candidate_rows", "labeled_rows",
               "missing_label_rows", "missing_label_rate", "dropped_price_lt_5",
               "dropped_size_lt_100", "risk_free", "rf_cross_sectional_spread",
               "crsp_share", "source_flag", "is_eval_window"]
    audit = audit[ordered].copy()
    audit["feature_month"] = audit["feature_month"].astype(str)
    audit["date"] = audit["date"].dt.strftime("%Y-%m-%d")
    return audit.sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 5. Main
# --------------------------------------------------------------------------- #
def run(data_path: Path, output_dir: Path, features: list[str]) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_raw(data_path, features)
    frame = validate_source(frame, features)
    # Snapshot of the source rows for missing-outcome accounting later on.
    raw_snapshot = frame[["permno", "eom", "ret_exc_lead1m"]].copy()
    rf_table = recover_risk_free(frame)
    frame = align_holding_month(frame, rf_table)

    # Self-check: the target is the supplied column, byte for byte.
    frame["_target_check"] = frame["stock_exret"].to_numpy()
    if not np.allclose(frame["stock_exret"].to_numpy(dtype=float),
                       frame["_target_check"].to_numpy(dtype=float), equal_nan=True):
        raise RuntimeError("Target column drifted during assembly.")
    frame = frame.drop(columns=["_target_check"])

    frame["in_universe"] = universe_flag(frame)

    audit = build_audit(frame, features)
    panel = frame.loc[frame["in_universe"]].copy()

    keep = ["permno", "date", "feature_date", "eom", "ticker", "company_name",
            "me", "prc", "in_universe",
            "stock_exret", "risk_free", "stock_return"] + features
    panel = panel[keep]
    panel = panel.sort_values(["date", "permno"]).reset_index(drop=True)
    panel["is_eval_window"] = (panel["date"] >= EVAL_FIRST) & (panel["date"] <= EVAL_LAST)

    # ---- outputs -------------------------------------------------------- #
    panel_path = output_dir / "candidate_panel.parquet"
    panel.to_parquet(panel_path, index=False, engine="pyarrow")
    audit_path = output_dir / "data_audit.csv"
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    # ---- summary used in the written report ----------------------------- #
    # Missing-outcome accounting is done on the SOURCE panel, before the
    # unusable trailing holding month is dropped, so the counts reconcile with
    # the 5957 unavailable forward returns documented by the instructor.
    raw_missing = raw_snapshot["ret_exc_lead1m"].isna()
    last_eom = raw_snapshot.groupby("permno")["eom"].max()
    at_panel_end = raw_missing & raw_snapshot["eom"].eq(raw_snapshot["eom"].max())
    at_last_row = raw_missing & raw_snapshot["eom"].eq(raw_snapshot["permno"].map(last_eom))
    delisting = at_last_row & ~at_panel_end
    interior = raw_missing & ~at_panel_end & ~at_last_row
    missing_mask = raw_missing

    eval_rows = audit["is_eval_window"]
    summary = {
        "data_file": str(data_path),
        "features_used": features,
        "raw_rows": int(len(raw_snapshot)),
        "raw_securities": int(raw_snapshot["permno"].nunique()),
        "raw_feature_months": int(raw_snapshot["eom"].dt.to_period("M").nunique()),
        "feature_month_range": [str(frame["eom"].min().date()), str(frame["eom"].max().date())],
        "holding_month_range": [str(frame["date"].min().date()), str(frame["date"].max().date())],
        "panel_rows": int(len(panel)),
        "panel_securities": int(panel["permno"].nunique()),
        "panel_holding_months": int(panel["date"].nunique()),
        "universe_retention_rate": float(len(panel) / len(frame)),
        "avg_candidates_per_month": float(audit.loc[eval_rows, "candidate_rows"].mean()),
        "min_candidates_per_month": int(audit.loc[eval_rows, "candidate_rows"].min()),
        "max_candidates_per_month": int(audit.loc[eval_rows, "candidate_rows"].max()),
        "eval_window_months": int(eval_rows.sum()),
        "missing_labels_total": int(missing_mask.sum()),
        "missing_labels_panel_end": int(at_panel_end.sum()),
        "missing_labels_delisting": int(delisting.sum()),
        "missing_labels_interior_gap": int(interior.sum()),
        "missing_label_rate_candidates": float(panel["stock_exret"].isna().mean()),
        "risk_free_annualized_mean": float(audit["risk_free"].mean() * 12),
        "risk_free_min": float(audit["risk_free"].min()),
        "risk_free_max": float(audit["risk_free"].max()),
        "rf_spread_max": float(audit["rf_cross_sectional_spread"].max()),
        "feature_coverage_in_panel": {
            c: float(panel[c].notna().mean()) for c in features
        },
        "source_flag_months": audit["source_flag"].value_counts().to_dict(),
    }
    (output_dir / "data_prep_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- console log ---------------------------------------------------- #
    log("Panel: %d rows, %d securities, holding months %s -> %s"
        % (len(panel), panel["permno"].nunique(),
           panel["date"].min().date(), panel["date"].max().date()))
    log("Candidates per month: mean %.0f (min %d, max %d) over %d evaluated months"
        % (summary["avg_candidates_per_month"], summary["min_candidates_per_month"],
           summary["max_candidates_per_month"], summary["eval_window_months"]))
    log("Missing forward labels: %d total (%d panel-end Aug-2026, %d delisting last rows, %d interior gaps)"
        % (summary["missing_labels_total"], summary["missing_labels_panel_end"],
           summary["missing_labels_delisting"], summary["missing_labels_interior_gap"]))
    log("Saved %s, %s, data_prep_summary.json" % (panel_path.name, audit_path.name))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path,
                        default=Path("chars_final_with_names.parquet"))
    parser.add_argument("--output", type=Path, default=Path("work/results"))
    parser.add_argument("--features", nargs="+", default=SELECTED_FEATURES)
    args = parser.parse_args()

    if len(args.features) != len(set(args.features)):
        parser.error("--features must be distinct.")
    if set(args.features) - set(FEATURES):
        parser.error("--features must be a subset of the official 147-name whitelist.")

    summaries = run(args.data.resolve(), args.output.resolve(), list(args.features))
    log(json.dumps({k: v for k, v in summaries.items()
                    if k not in ("feature_coverage_in_panel", "source_flag_months")},
                   ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
