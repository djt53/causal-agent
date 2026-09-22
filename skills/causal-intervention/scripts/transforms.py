"""
Transparent data preparation for causal-impact analysis.

Every function returns (result, log_entries) where log_entries is a list of
human-readable strings describing WHAT was done, WHY it was necessary, and HOW.
The Skill requires the agent to relay this log to the user before fitting — no
silent reshaping. Transformations that would invalidate the analysis raise
PreparationError instead of coercing the data.

Runtime dependency: pandas (pre-installed in the sandbox).
"""
from __future__ import annotations

import pandas as pd


class PreparationError(Exception):
    """Raised when the data cannot be validly prepared for causal analysis.

    The Skill instructs the agent to surface this to the user and stop — NOT to
    work around it — because proceeding would produce a misleading estimate.
    """


def prepare(
    df: pd.DataFrame,
    date_col: str,
    outcome_col: str,
    control_cols: list[str],
    intervention_date: str,
    freq: str = "D",
) -> tuple[pd.DataFrame, str, list[str]]:
    """Validate and prepare a panel for causal-impact estimation.

    Returns:
        (prepared_df, resolved_intervention_date, transform_log)
    Raises:
        PreparationError if the data cannot be validly prepared.
    """
    log: list[str] = []

    missing = [c for c in [date_col, outcome_col, *control_cols] if c not in df.columns]
    if missing:
        raise PreparationError(f"columns not found in the data: {missing}")
    if not control_cols:
        raise PreparationError(
            "no control columns given; a counterfactual needs at least one "
            "control series that is unaffected by the intervention"
        )

    df = df[[date_col, outcome_col, *control_cols]].copy()

    # 1. Parse and sort dates.
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    n_bad = int(df[date_col].isna().sum())
    if n_bad:
        df = df.dropna(subset=[date_col])
        log.append(
            f"Dropped {n_bad} row(s) with unparseable dates — WHY: the model "
            f"indexes on time and cannot place undated observations; HOW: "
            f"pandas.to_datetime with coerce, then removed the NaT rows."
        )
    df = df.sort_values(date_col).set_index(date_col)
    log.append(f"Sorted rows chronologically and indexed on '{date_col}'.")

    # 2. Resample to a regular frequency.
    inferred = pd.infer_freq(df.index)
    if inferred != freq:
        before = len(df)
        df = df.resample(freq).mean()
        log.append(
            f"Resampled to regular '{freq}' frequency (was '{inferred or 'irregular'}') "
            f"— WHY: a structural time-series model assumes evenly spaced "
            f"observations; HOW: pandas resample('{freq}').mean(), {before}->{len(df)} rows."
        )

    # 3. Handle missing values via interpolation (bounded).
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        frac = n_missing / (df.shape[0] * df.shape[1])
        if frac > 0.20:
            raise PreparationError(
                f"{frac:.0%} of values are missing after resampling — too many "
                f"to interpolate without distorting the series. Provide denser "
                f"data or a different frequency."
            )
        df = df.interpolate(method="time").ffill().bfill()
        log.append(
            f"Filled {n_missing} missing value(s) ({frac:.1%} of cells) — WHY: "
            f"the model cannot fit on gaps; HOW: time-weighted interpolation "
            f"with edge fill. Flag: interpolation invents data; treat effects "
            f"near heavily-filled spans with caution."
        )

    # 4. Locate the intervention and validate the pre-period.
    inter = pd.to_datetime(intervention_date)
    if inter <= df.index.min() or inter >= df.index.max():
        raise PreparationError(
            f"intervention date {inter.date()} falls outside the data range "
            f"[{df.index.min().date()}, {df.index.max().date()}] — need both a "
            f"pre- and post-intervention window."
        )
    pre_n = int((df.index < inter).sum())
    post_n = int((df.index >= inter).sum())
    if pre_n < 30:
        raise PreparationError(
            f"only {pre_n} pre-intervention observations — too few to learn a "
            f"reliable counterfactual (need ~30+ for daily data with weekly "
            f"seasonality). Provide a longer pre-period."
        )
    log.append(
        f"Located intervention at {inter.date()}: {pre_n} pre-period and "
        f"{post_n} post-period observations."
    )

    return df, inter.isoformat(), log


def precheck_controls(
    df: pd.DataFrame,
    outcome_col: str,
    control_cols: list[str],
    intervention_date: str,
    min_pre_corr: float = 0.30,
) -> tuple[bool, list[str]]:
    """Diagnostic checks on the controls. Returns (ok, findings).

    This is a DIAGNOSTIC AID, not a guarantee: a control shifting at the
    intervention is evidence of contamination, but the ultimate judgment
    (is this control causally downstream of the treatment?) is domain
    knowledge the agent must confirm with the user. See assumptions.md.
    """
    findings: list[str] = []
    ok = True
    inter = pd.to_datetime(intervention_date)
    pre = df.index < inter
    post = df.index >= inter

    for c in control_cols:
        # Pre-period correlation with the outcome — a useful control must track y.
        corr = df.loc[pre, outcome_col].corr(df.loc[pre, c])
        if pd.isna(corr) or abs(corr) < min_pre_corr:
            ok = False
            findings.append(
                f"Control '{c}': weak pre-period correlation with the outcome "
                f"(r={corr:.2f}). A control that doesn't track the outcome "
                f"before the intervention can't predict the counterfactual."
            )
        # Level shift in the control at the intervention -> possible contamination.
        pre_mean = df.loc[pre, c].mean()
        post_mean = df.loc[post, c].mean()
        pre_sd = df.loc[pre, c].std() or 1.0
        shift = abs(post_mean - pre_mean) / pre_sd
        if shift > 2.0:
            ok = False
            findings.append(
                f"Control '{c}': shifts sharply at the intervention "
                f"({shift:.1f} pre-period SDs). If the intervention affected "
                f"this control, it is CONTAMINATED and will bias the effect "
                f"toward zero. Confirm this control is truly independent of the "
                f"treatment before proceeding."
            )
    if ok:
        findings.append(
            "Controls pass automated diagnostics (track the outcome pre-period; "
            "no sharp shift at the intervention). Still confirm with the user "
            "that no control is causally downstream of the treatment."
        )
    return ok, findings
