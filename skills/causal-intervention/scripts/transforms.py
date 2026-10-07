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


# Resample rule + minimum pre-period observations, keyed by detected cadence.
_MIN_PRE = {"D": 30, "B": 30, "W": 20, "MS": 24, "QS": 12, "YS": 8}
_FREQ_LABEL = {"D": "daily", "B": "business-daily", "W": "weekly",
               "MS": "monthly", "QS": "quarterly", "YS": "annual"}


def _infer_frequency(idx: pd.DatetimeIndex) -> tuple[str, str]:
    """Detect the series' NATIVE cadence and return (resample_rule, label).

    This is the core fix: we model at the data's own frequency instead of forcing
    a daily grid (which made monthly data 97% "missing" and counted weekends as
    gaps for business-day series). Business-day series map to 'B', so Saturdays and
    Sundays are simply not part of the grid rather than being treated as missing.
    """
    f = pd.infer_freq(idx)
    if f:
        u = f.upper()
        if u.startswith("B"):
            return "B", _FREQ_LABEL["B"]
        if u.startswith("W"):
            return "W", _FREQ_LABEL["W"]
        if u.startswith("D"):
            return "D", _FREQ_LABEL["D"]
        if u.startswith("M"):
            return "MS", _FREQ_LABEL["MS"]
        if u.startswith("Q"):
            return "QS", _FREQ_LABEL["QS"]
        if u.startswith(("Y", "A")):
            return "YS", _FREQ_LABEL["YS"]
        return "D", _FREQ_LABEL["D"]  # sub-daily → treat as daily

    # Fallback: infer from the typical gap between observations.
    gaps = idx.to_series().diff().dropna().dt.days
    if gaps.empty:
        return "D", _FREQ_LABEL["D"]
    med = float(gaps.median())
    weekend_frac = float((idx.weekday >= 5).mean())
    if med <= 1.5:
        # one-per-day: business-day if almost nothing lands on a weekend
        return ("B", _FREQ_LABEL["B"]) if weekend_frac < 0.10 else ("D", _FREQ_LABEL["D"])
    if med <= 10:
        return "W", _FREQ_LABEL["W"]
    if med <= 45:
        return "MS", _FREQ_LABEL["MS"]
    if med <= 130:
        return "QS", _FREQ_LABEL["QS"]
    return "YS", _FREQ_LABEL["YS"]


def prepare(
    df: pd.DataFrame,
    date_col: str,
    outcome_col: str,
    control_cols: list[str],
    intervention_date: str,
    freq: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> tuple[pd.DataFrame, str, list[str]]:
    """Validate and prepare a panel for causal-impact estimation.

    Models at the data's NATIVE frequency (monthly/weekly/business-daily/daily),
    inferred automatically unless `freq` is given. Trims to the span where every
    series has data (so mismatched start dates don't create spurious gaps); honor
    optional `start`/`end` (ISO dates) to further restrict the window.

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

    cols = [outcome_col, *control_cols]
    df = df[[date_col, *cols]].copy()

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

    # 2. Trim to the window where EVERY series has data (fixes the mismatched-
    #    start-date problem, e.g. one control going back decades further than
    #    another, which otherwise inflates the missing-data fraction).
    common_start = max(df[c].first_valid_index() for c in cols)
    common_end = min(df[c].last_valid_index() for c in cols)
    if common_start is None or common_end is None or common_start >= common_end:
        raise PreparationError(
            "the series do not overlap in time — no common window where the "
            "outcome and all controls are present."
        )
    if start:
        common_start = max(common_start, pd.to_datetime(start))
    if end:
        common_end = min(common_end, pd.to_datetime(end))
    before = len(df)
    df = df.loc[common_start:common_end]
    log.append(
        f"Using the common window {common_start.date()} → {common_end.date()} "
        f"where all series overlap ({before}→{len(df)} rows). Indexed on '{date_col}'."
    )

    # 3. Model at the data's native frequency (inferred unless specified).
    if freq is None:
        rule, label = _infer_frequency(df.index)
    else:
        rule = freq
        label = _FREQ_LABEL.get(freq, freq)
    resampled = df.resample(rule).mean()
    log.append(
        f"Detected {label} data; modeling at that frequency ('{rule}') "
        f"— WHY: a structural time-series model needs evenly spaced observations, "
        f"and using the native cadence avoids inventing gaps (e.g. weekends for "
        f"business-day series, or days inside a monthly series); HOW: "
        f"resample('{rule}').mean()."
    )
    df = resampled

    # 4. Handle the small residual gaps (e.g. market holidays) via interpolation.
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        frac = n_missing / (df.shape[0] * df.shape[1])
        if frac > 0.20:
            raise PreparationError(
                f"{frac:.0%} of values are still missing at {label} frequency — too "
                f"many to interpolate without distorting the series. The series may be "
                f"irregular or have internal gaps; provide denser data, a narrower "
                f"window (start/end), or an explicit freq."
            )
        df = df.interpolate(method="time").ffill().bfill()
        log.append(
            f"Filled {n_missing} residual gap(s) ({frac:.1%} of cells, e.g. holidays) "
            f"— HOW: time-weighted interpolation with edge fill. Flag: interpolation "
            f"invents data; treat effects near heavily-filled spans with caution."
        )

    # 5. Locate the intervention and validate the pre-period (frequency-aware).
    inter = pd.to_datetime(intervention_date)
    if inter <= df.index.min() or inter >= df.index.max():
        raise PreparationError(
            f"intervention date {inter.date()} falls outside the data range "
            f"[{df.index.min().date()}, {df.index.max().date()}] — need both a "
            f"pre- and post-intervention window."
        )
    pre_n = int((df.index < inter).sum())
    post_n = int((df.index >= inter).sum())
    min_pre = _MIN_PRE.get(rule, 20)
    if pre_n < min_pre:
        raise PreparationError(
            f"only {pre_n} pre-intervention {label} observations — too few to learn "
            f"a reliable counterfactual (need ~{min_pre}+ at {label} frequency). "
            f"Provide a longer pre-period."
        )
    log.append(
        f"Located intervention at {inter.date()}: {pre_n} pre-period and "
        f"{post_n} post-period {label} observations."
    )

    return df, inter.isoformat(), log


def boundary_shift_sds(df: pd.DataFrame, col: str, intervention_date) -> float:
    """Detect a DISCONTINUITY at the intervention, robust to trend/drift.

    The naive metric (post-mean vs pre-mean, in pre-period SDs) false-flags any
    trending or random-walk series — real macro/financial controls drift far from
    their pre-period mean without any contamination. A true contamination is a
    one-time STEP at the intervention: it shows up as an anomalous single-period
    CHANGE. So we measure the first-difference landing at the intervention against
    the distribution of pre-period first-differences. Smooth drift spreads across
    all diffs and doesn't trigger; a step does.
    """
    inter = pd.to_datetime(intervention_date)
    diffs = df[col].diff()
    pre_diffs = diffs[df.index < inter].dropna()
    post_diffs = diffs[df.index >= inter].dropna()
    if pre_diffs.empty or post_diffs.empty:
        return 0.0
    dsd = pre_diffs.std()
    if not dsd or pd.isna(dsd):
        dsd = (pre_diffs.abs().mean() or 1.0)
    boundary = post_diffs.iloc[0]  # the change across the intervention boundary
    return float(abs(boundary - pre_diffs.mean()) / dsd)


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
        # Discontinuity at the intervention -> possible contamination (drift-robust).
        shift = boundary_shift_sds(df, c, intervention_date)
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
