"""Extract pCTR residuals using only observable input scores as labels."""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


def expected_pctr(frame, feature_blocks, threads):
    """Fit pCTR models within each day, with whole-search cross-fitting."""
    tabular = feature_blocks["tabular"]
    context = [
        column
        for column in tabular
        if "pctr" not in column and not column.startswith(("user_", "price_vs_user"))
    ]
    features = pd.concat([tabular[context], feature_blocks["lexical"]], axis=1)
    log_pctr = np.log(frame.pctr.clip(lower=1e-7))
    # A median computed from the whole search would include the target for small groups.
    # Use an observable score level from all the other candidates instead.
    groups = log_pctr.groupby(frame.search_id, sort=False)
    count = groups.transform("count") - log_pctr.notna()
    features["other_candidate_log_pctr"] = (
        groups.transform("sum") - log_pctr.fillna(0)
    ) / count.where(count.gt(0))
    bucket = pd.util.hash_pandas_object(frame.search_id, index=False).mod(2)
    expected = pd.Series(np.nan, index=frame.index, dtype=np.float32)
    for _, rows in frame.groupby("day", sort=False):
        for fit_bucket in (0, 1):
            fit = rows.index[
                bucket.loc[rows.index].eq(fit_bucket) & log_pctr.loc[rows.index].notna()
            ]
            valid = rows.index[bucket.loc[rows.index].ne(fit_bucket)]
            if len(fit) < 100 or valid.empty:
                continue
            model = LGBMRegressor(
                n_estimators=64,
                num_leaves=31,
                learning_rate=0.1,
                min_child_samples=100,
                max_bin=127,
                reg_lambda=2.0,
                n_jobs=threads,
                random_state=42,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            model.fit(features.loc[fit], log_pctr.loc[fit])
            expected.loc[valid] = model.predict(features.loc[valid]).astype(np.float32)
    residual = log_pctr - expected
    return pd.DataFrame(
        {
            "expected_log_pctr": expected,
            "expected_pctr_residual": residual,
            "expected_pctr_residual_rank": residual.groupby(frame.search_id, sort=False).rank(
                pct=True
            ),
        },
        dtype=np.float32,
    )
