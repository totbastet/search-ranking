"""Reproduce the day-4 metric discrepancy and measure test coverage without labels."""

import numpy as np
import pandas as pd

from avito_rank.metric import DISCOUNTS, NDCG


def check_metric():
    columns = ["search_id", "item_id", "target", "pctr", "day"]
    chunks = pd.read_csv("data/train.csv.gz", usecols=columns, chunksize=250_000)
    frame = pd.concat([part.loc[part.day.eq(4)] for part in chunks], ignore_index=True)
    metric = NDCG(frame)
    score = metric.per_search(frame.pctr)
    # Negative control only. A total of three may mean three opens or one contact.
    total = frame.groupby("search_id").target.sum().reindex(metric.searches).to_numpy()
    prefix = np.r_[0, DISCOUNTS.cumsum()]
    contacts = np.minimum(total // 3, 10)
    fake = 2 * prefix[contacts] + prefix[np.minimum(contacts + total - 3 * contacts, 10)]
    active = metric.active
    wrong = (score[active] * metric.ideal[active] / fake[active]).mean()
    return dict(
        searches=len(active),
        positive=int(active.sum()),
        pctr=np.nanmean(score),
        wrong_sum_based_idcg=wrong,
        affected=int((~np.isclose(metric.ideal, fake)).sum()),
    )


def coverage():
    keys = [
        "day",
        "item_id",
        "category",
        "user_known",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    df = pd.read_csv("data/test.csv.gz", usecols=["search_id", "pctr"] + keys)
    same_day = df.duplicated(keys[:2], keep=False)
    masks = {
        "same_day": same_day,
        "same_day_pctr_differs": df.groupby(keys[:2]).pctr.transform("nunique").gt(1),
        "same_day_same_profile_fields": df.duplicated(keys, keep=False),
        "extra_other_day": ~same_day & df.duplicated("item_id", keep=False),
        "extra_past_day": ~same_day & df.day.gt(df.groupby("item_id").day.transform("min")),
    }
    return pd.DataFrame(
        [
            dict(
                condition=k, rows=m.sum(), share=m.mean(), searches=df.loc[m, "search_id"].nunique()
            )
            for k, m in masks.items()
        ]
    )


if __name__ == "__main__":
    audit = pd.DataFrame([check_metric()])
    test = coverage()
    print(audit.to_string(index=False), test.to_string(index=False), sep="\n")
    audit.to_csv("reports/results/metric_audit.csv", index=False)
    test.to_csv("reports/results/test_coverage.csv", index=False)
