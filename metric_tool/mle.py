from __future__ import annotations

from typing import Any

import pandas as pd

from post_selection_tool.utility_proxy import compute_utility_exact_metrics

from .frame_canon import accepts_test_df_keyword


@accepts_test_df_keyword("utility_eval_df")
def evaluate_mle(selector: Any, df: pd.DataFrame, utility_eval_df: pd.DataFrame) -> dict[str, Any]:
    return compute_utility_exact_metrics(selector, df, utility_eval_df)
