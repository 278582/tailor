from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .data_io import load_csv, save_csv
from .tabdiff_utils import TabDiffPaths, get_tabdiff_paths


ROOT_DIR = Path(__file__).resolve().parents[1]
_SEARCH_PARTITIONS = ContextVar("tabdiff_search_partitions", default=False)


@contextmanager
def search_partition_scope() -> Iterator[None]:
    """Use search splits inside selection-core calls that load their own context."""
    token = _SEARCH_PARTITIONS.set(True)
    try:
        yield
    finally:
        _SEARCH_PARTITIONS.reset(token)


_TABDIFF_SELECTION_OVERRIDES: dict[str, dict[str, Any]] = {
    "adult": {
        "logical_name": "adult",
        "target_column": "income",
        "discrete_numerical_columns": ["education.num"],
        "privacy_sensitive_columns": ["age", "fnlwgt", "race", "sex", "native.country"],
        "artifact_root": ROOT_DIR / "artifacts" / "postprocess" / "tabdiff" / "adult",
    },
    "adult_tgm_w1": {
        "logical_name": "adult",
        "target_column": "income",
        "discrete_numerical_columns": ["education.num"],
        "privacy_sensitive_columns": ["age", "fnlwgt", "race", "sex", "native.country"],
        "artifact_root": ROOT_DIR / "artifacts" / "postprocess" / "tabdiff" / "adult_tgm_w1",
    },
    "magic": {
        "logical_name": "magic",
        "target_column": "class",
        "discrete_numerical_columns": [],
        "privacy_sensitive_columns": ["Length", "Width", "Size", "Alpha", "Dist"],
        "artifact_root": ROOT_DIR / "artifacts" / "postprocess" / "tabdiff" / "magic",
    },
    "shoppers": {
        "logical_name": "shoppers",
        "target_column": "Revenue",
        "discrete_numerical_columns": ["Administrative", "Informational", "ProductRelated"],
        "privacy_sensitive_columns": [
            "Administrative",
            "Administrative_Duration",
            "Informational",
            "Informational_Duration",
            "ProductRelated",
        ],
        "artifact_root": ROOT_DIR / "artifacts" / "postprocess" / "tabdiff" / "shoppers",
    },
    "us_census_data_1990": {
        "logical_name": "us_census_data_1990",
        "target_column": "poverty",
        "discrete_numerical_columns": [
            "dAge",
            "dHour89",
            "dWeek89",
            "dTravtime",
            "dIncome1",
            "dRpincome",
        ],
        "privacy_sensitive_columns": ["dAge", "iSex", "iMarital", "dPOB", "iCitizen"],
        "artifact_root": ROOT_DIR / "artifacts" / "postprocess" / "tabdiff" / "us_census_data_1990",
    },
}


@dataclass
class TabDiffSelectionContext:
    dataset_name: str
    logical_name: str
    info: dict[str, Any]
    task_type: str
    train_df: pd.DataFrame
    holdout_df: pd.DataFrame
    test_df: pd.DataFrame
    target_column: str
    numerical_columns: list[str]
    categorical_columns: list[str]
    discrete_numerical_columns: list[str]
    privacy_sensitive_columns: list[str]
    artifact_root: Path
    train_source_path: Path
    test_source_path: Path | None
    holdout_source_path: Path
    holdout_fraction: float
    holdout_strategy: str

    utility_val_df: pd.DataFrame | None = None
    utility_val_source_path: Path | None = None

    @property
    def search_evaluation_sources(self) -> dict[str, str]:
        if self.utility_val_source_path is None:
            raise ValueError("Search provenance requires a context loaded with search_validation=True")
        return {
            "utility_validation_source_path": str(self.utility_val_source_path),
            "dcr_reference_source_path": str(self.holdout_source_path),
            "repair_holdout_source_path": str(self.holdout_source_path),
        }

    def to_manifest(self) -> dict[str, Any]:
        manifest = {
            "dataset_name": self.dataset_name,
            "logical_name": self.logical_name,
            "task_type": self.task_type,
            "target_column": self.target_column,
            "numerical_columns": self.numerical_columns,
            "categorical_columns": self.categorical_columns,
            "discrete_numerical_columns": self.discrete_numerical_columns,
            "privacy_sensitive_columns": self.privacy_sensitive_columns,
            "artifact_root": str(self.artifact_root),
            "train_source_path": str(self.train_source_path),
            "test_source_path": str(self.test_source_path) if self.test_source_path is not None else None,
            "holdout_source_path": str(self.holdout_source_path),
            "holdout_fraction": self.holdout_fraction,
            "holdout_strategy": self.holdout_strategy,
            "train_rows": int(len(self.train_df)),
            "holdout_rows": int(len(self.holdout_df)),
            "test_rows": int(len(self.test_df)),
        }
        if self.utility_val_df is not None:
            manifest.update(self.search_evaluation_sources, utility_val_rows=len(self.utility_val_df))
        return manifest


def _tabdiff_reference_path(paths: TabDiffPaths, name: str) -> Path:
    synthetic_path = paths.synthetic_dir / name
    return synthetic_path if synthetic_path.is_file() else paths.data_dir / name


def _load_info(dataset_name: str) -> dict[str, Any]:
    paths = get_tabdiff_paths(dataset_name)
    candidates = [
        paths.data_dir / "info.json",
        ROOT_DIR / "third_party" / "TabDiff" / "data" / "Info" / f"{dataset_name}.json",
    ]
    for info_path in candidates:
        if info_path.exists():
            with info_path.open("r", encoding="utf-8") as fp:
                return json.load(fp)
    raise FileNotFoundError(f"Cannot resolve TabDiff info.json for dataset={dataset_name}")


def _uses_lstripped_column_names(dataset_name: str) -> bool:
    return dataset_name == "news"


def _lstrip_column_names(columns: list[Any], *, dataset_name: str) -> list[str]:
    normalized = [str(column).lstrip() for column in columns]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Removing leading whitespace creates duplicate columns for dataset={dataset_name}")
    return normalized


def normalize_tabdiff_info(dataset_name: str, info: dict[str, Any]) -> dict[str, Any]:
    if not _uses_lstripped_column_names(dataset_name):
        return info
    normalized = dict(info)
    if "column_names" in normalized:
        normalized["column_names"] = _lstrip_column_names(
            list(normalized["column_names"]),
            dataset_name=dataset_name,
        )
    return normalized


def normalize_tabdiff_dataframe_columns(dataset_name: str, df: pd.DataFrame) -> pd.DataFrame:
    if not _uses_lstripped_column_names(dataset_name):
        return df
    normalized_columns = _lstrip_column_names(list(df.columns), dataset_name=dataset_name)
    if list(df.columns) == normalized_columns:
        return df
    normalized = df.copy()
    normalized.columns = normalized_columns
    return normalized


def _dataset_override(dataset_name: str) -> dict[str, Any]:
    return _TABDIFF_SELECTION_OVERRIDES.get(dataset_name, {})


def _resolve_target_column(dataset_name: str, info: dict[str, Any], override: dict[str, Any]) -> str:
    if "target_column" in override:
        return str(override["target_column"])
    target_indices = info.get("target_col_idx", [])
    column_names = info.get("column_names", [])
    if target_indices and column_names:
        return str(column_names[int(target_indices[0])])
    raise KeyError(f"Cannot resolve target column for dataset={dataset_name}")


def _default_privacy_columns(info: dict[str, Any], target_column: str) -> list[str]:
    columns = [str(name) for name in info.get("column_names", [])]
    return [column for column in columns if column != target_column][:5]


def _ordered_unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _normalize_split(df: pd.DataFrame, info: dict[str, Any]) -> pd.DataFrame:
    if info.get("header", "infer") == "none":
        columns = info.get("column_names", [])
        if columns and list(df.columns) != columns:
            df = df.copy()
            df.columns = columns
    return df.reset_index(drop=True)


def resolve_tabdiff_selection_context(
    dataset_name: str,
    seed: int,
    holdout_fraction: float = 0.1,
    reference_split_dir: Path | None = None,
    load_test: bool = True,
    *,
    search_validation: bool = False,
) -> TabDiffSelectionContext:
    search_validation = search_validation or _SEARCH_PARTITIONS.get()
    paths = get_tabdiff_paths(dataset_name)
    override = _dataset_override(dataset_name)
    info = normalize_tabdiff_info(dataset_name, _load_info(dataset_name))
    logical_name = str(override.get("logical_name", dataset_name))

    eval_filename = "val.csv" if search_validation else "test.csv"
    repo_dir = ROOT_DIR / "synthetic" / dataset_name
    train_path = repo_dir / "train.csv"
    use_repo_layout = train_path.is_file() and (
        search_validation or ((repo_dir / "hold.csv").is_file() and (repo_dir / eval_filename).is_file())
    )
    if reference_split_dir is not None or use_repo_layout:
        reference_dir = Path(reference_split_dir) if reference_split_dir is not None else repo_dir
        hold_path = reference_dir / "hold.csv"
        eval_path = reference_dir / eval_filename
        holdout_strategy = "repo_synthetic_train_hold_val" if search_validation else "repo_synthetic_train_hold_test"
    else:
        synthetic_train_path = paths.synthetic_dir / "real.csv"
        train_path = synthetic_train_path if synthetic_train_path.is_file() else paths.data_dir / "train.csv"
        eval_path = _tabdiff_reference_path(paths, eval_filename)
        hold_path = _tabdiff_reference_path(paths, "val.csv")
        holdout_strategy = "val_as_holdout_full_train"
        if search_validation:
            legacy_hold = _tabdiff_reference_path(paths, "hold.csv")
            if legacy_hold.is_file():
                hold_path = legacy_hold
                holdout_strategy = "hold_as_holdout_full_train"
        elif not hold_path.is_file():
            hold_path = eval_path
            holdout_strategy = "test_as_holdout_full_train"

    for path in (train_path, eval_path, hold_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required split for dataset={dataset_name}: {path}")

    def read_split(path: Path) -> pd.DataFrame:
        return normalize_tabdiff_dataframe_columns(dataset_name, _normalize_split(load_csv(path), info=info))

    # Keep holdout_fraction for CLI/API compatibility; selection now uses full train and a file-backed holdout.
    train_df = read_split(train_path)
    eval_df = read_split(eval_path) if search_validation or load_test else train_df.iloc[:0].copy()
    holdout_df = eval_df.copy() if hold_path == eval_path else read_split(hold_path)

    target_column = _resolve_target_column(dataset_name=dataset_name, info=info, override=override)
    raw_column_names = info.get("column_names")
    column_names = (
        [str(name) for name in raw_column_names]
        if raw_column_names
        else [str(name) for name in train_df.columns]
    )
    target_indices = [int(idx) for idx in info.get("target_col_idx", [])]
    target_columns = [column_names[idx] for idx in target_indices if 0 <= idx < len(column_names)]
    task_type = str(info.get("task_type", "binclass"))
    numerical_columns = [column_names[int(idx)] for idx in info.get("num_col_idx", [])]
    categorical_columns = [column_names[int(idx)] for idx in info.get("cat_col_idx", [])]
    if task_type == "regression":
        numerical_columns = _ordered_unique(numerical_columns + target_columns)
    else:
        categorical_columns = _ordered_unique(categorical_columns + target_columns)
    discrete_numerical_columns = list(override.get("discrete_numerical_columns", []))
    privacy_sensitive_columns = list(
        override.get("privacy_sensitive_columns", _default_privacy_columns(info=info, target_column=target_column))
    )
    artifact_root = Path(override.get("artifact_root", ROOT_DIR / "artifacts" / "postprocess" / "tabdiff" / logical_name))

    return TabDiffSelectionContext(
        dataset_name=dataset_name,
        logical_name=logical_name,
        info=info,
        task_type=task_type,
        train_df=train_df,
        holdout_df=holdout_df,
        test_df=train_df.iloc[:0].copy() if search_validation else eval_df,
        target_column=target_column,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
        discrete_numerical_columns=discrete_numerical_columns,
        privacy_sensitive_columns=privacy_sensitive_columns,
        artifact_root=artifact_root,
        train_source_path=train_path,
        test_source_path=None if search_validation else eval_path,
        holdout_source_path=hold_path,
        holdout_fraction=float(holdout_fraction),
        holdout_strategy=holdout_strategy,
        utility_val_df=eval_df if search_validation else None,
        utility_val_source_path=eval_path if search_validation else None,
    )


def canonicalize_repo_synthetic_splits(dataset_name: str) -> dict[str, Any]:
    context = resolve_tabdiff_selection_context(dataset_name, seed=0)
    if context.holdout_strategy != "repo_synthetic_train_hold_test":
        raise ValueError(
            f"Cannot canonicalize dataset={dataset_name}: expected repo synthetic splits, "
            f"got holdout_strategy={context.holdout_strategy}"
        )
    train_df = _canonicalize_missing_tokens(context.train_df)
    holdout_df = _canonicalize_missing_tokens(context.holdout_df)
    test_df = _canonicalize_missing_tokens(context.test_df)
    save_csv(context.train_source_path, train_df)
    save_csv(context.holdout_source_path, holdout_df)
    save_csv(context.test_source_path, test_df)
    return {
        "dataset_name": dataset_name,
        "train_path": str(context.train_source_path),
        "hold_path": str(context.holdout_source_path),
        "test_path": str(context.test_source_path),
        "train_rows": int(len(train_df)),
        "holdout_rows": int(len(holdout_df)),
        "test_rows": int(len(test_df)),
    }


def _canonicalize_missing_tokens(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    for column in work.columns:
        if work[column].dtype == object:
            stripped = work[column].map(lambda value: value.strip() if isinstance(value, str) else value)
            work[column] = stripped.replace({"?": pd.NA, "": pd.NA})
    return work
