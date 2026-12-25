"""Data loading, preprocessing, projection and evaluation. No Streamlit code here."""

from __future__ import annotations

import csv
import inspect
import io
import re
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn import datasets as skdata
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

SCALERS = {
    "Standard (mean 0, variance 1)": StandardScaler,
    "Min-max (0 to 1)": MinMaxScaler,
    "Robust (median and IQR)": RobustScaler,
    "None": None,
}
MIN_ROWS = 10
MAX_LEVELS = 30  # one-hot columns per text feature; rarer values share one column
MISSING = "(missing)"

# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

# The four blobs of the original notebook.
BLOB_CENTERS = [[2, -6, -6], [-1, 9, 4], [-8, 7, 2], [4, 7, 9]]
BLOB_STDS = [1.0, 1.0, 2.0, 3.5]


def make_notebook_blobs(n_samples=500, stds=tuple(BLOB_STDS), seed=42) -> pd.DataFrame:
    X, labels = skdata.make_blobs(
        n_samples=n_samples,
        centers=BLOB_CENTERS,
        n_features=3,
        cluster_std=list(stds),
        random_state=seed,
    )
    df = pd.DataFrame(X, columns=["X", "Y", "Z"])
    df["blob"] = [f"blob {i}" for i in labels]
    return df


SAMPLES = {
    "Iris (150 × 4)": skdata.load_iris,
    "Wine (178 × 13)": skdata.load_wine,
    "Breast cancer (569 × 30)": skdata.load_breast_cancer,
    "Handwritten digits (1,797 × 64)": skdata.load_digits,
}


def load_sample(name: str) -> pd.DataFrame:
    bunch = SAMPLES[name](as_frame=True)
    df = bunch.data.copy()
    names = [str(n) for n in bunch.target_names]
    df["target"] = [names[i] for i in bunch.target]
    return df


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def guess_separator(text: str) -> str:
    """Pick the separator that splits the first lines into a constant number of fields."""
    lines = [line for line in text[:200_000].splitlines()[:50] if line.strip()]
    if len(text) > 200_000 and len(lines) > 1:
        lines = lines[:-1]  # the last line may be cut short
    # Comma comes after the others because it is also a decimal mark.
    for sep in (";", "\t", "|", ","):
        counts = {len(row) for row in csv.reader(lines, delimiter=sep)}
        if len(counts) == 1 and counts.pop() > 1:
            return sep
    if lines and not any("," in line for line in lines):
        counts = {len(line.split()) for line in lines}
        if len(counts) == 1 and counts.pop() > 1:
            return r"\s+"
    return ","


def _count_numeric(df: pd.DataFrame) -> int:
    return df.select_dtypes("number").shape[1]


def load_table(raw: bytes, filename: str, sep="auto", decimal="auto", header=True, sheet=0):
    """Read an uploaded file into a DataFrame."""
    ext = filename.lower().rsplit(".", 1)[-1]
    head = 0 if header else None
    if ext in ("xlsx", "xlsm"):
        df = pd.read_excel(io.BytesIO(raw), sheet_name=sheet, header=head)
    elif ext == "parquet":
        df = pd.read_parquet(io.BytesIO(raw))
    elif ext in ("json", "jsonl", "ndjson"):
        text = _decode(raw)
        try:
            df = pd.read_json(io.StringIO(text), lines=ext != "json")
        except ValueError:
            df = pd.read_json(io.StringIO(text), lines=True)
    else:
        text = _decode(raw)
        used = guess_separator(text) if sep == "auto" else sep

        def read(dec):
            return pd.read_csv(io.StringIO(text), sep=used, decimal=dec, header=head)

        if decimal != "auto":
            df = read(decimal)
        else:
            df = read(".")
            if used != ",":
                with_comma = read(",")
                if _count_numeric(with_comma) > _count_numeric(df):
                    df = with_comma
    return df


def excel_sheets(raw: bytes) -> list[str]:
    with pd.ExcelFile(io.BytesIO(raw)) as book:
        return [str(s) for s in book.sheet_names]


def tidy(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Give every column a unique text name and a usable type. Returns notes for the user."""
    notes: list[str] = []
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)

    names: list[str] = []
    for i, col in enumerate(df.columns):
        base = f"column_{i + 1}" if isinstance(col, (int, np.integer)) else str(col).strip()
        name, n = base, 2
        while name in names:
            name, n = f"{base}_{n}", n + 1
        names.append(name)
    df.columns = names

    out = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            s = s.astype(str)
        elif pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
            pass
        elif pd.api.types.is_numeric_dtype(s):
            # Nullable and decimal types become plain NumPy numbers.
            if not isinstance(s.dtype, np.dtype):
                s = s.astype("float64") if s.isna().any() else s.astype(s.dtype.numpy_dtype)
            if s.dtype.kind == "f":
                s = s.replace([np.inf, -np.inf], np.nan)
        else:
            s = s.map(lambda v: v if pd.isna(v) is True else str(v).strip()).astype(object)
            present = s.dropna()
            numbers = pd.to_numeric(present, errors="coerce").replace([np.inf, -np.inf], np.nan)
            # Mostly numbers with a few placeholders such as "?" is a number column.
            if len(present) and numbers.notna().mean() >= 0.9:
                lost = int(numbers.isna().sum())
                if lost:
                    notes.append(f"**{col}**: {lost} non-numeric value(s) treated as missing.")
                s = numbers.reindex(s.index).astype("float64")
        out[col] = s
    return pd.DataFrame(out), notes


# --------------------------------------------------------------------------
# Column roles
# --------------------------------------------------------------------------

LABEL_NAMES = re.compile(
    r"^(target|label|labels|class|classes|species|cluster|category|group|type|y|outcome|diagnosis)$",
    re.I,
)
ID_NAMES = re.compile(r"(^|[_\s-])(id|uuid|index)$|^unnamed", re.I)


def is_categorical(s: pd.Series) -> bool:
    """Text, or whole numbers with few distinct values, are shown as groups."""
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
        return False
    if not pd.api.types.is_numeric_dtype(s):
        return True
    values = s.dropna()
    return bool(len(values)) and values.nunique() <= 12 and bool((values % 1 == 0).all())


def looks_like_id(name: str, s: pd.Series) -> bool:
    values = s.dropna()
    if len(values) < 3 or values.nunique() < len(values):
        return False
    if ID_NAMES.search(name):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return bool((values.diff().dropna() == 1).all())
    return False


def guess_color(df: pd.DataFrame) -> str | None:
    """Find the column that most likely holds the group labels."""
    groups = [c for c in df.columns if is_categorical(df[c]) and 2 <= df[c].nunique() <= 50]
    for col in groups:
        if LABEL_NAMES.match(col):
            return col
    text = [c for c in groups if not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        return text[-1]
    # Whole-number codes at the end of a table of measurements are usually labels too.
    last = df.columns[-1]
    others = [c for c in df.columns[:-1] if not looks_like_id(c, df[c])]
    if last in groups and sum(c in groups for c in others) * 2 < len(others):
        return last
    return None


def usable_features(df: pd.DataFrame) -> list[str]:
    return [
        c
        for c in df.columns
        if not pd.api.types.is_datetime64_any_dtype(df[c])
        and not pd.api.types.is_timedelta64_dtype(df[c])
        and df[c].nunique() > 1
    ]


def guess_features(df: pd.DataFrame, color: str | None) -> list[str]:
    """Every numeric column except the labels and row ids; text only if nothing else is left."""
    options = [c for c in usable_features(df) if c != color and not looks_like_id(c, df[c])]
    numeric = [c for c in options if pd.api.types.is_numeric_dtype(df[c])]
    if len(numeric) >= 2:
        return numeric
    return numeric + [c for c in options if c not in numeric and df[c].nunique() <= MAX_LEVELS]


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------


@dataclass
class Prepared:
    X: np.ndarray  # scaled matrix given to the models
    rows: np.ndarray  # positions of those rows in the source DataFrame
    columns: list[str]  # matrix column names, after one-hot encoding
    notes: list[str] = field(default_factory=list)


def prepare(df, features, scaler, missing="drop", max_rows=2000, seed=42) -> Prepared:
    """Handle missing values, sample, one-hot encode and scale. Raises ValueError with advice."""
    if not features:
        raise ValueError("Choose at least one feature column.")
    notes: list[str] = []
    part = df[list(features)]

    if missing == "drop":
        keep = part.notna().all(axis=1).to_numpy()
        if (~keep).any():
            notes.append(f"{int((~keep).sum()):,} row(s) with missing values were left out.")
        rows = np.flatnonzero(keep)
    else:
        n_missing = int(part.isna().sum().sum())
        if n_missing:
            notes.append(f"{n_missing:,} missing value(s) were filled in.")
        rows = np.arange(len(part))

    if len(rows) < MIN_ROWS:
        advice = (
            " Fill in missing values instead of dropping rows, or remove the emptiest columns."
            if missing == "drop" and len(part) >= MIN_ROWS
            else ""
        )
        raise ValueError(f"Only {len(rows)} usable row(s), at least {MIN_ROWS} are needed.{advice}")

    if len(rows) > max_rows:
        notes.append(f"A random sample of {max_rows:,} out of {len(rows):,} rows is used.")
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(rows, max_rows, replace=False))

    blocks, names = [], []
    for col in features:
        s = part[col]
        if pd.api.types.is_numeric_dtype(s):
            values = s.iloc[rows].astype("float64")
            blocks.append(values.fillna(s.median()).to_numpy()[:, None])
            names.append(col)
        else:
            values = s.iloc[rows].astype(object).where(s.iloc[rows].notna(), MISSING).astype(str)
            top = values.value_counts().index[:MAX_LEVELS]
            if values.nunique() > MAX_LEVELS:
                notes.append(f"**{col}**: only the {MAX_LEVELS} most frequent values are kept apart.")
                values = values.where(values.isin(top), "(other)")
            dummies = pd.get_dummies(values, dtype=float)
            blocks.append(dummies.to_numpy())
            names += [f"{col}={v}" for v in dummies.columns]

    X = np.hstack(blocks)
    varying = np.ptp(X, axis=0) > 0
    X, names = X[:, varying], [n for n, v in zip(names, varying) if v]
    if X.shape[1] < 2:
        raise ValueError("At least two feature columns with varying values are needed.")
    if SCALERS[scaler] is not None:
        X = SCALERS[scaler]().fit_transform(X)
    return Prepared(X, rows, names, notes)


# --------------------------------------------------------------------------
# Projections
# --------------------------------------------------------------------------


@dataclass
class Projection:
    embedding: np.ndarray
    seconds: float
    explained: np.ndarray | None = None  # PCA only


def compress(X, n_components: int | None, seed=42):
    """Optional PCA step that speeds up t-SNE and UMAP on wide data."""
    if not n_components or n_components >= min(X.shape):
        return X
    return PCA(n_components=n_components, random_state=seed).fit_transform(X)


def run_pca(X, dims=2, seed=42) -> Projection:
    start = time.perf_counter()
    model = PCA(n_components=dims, random_state=seed)
    emb = model.fit_transform(X)
    return Projection(emb, time.perf_counter() - start, model.explained_variance_ratio_)


def run_tsne(X, dims=2, seed=42, perplexity=30.0, max_iter=1000, metric="euclidean") -> Projection:
    start = time.perf_counter()
    model = TSNE(
        n_components=dims,
        random_state=seed,
        perplexity=perplexity,
        max_iter=max_iter,
        metric=metric,
    )
    emb = model.fit_transform(X)
    return Projection(emb, time.perf_counter() - start)


def run_umap(
    X, dims=2, seed=42, n_neighbors=15, min_dist=0.5, spread=1.0, metric="euclidean"
) -> Projection:
    import umap  # slow import, so only when needed

    options = dict(
        n_components=dims,
        random_state=seed,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        spread=spread,
        metric=metric,
        n_jobs=1,  # needed for reproducible results
    )
    # Newer releases ask which layout to use. True gives the notebook's results.
    if "compatibility_layout" in inspect.signature(umap.UMAP.__init__).parameters:
        options["compatibility_layout"] = True
    if len(X) <= dims + 20:
        options["init"] = "random"  # the default start needs more rows than this
    start = time.perf_counter()
    emb = umap.UMAP(**options).fit_transform(X)
    return Projection(np.asarray(emb), time.perf_counter() - start)


def warm_up_umap() -> None:
    """UMAP compiles itself on first use. Do that on toy data so timings are fair."""
    run_umap(np.random.default_rng(0).normal(size=(60, 4)))


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def _spearman(a, b) -> float:
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(spearmanr(a, b)[0])


def evaluate(X, emb, labels=None, seed=42, max_rows=2000) -> dict[str, float]:
    """Score how much of the structure of X survives in the embedding. Higher is better."""
    if len(X) > max_rows:
        pick = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, emb = X[pick], emb[pick]
        labels = None if labels is None else np.asarray(labels)[pick]
    k = max(2, min(15, (len(X) - 1) // 2 - 1))

    def spread_around(points):
        # Drop the first neighbour, which is the point itself.
        dist = NearestNeighbors(n_neighbors=k + 1).fit(points).kneighbors(points)[0]
        return dist[:, 1:].mean(axis=1)

    scores = {
        "Neighbours": float(trustworthiness(X, emb, n_neighbors=k)),
        "Distances": _spearman(pdist(X), pdist(emb)),
        "Densities": _spearman(spread_around(X), spread_around(emb)),
    }
    if labels is not None:
        labels = np.asarray(labels)
        if 2 <= len(np.unique(labels)) < len(labels):
            scores["Group separation"] = float(silhouette_score(emb, labels))
    return scores
