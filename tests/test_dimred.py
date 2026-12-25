import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import dimred as dr
import plots

STANDARD = list(dr.SCALERS)[0]


def test_notebook_steps_are_reproduced():
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    df = dr.make_notebook_blobs()
    data = dr.prepare(df, ["X", "Y", "Z"], STANDARD)
    X = StandardScaler().fit_transform(df[["X", "Y", "Z"]].to_numpy())
    np.testing.assert_allclose(data.X, X)
    np.testing.assert_allclose(dr.run_pca(data.X).embedding, PCA(n_components=2).fit_transform(X))
    expected = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000).fit_transform(X)
    np.testing.assert_allclose(dr.run_tsne(data.X).embedding, expected)


@pytest.mark.parametrize(
    "text",
    ["a,b,c\n1.5,2,x\n2.5,3,y\n", "a;b;c\n1,5;2;x\n2,5;3;y\n", "a\tb\tc\n1.5\t2\tx\n2.5\t3\ty\n",
     "a b c\n1.5 2 x\n2.5  3 y\n", "a|b|c\n1.5|2|x\n2.5|3|y\n"],
)
def test_separator_and_decimal_are_detected(text):
    df = dr.load_table(text.encode(), "t.csv")
    assert df["a"].tolist() == [1.5, 2.5] and df["b"].tolist() == [2, 3]


def test_other_formats_and_encodings():
    df = pd.DataFrame({"a": [1, 2], "b": ["é", "y"]})
    for ext, write in {
        "xlsx": lambda b: df.to_excel(b, index=False),
        "parquet": lambda b: df.to_parquet(b),
        "json": lambda b: b.write(df.to_json(orient="records").encode()),
        "jsonl": lambda b: b.write(df.to_json(orient="records", lines=True).encode()),
        "csv": lambda b: b.write(df.to_csv(index=False).encode("cp1252")),
        "tsv": lambda b: b.write(df.to_csv(index=False, sep="\t").encode("utf-16")),
    }.items():
        buffer = io.BytesIO()
        write(buffer)
        assert dr.load_table(buffer.getvalue(), f"t.{ext}").values.tolist() == df.values.tolist(), ext


def test_tidy_and_guesses_on_messy_table():
    n = 40
    raw = pd.DataFrame({
        "id": range(n),
        "size": [str(i / 3) for i in range(n - 1)] + ["?"],
        "weight": pd.array([None, *range(2, 2 * n, 2)], dtype="Int64"),
        "ratio": [np.inf, *np.linspace(0, 1, n - 1)],
        "empty": [None] * n,
        "same": 1,
        "day": pd.date_range("2024-01-01", periods=n),
        "flag": [True, False] * (n // 2),
        "species": ["a", "b"] * (n // 2),
    })
    df, notes = dr.tidy(raw)
    assert "empty" not in df and len(notes) == 1 and df["size"].isna().sum() == 1
    assert dr.guess_color(df) == "species"
    assert dr.guess_features(df, "species") == ["size", "weight", "ratio"]
    dropped = dr.prepare(df, ["size", "weight", "ratio", "flag"], STANDARD)
    filled = dr.prepare(df, ["size", "weight", "ratio", "flag"], STANDARD, missing="fill")
    assert len(dropped.X) == n - 2 and len(filled.X) == n
    assert np.isfinite(filled.X).all() and filled.X.shape[1] == 5


def test_duplicate_and_missing_names():
    df, _ = dr.tidy(pd.DataFrame([[1, 2, 3], [4, 5, 6]], columns=["a", "a", 0]))
    assert list(df.columns) == ["a", "a_2", "column_3"]


def test_unusable_choices_give_advice():
    df = pd.DataFrame({"a": range(20), "b": [np.nan] * 15 + [1.0, 2, 3, 4, 5]})
    for features, message in [([], "Choose"), (["a"], "two feature"), (["a", "b"], "Fill in")]:
        with pytest.raises(ValueError, match=message):
            dr.prepare(df, features, STANDARD)


def test_sampling_keeps_row_positions():
    df = pd.DataFrame({"a": np.arange(100.0), "b": np.arange(100.0) ** 2})
    data = dr.prepare(df, ["a", "b"], "None", max_rows=30)
    assert len(data.rows) == 30
    np.testing.assert_array_equal(data.X[:, 0], data.rows)


@pytest.mark.parametrize("n", [10, 23, 60])
@pytest.mark.parametrize("dims", [2, 3])
def test_small_tables(n, dims):
    X = np.random.default_rng(1).normal(size=(n, 4))
    for projection in (
        dr.run_pca(X, dims),
        dr.run_tsne(X, dims, perplexity=min(30, (n - 1) // 3), max_iter=250, metric="cosine"),
        dr.run_umap(X, dims, n_neighbors=min(15, n - 1), metric="cosine"),
    ):
        assert projection.embedding.shape == (n, dims) and np.isfinite(projection.embedding).all()
        scores = dr.evaluate(X, projection.embedding, np.arange(n) % 2)
        assert len(scores) == 4 and np.isfinite(list(scores.values())).all()


def test_perfect_projection_scores_one():
    X = np.random.default_rng(0).normal(size=(200, 2))
    assert min(dr.evaluate(X, X * 3).values()) == pytest.approx(1)


def test_groups_look_different():
    values = pd.Series([f"g{i:02}" for i in range(30)] * 3, name="g")
    fig = plots.scatter(np.zeros((90, 2)), ["x", "y"], "t", values)
    looks = [(t.marker.color, t.marker.symbol) for t in fig.data if t.name != plots.OTHER]
    assert len(looks) == len(set(looks)) == plots.MAX_GROUPS
    assert sum(len(t.x) for t in fig.data) == 90


def test_labels_are_never_default_features():
    tables = [dr.make_notebook_blobs(), *(dr.load_sample(name) for name in dr.SAMPLES)]
    coded = dr.make_notebook_blobs()
    coded["code"] = coded.pop("blob").str[-1].astype(int)  # an unusual name and numeric labels
    for raw in [*tables, coded]:
        df, _ = dr.tidy(raw)
        label = raw.columns[-1]
        assert dr.guess_color(df) == label
        assert label not in dr.guess_features(df, label)
