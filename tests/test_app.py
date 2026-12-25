import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app.py")


def start():
    return AppTest.from_file(APP, default_timeout=180).run()


def widget(kind, label):
    return next(w for w in kind if w.label == label)


def run_models(at):
    widget(at.button, "Run the projections").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    return at.dataframe[-1].value


def test_notebook_blobs_then_changed_settings():
    at = start()
    table = run_models(at)
    assert widget(at.selectbox, "Colour by").value == "blob"
    assert widget(at.multiselect, "Features").value == ["X", "Y", "Z"]
    assert list(table.index) == ["t-SNE", "UMAP", "PCA"]
    assert table["Distances"].idxmax() == "PCA"  # the notebook's own conclusion
    assert not at.warning
    widget(at.slider, "Perplexity").set_value(10).run()
    assert "settings have changed" in at.warning[0].value
    widget(at.selectbox, "Colour by").set_value("(no colour)").run()
    assert not at.exception and "Group separation" not in at.dataframe[-1].value


@pytest.mark.parametrize("name", ["Iris (150 × 4)", "Handwritten digits (1,797 × 64)"])
def test_sample_in_3d(name):
    at = start()
    widget(at.radio, "Source").set_value("Sample dataset").run()
    widget(at.selectbox, "Dataset").set_value(name).run()
    widget(at.radio, "Project to").set_value(3).run()
    widget(at.multiselect, "Methods").set_value(["UMAP", "PCA"]).run()
    assert len(run_models(at)) == 2


def upload(df_or_bytes, name="t.csv"):
    raw = df_or_bytes if isinstance(df_or_bytes, bytes) else df_or_bytes.to_csv(index=False).encode()
    at = start()
    widget(at.radio, "Source").set_value("Upload a file").run()
    at.file_uploader[0].upload(name, raw, "text/csv").run()
    assert not at.exception
    return at


def test_mixed_table_with_gaps():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    df.loc[:4, "b"] = np.nan
    df["when"] = pd.date_range("2024-01-01", periods=80).astype(str)
    df["price"] = rng.normal(size=80)
    df["city"] = rng.choice(["Rome", "Oslo", None], 80)
    at = upload(df)
    run_models(at)
    for column in ("price", "when", "a"):
        widget(at.selectbox, "Colour by").set_value(column).run()
        assert not at.exception


def test_text_only_and_tiny_tables():
    rng = np.random.default_rng(0)
    text = pd.DataFrame({c: rng.choice(list("xyz"), 60) for c in "pqr"})
    run_models(upload(text))
    run_models(upload(pd.DataFrame(rng.normal(size=(10, 2)), columns=["a", "b"])))


def test_bad_files_are_explained():
    for raw, name in [(b"", "t.csv"), (b"nonsense", "t.xlsx"), (b"a,b\n1,2\n", "t.csv")]:
        assert upload(raw, name).error
