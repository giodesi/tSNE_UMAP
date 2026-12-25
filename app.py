"""Compare t-SNE, UMAP and PCA on any table. Start with: streamlit run app.py"""

from __future__ import annotations

import hashlib
import html

import numpy as np
import pandas as pd
import streamlit as st

import dimred as dr
import plots

st.set_page_config(page_title="t-SNE, UMAP and PCA explorer", page_icon="🔭", layout="wide")

METHODS = ["t-SNE", "UMAP", "PCA"]
NO_COLOR = "(no colour)"
METRICS = ["euclidean", "manhattan", "cosine"]
COLUMN_HELP = {
    "Neighbours": "Are points that sit close together in the plot also close in the data? "
    "Trustworthiness: 1 is perfect, about 0.5 is random.",
    "Distances": "Do near and far pairs of points stay near and far? "
    "Rank correlation of all pairwise distances: 1 is perfect, 0 is random.",
    "Densities": "Do dense and sparse regions stay dense and sparse? "
    "Rank correlation of the distance to the nearest neighbours: 1 is perfect, 0 is random.",
    "Group separation": "How cleanly the colour groups come apart in the plot (silhouette, -1 to 1). "
    "Higher is not always better: groups that overlap in the data should overlap here too.",
}

# Cached wrappers: changing one model's settings does not recompute the others.
load_table = st.cache_data(max_entries=4, show_spinner="Reading the file")(dr.load_table)
excel_sheets = st.cache_data(max_entries=4, show_spinner=False)(dr.excel_sheets)
tidy = st.cache_data(max_entries=4, show_spinner=False)(dr.tidy)
prepare = st.cache_data(max_entries=8, show_spinner="Preparing the data")(dr.prepare)
compress = st.cache_data(max_entries=8, show_spinner=False)(dr.compress)
evaluate = st.cache_data(max_entries=32, show_spinner="Scoring the projections")(dr.evaluate)
RUNNERS = {
    "t-SNE": st.cache_data(max_entries=16, show_spinner=False)(dr.run_tsne),
    "UMAP": st.cache_data(max_entries=16, show_spinner=False)(dr.run_umap),
    "PCA": st.cache_data(max_entries=16, show_spinner=False)(dr.run_pca),
}
warm_up_umap = st.cache_resource(show_spinner=False)(dr.warm_up_umap)


def pick_data() -> tuple[pd.DataFrame, str, str]:
    """Sidebar data source. Returns the raw table, its name and an id that changes with it."""
    st.header("1. Data")
    source = st.radio("Source", ["Upload a file", "Notebook blobs", "Sample dataset"], index=1)

    if source == "Notebook blobs":
        n = st.slider("Points", 50, 3000, 500, 50)
        with st.expander("Spread of each blob"):
            stds = tuple(
                st.slider(f"Blob {i}", 0.1, 6.0, s, 0.1, key=f"std{i}")
                for i, s in enumerate(dr.BLOB_STDS)
            )
        return dr.make_notebook_blobs(n, stds), "blobs", f"blobs-{n}-{stds}"

    if source == "Sample dataset":
        name = st.selectbox("Dataset", list(dr.SAMPLES))
        return dr.load_sample(name), name.split(" (")[0], name

    file = st.file_uploader(
        "Table with one row per observation",
        type=["csv", "tsv", "txt", "data", "xlsx", "xlsm", "parquet", "json", "jsonl", "ndjson"],
    )
    if file is None:
        st.info("Upload a CSV, Excel, Parquet or JSON file to begin.")
        st.stop()
    raw = file.getvalue()
    ext = file.name.lower().rsplit(".", 1)[-1]
    sep = decimal = "auto"
    header, sheet = True, 0
    try:
        if ext in ("xlsx", "xlsm"):
            sheet = st.selectbox("Sheet", excel_sheets(raw))
        if ext not in ("parquet", "json", "jsonl", "ndjson"):
            with st.expander("Reading options"):
                header = st.checkbox("First row holds the column names", True)
                if ext not in ("xlsx", "xlsm"):
                    seps = {"Detect": "auto", "Comma": ",", "Semicolon": ";", "Tab": "\t",
                            "Pipe": "|", "Spaces": r"\s+"}
                    sep = seps[st.selectbox("Separator", list(seps))]
                    decimals = {"Detect": "auto", "Point (1.5)": ".", "Comma (1,5)": ","}
                    decimal = decimals[st.selectbox("Decimal mark", list(decimals))]
        df = load_table(raw, file.name, sep, decimal, header, sheet)
    except Exception as error:  # any parser can fail on a user's file
        st.error(f"This file could not be read: {error}")
        st.stop()
    digest = hashlib.sha1(raw).hexdigest()
    return df, file.name.rsplit(".", 1)[0], f"{digest}-{sep}-{decimal}-{header}-{sheet}"


def pick_columns(df: pd.DataFrame, data_id: str) -> tuple[str | None, list[str]]:
    st.header("2. Columns")
    if not (options := dr.usable_features(df)):
        st.error("This table has no column with varying values.")
        st.stop()
    # Keys hold the data id, so that a new table starts from fresh guesses.
    guess = dr.guess_color(df)
    choices = [NO_COLOR, *df.columns]
    color = st.selectbox(
        "Colour by",
        choices,
        index=choices.index(guess or NO_COLOR),
        key=f"color-{data_id}",
        help="Only used to colour the points, for example with known groups. "
        "The models never see it unless you also choose it as a feature.",
    )
    features = st.multiselect(
        "Features",
        options,
        default=dr.guess_features(df, guess),
        key=f"features-{data_id}",
        help="The columns to reduce. Text columns are one-hot encoded.",
    )
    if color == NO_COLOR:
        color = None
    if color in features and dr.is_categorical(df[color]):
        st.warning(f"“{color}” is both the colour and a feature, so the groups will separate too well.")
    return color, features


def pick_preparation(n_rows: int) -> dict:
    st.header("3. Preparation")
    scaler = st.selectbox("Scaling", list(dr.SCALERS))
    missing = st.radio(
        "Missing values",
        ["drop", "fill"],
        format_func={"drop": "Drop the row", "fill": "Fill in (median)"}.get,
        horizontal=True,
        help="Filling in uses the column median for numbers and a separate value for text.",
    )
    max_rows = 2000
    if n_rows > 500:
        max_rows = st.select_slider(
            "Rows to use at most",
            [500, 1000, 2000, 5000, 10000, 20000],
            value=2000,
            help="Larger tables are sampled at random. t-SNE gets slow above a few thousand rows.",
        )
    seed = st.number_input("Random seed", 0, 2**31 - 1, 42)
    return dict(scaler=scaler, missing=missing, max_rows=max_rows, seed=int(seed))


def pick_models(n_rows: int, n_cols: int) -> tuple[int, dict[str, dict], int | None]:
    st.header("4. Models")
    chosen = st.multiselect("Methods", METHODS, default=METHODS)
    dims = 2
    if n_cols >= 3:
        dims = st.radio("Project to", [2, 3], format_func=lambda d: f"{d}D", horizontal=True)
    params: dict[str, dict] = {}
    if "t-SNE" in chosen:
        with st.expander("t-SNE settings", expanded=True):
            top = min(100, (n_rows - 1) // 3)
            params["t-SNE"] = dict(
                perplexity=float(
                    st.slider("Perplexity", 2, max(top, 3), min(30, top),
                              help="Roughly how many neighbours each point attends to. "
                              "Results can change a lot with it, so try several values.")
                ),
                max_iter=st.slider("Iterations", 250, 5000, 1000, 250),
                metric=st.selectbox("Distance", METRICS, key="tsne_metric"),
            )
    if "UMAP" in chosen:
        with st.expander("UMAP settings", expanded=True):
            top = min(200, n_rows - 1)
            neighbors = st.slider("Neighbours", 2, top, min(15, top),
                                  help="Low values show fine detail, high values the overall shape.")
            spread = st.slider("Spread", 0.5, 3.0, 1.0, 0.1, help="Overall scale of the layout.")
            min_dist = st.slider("Minimum distance", 0.0, 0.99, 0.5, 0.01,
                                 help="How tightly points may be packed. Capped at the spread.")
            params["UMAP"] = dict(
                n_neighbors=neighbors,
                min_dist=min(min_dist, spread),
                spread=spread,
                metric=st.selectbox("Distance", METRICS, key="umap_metric"),
            )
    if "PCA" in chosen:
        params["PCA"] = {}
    first = None
    if n_cols > 50 and {"t-SNE", "UMAP"} & set(chosen):
        if st.checkbox("Reduce to 50 dimensions with PCA first", n_cols > 100,
                       help="Speeds up t-SNE and UMAP on wide tables."):
            first = 50
    return dims, params, first


def hover_text(df: pd.DataFrame, columns: list[str]) -> list[str]:
    def show(value):
        text = f"{value:.4g}" if isinstance(value, float) else str(value)
        return html.escape(text[:60])

    parts = [df[c].tolist() for c in columns]
    names = [html.escape(str(c)[:40]) for c in columns]
    return [
        f"<b>row {row + 1}</b><br>" + "<br>".join(f"{n}: {show(v)}" for n, v in zip(names, values))
        for row, *values in zip(df.index, *parts)
    ]


def color_values(df: pd.DataFrame, column: str | None) -> tuple[pd.Series | None, bool]:
    if column is None:
        return None, True
    s = df[column]
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s):
        s = s.astype(str)
    if dr.is_categorical(s):
        if pd.api.types.is_float_dtype(s):  # whole numbers read as 1.0 because of gaps
            s = s.astype("Int64")
        return s.astype(object).where(s.notna(), dr.MISSING).astype(str).rename(column), True
    return s, False


def findings(table: pd.DataFrame, grouped: bool) -> list[str]:
    """Put the score table into words, as the notebook does by hand."""
    lines = []
    texts = {
        "Neighbours": "keeps close points together best",
        "Distances": "keeps the overall layout (near and far) best",
        "Densities": "keeps dense and sparse regions best",
    }
    for column, text in texts.items():
        scores = table[column].dropna().sort_values(ascending=False)
        if len(scores) < 2:
            continue
        if scores.iloc[0] - scores.iloc[1] < 0.01:
            tied = scores.index[scores.iloc[0] - scores < 0.01]
            names = " and ".join([", ".join(tied[:-1]), tied[-1]])
            lines.append(f"**{column}**: {names} score about the same ({scores.iloc[0]:.2f}).")
        else:
            lines.append(
                f"**{scores.index[0]}** {text} ({scores.iloc[0]:.2f}, "
                f"then {scores.index[1]} with {scores.iloc[1]:.2f})."
            )
    if grouped and "Group separation" in table and len(table) > 1:
        best = table["Group separation"].idxmax()
        lines.append(
            f"**{best}** pulls the colour groups furthest apart. "
            "Check the original data before you read that as real separation."
        )
    if "PCA" in table.index and len(table) > 1:
        wins = [c for c in ("Distances", "Densities") if table[c].idxmax() == "PCA"]
        if wins:
            lines.append(
                "The simple PCA baseline wins on " + " and ".join(w.lower() for w in wins)
                + ", so the more advanced methods are not an improvement in every respect here."
            )
    return lines


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

st.title("t-SNE, UMAP and PCA explorer")
st.caption("Project any table to two or three dimensions and compare what each method preserves.")

with st.sidebar:
    raw_df, data_name, data_id = pick_data()
    df, load_notes = tidy(raw_df)
    if len(df) < dr.MIN_ROWS:
        st.error(f"This table has {len(df)} row(s), at least {dr.MIN_ROWS} are needed.")
        st.stop()
    color, features = pick_columns(df, data_id)
    prep_options = pick_preparation(len(df))
    try:
        data = prepare(df, features, **prep_options)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    dims, params, first = pick_models(*data.X.shape)

theme = "dark" if st.context.theme.type == "dark" else "light"

# --------------------------------------------------------------------------
# Original data
# --------------------------------------------------------------------------

st.subheader("Original data")
tiles = st.columns(4)
tiles[0].metric("Rows in table", f"{len(df):,}")
tiles[1].metric("Rows used", f"{len(data.rows):,}")
tiles[2].metric("Features chosen", f"{len(features):,}")
tiles[3].metric("Model inputs", f"{data.X.shape[1]:,}", help="After encoding text columns.")
for note in load_notes + data.notes:
    st.caption(f"ℹ️ {note}")

used = df.iloc[data.rows]
with st.expander("Table preview and statistics"):
    st.dataframe(df.head(200), width="stretch")
    st.dataframe(df[features].describe(include="all").T.astype(str), width="stretch")

numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
if len(numeric) >= 2:
    preferred = [c for c in features if c in numeric] + [c for c in numeric if c not in features]
    axes = st.multiselect(
        "Axes (two or three columns, unscaled)",
        numeric,
        default=preferred[:3],
        max_selections=3,
        key=f"axes-{data_id}",
    )
    if len(axes) >= 2:
        values, categorical = color_values(used, color)
        shown = list(dict.fromkeys(([color] if color else []) + axes))
        figure = plots.scatter(
            used[axes].to_numpy(), axes, f"{len(axes)}D scatter plot of the original data",
            values, categorical, hover_text(used, shown), theme, show_axes=True, height=600,
        )
        st.plotly_chart(figure, width="stretch", key="original")
        if len(data.columns) > len(axes):
            st.caption(f"This plot shows {len(axes)} of {len(data.columns)} dimensions.")

# --------------------------------------------------------------------------
# Projections
# --------------------------------------------------------------------------

st.subheader("Projections")
if not params:
    st.info("Choose at least one method in the sidebar.")
    st.stop()

# Everything the result depends on. Colour is left out: it can change without a new run.
signature = (data_id, tuple(features), tuple(prep_options.items()), dims, first,
             tuple((m, tuple(p.items())) for m, p in params.items()))
result = st.session_state.get("result")
if result and result["data_id"] != data_id:
    result = None

if st.button("Run the projections", type="primary"):
    projections, failed = {}, {}
    seed = prep_options["seed"]
    with st.status("Running", expanded=True) as status:
        for method, options in params.items():
            st.write(f"{method} on {data.X.shape[0]:,} rows and {data.X.shape[1]:,} columns")
            try:
                if method == "UMAP":
                    warm_up_umap()
                X_in = data.X if method == "PCA" else compress(data.X, first, seed)
                projections[method] = RUNNERS[method](X_in, dims, seed, **options)
            except Exception as error:  # show it and go on with the other methods
                failed[method] = str(error)
        status.update(label="Done", state="error" if failed else "complete", expanded=False)
    result = dict(data_id=data_id, signature=signature, projections=projections, failed=failed,
                  X=data.X, rows=data.rows, dims=dims, features=features)
    st.session_state["result"] = result

if not result:
    st.info("Check the settings in the sidebar, then run the projections.")
    st.stop()
if result["signature"] != signature:
    st.warning("The settings have changed since this run. Run the projections again to update.")
for method, message in result["failed"].items():
    st.error(f"{method} failed: {message}")
if not result["projections"]:
    st.stop()

used = df.iloc[result["rows"]]
values, categorical = color_values(used, color)
hover = hover_text(used, list(dict.fromkeys(([color] if color else []) + result["features"][:6])))

frames = [used.rename_axis("row").reset_index().assign(row=lambda d: d["row"] + 1)]
per_line = 1 if result["dims"] == 3 else 2
cells = None
for i, (method, projection) in enumerate(result["projections"].items()):
    if i % per_line == 0:
        cells = st.columns(per_line)
    labels = [f"{method} component {d + 1}" for d in range(result["dims"])]
    axis_names = labels
    if projection.explained is not None:
        axis_names = [f"{a} ({v:.0%} of variance)" for a, v in zip(labels, projection.explained)]
    figure = plots.scatter(
        projection.embedding, axis_names, f"{result['dims']}D {method} projection",
        values, categorical, hover, theme,
    )
    cells[i % per_line].plotly_chart(figure, width="stretch", key=f"plot-{method}")
    frames.append(pd.DataFrame(projection.embedding, columns=labels))

st.caption("Double-click a legend entry to show one group alone. Hover over a point for its values.")
st.download_button(
    "Download the coordinates (CSV)",
    pd.concat(frames, axis=1).to_csv(index=False).encode("utf-8-sig"),
    file_name=f"{data_name}_projections.csv",
    mime="text/csv",
)

# --------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------

st.subheader("Comparison")
grouped = values is not None and categorical and values.nunique() <= 50
table = pd.DataFrame(
    {
        method: {
            **evaluate(result["X"], np.asarray(p.embedding, dtype=float),
                       values.to_numpy(dtype=str) if grouped else None),
            "Seconds": p.seconds,
        }
        for method, p in result["projections"].items()
    }
).T
config = {
    name: st.column_config.NumberColumn(name, help=COLUMN_HELP.get(name), format="%.2f")
    for name in table.columns
}
config["Seconds"] = st.column_config.NumberColumn("Seconds", format="%.3f", help="Fitting time.")
st.dataframe(table, column_config=config, width="stretch")
for line in findings(table, grouped):
    st.markdown(f"- {line}")

with st.expander("How to read these results"):
    st.markdown(
        "\n".join(f"- **{name}**: {text}" for name, text in COLUMN_HELP.items() if name in table)
        + "\n- The scores compare each plot with the prepared data, by Euclidean distance"
        + (" and on a random 2,000 rows" if len(result["X"]) > 2000 else "")
        + ".\n- t-SNE and UMAP tend to even out densities, and the gaps between their clusters "
        "are only a rough guide to real distances. PCA is linear: it keeps global shape but can "
        "overlay groups that differ in other directions."
    )
