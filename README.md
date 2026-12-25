# t-SNE, UMAP and PCA explorer

A Streamlit version of `tSNE_UMAP.ipynb` that works on any table.

## Start it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Use it

1. **Data**: upload a CSV, TSV, Excel, Parquet or JSON file, or use the notebook's blobs or a sample dataset.
2. **Columns**: check the guessed features and the colour column. The colour column is not given to the models.
3. **Preparation**: choose the scaling, the handling of missing values and the row limit.
4. **Models**: choose the methods, 2D or 3D, and their settings. Then press **Run the projections**.

The default settings are those of the notebook.

## Files

| File | Content |
|---|---|
| `app.py` | The Streamlit page |
| `dimred.py` | Loading, preparation, models and scores, usable without Streamlit |
| `plots.py` | The Plotly figures |
| `tests/` | Run with `pip install pytest`, then `pytest` |

## Good to know

- One row must be one observation, with at least 10 rows and 2 varying columns.
- Tables above the row limit (2,000 by default, 20,000 at most) are sampled at random.
- Date columns can colour the points but cannot be features.
- Streamlit accepts files up to 200 MB. Raise it with `streamlit run app.py --server.maxUploadSize 1000`.
