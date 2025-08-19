## Thesis code: clustering, visualization, and graph analysis

This repository contains code to:

- Run clustering pipelines over longitudinal event data (see `clustering_pipeline.py`)
- Plot per-solution summaries and Sankey diagrams (see `solution_plotting.py`)
- Explore and visualize relationships between solutions as graphs (see `graph_analysis.py` and `graph_widgets.py`)
- Batch-run and export plots from saved solutions (see `access_solutions.py`)

### Key modules

- `clustering_pipeline.py`: alias that exposes the main clustering utilities (re-exports from the original `gpt_code.py`).
- `solution_plotting.py`: plotting utilities for a single solution, including CDG plots, subject Sankeys, and summary image composition (migrated from `plotting_pipeline.py`).
- `graph_analysis.py`: alias re-exporting graph helper functions (from `graph_functions.py`).
- `graph_widgets.py`: Jupyter widgets to filter solutions and interactively plot graphs and Sankeys.
- `graph_plotting_results.py`: widget-driven plots and saved outputs of graph components and solution parameters.
- `access_solutions.py`: script to load solutions from disk and export figures.

The original files `gpt_code.py`, `graph_functions.py`, and `plotting_pipeline.py` remain for compatibility; code has been updated to import the clearer module names. Two alias modules (`clustering_pipeline.py`, `graph_analysis.py`) are provided to help migrate gradually.

### Setup

Install Python dependencies (examples):

```
pip install numpy pandas matplotlib distinctipy networkx dataframe-image pillow prince scikit-learn pomegranate hmmlearn hyperopt plotly seaborn
```

You also need an engine for Plotly static image export (e.g., `kaleido`):

```
pip install -U kaleido
```

### Typical usage

In notebooks, import the clearer modules:

```
from clustering_pipeline import *
from solution_plotting import *
from graph_analysis import *
```

For interactive exploration in a notebook:

```
from graph_widgets import widget_view_graph
widget_view_graph()
```

### Repository layout

- Notebooks: `synthetic_hmm_clustering_experiments.ipynb`, `interactive_waves_sankey_explorer.ipynb`, `interactive_solution_components_dashboard.ipynb`, `load_and_plot_single_solution.ipynb`
- Core Python modules: `clustering_pipeline.py`, `solution_plotting.py`, `graph_analysis.py`, `graph_widgets.py`, `graph_plotting_results.py`, `access_solutions.py`

### Version control

This repo is initialized with Git. Use standard Git workflows to track changes.


