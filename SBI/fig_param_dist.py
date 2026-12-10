import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import traceback

# --- Configuration ---
PLOT_PARAMS = [
    'lapse',
    'horizon',
    'temp',
    'aligned_weight','orthogonal_weight',
    'weight_index',
]
DISCRETE_PARAMS = {'horizon'}

# LaTeX formatted names
PARAM_DISPLAY_NAMES = {
    'temp': r"$\tau$",
    'lapse': r"$\lambda$",
    'aligned_weight': r"$w_{aligned}$",
    'orthogonal_weight': r"$w_{orthogonal}$",
    'horizon': r"$H$",
    'weight_index': r"$W$",
}

# Plot Colors
EDGE_COLOR = "#ffffff"
FILL_COLOR = "#534F57"   # Original Grey
COLOR_MEAN = "#B03A2E"   # Deep Carmine (Red)
COLOR_MEDIAN = "#21618C" # Steel Blue (Blue)
COLOR_MODE = "#B7950B"   # Dark Ochre (Gold)

BINS = 40

# Params whose panels share an x-range (and bin edges)
SHARED_XLIM_GROUPS = [('aligned_weight', 'orthogonal_weight')]

# Per-panel size (inches)
PANEL_W, PANEL_H, MAX_FIG_W = 2.5, 2.0, 7.5

# PLOS CB Style Settings
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 10         
plt.rcParams['axes.labelsize'] = 10    
plt.rcParams['xtick.labelsize'] = 9   
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 8    

# --- Core Functions ---

def grid_shape(n):
    if n <= 3:
        return 1, max(n, 1)
    ncols = int(np.ceil(np.sqrt(n)))
    return int(np.ceil(n / ncols)), ncols


def weight_index(a, o):
    """W = (w_aligned - w_orthogonal) / (w_aligned + w_orthogonal), in [-1, 1]:
    +1 = aligned only, -1 = orthogonal only. NaN if both weights are 0."""
    return (a - o) / (a + o).replace(0, np.nan)


def add_weight_index(df_pivot, subjects_dir=None):
    """Fill in each participant's posterior mean of W, in order of preference:
      1. already in the summary CSV (newer tesbi_e2e runs summarise it per sample);
      2. E[W] over that participant's saved joint posterior samples;
      3. plug-in W(E[w_aligned], E[w_orthogonal]) -- an approximation, since W is
         nonlinear and depends on the correlation between the two weights.
    """
    if not {'aligned_weight', 'orthogonal_weight'} <= set(df_pivot.columns):
        return df_pivot
    if 'weight_index' not in df_pivot.columns:
        df_pivot['weight_index'] = np.nan
    have = df_pivot['weight_index'].notna()
    n_csv = int(have.sum())

    n_samples = 0
    if subjects_dir is not None and Path(subjects_dir).is_dir():
        for i in df_pivot.index[~have]:
            path = Path(subjects_dir) / str(df_pivot.at[i, 'pid']) / "posterior_samples.csv"
            if not path.exists():
                continue
            s = pd.read_csv(path, usecols=['aligned_weight', 'orthogonal_weight'])
            df_pivot.at[i, 'weight_index'] = weight_index(s['aligned_weight'], s['orthogonal_weight']).mean()
            n_samples += 1

    missing = df_pivot['weight_index'].isna()
    n_plugin = int(missing.sum())
    if n_plugin:
        df_pivot.loc[missing, 'weight_index'] = weight_index(
            df_pivot.loc[missing, 'aligned_weight'], df_pivot.loc[missing, 'orthogonal_weight'])

    print(f"Weight index W: {n_csv} from summary CSV, {n_samples} from posterior samples, "
          f"{n_plugin} plug-in from posterior means")
    if n_plugin:
        print(f"  WARNING: plug-in W(E[w]) is only an approximation to E[W] "
              f"(no posterior samples found in {subjects_dir}).")
    return df_pivot


def drop_fixed_params(df, params):
    """Remove continuous params that were fixed rather than inferred"""
    keep = []
    for p in params:
        if p in df.columns and p not in DISCRETE_PARAMS and df[p].dropna().nunique() <= 1:
            val = df[p].dropna().iloc[0] if df[p].notna().any() else np.nan
            print(f"Skipping fixed param '{p}' (value = {val})")
            continue
        keep.append(p)
    return keep


def shared_ranges(df, params):
    """Map each param in a SHARED_XLIM_GROUPS group to the group's common
    (min, max) range over all participants."""
    ranges = {}
    for group in SHARED_XLIM_GROUPS:
        members = [p for p in group if p in params and p in df.columns]
        if len(members) < 2:
            continue
        vals = pd.concat([df[p].dropna() for p in members])
        lo, hi = float(vals.min()), float(vals.max())
        for p in members:
            ranges[p] = (lo, hi)
    return ranges


def load_and_merge_data(params_path, stats_path, params_to_keep, subjects_dir=None):
    """
    Loads and merges parameter data with behavioral stats, safely filtering for baseline.
    """
    print(f"Loading parameters from: {params_path}"
          f"\nLoading stats from: {stats_path}")
    missing_files = [p.name for p in [params_path, stats_path] if not p.exists()]
    if missing_files:
        raise FileNotFoundError(f"Missing input files in 'data' folder: {', '.join(missing_files)}")

    # 1. Load Parameters
    df_param = pd.read_csv(params_path)
    if 'subject_year' in df_param.columns:
        df_param = df_param.rename(columns={"subject_year": "year"})
    
    # Force string for merging
    if 'year' in df_param.columns:
        df_param['year'] = df_param['year'].astype(str)
    
    # Pivot logic using pivot_table to handle duplicates gracefully
    if 'index' in df_param.columns:
        pivot_col = 'index'
    elif 'param' in df_param.columns:
        pivot_col = 'param'
    else:
        raise ValueError("Cannot figure out pivot column (expected 'index' or 'param').")

    df_pivot = df_param.pivot_table(index='pid', columns=pivot_col, values='mean')

    # Discrete params summarise as the modal category, not the mean.
    if 'mode' in df_param.columns:
        df_mode = df_param.pivot_table(index='pid', columns=pivot_col, values='mode')
        for p in DISCRETE_PARAMS:
            if p in df_mode.columns:
                df_pivot[p] = df_mode[p]

    df_pivot = df_pivot.reset_index()
    df_pivot.columns.name = None
    add_weight_index(df_pivot, subjects_dir)
    
    # 2. Load Stats
    df_stats = pd.read_csv(stats_path)
    if 'year' in df_stats.columns:
        df_stats['year'] = df_stats['year'].astype(str)
    
    # 3. Merge
    df_merged = pd.merge(df_stats, df_pivot, on=['pid'], how='inner')
    df_merged = df_merged.drop_duplicates(subset='pid')
    
    # 4. Filter for Baseline
    df_baseline = df_merged.copy()
    
    # 5. Drop NA only across parameters we actually want to plot
    avail_cols = [c for c in params_to_keep if c in df_baseline.columns]
    df_final = df_baseline.dropna(subset=avail_cols).copy()
    
    print(f"Data Loaded. Subjects (Baseline): {len(df_final)}")
    return df_final


def plot_discrete_distribution(ax, data, param, show_ylabel):
    # Only the values that actually occur, placed at evenly spaced positions
    # so e.g. {0, 3} doesn't leave empty slots for 1 and 2.
    cats = sorted(int(v) for v in data.unique())
    pos = np.arange(len(cats))
    props = data.value_counts(normalize=True)
    heights = [float(props.get(c, 0.0)) for c in cats]
    top = cats[int(np.argmax(heights))]

    colors = [COLOR_MODE if c == top else FILL_COLOR for c in cats]
    ax.bar(pos, heights, color=colors, edgecolor=EDGE_COLOR, linewidth=0.5, alpha=0.75)
    for x, h in zip(pos, heights):
        ax.text(x, h, f"{h:.2f}", ha='center', va='bottom', fontsize=8)

    label = PARAM_DISPLAY_NAMES.get(param, param)
    ax.set_xlabel(label, labelpad=5)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(c) for c in cats])
    ax.set_ylim(0, max(heights) * 1.15 if heights else 1)
    ax.set_ylabel("Prop. of participants" if show_ylabel else "")

    sns.despine(ax=ax)

    print(f"Variable: {label} (discrete)")
    print(f"  Most common mode: {top}")
    print(f"  Distribution: {dict(zip(cats, [round(h, 3) for h in heights]))}")
    print("-" * 20)


def plot_continuous_panel(ax, data, param, xranges, show_ylabel, legend_loc='best'):
    mean_val = data.mean()
    median_val = data.median()
    mode_val = data.round(3).mode()
    mode_val = mode_val[0] if not mode_val.empty else median_val

    # --- Print to Console ---
    label = PARAM_DISPLAY_NAMES.get(param, param)
    print(f"Variable: {label}")
    print(f"  Mean:   {mean_val:.4f}")
    print(f"  Median: {median_val:.4f}")
    print(f"  Mode:   {mode_val:.4f}")
    print("-" * 20)

    # --- Handle Bin Widths ---
    if param.startswith('q_'):
        current_bin_range = (0, 1)
    elif param == 'weight_index':
        current_bin_range = (-1, 1)
    elif param in xranges:
        current_bin_range = xranges[param] # Shared with its group
    else:
        current_bin_range = None # Default: use data min/max

    # --- Plot Histogram ---
    sns.histplot(data, bins=BINS, binrange=current_bin_range,
                 color=FILL_COLOR, edgecolor=EDGE_COLOR,
                 linewidth=0.3, stat="density", ax=ax, alpha=0.4)

    # --- Add Vertical Lines ---
    ax.axvline(mean_val, color=COLOR_MEAN, linestyle='--', linewidth=1.2, zorder=5)
    ax.axvline(median_val, color=COLOR_MEDIAN, linestyle='-', linewidth=1.2, zorder=5)
    ax.axvline(mode_val, color=COLOR_MODE, linestyle='-.', linewidth=1.2, zorder=5)

    # --- Formatting ---
    ax.set_xlabel(label, labelpad=5)

    ## 0-1 if q_*, lapse or temp, otherwise shared range if defined
    if param.startswith('q_') or param in ['lapse', 'temp']:
        ax.set_xlim(0, 1)
    elif param in xranges:
        lo, hi = xranges[param]
        pad = 0.05 * (hi - lo) if hi > lo else 0.1
        ax.set_xlim(lo - pad, hi + pad)

    ax.set_ylabel("Density" if show_ylabel else "")

    # --- Legend ---
    custom_lines = [
        Line2D([0], [0], color=COLOR_MEAN, linestyle='--', lw=1.2),
        Line2D([0], [0], color=COLOR_MEDIAN, linestyle='-', lw=1.2),
        Line2D([0], [0], color=COLOR_MODE, linestyle='-.', lw=1.2)
    ]
    ax.legend(custom_lines,
              [f'Mean: {mean_val:.2f}', f'Med: {median_val:.2f}', f'Mode: {mode_val:.2f}'],
              frameon=False, loc=legend_loc)

    sns.despine(ax=ax)


def plot_parameter_distributions(df, params, output_path):
    params = drop_fixed_params(df, params)
    nrows, ncols = grid_shape(len(params))
    xranges = shared_ranges(df, params)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(min(MAX_FIG_W, PANEL_W * ncols), PANEL_H * nrows),
                             squeeze=False)
    axes = axes.flatten()

    print("\n" + "="*40)
    print(f"PARAMETER STATISTICS  [n = {len(df)}]")
    print("="*40)

    for i, param in enumerate(params):
        ax = axes[i]

        if param not in df.columns:
            ax.text(0.5, 0.5, f"{param} missing", ha='center', va='center')
            ax.axis('off')
            continue

        data = df[param].dropna()
        if data.empty:
            ax.axis('off')
            continue

        # Discrete params: bar chart of modal categories, not a density histogram.
        if param in DISCRETE_PARAMS:
            plot_discrete_distribution(ax, data, param, show_ylabel=(i % ncols == 0))
        else:
            plot_continuous_panel(ax, data, param, xranges, show_ylabel=(i % ncols == 0))

    # Hide any unused panels in the grid.
    for j in range(len(params), len(axes)):
        axes[j].axis('off')

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.25, hspace=0.55)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nPlot saved to: {output_path}")


def plot_distributions_by_horizon(df, params, output_path, horizon_col='horizon'):
    """
    One figure with a row per inferred horizon MAP value and a column per
    continuous param
    """
    if horizon_col not in df.columns:
        print(f"No '{horizon_col}' column; skipping per-horizon plot.")
        return
    # Panels are decided on the full sample (a small group can trivially have a
    # single unique value for a param).
    params = [p for p in drop_fixed_params(df, params) if p != horizon_col]
    horizons = sorted(df[horizon_col].dropna().unique())
    if not params or not horizons:
        return

    # Full-sample range for every column -> identical bins across rows.
    xranges = {p: (float(df[p].min()), float(df[p].max())) for p in params}
    xranges.update(shared_ranges(df, params))

    nrows, ncols = len(horizons), len(params)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(min(MAX_FIG_W, PANEL_W * ncols), PANEL_H * nrows),
                             squeeze=False, sharex='col')

    for r, h in enumerate(horizons):
        sub = df[df[horizon_col] == h]
        h_label = int(h) if float(h).is_integer() else h
        print("\n" + "="*40)
        print(f"PARAMETER STATISTICS (H = {h_label})  [n = {len(sub)}]")
        print("="*40)
        for c, param in enumerate(params):
            ax = axes[r, c]
            data = sub[param].dropna()
            if data.empty:
                ax.axis('off')
                continue
            plot_continuous_panel(ax, data, param, xranges, show_ylabel=False)
            if r < nrows - 1:
                ax.set_xlabel("")
        # Row label on the left-most panel.
        axes[r, 0].set_ylabel(f"H = {h_label} (n = {len(sub)})\nDensity")

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.25, hspace=0.35)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nPlot saved to: {output_path}")


# --- Main Execution ---

def main():
    try:
        parser = argparse.ArgumentParser(description="Parameter Recovery Plotting Script")
        parser.add_argument("--n_sims", type = int, default = 20000, help = "Simulations")
        parser.add_argument("--n_samples", type = int, default = 10000, help = "BAMCP samples")
        args = parser.parse_args()

        # --- Directory Setup ---
        CURRENT_DIR = Path(__file__).resolve().parent
        # PROJECT_ROOT = CURRENT_DIR.parent
        PROJECT_ROOT = CURRENT_DIR

        DATA_DIR = PROJECT_ROOT / "data"
        OUT_DIR = PROJECT_ROOT / f"outputs/{args.n_sims}_sims_{args.n_samples}_samples"

        # Ensure output directory exists
        FIG_DIR = OUT_DIR / "figs"
        FIG_DIR.mkdir(parents=True, exist_ok=True)

        # --- Input Files ---
        PARAMS_CSV = OUT_DIR / "params_posteriors.csv"
        STATS_CSV = "/Users/grahamadmin/Documents/context_exploration/expt/data/complete/expt_3/df.csv"
        STATS_CSV = Path(STATS_CSV)

        # --- Output ---
        OUTPUT_PLOT = FIG_DIR / "fig_param_dist.png"
        df = load_and_merge_data(PARAMS_CSV, STATS_CSV, PLOT_PARAMS, subjects_dir=OUT_DIR / "subjects")
        if df is not None and not df.empty:
            plot_parameter_distributions(df, PLOT_PARAMS, OUTPUT_PLOT)
            plot_distributions_by_horizon(df, PLOT_PARAMS, FIG_DIR / "fig_param_dist_by_horizon.png")
        else:
            print("Warning: Dataset is empty after processing. No plot generated.")
            
    except Exception as e:
        print(f"An error occurred: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()