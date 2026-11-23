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

# Order matters: with grid_shape(), the weights land together on the bottom row
# (4 params -> 2x2, 5 params with free temp -> 2x3).
PLOT_PARAMS = [
    'lapse',
    'horizon',
    'temp',
    'aligned_weight','orthogonal_weight',
]

# Discrete (categorical) params. These summarise per participant as a modal
# category, so the across-participant distribution is a bar chart of modes
# rather than a density histogram of means. Mirrors DISCRETE_PARAMS in
# SBI/hpc/tesbi.py.
DISCRETE_PARAMS = {'horizon'}

# LaTeX formatted names
PARAM_DISPLAY_NAMES = {
    'temp': r"$\tau$",
    'lapse': r"$\lambda$",
    'aligned_weight': r"$w_{aligned}$",
    'orthogonal_weight': r"$w_{orthogonal}$",
    'horizon': r"$H$",
}

# Plot Colors
EDGE_COLOR = "#ffffff"
FILL_COLOR = "#534F57"   # Original Grey
COLOR_MEAN = "#B03A2E"   # Deep Carmine (Red)
COLOR_MEDIAN = "#21618C" # Steel Blue (Blue)
COLOR_MODE = "#B7950B"   # Dark Ochre (Gold)

BINS = 40

# Params whose panels share an x-range (and bin edges), so they can be compared
# directly by eye.
SHARED_XLIM_GROUPS = [('aligned_weight', 'orthogonal_weight')]

# Per-panel size (inches); PLOS max width is ~7.5in.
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
    """Near-square grid for n panels: 1-3 -> one row; otherwise ceil(sqrt(n))
    columns (4 -> 2x2, 5-6 -> 2x3, 7-9 -> 3x3)."""
    if n <= 3:
        return 1, max(n, 1)
    ncols = int(np.ceil(np.sqrt(n)))
    return int(np.ceil(n / ncols)), ncols


def drop_fixed_params(df, params):
    """Remove continuous params that were fixed rather than inferred. A fixed
    param is written to the posteriors CSV with the same value (std 0) for every
    participant, so it has no across-participant distribution worth plotting."""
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


def load_and_merge_data(params_path, stats_path, params_to_keep):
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

    # Discrete params summarise as the modal category, not the (meaningless) mean.
    # Overwrite their column with the stored `mode` value where available.
    if 'mode' in df_param.columns:
        df_mode = df_param.pivot_table(index='pid', columns=pivot_col, values='mode')
        for p in DISCRETE_PARAMS:
            if p in df_mode.columns:
                df_pivot[p] = df_mode[p]

    df_pivot = df_pivot.reset_index()
    df_pivot.columns.name = None
    
    # 2. Load Stats
    df_stats = pd.read_csv(stats_path)
    if 'year' in df_stats.columns:
        df_stats['year'] = df_stats['year'].astype(str)
    
    # 3. Merge
    df_merged = pd.merge(df_stats, df_pivot, on=['pid'], how='inner')
    # The stats CSV is trial-level; keep one row per participant so counts and
    # per-group subsets reflect participants, not trials.
    df_merged = df_merged.drop_duplicates(subset='pid')
    
    # 4. Filter for Baseline
    # df_baseline = df_merged[df_merged['year'] == 'baseline'].copy()
    df_baseline = df_merged.copy() # --- Keep all years for distribution plotting ---
    
    # 5. Drop NA only across parameters we actually want to plot
    avail_cols = [c for c in params_to_keep if c in df_baseline.columns]
    df_final = df_baseline.dropna(subset=avail_cols).copy()
    
    print(f"Data Loaded. Subjects (Baseline): {len(df_final)}")
    return df_final


def plot_discrete_distribution(ax, data, param, show_ylabel):
    """Bar chart of the across-participant distribution of modal categories for a
    discrete param: x = category, height = fraction of participants whose
    posterior mode is that category. The most common category is highlighted."""
    cats = list(range(int(data.min()), int(data.max()) + 1))
    props = data.value_counts(normalize=True)
    heights = [float(props.get(c, 0.0)) for c in cats]
    top = cats[int(np.argmax(heights))]

    colors = [COLOR_MODE if c == top else FILL_COLOR for c in cats]
    ax.bar(cats, heights, color=colors, edgecolor=EDGE_COLOR, linewidth=0.5, alpha=0.75)
    for c, h in zip(cats, heights):
        if h > 0:
            ax.text(c, h, f"{h:.2f}", ha='center', va='bottom', fontsize=8)

    label = PARAM_DISPLAY_NAMES.get(param, param)
    ax.set_xlabel(label, labelpad=5)
    ax.set_xticks(cats)
    ax.set_ylim(0, max(heights) * 1.15 if heights else 1)
    ax.set_ylabel("Prop. of participants" if show_ylabel else "")

    sns.despine(ax=ax)

    print(f"Variable: {label} (discrete)")
    print(f"  Most common mode: {top}")
    print(f"  Distribution: {dict(zip(cats, [round(h, 3) for h in heights]))}")
    print("-" * 20)


def plot_continuous_panel(ax, data, param, xranges, show_ylabel, legend_loc='best'):
    """Density histogram of one continuous param with mean/median/mode lines."""
    # --- Calculate Statistics ---
    mean_val = data.mean()
    median_val = data.median()
    # Mode calculation (taking the first mode if multiple exist)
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
    # Lock bin_range to [0,1] for parameters starting with 'q_'
    if param.startswith('q_'):
        current_bin_range = (0, 1)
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
    """
    Generates a near-square grid of parameter distributions with mean, median,
    and mode lines. Fixed (non-inferred) params are omitted.
    """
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
    continuous param; each row shows the param distributions over only the
    participants with that horizon. Every column uses the same bin edges and
    x-range across rows so the horizon groups can be compared by eye.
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
        parser.add_argument("--n1_pre", type = int, default = 20000, help = "Simulations for pretraining/Round 1")
        parser.add_argument("--n2", type = int, default = 15000, help = "Simulations for SNPE Round 2")
        parser.add_argument("--n_samples", type = int, default = 10000, help = "BAMCP samples")
        parser.add_argument("--method", type = str, default = 'e2e', help = "SBI method")
        args = parser.parse_args()

        # --- Directory Setup ---
        CURRENT_DIR = Path(__file__).resolve().parent
        PROJECT_ROOT = CURRENT_DIR.parent

        DATA_DIR = PROJECT_ROOT / "data"
        if args.method == '2_step':
            OUT_DIR = PROJECT_ROOT / f"outputs/2_step/{args.n1_pre}_n1sims_{args.n2}_n2sims_{args.n_samples}_samples"
        elif args.method == 'e2e':
            OUT_DIR = PROJECT_ROOT / f"outputs/e2e/{args.n1_pre}_sims_{args.n_samples}_samples"
        else:
            raise ValueError(f"Unknown method: {args.method}. Please choose '2step' or 'e2e'.")

        # Ensure output directory exists
        FIG_DIR = OUT_DIR / "figs"
        FIG_DIR.mkdir(parents=True, exist_ok=True)

        # --- Input Files ---
        PARAMS_CSV = OUT_DIR / "params_posteriors.csv"
        STATS_CSV = "/Users/grahamadmin/Documents/context_exploration/expt/data/complete/expt_3/df.csv"
        STATS_CSV = Path(STATS_CSV)

        # --- Output ---
        OUTPUT_PLOT = FIG_DIR / "fig_param_dist.png"
        df = load_and_merge_data(PARAMS_CSV, STATS_CSV, PLOT_PARAMS)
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