import sys
from pathlib import Path
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnchoredText
import numpy as np
import pandas as pd
import traceback
import argparse

# ==========================================
# 1. CONFIGURATION & PATHS
# ==========================================
PARAMS = [
    'lapse',
    'horizon',
    'temp',
    'aligned_weight','orthogonal_weight',
]
DISCRETE_PARAMS = {'horizon'}

# LaTeX formatted names
PARAM_DISPLAY_NAMES = {
    'temp': r"$\tau$",
    'lapse': r"$\lambda$",
    'aligned_weight': r"$w_{aligned}$",
    'orthogonal_weight': r"$w_{orthogonal}$",
    'horizon': r"$H$",
}

# Plot Settings
PANEL_SIZE = 3.4
MAX_FIG_W = 12.0
MAX_POINTS = 2000

# ==========================================
# 2. PLOS STYLING SETUP
# ==========================================
import plot_style  # sets notebook-matching rcParams (Arial, sizes, ...)

STYLE = {
    "label_fontsize": plot_style.LABEL_FONTSIZE,
    "title_fontsize": plot_style.TITLE_FONTSIZE,
    "tick_fontsize": plot_style.TICK_FONTSIZE,
    "annot_fontsize": plot_style.ANNOT_FONTSIZE,
    "panel_label_size": 12,
    
    "scatter_color": "#2F2F2F", # Dark Charcoal
    "scatter_alpha": 0.4,
    "scatter_size": 12,
    
    "line_color": "black",
    "line_width": 0.8,
    "line_alpha": 0.5,
    "line_style": "--",
}

# ==========================================
# 3. CORE FUNCTIONS
# ==========================================

def grid_shape(n):
    if n <= 3:
        return 1, max(n, 1)
    ncols = int(np.ceil(np.sqrt(n)))
    return int(np.ceil(n / ncols)), ncols


def available_params(df, params):
    keep = []
    for p in params:
        rec_col = f"mode_{p}" if (p in DISCRETE_PARAMS and f"mode_{p}" in df.columns) else f"mu_{p}"
        if f"gt_{p}" in df.columns and rec_col in df.columns:
            keep.append(p)
        else:
            print(f"Skipping '{p}': no recovery columns (fixed param?)")
    return keep


def load_data(csv_path):
    print(f"Loading recovery data from: {csv_path}")
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Recovery file not found: {csv_path.name}. "
            "Please ensure the mock data is generated in the 'data' folder."
        )
    df = pd.read_csv(csv_path)
    return df

def get_stats(x, y):
    """Computes Pearson r and RMSE."""
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    
    if len(x) < 2:
        return np.nan, np.nan
    
    r, p = pearsonr(x, y)
    rmse = np.sqrt(np.mean((x - y)**2))
    return r, rmse

def plot_discrete_recovery(ax, df, param):
    col_true, col_mode = f"gt_{param}", f"mode_{param}"
    if col_true not in df.columns or col_mode not in df.columns:
        print(f"Warning: Missing discrete columns for {param}. Skipping.")
        ax.axis('off')
        return

    x = df[col_true].to_numpy(float).round().astype(int)
    y = df[col_mode].to_numpy(float).round().astype(int)
    # Only the horizon values that actually occur (e.g. {0, 3} -> 2x2, not 4x4)
    cats = sorted(int(v) for v in set(np.unique(x)) | set(np.unique(y)))
    K = len(cats)
    idx = {c: i for i, c in enumerate(cats)}

    cm = np.zeros((K, K))
    for t, p in zip(x, y):
        cm[idx[t], idx[p]] += 1
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    # Overall accuracy: prefer the stored per-case flag, else the matrix trace.
    if f"correct_{param}" in df.columns:
        acc = df[f"correct_{param}"].mean()
    else:
        acc = np.trace(cm) / cm.sum() if cm.sum() else np.nan

    ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1, aspect='equal')
    for r in range(K):
        for c in range(K):
            frac = cm_norm[r, c]
            ax.text(c, r, f"{frac:.2f}\n({int(cm[r, c])})",
                    ha='center', va='center',
                    fontsize=STYLE['annot_fontsize'],
                    color='white' if frac > 0.5 else STYLE['scatter_color'])

    display_name = PARAM_DISPLAY_NAMES.get(param, param)
    ax.set_xticks(range(K)); ax.set_xticklabels(cats)
    ax.set_yticks(range(K)); ax.set_yticklabels(cats)
    ax.set_xlabel(f"Recovered {display_name} (mode)", fontsize=STYLE['label_fontsize'])
    ax.set_ylabel(f"True {display_name}", fontsize=STYLE['label_fontsize'])
    ax.set_title(f"acc = {acc:.3f}", fontsize=STYLE['title_fontsize'])
    ax.tick_params(axis='both', which='major', labelsize=STYLE['tick_fontsize'])

    print(f"Parameter: {param:15s} | modal accuracy = {acc:.3f}")


def plot_recovery_grid(df, params, output_path):
    params = available_params(df, params)
    n_rows, n_cols = grid_shape(len(params))

    # Calculate figure size: PLOS width is ~7.5 inches.
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(min(MAX_FIG_W, PANEL_SIZE * n_cols), n_rows * PANEL_SIZE),
                             dpi=300, squeeze=False)
    axes = axes.flatten()

    for i, param in enumerate(params):
        ax = axes[i]

        # Discrete params get a confusion matrix instead of a scatter
        if param in DISCRETE_PARAMS and f"mode_{param}" in df.columns:
            plot_discrete_recovery(ax, df, param)
            continue

        # 1. Extract Data
        col_true = f"gt_{param}"
        col_rec = f"mu_{param}"

        if col_true not in df.columns or col_rec not in df.columns:
            print(f"Warning: Missing columns for parameter {param}. Skipping.")
            ax.axis('off')
            continue

        x = df[col_true].to_numpy(float)
        y = df[col_rec].to_numpy(float)

        # 2. Stats & Filtering
        r_val, rmse_val = get_stats(x, y)
        
        # Print stats to console
        print(f"Parameter: {param:15s} | r = {r_val:.3f} | RMSE = {rmse_val:.3f}")

        # Downsample for visualization if too dense
        if MAX_POINTS is not None and len(x) > MAX_POINTS:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(x), size=MAX_POINTS, replace=False)
            x_plot, y_plot = x[idx], y[idx]
        else:
            x_plot, y_plot = x, y

        # 3. Determine Axis Limits & Ticks
        # =========================================================
        
        # Default calculations
        all_vals = np.concatenate([x, y])
        v_min, v_max = np.min(all_vals), np.max(all_vals)
        pad = (v_max - v_min) * 0.05
        if pad == 0: pad = 0.1
        lims = [v_min - pad, v_max + pad]
        current_ticks = None


        # Apply settings
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        
        if current_ticks is not None:
            ax.set_xticks(current_ticks)
            ax.set_yticks(current_ticks)

        # 4. Plot Identity Line (Diagonal)
        ax.plot(lims, lims, linestyle=STYLE['line_style'], color=STYLE['line_color'], 
                linewidth=STYLE['line_width'], alpha=STYLE['line_alpha'], zorder=1)

        # 5. Plot Scatter
        ax.scatter(x_plot, y_plot, 
                   s=STYLE['scatter_size'], 
                   color=STYLE['scatter_color'], 
                   alpha=STYLE['scatter_alpha'], 
                   edgecolors='none', 
                   zorder=2)

        # 6. Annotation (Stats)
        stats_text = f"$r = {r_val:.3f}$\n$RMSE = {rmse_val:.3f}$"
        at = AnchoredText(stats_text, prop=dict(size=STYLE['annot_fontsize']), 
                          frameon=False, loc='upper left')
        ax.add_artist(at)

        # 7. Formatting
        display_name = PARAM_DISPLAY_NAMES.get(param, param)
        
        ax.set_xlabel(f"True {display_name}", fontsize=STYLE['label_fontsize'])
        ax.set_ylabel(f"Recovered {display_name}", fontsize=STYLE['label_fontsize'])
        
        ax.set_aspect('equal')
        ax.tick_params(axis='both', which='major', labelsize=STYLE['tick_fontsize'])
        
        # Spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Hide empty subplots
    for j in range(len(params), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.35, hspace=0.4) 

    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight', pil_kwargs={"compression": "tiff_lzw"})
        print(f"\nPlot saved to: {output_path}")
    else:
        plt.show()

# ==========================================
# 4. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    try:
        parser = argparse.ArgumentParser(description="Parameter Recovery Plotting Script")
        parser.add_argument("--n_sims", type = int, default = 20000, help = "Simulations")
        parser.add_argument("--n_samples", type = int, default = 10000, help = "BAMCP samples")
        parser.add_argument("--free_temp", action='store_true', help = "Free temperature parameter")
        args = parser.parse_args()

        # --- Directory Setup ---
        CURRENT_DIR = Path(__file__).resolve()
        PROJECT_ROOT = CURRENT_DIR.parent

        DATA_DIR = PROJECT_ROOT / "data"
        OUT_DIR = PROJECT_ROOT / f"outputs/{args.n_sims}_sims_{args.n_samples}_samples{['','_freetemp'][args.free_temp]}"

        # Ensure output directory exists
        FIG_DIR = OUT_DIR / "figs"
        FIG_DIR.mkdir(parents=True, exist_ok=True)


        # Input/Output Files
        RECOVERY_CSV = OUT_DIR / "params_recovery.csv"
        OUTPUT_PLOT = FIG_DIR / "fig_params_recovery.png" 


        print('recovery csv path:', RECOVERY_CSV)
        df_rec = load_data(RECOVERY_CSV)
        plot_recovery_grid(df_rec, PARAMS, OUTPUT_PLOT)
    except Exception as e:
        print(f"An error occurred: {e}")
        traceback.print_exc()