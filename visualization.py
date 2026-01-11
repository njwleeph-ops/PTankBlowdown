"""
Visualization

Plotting functions that work with DataFrame.
"""

import pandas as pd
from pandas import DataFrame

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def plot_blowdown(df: DataFrame, p_amb: float=101325, save: str=None) -> Figure:
    """Plot simulation DataFrame: p, T, m, mass flow rate, vs time."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle('Tank Blowdown Simulation', fontweight='bold')

    df.plot(x='time', y='pressure', ax=axes[0, 0], legend=False)
    axes[0, 0].axhline(p_amb, color='r', ls='--', alpha=0.7)
    axes[0, 0].set(xlabel='Time [s]', ylabel='Pressure [Pa]', title='Pressure [Pa] vs. Time [s]')

    df.plot(x='time', y='temperature', ax=axes[0, 1], legend=False, color='red')
    axes[0, 1].set(xlabel='Time [s]', ylabel='Temperature [K]', title='Temperature [K] vs. Time [s]')

    df.plot(x='time', y='mass', ax=axes[1, 0], legend=False, color='green')
    axes[1, 0].set(xlabel='Time [s]', ylabel='Mass [kg]', title='Mass [kg] vs. Time [s]')

    df.plot(x='time', y='mass_flow_rate', ax=axes[1, 1], legend=False, color='purple')
    axes[1, 1].set(xlabel='Time [s]', ylabel='dm/dt [kg/s]', title='Mass Flow Rate [kg/s] vs. Time [s]')

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
    
    return fig
  

def plot_validation(df_val: DataFrame, save: str=None) -> Figure:
    """Plot validation DataFrame: numerical vs. analytical."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle('Validation: Numerical vs. Analytical', fontweight='bold')

    # Pressure comparison
    df_val.plot(x='time', y='p_numerical', ax=axes[0], label='Numerical', lw=2)
    df_val.plot(x='time', y='p_analytical', ax=axes[0], label='Analytical', ls='--', lw=2)
    axes[0].set(xlabel='Time [s]', ylabel='Pressure [Pa]', title='Pressure [Pa] vs. Time [s] Comparisons')
    axes[0].legend()

    # Temperature comparison
    df_val.plot(x='time', y='T_numerical', ax=axes[1], label='Numerical', lw=2)
    df_val.plot(x='time', y='T_analytical', ax=axes[1], label='Analytical', ls='--', lw=2)
    axes[1].set(xlabel='Time [s]', ylabel='Temperature [K]', title='Temperature [K] vs. Time [s] Comparisopn')
    axes[1].legend()

    # Errors
    df_val.plot(x='time', y='p_error_pct', ax=axes[2], legend=False, color='black')
    axes[2].axhline(5, color='r', ls='--', alpha=0.5)
    axes[2].axhline(-5, color='r', ls='--', alpha=0.5)
    axes[2].axhline(0, color='gray', ls='-', alpha=0.3)
    axes[2].set(xlabel='Time [s]', ylabel='Percent Error', title='Pressure Percent Error vs. Time [s]')

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
    
    return fig
    

def plot_monte_carlo(df_mc: DataFrame, save: str=None) -> Figure:
    """Plot Monte Carlo DataFrame results."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    fig.suptitle('Monte Carlo Sensitivity Analysis', fontweight='bold')

    # Histogram
    df_mc['t_blow'].hist(bins=40, ax=axes[0, 0], color='steelblue', edgecolor='white')
    axes[0, 0].axvline(df_mc['t_blow'].mean(), color='red', ls='--', label=f"Mean: {df_mc['t_blow'].mean():.2f} s")
    axes[0, 0].axvline(df_mc['t_blow'].quantile(0.05), color='orange', ls=':')
    axes[0, 0].axvline(df_mc['t_blow'].quantile(0.95), color='orange', ls=':')
    axes[0, 0].set(xlabel='Blowdown Time [s]', ylabel='Counts', title='Blowdown Time Distribution')
    axes[0, 0].legend(fontsize=8)
    
    # Scatter: Cd
    sc = axes[0, 1].scatter(df_mc['Cd'], df_mc['t_blow'], c=df_mc['p0']/1e6,
                            cmap='viridis', alpha=0.5, s=10)
    axes[0, 1].set(xlabel='Cd', ylabel='Blowdown Time [s]', title='Cd Effect')
    plt.colorbar(sc, ax=axes[0, 1], label='p0 [MPa]')

    # Scatter p0
    sc = axes[0, 2].scatter(df_mc['p0']/1e6, df_mc['t_blow'], c=df_mc['Cd'],
                            cmap='plasma', alpha=0.5, s=10)
    axes[0, 2].set(xlabel='p0 [MPa]', ylabel='Blowdown Time [s]', title='p0 Effect')
    plt.colorbar(sc, ax=axes[0, 2], label='Cd')

    # Scatter T0
    sc = axes[1, 0].scatter(df_mc['T0'], df_mc['t_blow'], c=df_mc['Cd'],
                            cmap='plasma', alpha=0.5, s=10)
    axes[1, 0].set(xlabel='T0 [K]', ylabel='Blowdown Time [s]', title='T0 Effect')
    plt.colorbar(sc, ax=axes[1, 0], label='Cd')

    # Sensitivity bars
    r_Cd = df_mc['Cd'].corr(df_mc['t_blow'])
    r_p0 = df_mc['p0'].corr(df_mc['t_blow'])
    r_T0 = df_mc['T0'].corr(df_mc['t_blow'])
    total = abs(r_Cd) + abs(r_p0) + abs(r_T0)
    sens = [abs(r_Cd)/total, abs(r_p0)/total, abs(r_T0)/total]

    bars = axes[1, 1].bar(['Cd', 'p0', 'T0'], sens, color=['#e74c3c', '#3498db', '#2ecc71'])
    axes[1, 1].set(ylabel='Sensitivity', title='Sensitivity Indices', ylim=(0, 1))
    for bar, s in zip(bars, sens):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, s + 0.02, f'{s:.2f}', ha='center')

    # Stats text
    axes[1, 2].axis('off')
    stats_text = f"""Statistics
    {'-'*25}
    n = {len(df_mc)}
    Mean: {df_mc['t_blow'].mean():.3f} s
    Std: {df_mc['t_blow'].std():.3f} s
    CV: {100 * df_mc['t_blow'].std()/df_mc['t_blow'].mean():.2f}%

    90% CI: [{df_mc['t_blow'].quantile(0.05):.2f}, {df_mc['t_blow'].quantile(0.95):.2f}] s

    Correlations:
    ρ(Cd, t) = {r_Cd:+.3f}
    ρ(P₀, t) = {r_p0:+.3f}
    ρ(T₀, t) = {r_T0:+.3f}"""

    axes[1, 2].text(0.1, 0.9, stats_text, transform=axes[1, 2].transAxes, fontsize=10,
                    va='top', family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
  
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
    
    return fig


def plot_oat(df_oat: DataFrame, save: str=None) -> Figure:
    """Plot one-at-a-tie sensitivity DataFrame."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    fig.suptitle('One-at-a-Time Sensitivity', fontweight='bold')

    params = ['Cd', 'p0', 'T0']
    colors = ['blue', 'red', 'green']
    xlabels = ['Cd', 'p0 [Pa]', 'T0 [K]']

    for ax, param, color, xlabel in zip(axes, params, colors, xlabels):
        subset = df_oat[df_oat['parameter'] == param]
        ax.plot(subset['value'], subset['t_blow'], 'o-', color=color, ms=4, lw=1.5)
        ax.set(xlabel=xlabel, ylabel='Blowdown Time [s]', title=f"Sensitivity to {param}")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=150, bbox_inches='tight')
    
    return fig



  