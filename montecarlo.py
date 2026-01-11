"""
Monte Carlo Sensitivity Analysis

Analyze blowdown time sensitivity to Cd and initial conditions.
Returns results as DataFrames for easy analysis.
"""

import numpy as np

import pandas as pd
from pandas import DataFrame

from blowdown import blowdown_time, GASES


def run_monte_carlo(n: int=500, V: float=0.01, d: float=0.005, gas: str='N2', seed: int=42, 
                    Cd_nom: float=0.7, Cd_std: float=0.05,
                    p0_nom: float=3e6, p0_std: float=0.1e6,
                    T0_nom: float=300, T0_std: float=10) -> DataFrame:
    """
    Run Monte Carlo analysis on blowdown time.

    Args:
        n (int): Number of samples
        V (float): Tank volume
        d (float): Orifice diameter
        gas (str): Gas name
        seed (int): Random seed for random number generator
        Cd_nom (float): Mean Cd (discharge coefficient)
        Cd_std (float): Cd std dev
        p0_nom (float): Mean p0 (initial pressure)
        p0_std (float): p0 std dev
        T0_nom (float): Mean T0 (initial temperature)
        T0_std (float): T0 std dev
  
    Returns: 
        DataFrame: Columns are run, Cd, p0, T0, t_blow
    """
    rng = np.random.default_rng(seed)

    # Sample params
    Cd = np.clip(rng.normal(Cd_nom, Cd_std, n), 0.5, 0.95)
    p0 = np.clip(rng.normal(p0_nom, p0_std, n), 1e6, 10e6)
    T0 = np.clip(rng.normal(T0_nom, T0_std, n), 200, 400)

    # Run simulations
    t_blow = np.array([
        blowdown_time(p0[i], T0[i], V, d, Cd[i], gas)
        for i in range(n)
    ])

    return pd.DataFrame({
        'run': np.arange(n),
        'Cd': Cd,
        'p0': p0,
        'T0': T0,
        't_blow': t_blow,
    })


def compute_statistics(df_mc):
    """Compute statistics from Monte Carlo DataFrame."""
    t = df_mc['t_blow']

    stats = {
        'mean': t.mean(),
        'std': t.std(),
        'cv_pct': 100 * t.std() / t.mean(),
        'min': t.min(),
        'max': t.max(),
        'p5': t.quantile(0.05),
        'p50': t.quantile(0.5),
        'p95': t.quantile(0.95),
    }

    return pd.Series(stats)


def compute_sensitivity(df_mc: DataFrame) -> DataFrame:
    """Compute correlation-based sensitivity indices."""
    t = df_mc['t_blow']

    r_Cd = df_mc['Cd'].corr(t)
    r_p0 = df_mc['p0'].corr(t)
    r_T0 = df_mc['T0'].corr(t)

    total = abs(r_Cd) + abs(r_p0) + abs(r_T0)

    return pd.DataFrame({
        'parameter': ['Cd', 'p0', 'T0'],
        'correlation': [r_Cd, r_p0, r_T0],
        'sensitivity': [abs(r_Cd) / total, abs(r_p0) / total, abs(r_T0) / total]
    })


def one_at_a_time(V: float=0.01, d: float=0.005, gas: str='N2', n_pts: int=30, var_frac: float=0.2,
                  Cd_nom: float=0.7, p0_nom: float=3e6, T0_nom: float=300) -> DataFrame:
    """
    One-at-a-time sensitivity sweep.

    Args:
        V (float): Tank volume
        d (float): Orifice diameter
        gas (str): Gas name
        n_pts (int): Number of points
        var_frac (float): Variation range
        Cd_nom (float): Mean of Cd (discharge coefficient)
        p0_nom (float): Mean of p0 (initial pressure)
        T0_nom (float): Mean of T0 (initial temperature)
  
    Returns:
        DataFrame: Columns are parameter, value, t_blow
    """
    records = []

    # Cd sweep
    for Cd in np.linspace(Cd_nom * (1 - var_frac), Cd_nom * (1 + var_frac), n_pts):
        records.append({'parameter': 'Cd', 'value': Cd,
                        't_blow': blowdown_time(p0_nom, T0_nom, V, d, Cd, gas)})
    
    # p0 sweep
    for p0 in np.linspace(p0_nom * (1 - var_frac), p0_nom * (1 + var_frac), n_pts):
        records.append({'parameter': 'p0', 'value': p0,
                        't_blow': blowdown_time(p0, T0_nom, V, d, Cd_nom, gas)})
    
    # T0 sweep
    for T0 in np.linspace(T0_nom * (1 - var_frac), T0_nom * (1 + var_frac), n_pts):
        records.append({'parameter': 'T0', 'value': T0,
                        't_blow': blowdown_time(p0_nom, T0, V, d, Cd_nom, gas)})
  
    return pd.DataFrame(records)


def print_results(df_mc: DataFrame) -> None:
    """Print formatted Monte Carlo results."""
    stats = compute_statistics(df_mc)
    sens = compute_sensitivity(df_mc)

    print(f"\nMonte Carlo Results (n = {len(df_mc)})")
    print("=" * 40)
    print(f"Blowdown Time: ")
    print(f"  Mean:  {stats['mean']:.3f} s")
    print(f"  Std:  {stats['std']:.3f} s")
    print(f"  CV:  {stats['cv_pct']:.1f}%")
    print(f"  90% CI:  [{stats['p5']:.2f}, {stats['p95']:.2f}] s")
    print(f"\nSensitivity: ")
    for _, row in sens.iterrows():
        print(f"  {row['parameter']:.3s}: {row['sensitivity']:.3f} (r = {row['correlation']:+.3f})")


if __name__ == "__main__":
    df_mc = run_monte_carlo(n=300)
    print_results(df_mc)
    print(f"\nDataFrame head: \n{df_mc.head()}")
