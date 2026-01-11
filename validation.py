"""
Validation Module

Compare numerical solution against analytical and check physical self-consistency.
Returns results as DataFrames.
"""

import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy.integrate import cumulative_trapezoid

from blowdown import simulate, analytical_pressure, analytical_temperature, GASES, P_ATM

def validate(p0: float=3e6, T0: float=300, V: float=0.01, d: float=0.005, Cd: float=0.7, gas: str='N2', p_amb: float=P_ATM) -> DataFrame:
    """
    Run validation comparing numerical against analytical.

    Args:
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        V (float): Tank volume
        d (float): Orifice diameter
        Cd (float): Discharge coefficient
        gas (str): Gas name
        p_amb (float): Ambient atmospheric pressure
  
    Returns:
        DataFrame: Columns are time, p_numerical, T_numerical, p_analytical, T_analytical, p_error_pct
    """
    gamma, R = GASES[gas]

    # Numerical solution
    df_num = simulate(p0, T0, V, d, Cd, gas, p_amb)

    # Analytical solution
    p_ana = analytical_pressure(df_num['time'].values, p0, T0, V, d, Cd, gamma, R)
    p_ana = np.maximum(p_ana, p_amb)
    T_ana = analytical_temperature(p_ana, p0, T0, gamma)

    # Build comparison DataFrame
    df = pd.DataFrame({
        'time': df_num['time'],
        'p_numerical': df_num['pressure'],
        'T_numerical': df_num['temperature'],
        'm_numerical': df_num['mass'],
        'mdot': df_num['mdot'],
        'p_analytical': p_ana,
        'T_analytical': T_ana,
        'p_error_pct': 100 * (df_num['pressure'] - p_ana) / p_ana,
        'T_error_pct': 100 * (df_num['temperature'] - T_ana) / T_ana,
    })

    return df


def check_physics(df_val: DataFrame, p0: float, T0: float, V: float, gamma: float) -> DataFrame:
    """
    Check physics self-consistency.

    Args:
        df_val (DataFrame): DataFrame with numerical solution data
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        V (float): Tank volume
        gamma (float): Specific heat ratio
  
    Returns:
        DataFrame: Error metrics
    """
    checks = []

    # 1. Mass conservation
    m_integrated = df_val['m_numerical'].iloc[0] - cumulative_trapezoid(
        df_val['mdot'].values, df_val['time'].values, initial=0
    )
    mass_err = 100 * np.max(np.abs(df_val['m_numerical'].values - m_integrated)) / df_val['m_numerical'].iloc[0]
    checks.append({'check': 'mass_conservation', 'error_pct': mass_err, 'threshold': 1.0})

    # 2. Isentropic P-T relation
    T_expected = T0 * (df_val['p_numerical'] / p0) ** ((gamma - 1) / gamma)
    isen_err = 100 * np.max(np.abs(df_val['T_numerical'] - T_expected)) / T0
    checks.append({'check': 'isentropic_relation', 'error_pct': isen_err, 'threshold': 1.0})

    # 3. Ideal gas law
    R = p0 * V / (df_val['m_numerical'].iloc[0] * T0)
    pV = df_val['p_numerical'] * V
    mRT = df_val['m_numerical'] * R * df_val['T_numerical']
    gas_err = 100 * np.max(np.abs(pV - mRT)) / pV.iloc[0]
    checks.append({'check': 'ideal_gas_law', 'error_pct': gas_err, 'threshold': 1.0})

    df_checks = pd.DataFrame(checks)
    df_checks['pass'] = df_checks['error_pct'] < df_checks['threshold']

    return df_checks


def run_validation(p0: float=3e6, T0: float=300, V: float=0.01, d: float=0.005, Cd: float=0.7, gas: str='N2', verbose: bool=True):
    """
    Run full validation suite.

    Args:
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        V (float): Tank volume
        d (float): Orifice diameter
        Cd (float): Discharge coefficient
        gas (str): Gas name
        verbose (bool): Check physics pass or not
  
    Returns:
    list[DataFrame, DataFrame, list]: (df_comparison, df_checks, all_passed)
    """
    gamma, R = GASES[gas]

    df_val = validate(p0, T0, V, d, Cd, gas)
    df_checks = check_physics(df_val, p0, T0, V, gamma)

    all_passed = df_checks['pass'].all()

    if verbose:
        status = 'PASS' if all_passed else 'FAIL'
        print(f"\nValidation Results ({status})")
        print("=" * 45)
        print("Physics Self-Consistency")
        for _, row, in df_checks.iterrows():
            mark = "Passed" if row['pass'] else "Fail"
            print(f"  {row['check']:20s}: {row['error_pct']:.4f}% {mark}")
        print(f"\nOverall: {status}")

    return df_val, df_checks, all_passed


if __name__ == "__main__":
  df_val, df_checks, passed = run_validation()
  print(f"\nValidation DataFrame: \n{df_val.head()}")
  print(f"\nChekcs DataFrame: \n{df_checks}")
