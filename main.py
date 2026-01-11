"""
Propellant Tank Blowdown Model

Run simulation, save data as CSVs, generate plots.

Run Options: 
    None                   # Run everything
    --validate             # Validation only
    --mc                   # Monte Carlo Analysis only
"""

import argparse
from pathlib import Path

from blowdown import simulate, blowdown_time, GASES
from montecarlo import run_monte_carlo, one_at_a_time, compute_statistics, compute_sensitivity, print_results
from validation import run_validation
from visualization import plot_blowdown, plot_validation, plot_monte_carlo, plot_oat


def setup_output_dir(dirname: str='outputs') -> None:
    """Setup output directory with whatever string name input."""
    out = Path(dirname)
    out.mkdir(exist_ok=True)
    return out


def demo_simulation(out_dir: str) -> None:
    """Runs simulation and stores csv data in 'out_dir'."""
    print("\n" + "=" * 50)
    print("Blowdown Simulation")
    print("=" * 50)

    p0, T0, V, d, Cd = 3e6, 300, 0.01, 0.005, 0.7
    gas = 'N2'
    gamma, R = GASES[gas]

    print(f"\nConfig: {V * 1000:.0f} L tank, {d * 1000:.0f} mm orifice, {gas}")
    print(f"Initial: p = {p0/1e6:.1f} MPa, T = {T0:.0f} K, Cd = {Cd}")

    # Run simulation (returns DataFrame)
    df = simulate(p0, T0, V, d, Cd, gas)
    t_blow = blowdown_time(p0, T0, V, d, Cd, gas)

    # Print summary
    print(f"\nResults:")
    print(f"  Points:         {len(df)}")
    print(f"  Final p:        {df['pressure'].iloc[-1]/1e6:.4f} MPa")
    print(f"  Final T:        {df['temperature'].iloc[-1]:.1f} K")
    print(f"  Blowdown Time: {t_blow:.2f} s")

    # Save csv
    csv_path = out_dir / 'simulation.csv'
    df.to_csv(csv_path, index=False)
    print(f"\n -> Saved: {csv_path}")

    return df


def demo_validation(out_dir: str) -> None:
    """
    Runs validation on csv data from simulation and 
    stores validation data in csv form in 'out_dir'.
    """
    print("\n" + "=" * 50)
    print("Validation Results")
    print("=" * 50)

    df_val, df_checks, passed = run_validation()

    # Save csvs
    csv_val = out_dir / 'validation.csv'
    csv_checks = out_dir / 'validation_checks.csv'
    df_val.to_csv(csv_val, index=False)
    df_checks.to_csv(csv_checks, index=False)
    print(f"\n -> Saved: {csv_val}")
    print(f" -> Saved: {csv_checks}")

    # Save plot
    plot_path = out_dir / 'validation.png'
    plot_validation(df_val, save=plot_path)
    print(f" -> Saved: {plot_path}")

    return df_val, df_checks


def demo_monte_carlo(out_dir: str, n: int=500) -> None:
    """Runs Monte-Carlo simulation and stores csv data in 'out_dir' with 'n' samples."""
    print("\n" + "=" * 50)
    print("Monte Carlo Analysis Results")
    print("=" * 50)

    print(f"\nRunning {n} samples...")
    df_mc = run_monte_carlo(n=n)
    print_results(df_mc)

    # Save csv
    csv_path = out_dir / 'monte_carlo.csv'
    df_mc.to_csv(csv_path, index=False)
    print(f"\n -> Saved: {csv_path}")

    # Save plot
    plot_path = out_dir / 'monte_carlo.png'
    plot_monte_carlo(df_mc, save=plot_path)
    print(f" -> Saved: {plot_path}")

    # OAT Analysis
    print("\nRunning OAT sensitivity...")
    df_oat = one_at_a_time()

    csv_oat = out_dir / 'oat_sensitivity.csv'
    df_oat.to_csv(csv_oat, index=False)
    print(f" -> Saved: {csv_oat}")

    plot_oat_path = out_dir / 'oat_sensitivity.png'
    plot_oat(df_oat, save=plot_oat_path)
    print(f" -> Saved: {plot_oat_path}")

    return df_mc, df_oat


def demo_parametric(out_dir: str) -> None:
    """Compares different parameters and their respective outcomes. Stores csv data in 'out_dir'."""
    print("\n" + "=" * 50)
    print("Parametric Sweep")
    print("=" * 50)

    import pandas as pd

    records = []

    # Orifice sweep
    print("\nOrifice diameter effect:")
    for d_mm in [2, 3, 4, 5, 6, 7, 8, 9, 10]:
        d = d_mm * 1e-3
        t = blowdown_time(3e6, 300, 0.01, d)
        records.append({'sweep': 'orifice', 'parameter': 'd_mm', 'value': d_mm, 't_blow': t})
        print(f"  d = {d_mm} mm -> t = {t:.2f} s")

    # Gas comparison
    print("\nGas comparison:")
    for gas in ['N2', 'He', 'air']:
        gamma, R = GASES[gas]
        m0 = 3e6 * 0.01 / (R * 300)
        t = blowdown_time(3e6, 300, 0.01, 0.005, gas=gas)
        records.append({'sweep': 'gas', 'parameter': gas, 'value': m0 * 1000, 't_blow': t})
        print(f"  {gas:.4s} -> m0 = {m0:.2f} kg, t={t:.2f} s")

    df_param = pd.DataFrame(records)
    csv_path = out_dir / 'parametric.csv'
    df_param.to_csv(csv_path, index=False)
    print(f"\n -> Saved: {csv_path}")

    return df_param


def main() -> None:
    """Main function."""
    parser = argparse.ArgumentParser(description='Tank Blowdown Model')
    parser.add_argument('--validate', action='store_true', help='Validation only')
    parser.add_argument('--mc', action='store_true', help='Monte Carlo only')
    parser.add_argument('--parametric', action='store_true', help='Parametric only')
    parser.add_argument('-n', type=int, default=500, help='Monte Carlo samples')
    parser.add_argument('-o', '--output', default='outputs', help='Output directory')
    args = parser.parse_args()
    
    print("\n" + "="*50)
    print("PROPELLANT TANK BLOWDOWN MODEL")
    print("="*50)
    
    out_dir = setup_output_dir(args.output)
    print(f"Output directory: {out_dir.absolute()}")
    
    if args.validate:
        demo_validation(out_dir)
    elif args.mc:
        demo_monte_carlo(out_dir, args.n)
    elif args.parametric:
        demo_parametric(out_dir)
    else:
        # Run all
        demo_simulation(out_dir)
        demo_validation(out_dir)
        demo_monte_carlo(out_dir, args.n)
        demo_parametric(out_dir)
    
    print("\n" + "="*50)
    print("DONE — All outputs in:", out_dir.absolute())
    print("="*50 + "\n")


if __name__ == '__main__':
    main()
