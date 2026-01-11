# Propellant Tank Blowdown Model

Lumped-parameter isentropic blowdown simulation with choked-flow dynamics.

## Physics

```
dm/dt = -ṁ
dP/dt = γ(P/m)(dm/dt)
dT/dt = (γ-1)(T/m)(dm/dt)

Choked flow: ṁ = Cd·A·P·√(γ/RT)·[2/(γ+1)]^((γ+1)/(2(γ-1)))
```

## Usage

```bash
pip install -r requirements.txt
python main.py              # Run all, save CSVs + plots
python main.py --mc -n 1000 # Monte Carlo only, 1000 samples
```

## Output

All results saved to `outputs/`:

| File | Contents |
|------|----------|
| `simulation.csv` | Time history: t, m, P, T, mdot |
| `monte_carlo.csv` | Each run: Cd, P0, T0, t_blow |
| `validation.csv` | Numerical vs analytical comparison |
| `oat_sensitivity.csv` | One-at-a-time parameter sweeps |
| `parametric.csv` | Orifice and gas comparison |
| `*.png` | Corresponding plots |

## Project Structure

| File | Purpose |
|------|---------|
| `blowdown.py` | Core simulation — returns DataFrame |
| `monte_carlo.py` | Sensitivity analysis — returns DataFrame |
| `validation.py` | Physics checks — returns DataFrame |
| `plots.py` | Visualization from DataFrames |
| `main.py` | Entry point — runs all, saves CSVs |

## Example: Load and Analyze Results

```python
import pandas as pd

# Load Monte Carlo results
df_mc = pd.read_csv('outputs/monte_carlo.csv')

# Statistics
print(df_mc['t_blow'].describe())

# Correlation
print(df_mc[['Cd', 'P0', 'T0', 't_blow']].corr())

# Filter high Cd runs
high_cd = df_mc[df_mc['Cd'] > 0.75]
```

## Validation

Physics self-consistency verified:
- Mass conservation: <0.01%
- Isentropic relation (P-T): <0.01%
- Ideal gas law: <0.01%

## Supported Gases

| Gas | γ | R [J/kg·K] |
|-----|---|------------|
| N2 | 1.40 | 296.8 |
| He | 1.66 | 2077.0 |
| Air | 1.40 | 287.0 |

## License

MIT