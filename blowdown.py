"""
Propellant Tank Blowdown Model

mdot = mass flow rate

Physics:
    dm/dt = -mdot
    dp/dt = gamma * (p / m) * (dm/dt)
    dT/dt = (gamma - 1) * (T / m) * (dm/dt)  

    Choked flow: mdot = Cd * A * p * sqrt((gamma / R * T) * [2 / (gamma + 1)]^((gamma + 1)/(2 * (gamma - 1))))
"""

import numpy as np

import pandas as pd
from pandas import DataFrame

from scipy.integrate import solve_ivp


# Gas properties: (gamma, R [J / kg * K])
GASES = {
    'N2': (1.40, 296.8),
    'He': (1.66, 2077.0),
    'air': (1.40, 287.0),
}

# Pressure Unit Conversion Factor
P_ATM = 101325.0    # atm -> Pa


def choked_flow_factor(gamma: float) -> float:
    """Compute choked flow factor from gamma."""
    return np.sqrt(gamma) * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))


def compute_mass_flow_rate(p: float, T: float, A: float, Cd: float, 
                   gamma: float, R: float, p_amb: float = P_ATM) -> float:
    """
    Mass flow rate through orifice. Handles choked and subsonic.
    
    Args:
        p (float): Pressure
        T (float): Temperature
        A (float): Cross-sectional area
        Cd (float): Discharge coefficient
        gamma (float): Specific heat ratio
        R (float): Specific gas constant per molar mass
        p_amb (float): Ambient atmospheric pressure
    
    Returns:
        float: Mass flow rate (mdot) 
    """
    if p <= p_amb:
        return 0.0
  
    p_crit_ratio = (2 / (gamma + 1)) ** (gamma / (gamma - 1))

    if (p_amb / p) <= p_crit_ratio:
        # Choked
        return Cd * A * p * choked_flow_factor(gamma) / np.sqrt(R * T)
    else:
        # Subsonic
        pr = p_amb / p
        term = (2 * gamma / (gamma - 1)) * (pr ** (2 / gamma) - pr ** ((gamma + 1) / gamma))
        return Cd * A * p * np.sqrt(max(0, term) / (R * T)) if term > 0 else 0.0
  

def blowdown_ode(t: float, y: list, A: float, Cd: float, gamma: float, R: float, p_amb: float) -> list:
    """
    RHS of blowdown ODE: y = [m, p, T].
    
    Args:
        t (float): Time (passed)
        y (list): State vector [m, p, T]
        A (float): Orifice cross-sectional area
        Cd (float): Disharge coefficient
        gamma (float): Specific heat ratio 
        R (float): Specific gas constant per molar mass
        p_amb (float): Ambient atmospheric pressure

    Returns:
        list: [dm/dt, dp/dt, dT/dt] where m is mass, p is pressure, and T is temperature
    """
    m, p, T = y

    if m <= 0 or p <= p_amb or T <= 0:
        return [0.0, 0.0, 0.0]
  
    mass_flow_rate = compute_mass_flow_rate(p, T, A, Cd, gamma, R, p_amb)

    dm_dt = -mass_flow_rate
    dp_dt = gamma * (p / m) * dm_dt
    dT_dt = (gamma - 1) * (T / m) * dm_dt

    return [dm_dt, dp_dt, dT_dt]


def simulate(p0: float, T0: float, V: float, d: float, Cd: float=0.7, gas: str='N2', p_amb: float=P_ATM, t_max: float=100, max_step: float=0.01) -> DataFrame:
    """
    Run blowdown simulation.

    Args:
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        V (float): Tank volume
        d (float): Orifice diameter
        Cd (float): Discharge coefficient
        gas (str): Gas name
        p_amb (float): Ambient atmospheric pressure
        t_max (float): Maximum simulation time
        max_step (float): Maximum ODE step size
  
    Returns:
        DataFrame: Columns are time, mass, pressure, temperature, mass_flow_rate
    """
    gamma, R = GASES[gas]
    A = np.pi * (d / 2) ** 2
    m0 = p0 * V / (R * T0)

    def hit_ambient(t, y):
        return y[1] - 1.01 * p_amb
    hit_ambient.terminal = True
    hit_ambient.direction = -1

    sol = solve_ivp(
        lambda t, y: blowdown_ode(t, y, A, Cd, gamma, R, p_amb),
        [0, t_max],
        [m0, p0, T0],
        method='RK45',
        max_step = max_step,
        events = hit_ambient
    )

    # Compute mass flow rate
    mass_flow_rate = np.array([compute_mass_flow_rate(sol.y[1, i], sol.y[2, i], A, Cd, gamma, R, p_amb)
                    for i in range(len(sol.t))])
  
    # Return as DataFrame
    return pd.DataFrame({
        'time': sol.t,
        'mass': sol.y[0],
        'pressure': sol.y[1],
        'temperature': sol.y[2],
        'mass_flow_rate': mass_flow_rate,
    })


def blowdown_time(p0: float, T0: float, V: float, d: float, Cd: float=0.7, gas: str='N2', 
                  p_target: float=None, p_amb: float=P_ATM, **kwargs) -> float:
    """
    Compute time to reach target pressure.
    
    Args:
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        V (float): Tank volume
        d (float): Orifice diameter
        Cd (float): Discharge coefficient
        gas (str): Gas name
        p_target (float): Target pressure (default is 1.1 * p_amb)
        p_amb (float): Ambient atmospheric pressure
        **kwargs: Passed to simulate()

    Returns:
        float: Time to reach p_target [s]
    """
    if p_target is None:
        p_target = 1.1 * p_amb

    df = simulate(p0, T0, V, d, Cd, gas, p_amb, **kwargs)

    idx = np.where(df['pressure'].values <= p_target)[0]
    if len(idx) == 0:
        return df['time'].iloc[-1]
  
    i = idx[0]
    if i == 0:
        return df['time'].iloc[0]
  
    # Linear interpolation
    p = df['pressure'].values
    t = df['time'].values

    return np.interp(p_target, p[i-1:i+1][::-1], t[i-1:i+1][::-1])


def analytical_pressure(t: list, p0: float, T0: float, V: float, d: float, Cd: float, gamma: float, R: float) -> list[float]:
    """
    Analytical isentropic solution (choked flow).
  
    Args:
        t (list): Time
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        V (float): Volume
        d (float): Orifice diameter
        Cd (float): Discharge coefficient
        gamma (float): Specific heat ratio
        R (float): Specific gas constant per molar mass

    Returns:
        list: Pressure at each point [Pa]
    """
    A = np.pi * (d / 2) ** 2
    Gamma = choked_flow_factor(gamma)
    tau = V / (Cd * A * np.sqrt(gamma * R * T0) * Gamma)

    exponent = -2 * gamma / (gamma - 1)
    return p0 * (1 + ((gamma - 1) / 2) * (t / tau)) ** exponent


def analytical_temperature(p: list | float, p0: float, T0: float, gamma: float) -> list | float:
    """
    Isentropic temperature: T/T0 = (p/p0)^((gamma - 1) * gamma).
  
    Args:
        p (list | float): Pressure 
        p0 (float): Initial pressure
        T0 (float): Initial temperature
        gamma (float): Specific heat ratio

    Returns:
        list | float: Temperature array or value at whatever pressure input
    """
    return T0 * (p / p0) ** ((gamma - 1) / gamma)


if __name__ == '__main__':
    df = simulate(p0 = 3e6, T0 = 300, V = 0.01, d = 0.005)
    t_blow = blowdown_time(p0 = 3e6, T0 = 300, V = 0.01, d = 0.005)

    print(df.head())
    print(f"\nBlowdown time: {t_blow:.2f} s")
    print(f"Final state: p = {df['pressure'].iloc[-1]/1e6:.4f} MPa, T = {df['temperature'].iloc[-1]:.1f} K")
  
