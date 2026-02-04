# -*- coding: utf-8 -*-
"""
Created on Mon Jan 12 12:31:58 2026

@author: VK
"""

import math
import numpy as np
import matplotlib.pyplot as plt

raw = input("Enter target ball temperature [K] (press Enter for 500): ").strip()
T_target = float(raw) if raw else 500.0

t_end = 2000.0
dt = 0.005

d_ball = 0.010
T_ball0 = 1000.0
T_oil0 = 300.0
m_steel = 200.0
m_oil = 500.0
h = 40.0
k_steel = 40.0
rho_steel = 7800.0
cp_steel = 600.0

cp_oil_const = 2118.0

T_tab = np.array([260, 280, 300, 320, 340, 360, 380, 400], dtype=float)
cp_tab = 1000.0 * np.array([1.76, 1.83, 1.91, 1.99, 2.08, 2.16, 2.25, 2.34], dtype=float)

USE_TEMP_DEP_CP = True

def cp_oil_engine(T):
    if T <= T_tab[0]:
        return float(cp_tab[0])
    if T >= T_tab[-1]:
        return float(cp_tab[-1])
    return float(np.interp(T, T_tab, cp_tab))

def cp_oil(T):
    return cp_oil_engine(T) if USE_TEMP_DEP_CP else cp_oil_const

def oil_enthalpy_change(T1, T2, n=4000):
    if T1 == T2:
        return 0.0
    Ts = np.linspace(T1, T2, n)
    cps = np.array([cp_oil(T) for T in Ts], dtype=float)
    return float(np.trapz(cps, Ts))  # J/kg

# geometry
r = d_ball / 2.0
V_ball = (4.0/3.0) * math.pi * r**3
A_ball = 4.0 * math.pi * r**2
m_ball = rho_steel * V_ball
N = m_steel / m_ball
A_total = N * A_ball

Lc = V_ball / A_ball
Bi = h * Lc / k_steel

UA = h * A_total
C_s = m_steel * cp_steel

def rhs(t, y):
    T_s, T_o = y
    dT = T_s - T_o
    dT_s = -(UA / C_s) * dT
    dT_o = +(UA / (m_oil * cp_oil(T_o))) * dT
    return np.array([dT_s, dT_o], dtype=float)

def rk4_step(t, y, dt):
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5*dt, y + 0.5*dt*k1)
    k3 = rhs(t + 0.5*dt, y + 0.5*dt*k2)
    k4 = rhs(t + dt, y + dt*k3)
    return y + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

# integrate for full t_end (NO EARLY BREAK)
nsteps = int(t_end / dt) + 1
t = np.linspace(0.0, t_end, nsteps)
T_s = np.zeros(nsteps)
T_o = np.zeros(nsteps)

T_s[0], T_o[0] = T_ball0, T_oil0
t_reach = None
To_cross = None

for i in range(1, nsteps):
    y_prev = np.array([T_s[i-1], T_o[i-1]], dtype=float)
    y = rk4_step(t[i-1], y_prev, dt)
    T_s[i], T_o[i] = y

    # detect crossing once (but keep simulating)
    if t_reach is None and T_s[i] <= T_target:
        Ts_prev, Ts_now = T_s[i-1], T_s[i]
        frac = (Ts_prev - T_target) / (Ts_prev - Ts_now) if Ts_prev != Ts_now else 1.0
        frac = min(max(frac, 0.0), 1.0)
        t_reach = t[i-1] + frac * dt
        To_cross = T_o[i-1] + frac * (T_o[i] - T_o[i-1])

# compute heat transferred until target (post-processing)
Qdot = UA * (T_s - T_o)  # W

Q_to_target = None
if t_reach is not None:
    # integrate up to the last full index before crossing
    idx = int(t_reach // dt)  # floor index
    # full intervals [0 .. idx]
    Q_part = float(np.trapz(Qdot[:idx+1], t[:idx+1]))
    # add the remaining partial interval from t[idx] -> t_reach
    t0 = t[idx]
    if t_reach > t0 and idx + 1 < len(t):
        # linear interpolate Qdot at crossing using Ts=target and To=To_cross
        Qdot_cross = UA * (T_target - To_cross)
        Q_part += 0.5 * (Qdot[idx] + Qdot_cross) * (t_reach - t0)
    Q_to_target = Q_part

# energy balance check at target
if t_reach is not None:
    E_from_balls = m_steel * cp_steel * (T_ball0 - T_target)
    E_to_oil = m_oil * oil_enthalpy_change(T_oil0, To_cross)

print(f"\nBiot number: {Bi:.5f}")
if t_reach is None:
    print("Target not reached within t_end.")
else:
    print(f"Time to target: {t_reach:.2f} s")
    print(f"Q_conv to target: {Q_to_target:,.0f} J ({Q_to_target/1e6:.3f} MJ)")
    print(f"E_from_balls:     {E_from_balls:,.0f} J ({E_from_balls/1e6:.3f} MJ)")
    print(f"E_to_oil:         {E_to_oil:,.0f} J ({E_to_oil/1e6:.3f} MJ)")
    print(f"(E_from_balls - E_to_oil) = {(E_from_balls - E_to_oil):,.0f} J")
    print(f"(Q_conv - E_to_oil)       = {(Q_to_target - E_to_oil):,.0f} J")

# plots (full 2000 s)
plt.figure()
plt.plot(t, T_s, label="Ball temperature")
plt.plot(t, T_o, label="Oil temperature")
plt.axhline(T_target, linestyle=":", label="Target")
plt.xlabel("Time [s]")
plt.ylabel("Temperature [K]")
plt.title("Cooling of Steel Balls in an Insulated Oil Bath (full t_end)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# cp(T) plot
Tgrid = np.linspace(250, max(450, float(T_o.max()) + 10), 300)
cpgrid = np.array([cp_oil(T) for T in Tgrid])
plt.figure()
plt.plot(Tgrid, cpgrid)
plt.xlabel("Oil temperature T [K]")
plt.ylabel("Oil specific heat cp [J/(kg·K)]")
plt.title("Oil cp(T) used in the model")
plt.grid(True)
plt.tight_layout()
plt.show()
