"""
1D vertical trajectory for a sounding rocket; thrust as a function of
altitude since ambient pressure changes as it climbs.

1D instead of RocketPy: lateral motion is small for a vertical launch, and
it's faster, which matters for the phase 3 sweep. RocketPy is used
in phase 4 for validation against a known flight.

Physics:
  m dv/dt = F(h) - D(v, h) - m g
  dh/dt   = v
  dm/dt   = -mdot_p during burn (mdot_p is constant for a given motor design)

Thrust with the altitude correction:
  F(h) = mdot_p * v_e + (P_e - P_amb(h)) * A_e
where v_e = Isp_vac * g0 and A_e = epsilon * A_t.

Throat area A_t comes from the required propellant mass flow:
  mdot_p = (Pc * A_t) / c*  -->  A_t = mdot_p * c* / Pc

Drag:
  D = 0.5 * rho(h) * v|v| * Cd * A_frontal
"""

import numpy as np
from scipy.integrate import solve_ivp

# US Standard Atmosphere 1976, simplified to troposphere + lower stratosphere
G0       = 9.80665      # m/s^2
R_SPEC   = 287.058      # J/(kg K), specific gas constant for air
T0_SL    = 288.15       # K
P0_SL    = 101325.0     # Pa
RHO0_SL  = 1.225        # kg/m^3
LAPSE    = -0.0065      # K/m (troposphere)
H_TROP   = 11000.0      # m

def atmosphere(h):
    """Return (P_pa, rho_kg_m3, T_K) at altitude h [m]. US Std 1976 simplified."""
    if h < H_TROP:
        T = T0_SL + LAPSE * h
        P = P0_SL * (T / T0_SL) ** (-G0 / (LAPSE * R_SPEC))
    else:
        T_trop = T0_SL + LAPSE * H_TROP
        P_trop = P0_SL * (T_trop / T0_SL) ** (-G0 / (LAPSE * R_SPEC))
        T = T_trop  # isothermal layer up to 20 km
        P = P_trop * np.exp(-G0 * (h - H_TROP) / (R_SPEC * T_trop))
    rho = P / (R_SPEC * T)
    return P, rho, T


class Rocket:
    """Holds all the design parameters in one place so phase 3 can sweep them."""
    def __init__(self,
                 m_dry=15.0,           # kg, structural + payload mass
                 m_prop=10.0,          # kg, propellant mass
                 burn_time=8.0,        # s
                 isp_vac=324.1,        # s (from CEA, eps=10 reference)
                 pe_pa=88820.0,        # Pa, exit pressure at design eps
                 eps=10.0,             # expansion ratio (dimensionless)
                 cstar_ms=1809.9,      # m/s
                 pc_pa=6.895e6,        # Pa (1000 psia)
                 cd=0.5,               # drag coefficient (subsonic baseline)
                 diameter=0.10):       # m, airframe diameter
        self.m_dry = m_dry
        self.m_prop = m_prop
        self.burn_time = burn_time
        self.isp_vac = isp_vac
        self.pe_pa = pe_pa
        self.eps = eps
        self.cstar_ms = cstar_ms
        self.pc_pa = pc_pa
        self.cd = cd
        self.area_frontal = np.pi * (diameter / 2.0) ** 2

        # geometry derived from the above
        self.mdot = m_prop / burn_time                       # kg/s
        self.area_throat = self.mdot * cstar_ms / pc_pa      # m^2 (from c* definition)
        self.area_exit = eps * self.area_throat              # m^2
        self.v_e = isp_vac * G0                              # m/s (vacuum exit velocity)

    def thrust(self, h, t):
        """Instantaneous thrust [N] at altitude h, time t since launch."""
        if t > self.burn_time:
            return 0.0
        P_amb, _, _ = atmosphere(max(h, 0.0))
        F = self.mdot * self.v_e + (self.pe_pa - P_amb) * self.area_exit
        return max(F, 0.0)   # Treat extreme over-expansion as thrust=0 (separation)

    def mass(self, t):
        """Vehicle mass at time t [s]."""
        if t <= 0:
            return self.m_dry + self.m_prop
        if t >= self.burn_time:
            return self.m_dry
        return self.m_dry + self.m_prop * (1.0 - t / self.burn_time)


def derivatives(t, y, rocket):
    """y = [h, v]. Returns [dh/dt, dv/dt]."""
    h, v = y
    P, rho, _ = atmosphere(max(h, 0.0))
    m = rocket.mass(t)
    F = rocket.thrust(h, t)
    drag = 0.5 * rho * v * abs(v) * rocket.cd * rocket.area_frontal
    a = (F - drag) / m - G0
    return [v, a]


def hit_ground(t, y, rocket):
    """Event: rocket returns to h=0 after apogee. Triggers when h crosses zero downward."""
    return y[0]
hit_ground.terminal = True
hit_ground.direction = -1


def simulate(rocket, t_max=300.0):
    """Run the trajectory. Returns dict with arrays and key results."""
    sol = solve_ivp(
        derivatives, [0, t_max], [0.0, 0.0],
        args=(rocket,),
        max_step=0.05,
        events=hit_ground,
        dense_output=True,
        rtol=1e-7, atol=1e-9,
    )
    h = sol.y[0]
    v = sol.y[1]
    apogee_idx = int(np.argmax(h))
    return {
        't': sol.t,
        'h': h,
        'v': v,
        'apogee_m': float(h[apogee_idx]),
        'apogee_time_s': float(sol.t[apogee_idx]),
        'max_v_ms': float(np.max(v)),
        'burnout_v_ms': float(np.interp(rocket.burn_time, sol.t, v))
                        if rocket.burn_time < sol.t[-1] else float(v[-1]),
    }


# baseline demo run, using the phase 1 reference numbers (eps=10)
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    rocket = Rocket(eps=10.0, isp_vac=324.1, pe_pa=88820.0)

    print(f"Baseline rocket configuration:")
    print(f"  dry mass        = {rocket.m_dry:.1f} kg")
    print(f"  propellant mass = {rocket.m_prop:.1f} kg")
    print(f"  burn time       = {rocket.burn_time:.1f} s")
    print(f"  mdot            = {rocket.mdot:.3f} kg/s")
    print(f"  throat area     = {rocket.area_throat*1e6:.2f} mm^2 "
          f"(diameter = {2*np.sqrt(rocket.area_throat/np.pi)*1000:.2f} mm)")
    print(f"  exit area       = {rocket.area_exit*1e4:.2f} cm^2")
    print(f"  v_e (vacuum)    = {rocket.v_e:.1f} m/s")
    print(f"  diameter        = {2*np.sqrt(rocket.area_frontal/np.pi)*100:.1f} cm")

    result = simulate(rocket)

    print(f"\nTrajectory result:")
    print(f"  Apogee          = {result['apogee_m']:.1f} m "
          f"({result['apogee_m']/1000:.2f} km)")
    print(f"  Time to apogee  = {result['apogee_time_s']:.1f} s")
    print(f"  Burnout v       = {result['burnout_v_ms']:.1f} m/s")
    print(f"  Max v           = {result['max_v_ms']:.1f} m/s "
          f"(Mach {result['max_v_ms']/340:.2f})")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(result['t'], result['h'] / 1000)
    axes[0].axvline(rocket.burn_time, color='r', linestyle='--', alpha=0.5,
                    label=f"Burnout (t={rocket.burn_time}s)")
    axes[0].set_xlabel('Time (s)')
    axes[0].set_ylabel('Altitude (km)')
    axes[0].set_title('Baseline trajectory (eps=10)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(result['t'], result['v'])
    axes[1].axhline(0, color='k', linewidth=0.5)
    axes[1].axvline(rocket.burn_time, color='r', linestyle='--', alpha=0.5)
    axes[1].set_xlabel('Time (s)')
    axes[1].set_ylabel('Velocity (m/s)')
    axes[1].set_title('Vertical velocity')
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('phase2_baseline_trajectory.png', dpi=130)
    print("\nSaved figure: phase2_baseline_trajectory.png")
