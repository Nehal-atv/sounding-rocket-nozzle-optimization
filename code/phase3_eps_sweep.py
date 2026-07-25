"""
Main result: For each eps in [2, 25]: look up Isp_vac(eps) and Pe(eps) from
the phase 1 CEA data, build a rocket, run the 1D trajectory, record apogee.
Then sweep again over propellant mass to see how the optimum shifts.

Output figures:
  phase3_apogee_vs_eps.png    - the headline plot
  phase3_optimum_vs_mass.png  - sensitivity to propellant mass
  phase3_thrust_curves.png    - illustrates the altitude-correction effect
"""

import numpy as np
import matplotlib.pyplot as plt
from phase2_trajectory_1d import Rocket, simulate, atmosphere, G0


# performance data from phase 1's CEA run
DATA = np.load('phase1_cea_data.npz')
EPS  = DATA['eps']
ISP_VAC = DATA['isp_vac']
PE_PSIA = DATA['pe_psia']
PE_PA   = PE_PSIA * 6894.76   # psia -> Pa

# interpolate so we can evaluate at any eps, not just the sampled points
def isp_at(eps):
    return float(np.interp(eps, EPS, ISP_VAC))
def pe_at(eps):
    return float(np.interp(eps, EPS, PE_PA))


def run_sweep(eps_array,
              m_prop=10.0,
              m_dry=15.0,
              burn_time=8.0):
    """Run the trajectory sim for each eps. Returns apogee array (m)."""
    apogees = np.empty_like(eps_array, dtype=float)
    for i, e in enumerate(eps_array):
        rocket = Rocket(
            m_dry=m_dry,
            m_prop=m_prop,
            burn_time=burn_time,
            isp_vac=isp_at(e),
            pe_pa=pe_at(e),
            eps=e,
        )
        res = simulate(rocket)
        apogees[i] = res['apogee_m']
    return apogees


# the headline sweep: apogee vs epsilon at baseline mass
print("Running headline sweep (apogee vs epsilon, baseline mass)")
eps_sweep = np.linspace(2, 25, 60)
apogees = run_sweep(eps_sweep)

i_opt = int(np.argmax(apogees))
eps_opt = eps_sweep[i_opt]
apg_opt = apogees[i_opt]

# find the eps where Pe matches sea-level ambient (roughly 101 kPa), for comparison
i_sl_match = int(np.argmin(np.abs(PE_PA - 101325.0)))
eps_sl_match = EPS[i_sl_match]
apg_sl_match = float(run_sweep(np.array([eps_sl_match]))[0])

print(f"Optimum eps          = {eps_opt:.2f}")
print(f"Apogee at optimum    = {apg_opt/1000:.3f} km")
print(f"Sea-level matched eps= {eps_sl_match:.2f} (Pe = P_atm at SL)")
print(f"Apogee at SL-matched = {apg_sl_match/1000:.3f} km")
print(f"Performance gain     = {(apg_opt - apg_sl_match)/1000:.3f} km "
      f"({100*(apg_opt-apg_sl_match)/apg_sl_match:+.2f}%)")

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(eps_sweep, apogees / 1000, linewidth=2.2, color='tab:blue')
ax.axvline(eps_opt, color='tab:red', linestyle='--', alpha=0.7,
           label=f'Optimum eps = {eps_opt:.2f}')
ax.axvline(eps_sl_match, color='tab:gray', linestyle=':', alpha=0.7,
           label=f'Sea-level matched eps = {eps_sl_match:.2f}')
ax.scatter([eps_opt], [apg_opt/1000], color='tab:red', s=80, zorder=5)
ax.set_xlabel('Expansion ratio epsilon = Ae/At')
ax.set_ylabel('Apogee (km)')
ax.set_title('Apogee vs expansion ratio - LOX/RP-1 sounding rocket\n'
             '(m_dry=15 kg, m_prop=10 kg, Pc=1000 psia, MR=2.24)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('phase3_apogee_vs_eps.png', dpi=130)
print("Saved figure: phase3_apogee_vs_eps.png")


# how does the optimum eps shift with propellant mass?
print("\nRunning sensitivity sweep over propellant mass")
masses = [5.0, 10.0, 20.0, 40.0]
eps_short = np.linspace(2, 25, 40)

fig, ax = plt.subplots(figsize=(9, 5.5))
results_summary = []
for mp in masses:
    apg = run_sweep(eps_short, m_prop=mp, burn_time=8.0 * (mp/10.0))
    i = int(np.argmax(apg))
    results_summary.append((mp, eps_short[i], apg[i]/1000))
    ax.plot(eps_short, apg/1000, label=f'm_prop = {mp:.0f} kg',
            linewidth=2)
    ax.scatter([eps_short[i]], [apg[i]/1000], s=60, zorder=5)
    print(f"  m_prop={mp:5.1f} kg  ->  eps_opt={eps_short[i]:5.2f}  "
          f"apogee_opt={apg[i]/1000:6.2f} km")

ax.set_xlabel('Expansion ratio epsilon')
ax.set_ylabel('Apogee (km)')
ax.set_title('Optimum epsilon shifts with propellant mass\n'
             '(larger rockets fly higher -> spend more time in low-density air '
             '-> higher eps optimum)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('phase3_optimum_vs_mass.png', dpi=130)
print("Saved figure: phase3_optimum_vs_mass.png")


# thrust vs altitude for a few epsilons, to show why the optimum shifts
print("\nPlotting thrust curves for three epsilons")
fig, ax = plt.subplots(figsize=(9, 5.5))
h_plot = np.linspace(0, 40000, 400)
for e, color in [(4, 'tab:blue'), (10, 'tab:orange'), (20, 'tab:red')]:
    rocket = Rocket(eps=e, isp_vac=isp_at(e), pe_pa=pe_at(e))
    thrust_arr = [rocket.thrust(h, 1.0)/1000 for h in h_plot]
    ax.plot(h_plot/1000, thrust_arr, label=f'eps = {e}', linewidth=2,
            color=color)
ax.set_xlabel('Altitude (km)')
ax.set_ylabel('Thrust (kN)')
ax.set_title('Instantaneous thrust vs altitude\n'
             '(low eps: stable, but lower peak. high eps: dramatic gain with altitude '
             'but penalized at sea level)')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('phase3_thrust_curves.png', dpi=130)
print("Saved figure: phase3_thrust_curves.png")


# save numeric results for the paper
np.savez(
    'phase3_results.npz',
    eps_sweep=eps_sweep, apogees=apogees,
    eps_opt=eps_opt, apg_opt=apg_opt,
    eps_sl_match=eps_sl_match, apg_sl_match=apg_sl_match,
    mass_summary=np.array(results_summary),
)
print("\nSaved numeric results: phase3_results.npz")

print("\nKey result for the paper:")
print(f"For this 25 kg sounding rocket, the optimum expansion ratio is "
      f"{eps_opt:.1f},")
print(f"giving {apg_opt/1000:.2f} km apogee vs {apg_sl_match/1000:.2f} km if you "
      f"picked\nthe sea-level matched value of eps={eps_sl_match:.1f}.")
print(f"That's a {100*(apg_opt-apg_sl_match)/apg_sl_match:+.1f}% gain, "
      f"or {(apg_opt-apg_sl_match):.0f} m of extra altitude.")
print("As propellant mass increases, the optimum eps shifts higher, because")
print("the vehicle spends more of its burn in low-density air.")
