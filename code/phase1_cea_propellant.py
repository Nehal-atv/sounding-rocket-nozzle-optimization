"""
CEA performance of LOX/RP-1 across a range of expansion ratios, checked
against Sutton's Rocket Propulsion Elements.

Sutton lists roughly 297s sea-level Isp at Pc=68 atm, MR=2.24, eps=10.
"""

import numpy as np
import matplotlib.pyplot as plt
from rocketcea.cea_obj import CEA_Obj

# LOX/RP-1: workhorse propellant, well documented (Sutton, Huzel & Huang, NASA)
OX_NAME  = 'LOX'
FUEL_NAME = 'RP-1'

PC_PSIA   = 1000.0    # chamber pressure, psia (~68 atm, ~6.9 MPa) - typical
MR        = 2.24      # O/F mixture ratio, near peak Isp for LOX/RP-1
EPS_RANGE = np.linspace(2, 25, 50)  # expansion ratio sweep range


def main():
    C = CEA_Obj(oxName=OX_NAME, fuelName=FUEL_NAME)

    print("Validation check")
    isp_vac   = C.get_Isp(Pc=PC_PSIA, MR=MR, eps=10)
    isp_sl, _ = C.estimate_Ambient_Isp(Pc=PC_PSIA, MR=MR, eps=10, Pamb=14.7)
    cstar     = C.get_Cstar(Pc=PC_PSIA, MR=MR)
    Tc        = C.get_Tcomb(Pc=PC_PSIA, MR=MR)

    print(f"LOX/RP-1 @ Pc={PC_PSIA} psia, MR={MR}, eps=10")
    print(f"  Vacuum Isp     = {isp_vac:6.1f} s   (Sutton ~324 s)")
    print(f"  Sea-level Isp  = {isp_sl:6.1f} s   (Sutton ~297 s)")
    print(f"  c*             = {cstar:6.1f} ft/s ({cstar*0.3048:.1f} m/s)")
    print(f"  Tc             = {Tc:6.1f} R    ({Tc*5/9:.1f} K)")

    # Now sweep over expansion ratio.
    print(f"\nSweeping epsilon = {EPS_RANGE.min():.1f} ... {EPS_RANGE.max():.1f}")

    isp_vac_arr = []
    isp_sl_arr  = []
    pe_psia_arr = []        # exit pressure

    for eps in EPS_RANGE:
        isp_v = C.get_Isp(Pc=PC_PSIA, MR=MR, eps=eps)
        isp_a, _ = C.estimate_Ambient_Isp(Pc=PC_PSIA, MR=MR, eps=eps, Pamb=14.7)
        # PcOvPe = Pc/Pe
        pc_over_pe = C.get_PcOvPe(Pc=PC_PSIA, MR=MR, eps=eps)
        pe = PC_PSIA / pc_over_pe
        isp_vac_arr.append(isp_v)
        isp_sl_arr.append(isp_a)
        pe_psia_arr.append(pe)

    isp_vac_arr = np.array(isp_vac_arr)
    isp_sl_arr  = np.array(isp_sl_arr)
    pe_psia_arr = np.array(pe_psia_arr)

    np.savez(
        'phase1_cea_data.npz',
        eps=EPS_RANGE,
        isp_vac=isp_vac_arr,
        isp_sl=isp_sl_arr,
        pe_psia=pe_psia_arr,
        Pc_psia=PC_PSIA,
        MR=MR,
    )
    print(f"\nSaved {len(EPS_RANGE)} sweep points to phase1_cea_data.npz")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(EPS_RANGE, isp_vac_arr, label='Vacuum', linewidth=2)
    ax.plot(EPS_RANGE, isp_sl_arr, label='Sea-level (P_amb=14.7 psia)', linewidth=2)
    ax.set_xlabel('Expansion ratio epsilon = Ae/At')
    ax.set_ylabel('Specific impulse Isp (s)')
    ax.set_title(f'{OX_NAME}/{FUEL_NAME} performance @ Pc={PC_PSIA} psia, MR={MR}')
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(EPS_RANGE, pe_psia_arr, color='tab:red', linewidth=2)
    ax.axhline(14.7, color='gray', linestyle='--', label='Sea-level ambient (14.7 psia)')
    ax.set_xlabel('Expansion ratio epsilon')
    ax.set_ylabel('Exit pressure Pe (psia)')
    ax.set_title('Nozzle exit pressure vs expansion ratio')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('phase1_isp_vs_eps.png', dpi=130)
    print("Saved figure: phase1_isp_vs_eps.png")

    print("\nInterpretation:")
    eps_best_sl_idx = np.argmax(isp_sl_arr)
    print(f"  At sea level, Isp peaks at eps ~ {EPS_RANGE[eps_best_sl_idx]:.1f} "
          f"(Isp={isp_sl_arr[eps_best_sl_idx]:.1f} s)")
    print(f"  Vacuum Isp is monotonic in eps (always increases) - "
          f"from {isp_vac_arr[0]:.1f} to {isp_vac_arr[-1]:.1f} s")
    print(f"  Trade-off is real: low eps wins at sea level, high eps wins in vacuum.")
    print(f"  Phase 3 finds the best eps for the whole flight, not just one regime.")


if __name__ == "__main__":
    main()
