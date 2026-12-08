import numpy as np
import matplotlib.pyplot as plt
from mosfet_dc import nmos_drain_current, V_TH


VDD = 3.3      # Supply voltage (V)
R_D = 2.0e3    # Drain load resistor (2.0 kOhm)


def solve_vout(v_in, v_dd=VDD, r_d=R_D, tol=1e-7, max_iter=80):
    """
    Solve KCL at the drain node: I_D(V_GS=v_in, V_DS=v_out) = (V_DD - v_out) / R_D
    using bisection on v_out in [0, V_DD].
    """
    if v_in <= V_TH:
        return v_dd  # Cutoff: I_D = 0 -> no drop across R_D

    low, high = 0.0, v_dd
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        f_mid = nmos_drain_current(v_in, mid) - (v_dd - mid) / r_d
        if abs(f_mid) < tol or (high - low) < tol:
            return mid
        # At mid=0: I_D=0 < V_DD/R_D (f < 0). As v_out increases, I_D rises and (V_DD-v_out)/R_D falls (f > 0).
        if f_mid < 0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def plot_cs_vtc():
    v_in_sweep = np.linspace(0.0, VDD, 400)
    v_out_sweep = np.array([solve_vout(vin) for vin in v_in_sweep])

    # Numerical small-signal voltage gain: A_v = dV_out / dV_in
    gain_av = np.gradient(v_out_sweep, v_in_sweep)

    # Locate Saturation-to-Triode boundary (where V_out = V_in - V_TH)
    diff = v_out_sweep - (v_in_sweep - V_TH)
    sat_to_triode_idx = np.argmin(np.abs(diff))
    vin_edge = v_in_sweep[sat_to_triode_idx]
    vout_edge = v_out_sweep[sat_to_triode_idx]

    # Peak gain operating point (Q-point)
    q_idx = np.argmin(gain_av)  # Most negative slope = maximum inverting gain
    vin_q = v_in_sweep[q_idx]
    vout_q = v_out_sweep[q_idx]
    av_peak = gain_av[q_idx]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)

    # Panel 1: Voltage Transfer Characteristic (V_out vs V_in)
    ax1.plot(v_in_sweep, v_out_sweep, color="#1f77b4", linewidth=2.4, label="$V_{out}$ vs. $V_{in}$")
    ax1.plot(v_in_sweep, np.maximum(0, v_in_sweep - V_TH), "--", color="gray", alpha=0.7, label="Pinch-off boundary ($V_{out} = V_{in} - V_{th}$)")
    ax1.axvline(V_TH, color="#ff7f0e", linestyle=":", linewidth=1.5, label=f"Cutoff $\\rightarrow$ Sat ($V_{{th}} = {V_TH}$ V)")
    ax1.plot(vin_edge, vout_edge, "ro", markersize=6, label=f"Sat $\\rightarrow$ Triode ({vin_edge:.2f} V, {vout_edge:.2f} V)")
    ax1.plot(vin_q, vout_q, "go", markersize=6, label=f"Peak Gain Q-Point ({vin_q:.2f} V, {vout_q:.2f} V)")

    ax1.set_ylabel("Output Voltage $V_{out}$ (V)", fontsize=11)
    ax1.set_title(f"SiliconLab Module 3: Common-Source Amplifier VTC ($V_{{DD}}={VDD}$ V, $R_D={R_D/1e3:.1f}$ k$\\Omega$)", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=9)

    # Panel 2: Small-Signal Voltage Gain A_v = dV_out / dV_in
    ax2.plot(v_in_sweep, gain_av, color="#d62728", linewidth=2.2)
    ax2.plot(vin_q, av_peak, "go", markersize=6)
    ax2.annotate(f"Peak Gain $A_v = {av_peak:.2f}$ V/V", xy=(vin_q, av_peak),
                 xytext=(vin_q + 0.25, av_peak + 1.0),
                 arrowprops=dict(arrowstyle="->", color="black"), fontsize=10)

    ax2.set_xlabel("Input Gate Voltage $V_{in}$ (V)", fontsize=11)
    ax2.set_ylabel("Voltage Gain $A_v = dV_{out}/dV_{in}$ (V/V)", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("cs_amplifier_vtc.png", dpi=200)
    plt.show()

    print(f"Cutoff -> Saturation transition : V_in = {V_TH:.2f} V, V_out = {VDD:.2f} V")
    print(f"Saturation -> Triode boundary  : V_in = {vin_edge:.2f} V, V_out = {vout_edge:.2f} V")
    print(f"Peak Small-Signal Gain (A_v)   : {av_peak:.2f} V/V at V_in = {vin_q:.2f} V, V_out = {vout_q:.2f} V")


if __name__ == "__main__":
    plot_cs_vtc()