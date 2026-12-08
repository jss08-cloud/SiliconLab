import numpy as np
import matplotlib.pyplot as plt
from mosfet_dc import nmos_drain_current, V_TH, LAMBDA, MU_N_COX, W_OVER_L


def extract_small_signal_params(v_gs, v_ds, delta=1e-4):
    """
    Numerically extract small-signal g_m, r_o, and intrinsic gain (g_m * r_o)
    using central finite differences around the DC operating point (v_gs, v_ds).
    """
    # 1. Transconductance: g_m = dI_D / dV_GS (at constant V_DS)
    id_gs_plus = nmos_drain_current(v_gs + delta, v_ds)
    id_gs_minus = nmos_drain_current(v_gs - delta, v_ds)
    g_m = (id_gs_plus - id_gs_minus) / (2 * delta)

    # 2. Output Conductance & Resistance: g_ds = dI_D / dV_DS, r_o = 1 / g_ds
    id_ds_plus = nmos_drain_current(v_gs, v_ds + delta)
    id_ds_minus = nmos_drain_current(v_gs, v_ds - delta)
    g_ds = (id_ds_plus - id_ds_minus) / (2 * delta)

    r_o = 1.0 / g_ds if g_ds > 1e-12 else np.inf
    intrinsic_gain = g_m * r_o if np.isfinite(r_o) else np.inf

    return g_m, r_o, intrinsic_gain


def plot_small_signal_metrics():
    v_gs_sweep = np.linspace(0.6, 2.4, 200)
    v_ds_fixed = 2.0  # Keep device biased in saturation (V_DS > V_GS - V_TH)

    gm_ms = []
    ro_kohm = []
    gain_vv = []

    for v_gs in v_gs_sweep:
        gm, ro, a0 = extract_small_signal_params(v_gs, v_ds_fixed)
        gm_ms.append(gm * 1e3)       # Convert A/V to mS (mA/V)
        ro_kohm.append(ro / 1e3)     # Convert Ohms to kOhms
        gain_vv.append(a0)           # Dimensionless V/V

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.5), sharex=True)

    # Subplot 1: Transconductance gm vs V_GS
    axes[0].plot(v_gs_sweep, gm_ms, color="#1f77b4", linewidth=2.2)
    axes[0].set_ylabel("$g_m$ (mS)", fontsize=11)
    axes[0].set_title(f"SiliconLab Module 2: Small-Signal Parameter Extraction ($V_{{DS}} = {v_ds_fixed}$ V)", fontsize=12)
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # Subplot 2: Output Resistance ro vs V_GS
    axes[1].plot(v_gs_sweep, ro_kohm, color="#d62728", linewidth=2.2)
    axes[1].set_ylabel("$r_o$ (k$\\Omega$)", fontsize=11)
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # Subplot 3: Intrinsic Gain gm*ro vs V_GS
    axes[2].plot(v_gs_sweep, gain_vv, color="#2ca02c", linewidth=2.2)
    axes[2].set_ylabel("Intrinsic Gain $g_m r_o$ (V/V)", fontsize=11)
    axes[2].set_xlabel("Gate-to-Source Bias Voltage $V_{GS}$ (V)", fontsize=11)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("nmos_small_signal.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    # Verify numerical extraction against textbook analytical formulas at V_GS=1.5V, V_DS=2.0V
    v_gs_test, v_ds_test = 1.5, 2.0
    gm_num, ro_num, a0_num = extract_small_signal_params(v_gs_test, v_ds_test)

    # Analytical saturation checks:
    # g_m = mu_n * C_ox * (W/L) * (V_GS - V_TH) * (1 + lambda * V_DS)
    v_ov = v_gs_test - V_TH
    gm_exact = MU_N_COX * W_OVER_L * v_ov * (1 + LAMBDA * v_ds_test)
    # r_o = 1 / (0.5 * mu_n * C_ox * (W/L) * V_OV^2 * lambda)
    ro_exact = 1.0 / (0.5 * MU_N_COX * W_OVER_L * (v_ov ** 2) * LAMBDA)

    print(f"Bias Point: V_GS = {v_gs_test} V, V_DS = {v_ds_test} V")
    print(f"g_m : Numerical = {gm_num*1e3:.4f} mS | Analytical = {gm_exact*1e3:.4f} mS")
    print(f"r_o : Numerical = {ro_num/1e3:.2f} kOhm | Analytical = {ro_exact/1e3:.2f} kOhm")
    print(f"Intrinsic Gain (g_m * r_o): {a0_num:.2f} V/V")

    plot_small_signal_metrics()