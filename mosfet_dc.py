import numpy as np
import matplotlib.pyplot as plt

# NMOS Technology & Geometry Parameters
MU_N_COX = 200e-6   # Process transconductance parameter (A/V^2)
W_OVER_L = 10.0     # Aspect ratio (W/L)
V_TH = 0.5          # Threshold voltage (V)
LAMBDA = 0.05       # Channel-length modulation parameter (1/V)


def nmos_drain_current(v_gs, v_ds, mu_cox=MU_N_COX, w_l=W_OVER_L, v_th=V_TH, lam=LAMBDA):
    """Calculate NMOS drain current I_D (in Amperes) for given V_GS and V_DS."""
    v_ov = v_gs - v_th  # Overdrive voltage

    # 1. Cutoff Region (V_GS <= V_TH)
    if v_ov <= 0:
        return 0.0

    # 2. Triode / Linear Region (V_DS < V_OV)
    if v_ds < v_ov:
        return mu_cox * w_l * ((v_ov * v_ds) - 0.5 * (v_ds ** 2)) * (1 + lam * v_ds)

    # 3. Saturation Region (V_DS >= V_OV)
    return 0.5 * mu_cox * w_l * (v_ov ** 2) * (1 + lam * v_ds)


def plot_iv_characteristics():
    v_ds_sweep = np.linspace(0, 3.0, 300)
    v_gs_values = [0.8, 1.2, 1.6, 2.0, 2.4]

    plt.figure(figsize=(9, 5.5))
    for v_gs in v_gs_values:
        i_d_ma = [nmos_drain_current(v_gs, v_ds) * 1e3 for v_ds in v_ds_sweep]
        plt.plot(v_ds_sweep, i_d_ma, linewidth=2, label=f"$V_{{GS}} = {v_gs:.1f}$ V")

        # Mark pinch-off boundary (V_DS = V_GS - V_TH)
        v_ds_sat = v_gs - V_TH
        if 0 < v_ds_sat <= 3.0:
            i_sat_ma = nmos_drain_current(v_gs, v_ds_sat) * 1e3
            plt.plot(v_ds_sat, i_sat_ma, "ko", markersize=5)

    plt.title("SiliconLab: NMOS $I_D - V_{DS}$ Output Characteristics (with Pinch-Off Locus)", fontsize=12)
    plt.xlabel("Drain-to-Source Voltage $V_{DS}$ (V)", fontsize=11)
    plt.ylabel("Drain Current $I_D$ (mA)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig("nmos_id_vds.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    test_id = nmos_drain_current(1.5, 2.0) * 1e3
    print(f"Test I_D at V_GS=1.5V, V_DS=2.0V: {test_id:.3f} mA (Expected: 1.100 mA)")
    plot_iv_characteristics()