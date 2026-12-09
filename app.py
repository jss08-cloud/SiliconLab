import streamlit as st
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from mosfet_dc import nmos_drain_current
from spice_validate import run_or_simulate_spice

st.set_page_config(page_title="SiliconLab | Semiconductor EDA Studio", page_icon="⚡", layout="wide")

st.markdown("""
<style>
    .stApp { background-color: #0b0f19; color: #e2e8f0; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #131b2e 0%, #1a243d 100%);
        border: 1px solid #2d3b59;
        padding: 14px 18px;
        border-radius: 10px;
    }
    div[data-testid="stSidebar"] { background-color: #0f1524; border-right: 1px solid #1e293b; }
</style>
""", unsafe_allow_html=True)

st.title("⚡ SiliconLab: Interactive Semiconductor & Analog EDA Studio")
st.caption("Real-time NMOS Compact Device Modeling • Small-Signal Extraction • Common-Source Amplifier VTC • SPICE Cross-Validation")

st.sidebar.header("1. Process & Geometry")
w_over_l = st.sidebar.slider("Aspect Ratio (W/L)", 1.0, 50.0, 10.0, 1.0)
v_th = st.sidebar.slider("Threshold Voltage V_th (V)", 0.20, 1.20, 0.50, 0.05)
lam = st.sidebar.slider("Channel-Length Modulation λ (1/V)", 0.00, 0.20, 0.05, 0.01)

st.sidebar.header("2. Q-Point & Load Network")
vgs_bias = st.sidebar.slider("Gate-Source Bias V_GS (V)", 0.50, 2.50, 1.50, 0.05)
vds_bias = st.sidebar.slider("Drain-Source Bias V_DS (V)", 0.20, 3.30, 2.00, 0.05)
r_d_kohm = st.sidebar.slider("Drain Load Resistor R_D (kΩ)", 0.5, 10.0, 2.0, 0.5)

mu_cox = 200e-6
delta = 1e-4

id_op = nmos_drain_current(vgs_bias, vds_bias, mu_cox, w_over_l, v_th, lam)
gm = (nmos_drain_current(vgs_bias + delta, vds_bias, mu_cox, w_over_l, v_th, lam) -
      nmos_drain_current(vgs_bias - delta, vds_bias, mu_cox, w_over_l, v_th, lam)) / (2 * delta)
gds = (nmos_drain_current(vgs_bias, vds_bias + delta, mu_cox, w_over_l, v_th, lam) -
       nmos_drain_current(vgs_bias, vds_bias - delta, mu_cox, w_over_l, v_th, lam)) / (2 * delta)
ro = 1.0 / gds if gds > 1e-12 else np.inf
a0 = gm * ro if np.isfinite(ro) else np.inf

c1, c2, c3, c4 = st.columns(4)
c1.metric("Drain Current (I_D)", f"{id_op*1e3:.3f} mA")
c2.metric("Transconductance (g_m)", f"{gm*1e3:.3f} mS")
c3.metric("Output Resistance (r_o)", f"{ro/1e3:.1f} kΩ" if np.isfinite(ro) else "∞")
c4.metric("Intrinsic Gain (g_m · r_o)", f"{a0:.1f} V/V" if np.isfinite(a0) else "∞")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Animated DC Characteristics (I_D–V_DS)",
    "2. Small-Signal Extraction (g_m, r_o, A_0)",
    "3. Common-Source Amplifier VTC & Gain",
    "4. SPICE Level-1 Validation"
])

with tab1:
    st.subheader("Interactive & Animated NMOS Output Family (Click ▶ Play Sweep)")
    vds_sweep = np.linspace(0, 3.3, 160)
    vgs_family = [0.8, 1.2, 1.6, 2.0, 2.4]
    colors = ["#38bdf8", "#fbbf24", "#34d399", "#f87171", "#c084fc"]

    anim_vgs = np.round(np.linspace(0.6, 2.5, 25), 2)
    frames = []
    for vg_step in anim_vgs:
        id_anim = [nmos_drain_current(vg_step, vd, mu_cox, w_over_l, v_th, lam) * 1e3 for vd in vds_sweep]
        v_sat = max(0.0, min(3.3, vg_step - v_th))
        id_sat = nmos_drain_current(vg_step, v_sat, mu_cox, w_over_l, v_th, lam) * 1e3
        frames.append(go.Frame(
            data=[
                go.Scatter(x=vds_sweep, y=id_anim, mode="lines", line=dict(color="#00f5d4", width=4), name=f"Live Sweep V_GS={vg_step:.2f}V"),
                go.Scatter(x=[v_sat], y=[id_sat], mode="markers", marker=dict(color="#ff006e", size=12, symbol="diamond"), name="Pinch-Off Point")
            ],
            name=f"{vg_step:.2f}V"
        ))

    init_vg = anim_vgs[0]
    init_id = [nmos_drain_current(init_vg, vd, mu_cox, w_over_l, v_th, lam) * 1e3 for vd in vds_sweep]
    init_vsat = max(0.0, init_vg - v_th)
    init_idsat = nmos_drain_current(init_vg, init_vsat, mu_cox, w_over_l, v_th, lam) * 1e3

    fig1 = go.Figure(
        data=[
            go.Scatter(x=vds_sweep, y=init_id, mode="lines", line=dict(color="#00f5d4", width=4), name="Active Animated Curve"),
            go.Scatter(x=[init_vsat], y=[init_idsat], mode="markers", marker=dict(color="#ff006e", size=12, symbol="diamond"), name="Pinch-Off Boundary")
        ],
        frames=frames
    )

    for vg, col in zip(vgs_family, colors):
        ids_ref = [nmos_drain_current(vg, vd, mu_cox, w_over_l, v_th, lam) * 1e3 for vd in vds_sweep]
        fig1.add_trace(go.Scatter(x=vds_sweep, y=ids_ref, mode="lines", line=dict(color=col, width=1.5, dash="dot"), name=f"Ref V_GS={vg:.1f}V"))

    fig1.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f19",
        plot_bgcolor="#111827",
        height=500,
        xaxis_title="Drain-to-Source Voltage V_DS (V)",
        yaxis_title="Drain Current I_D (mA)",
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.02, y=1.13,
            buttons=[
                dict(label="▶ Play Gate Sweep", method="animate", args=[None, {"frame": {"duration": 80, "redraw": True}, "fromcurrent": True}]),
                dict(label="⏸ Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}])
            ]
        )],
        sliders=[dict(
            active=0,
            currentvalue={"prefix": "Animated Gate Voltage V_GS = "},
            pad={"t": 40},
            steps=[dict(method="animate", args=[[f"{vg:.2f}V"], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}], label=f"{vg:.1f}V") for vg in anim_vgs]
        )]
    )
    st.plotly_chart(fig1, use_container_width=True)

with tab2:
    st.subheader(f"Small-Signal Extraction Across Gate Overdrive (V_DS = {vds_bias:.2f} V)")
    vgs_scan = np.linspace(v_th + 0.08, 2.5, 160)
    gm_arr, ro_arr, a0_arr = [], [], []
    for vg in vgs_scan:
        g_m = (nmos_drain_current(vg + delta, vds_bias, mu_cox, w_over_l, v_th, lam) -
               nmos_drain_current(vg - delta, vds_bias, mu_cox, w_over_l, v_th, lam)) / (2 * delta)
        g_ds = (nmos_drain_current(vg, vds_bias + delta, mu_cox, w_over_l, v_th, lam) -
                nmos_drain_current(vg, vds_bias - delta, mu_cox, w_over_l, v_th, lam)) / (2 * delta)
        r_out = 1.0 / g_ds if g_ds > 1e-12 else np.nan
        gm_arr.append(g_m * 1e3)
        ro_arr.append(r_out / 1e3)
        a0_arr.append(g_m * r_out)

    fig2 = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                         subplot_titles=("Transconductance g_m (mS)", "Output Resistance r_o (kΩ)", "Intrinsic Gain g_m · r_o (V/V)"))
    fig2.add_trace(go.Scatter(x=vgs_scan, y=gm_arr, line=dict(color="#38bdf8", width=3), name="g_m (mS)"), row=1, col=1)
    fig2.add_trace(go.Scatter(x=vgs_scan, y=ro_arr, line=dict(color="#f87171", width=3), name="r_o (kΩ)"), row=2, col=1)
    fig2.add_trace(go.Scatter(x=vgs_scan, y=a0_arr, line=dict(color="#34d399", width=3), name="g_m·r_o (V/V)"), row=3, col=1)
    fig2.update_layout(template="plotly_dark", paper_bgcolor="#0b0f19", plot_bgcolor="#111827", height=620, showlegend=False)
    fig2.update_xaxes(title_text="Gate-to-Source Bias V_GS (V)", row=3, col=1)
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    st.subheader(f"Common-Source Amplifier VTC & Inverting Gain (V_DD = 3.3 V, R_D = {r_d_kohm:.1f} kΩ)")
    v_dd = 3.3
    r_d = r_d_kohm * 1e3
    vin_sweep = np.linspace(0, v_dd, 250)
    vout_sweep = []
    for vin in vin_sweep:
        if vin <= v_th:
            vout_sweep.append(v_dd)
        else:
            lo, hi = 0.0, v_dd
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                f = nmos_drain_current(vin, mid, mu_cox, w_over_l, v_th, lam) - (v_dd - mid) / r_d
                if f < 0:
                    lo = mid
                else:
                    hi = mid
            vout_sweep.append(0.5 * (lo + hi))
    vout_sweep = np.array(vout_sweep)
    gain_av = np.gradient(vout_sweep, vin_sweep)

    fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                         subplot_titles=("Voltage Transfer Characteristic (V_out vs V_in)", "Small-Signal Voltage Gain A_v = dV_out / dV_in (V/V)"))
    fig3.add_trace(go.Scatter(x=vin_sweep, y=vout_sweep, line=dict(color="#38bdf8", width=3), name="V_out (V)"), row=1, col=1)
    fig3.add_trace(go.Scatter(x=vin_sweep, y=np.maximum(0, vin_sweep - v_th), line=dict(color="#94a3b8", dash="dash"), name="Pinch-Off (V_in - V_th)"), row=1, col=1)
    fig3.add_trace(go.Scatter(x=vin_sweep, y=gain_av, line=dict(color="#f43f5e", width=3), name="Gain A_v"), row=2, col=1)
    fig3.update_layout(template="plotly_dark", paper_bgcolor="#0b0f19", plot_bgcolor="#111827", height=580)
    fig3.update_xaxes(title_text="Input Gate Voltage V_in (V)", row=2, col=1)
    st.plotly_chart(fig3, use_container_width=True)

with tab4:
    st.subheader("Analytical Compact Model vs. SPICE Level-1 Benchmark")
    vds_grid = np.linspace(0.05, 3.0, 60)
    vds_sp, id_sp, sp_label = run_or_simulate_spice(vds_grid, v_gs=1.8)
    id_ana = np.array([nmos_drain_current(1.8, vd) for vd in vds_sp])
    rel_err = np.mean(np.abs(id_ana - id_sp) / np.maximum(id_sp, 1e-9)) * 100.0

    st.info(f"Benchmark Source: **{sp_label}** | Mean Relative Modeling Error: **{rel_err:.2f}%**")
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=vds_sp, y=id_ana * 1e3, mode="lines", line=dict(color="#00f5d4", width=3), name="SiliconLab Analytical"))
    fig4.add_trace(go.Scatter(x=vds_sp, y=id_sp * 1e3, mode="markers", marker=dict(color="#ff006e", size=7), name=sp_label))
    fig4.update_layout(template="plotly_dark", paper_bgcolor="#0b0f19", plot_bgcolor="#111827", height=460,
                       xaxis_title="Drain-to-Source Voltage V_DS (V)", yaxis_title="Drain Current I_D (mA)")
    st.plotly_chart(fig4, use_container_width=True)