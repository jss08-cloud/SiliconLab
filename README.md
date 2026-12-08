# SiliconLab: Python-Based MOSFET Device & Analog Circuit Modeling Engine

**SiliconLab** is an Electronic Design Automation (EDA) and compact semiconductor modeling toolkit built in Python. It implements analytical NMOS device physics, numerical small-signal parameter extraction, non-linear Common-Source amplifier load-line analysis, and SPICE Level-1 cross-validation.

---

## Core Modules & Architecture

| Module                         | File                | Engineering Capability                                                                                                                                                                                                                |
| :----------------------------- | :------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **1. Compact DC Device Model** | `mosfet_dc.py`      | Evaluates NMOS $I_D\text{–}V_{DS}$ characteristics across **Cutoff**, **Triode**, and **Saturation** regimes including channel-length modulation ($\lambda$) and pinch-off boundary tracking ($V_{DS,\text{sat}} = V_{GS} - V_{th}$). |
| **2. Small-Signal Extractor**  | `small_signal.py`   | Computes central finite-difference derivatives to extract transconductance ($g_m = \partial I_D/\partial V_{GS}$), output resistance ($r_o = (\partial I_D/\partial V_{DS})^{-1}$), and intrinsic gain ($A_0 = g_m r_o$).             |
| **3. Common-Source Amplifier** | `cs_amplifier.py`   | Solves KCL ($I_D(V_{in}, V_{out}) = (V_{DD}-V_{out})/R_D$) via bisection to generate the Voltage Transfer Characteristic (VTC), inverting gain $A_v = dV_{out}/dV_{in}$, and triode clipping boundaries.                              |
| **4. SPICE Cross-Validation**  | `spice_validate.py` | Generates automated Level-1 SPICE netlists (`nmos_char.cir`), benchmarks analytical currents against SPICE simulation data, and quantifies RMSE and relative error (`< 1%`).                                                          |

---

## Simulation Results

### 1. NMOS Output Characteristics & Pinch-Off Locus (`mosfet_dc.py`)

![NMOS Id-Vds Characteristics](nmos_id_vds.png)

### 2. Small-Signal Parameter Extraction (`small_signal.py`)

_Verified at $V_{GS} = 1.5\text{ V}, V*{DS} = 2.0\text{ V}$: $g_m = 2.2000\text{ mS}$, $r_o = 20.00\text{ k}\Omega$, Intrinsic Gain $g_m r_o = 44.00\text{ V/V}$.*
![Small Signal Extraction](nmos_small_signal.png)

### 3. Common-Source Amplifier VTC & Voltage Gain (`cs_amplifier.py`)

![Common Source VTC](cs_amplifier_vtc.png)

### 4. Analytical vs. SPICE Level-1 Validation (`spice_validate.py`)

![SPICE Validation](spice_validation.png)

---

## Quick Start

```bash
pip install numpy matplotlib
python mosfet_dc.py
python small_signal.py
python cs_amplifier.py
python spice_validate.py
```
