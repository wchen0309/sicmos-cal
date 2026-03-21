import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title='SiC MOS 结温快速估算', layout='wide')

st.markdown('''
<style>
.block-container {padding-top: 1.0rem; padding-bottom: 1.2rem; max-width: 1500px;}
.section-card {border: 1px solid #e8eaee; border-radius: 14px; padding: 14px 16px 10px 16px; background: white; box-shadow: 0 1px 4px rgba(0,0,0,0.04); margin-bottom: 14px;}
.big-metric {border: 2px solid #0f4c81; border-radius: 18px; padding: 12px 14px; background: #f7fbff; text-align: center; margin-bottom: 8px;}
.big-metric .label {font-size: 16px; color: #0f4c81; font-weight: 600; margin-bottom: 6px;}
.big-metric .value {font-size: 38px; color: #111827; font-weight: 800; line-height: 1.1;}
.small-note {font-size: 13px; color: #4b5563; line-height: 1.6;}
</style>
''', unsafe_allow_html=True)


def rds_on_vs_tj(tj_c, r25_mohm, r175_mohm, knee_c=50.0, tmax_c=175.0):
    r25 = r25_mohm / 1000.0
    r175 = r175_mohm / 1000.0
    if tj_c <= knee_c:
        return r25
    if tj_c >= tmax_c:
        return r175
    return r25 + (r175 - r25) * (tj_c - knee_c) / (tmax_c - knee_c)


def graphite_pad_rth(area_x_mm, area_y_mm, r_area_spec=0.042, contact_factor=3.0):
    area_cm2 = area_x_mm * area_y_mm / 100.0
    return r_area_spec / area_cm2 * contact_factor


def iterate_steady_state_tj(I, fs_khz, tw_c, r1, r2, r3,
                            r25_mohm, r175_mohm, eon_uj, eoff_uj,
                            deadtime_ns=0.0, vsd_v=3.5,
                            max_iter=80, tol=1e-4):
    fs = fs_khz * 1e3
    r_total = r1 + r2 + r3
    tj = tw_c
    for _ in range(max_iter):
        rds = rds_on_vs_tj(tj, r25_mohm, r175_mohm)
        p_cond = I * I * rds
        p_sw = fs * (eon_uj + eoff_uj) * 1e-6
        p_dead = 2.0 * I * vsd_v * deadtime_ns * 1e-9 * fs
        p_total = p_cond + p_sw + p_dead
        tj_new = tw_c + p_total * r_total
        if abs(tj_new - tj) < tol:
            tj = tj_new
            break
        tj = tj_new
    rds = rds_on_vs_tj(tj, r25_mohm, r175_mohm)
    p_cond = I * I * rds
    p_sw = fs * (eon_uj + eoff_uj) * 1e-6
    p_dead = 2.0 * I * vsd_v * deadtime_ns * 1e-9 * fs
    p_total = p_cond + p_sw + p_dead
    tc = tw_c + p_total * (r2 + r3)
    return {
        'Tj': tj,
        'Tc': tc,
        'Rds_on_ohm': rds,
        'P_cond': p_cond,
        'P_sw': p_sw,
        'P_dead': p_dead,
        'P_total': p_total,
        'R_total': r1 + r2 + r3,
    }


def simulate_cauer(p_total, t, tw, r1, c1, r2, c2, r3, c3):
    t1 = np.zeros_like(t) + tw
    t2 = np.zeros_like(t) + tw
    t3 = np.zeros_like(t) + tw
    dt = t[1] - t[0]
    for k in range(1, len(t)):
        d1 = (p_total - (t1[k-1] - t2[k-1]) / r1) / c1
        d2 = (((t1[k-1] - t2[k-1]) / r1) - ((t2[k-1] - t3[k-1]) / r2)) / c2
        d3 = (((t2[k-1] - t3[k-1]) / r2) - ((t3[k-1] - tw) / r3)) / c3
        t1[k] = t1[k-1] + d1 * dt
        t2[k] = t2[k-1] + d2 * dt
        t3[k] = t3[k-1] + d3 * dt
    return t1, t2, t3


def eval_case(case_i, case_tw, fs_khz, r1, r2, r3, r25_mohm, r175_mohm, eon_uj, eoff_uj, deadtime_ns, vsd_v):
    return iterate_steady_state_tj(case_i, fs_khz, case_tw, r1, r2, r3, r25_mohm, r175_mohm, eon_uj, eoff_uj, deadtime_ns, vsd_v)['Tj']


st.title('SiC MOS 结温快速估算')
st.caption('损耗按 Infineon 常用简化思路处理：Pavg = I²·Rds_on(Tj) + fs·(Eon+Eoff) + 2·I·Vsd·td·fs。热路采用三层 Cauer。')

left, right = st.columns([1, 1], gap='medium')

with left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('电气与损耗参数')
    c1, c2 = st.columns(2)
    with c1:
        I = st.number_input('电流 I (A)', min_value=0.0, value=15.0, step=1.0)
        fs_khz = st.number_input('开关频率 fs (kHz)', min_value=0.0, value=10.0, step=1.0)
        tw_c = st.number_input('冷却水温 Tw (°C)', value=20.0, step=1.0)
        sim_time = st.number_input('仿真时间 (s)', min_value=0.1, value=20.0, step=0.5)
    with c2:
        r25_mohm = st.number_input('Rds_on@≤50°C (mΩ)', min_value=0.1, value=47.0, step=1.0)
        r175_mohm = st.number_input('Rds_on@175°C (mΩ)', min_value=0.1, value=60.0, step=1.0)
        eon_uj = st.number_input('Eon (μJ)', min_value=0.0, value=407.6, step=10.0, format='%.1f')
        eoff_uj = st.number_input('Eoff (μJ)', min_value=0.0, value=43.1, step=10.0, format='%.1f')
        deadtime_ns = st.number_input('死区时间 td (ns)', min_value=0.0, value=0.0, step=50.0)
        vsd_v = st.number_input('Vsd / 反向导通压降 (V)', min_value=0.0, value=3.5, step=0.1)
    st.markdown('<div class="small-note">导通损耗随结温迭代更新；若当前不考虑体二极管死区损耗，可令 td = 0。</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader('热阻与冷却参数')
    rcol1, rcol2 = st.columns(2)
    with rcol1:
        contact_x = st.number_input('散热接触长度 (mm)', min_value=1.0, value=32.4, step=0.1)
        contact_y = st.number_input('散热接触宽度 (mm)', min_value=1.0, value=13.3, step=0.1)
        r_area_spec = st.number_input('垫片规格热阻 (K·cm²/W)', min_value=1e-6, value=0.042, format='%.5f')
        contact_factor = st.number_input('接触修正系数', min_value=1.0, value=3.0, step=0.5)
    with rcol2:
        r1 = st.number_input('R1 = 结到壳 (K/W)', min_value=1e-6, value=0.91, format='%.5f')
        r2_auto = graphite_pad_rth(contact_x, contact_y, r_area_spec, contact_factor)
        st.number_input('R2 = 壳到凸台等效热阻 (K/W)', min_value=1e-6, value=float(r2_auto), format='%.5f', disabled=True)
        r3 = st.number_input('R3 = 凸台到水道等效热阻 (K/W)', min_value=1e-6, value=0.33, format='%.5f')
        c1_th = st.number_input('C1 (J/K)', min_value=1e-6, value=0.15, format='%.5f')
        c2_th = st.number_input('C2 (J/K)', min_value=1e-6, value=0.50, format='%.5f')
        c3_th = st.number_input('C3 (J/K)', min_value=1e-6, value=35.0, format='%.5f')
    st.markdown(f'<div class="small-note">R2 按接触面积自动折算：<b>{r2_auto:.5f} K/W</b>。默认组合 R1=0.91、R2≈0.029、R3=0.33 可复核 15A@20°C 与 15A@65°C 案例点。</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

res = iterate_steady_state_tj(I, fs_khz, tw_c, r1, r2_auto, r3, r25_mohm, r175_mohm, eon_uj, eoff_uj, deadtime_ns, vsd_v)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.markdown(f'''
<div class="big-metric">
    <div class="label">MOS 结温估计</div>
    <div class="value">{res['Tj']:.2f} °C</div>
</div>
''', unsafe_allow_html=True)

row1 = st.columns(4)
row1[0].metric('器件平均损耗', f"{res['P_total']:.2f} W")
row1[1].metric('导通损耗', f"{res['P_cond']:.2f} W")
row1[2].metric('开关损耗', f"{res['P_sw']:.2f} W")
row1[3].metric('死区损耗', f"{res['P_dead']:.2f} W")

row2 = st.columns(4)
row2[0].metric('壳温估计', f"{res['Tc']:.2f} °C")
row2[1].metric('Rds_on(Tj)', f"{res['Rds_on_ohm']*1000:.2f} mΩ")
row2[2].metric('总热阻 Rtotal', f"{res['R_total']:.5f} K/W")
row2[3].metric('R2 + R3', f"{(r2_auto+r3):.5f} K/W")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
info_col, img_col = st.columns([1.0, 1.45], gap='medium')
with info_col:
    st.markdown('''
**计算链路**

- 平均损耗：  
  **Pavg = I²·Rds_on(Tj) + fs·(Eon+Eoff) + 2·I·Vsd·td·fs**
- 稳态结温：  
  **Tj = Tw + Pavg·(R1+R2+R3)**
- 瞬态：  
  **Pavg → [R1,C1] → [R2,C2] → [R3,C3] → Tw**

当前页面只做项目级快速估算，重点是把损耗口径和热阻口径统一起来。''')
with img_col:
    img_path = Path(__file__).with_name('thermal_model_schematic.png')
    if img_path.exists():
        st.image(str(img_path), use_container_width=True, caption='损耗源与三层 RC 热网络示意')
    else:
        st.info('未找到 thermal_model_schematic.png，请将图片与脚本放在同一目录。')
st.markdown('</div>', unsafe_allow_html=True)

t = np.linspace(0, sim_time, 5000)
Tj_curve, Tc_curve, Tb_curve = simulate_cauer(res['P_total'], t, tw_c, r1, c1_th, r2_auto, c2_th, r3, c3_th)

plot_left, plot_right = st.columns(2, gap='medium')
with plot_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    fig1, ax1 = plt.subplots(figsize=(8.0, 4.0))
    ax1.plot(t, Tj_curve, label='结温 Tj')
    ax1.plot(t, Tc_curve, label='壳温 Tc')
    ax1.plot(t, Tb_curve, label='基座温度 Tb')
    ax1.axhline(tw_c, linestyle='--', label='水温 Tw')
    ax1.set_xlabel('时间 (s)')
    ax1.set_ylabel('温度 (°C)')
    ax1.set_title('瞬态温度响应')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    st.pyplot(fig1)
    st.markdown('</div>', unsafe_allow_html=True)

with plot_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    fig2, ax2 = plt.subplots(figsize=(8.0, 4.0))
    labels = ['导通', '开关', '死区']
    vals = [res['P_cond'], res['P_sw'], res['P_dead']]
    ax2.bar(labels, vals)
    ax2.set_ylabel('功率 (W)')
    ax2.set_title('平均损耗分解')
    ax2.grid(True, axis='y', alpha=0.3)
    fig2.tight_layout()
    st.pyplot(fig2)
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader('案例复核')
case_cols = st.columns(3)
case_map = [
    ('15A / 20°C', 15.0, 20.0),
    ('15A / 65°C', 15.0, 65.0),
    ('30A / 20°C', 30.0, 20.0),
]
for col, (label, ci, ctw) in zip(case_cols, case_map):
    tj_case = eval_case(ci, ctw, fs_khz, r1, r2_auto, r3, r25_mohm, r175_mohm, eon_uj, eoff_uj, deadtime_ns, vsd_v)
    col.metric(label, f'{tj_case:.1f} °C')
st.markdown('</div>', unsafe_allow_html=True)
