import streamlit as st
import numpy as np
import pandas as pd
from scipy import stats
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import seaborn as sns

# Konfigurasi awal untuk matplotlib dan seaborn
plt.rcParams['font.family'] = 'Meiryo'
sns.set_theme(style="whitegrid")

# Judul aplikasi
st.title("📊 確率分布と数理モデルのインタラクティブな実験")
st.sidebar.title("🎛️ 設定パネル")

st.markdown("""
このアプリでは、確率分布や数学モデルの動作をインタラクティブに視覚化することができます。\n
以下のスライダーを使ってパラメータを変更し、グラフの変化を楽しみながら学びましょう。
""")

# Fungsi untuk memisahkan bagian
def section_splitter(title):
    st.markdown("---")
    st.header(title)

# ==============================================================================
# Bagian 1: Distribusi Probabilitas
# ==============================================================================
section_splitter("⚙️ 確率分布の視覚化")

# --- Distribusi Normal ---
st.subheader("🌟 正規分布（Normal Distribution）")
st.markdown("期待値 (μ) と 分散 (σ²) を調整して、確率密度関数 (PDF) の変化を確認できます。")

mu = st.sidebar.slider('正規分布の期待値 (μ)', min_value=-5.0, max_value=5.0, step=0.1, value=0.0)
variance = st.sidebar.slider('正規分布の分散 (σ²)', min_value=0.1, max_value=5.0, step=0.1, value=1.0)
sigma_std = np.sqrt(variance)

# Data untuk distribusi Normal
x_normal = np.linspace(-10, 10, 500)
y_normal = stats.norm.pdf(x_normal, mu, sigma_std)

# Visualisasi
fig_normal, ax = plt.subplots()
ax.plot(x_normal, y_normal, label=f'μ={mu}, σ²={variance} (σ={sigma_std:.2f})', color='#1f77b4', lw=2)
ax.fill_between(x_normal, y_normal, alpha=0.2, color='#1f77b4')
ax.set_title('正規分布 - 確率密度関数 (PDF)', fontsize=14)
ax.set_xlabel('x')
ax.set_ylabel('PDF 値')
ax.legend()
st.pyplot(fig_normal)

# --- Distribusi Poisson ---
st.subheader("🌟 ポアソン分布（Poisson Distribution）")
st.markdown("λ（平均数）を変更して、ポアソン分布の形状を探ります。")

lambda_poisson = st.sidebar.slider('ポアソン分布の期待値 (λ)', min_value=1, max_value=30, step=1, value=10)
x_poisson = np.arange(0, 30)
y_poisson = stats.poisson.pmf(x_poisson, lambda_poisson)

# Visualisasi
fig_poisson, ax = plt.subplots()
ax.bar(x_poisson, y_poisson, color='#00A968', alpha=0.7, label=f'λ={lambda_poisson}')
ax.set_title('ポアソン分布 - 確率質量関数 (PMF)', fontsize=14)
ax.set_xlabel('x (イベント数)')
ax.set_ylabel('確率')
ax.legend()
st.pyplot(fig_poisson)

# ==============================================================================
# Bagian 2: SIR Model
# ==============================================================================
section_splitter("🧪 数理モデルのシミュレーション - SIRモデル")

st.markdown("""
SIRモデル（Susceptible-Infectious-Recovered）は流行モデルの基本的な形です。以下のスライダーを使用して、
R₀（基本再生産数）や回復率（γ）を調整しシミュレーション結果を可視化します。
""")

# Parameter untuk SIR
r0 = st.sidebar.slider('基本再生産数 (R₀)', min_value=1.0, max_value=5.0, step=0.1, value=2.0)
recovery_days = st.sidebar.slider('回復日数 (Recovery Days)', min_value=1, max_value=20, step=1, value=14)
gamma = 1 / recovery_days  # Recovery rate
beta = r0 * gamma          # Infection rate

# Kondisi awal SIR model
S0, I0, R0 = 999, 1, 0
T = 200  # Durasi simulasi (hari)

# Fungsi SIR
def SIR(t, y):
    S, I, R = y
    dSdt = -beta * S * I
    dIdt = beta * S * I - gamma * I
    dRdt = gamma * I
    return [dSdt, dIdt, dRdt]

# Solusi analitik
solution = solve_ivp(
    SIR,
    t_span=[0, T],
    y0=[S0, I0, R0],
    t_eval=np.linspace(0, T, T),
)

# Visualisasi hasil SIR model
fig_sir = plt.figure(figsize=(8, 5))
plt.plot(solution.t, solution.y[0], label="Susceptible (S)", color="#1f77b4", linewidth=2)
plt.plot(solution.t, solution.y[1], label="Infectious (I)", color="#d62728", linewidth=2)
plt.plot(solution.t, solution.y[2], label="Recovered (R)", color="#2ca02c", linewidth=2)
plt.title('SIRモデル - 感染症シミュレーション', fontsize=16)
plt.xlabel('日数', fontsize=12)
plt.ylabel('人口', fontsize=12)
plt.legend(fontsize=10)
plt.grid(alpha=0.3)
st.pyplot(fig_sir)

# --- Data Table ---
st.subheader("📊 数値の確認")
df_sir = pd.DataFrame({
    'Day': solution.t,
    'Susceptible': solution.y[0],
    'Infectious': solution.y[1],
    'Recovered': solution.y[2]
})
st.write(df_sir.head(20))  # Tampilkan 20 baris pertama

# ==============================================================================
# Penutup
# ==============================================================================
section_splitter("🎉 結論")

st.markdown("""
本アプリケーションを使用して、確率分布や数理モデルがどのように機能するかを直感的に理解することができます。\n
ぜひ引き続き条件を変更して、モデルの変化を体感してください！
""")