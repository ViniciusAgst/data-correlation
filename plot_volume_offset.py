import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from scipy.signal import correlate

# Caminho dos arquivos CSV
FILE_DEVICE = "../dispositivo/18.06 - Amostra 3.csv" #Arquivo CSV do dispositivo
FILE_REF = "../powerlab/18.06 - Amostra 3.csv" #Aqui entra o arquivo convertido do PowerLab

#Config das colunas
DEVICE_TIME_COL = "timestamp"
DEVICE_VOLUME_COL = "volume"

REF_TIME_COL = "timestamp"
REF_VOLUME_COL = "volume"

#Aplicar Calibração
APPLY_GAIN = False
APPLY_OFFSET = False

#Frequencia de amostragem e intervalo de tempo
FS = 100.0
DT = 1.0 / FS

#Tempo antes e depois do centro para plotagem pra esxtrair o minuto central
ANTES_CENTRO = 30
DEPOIS_CENTRO = 30

device = pd.read_csv(FILE_DEVICE, sep=";")
ref = pd.read_csv(FILE_REF, sep=",")

device["time_s"] = device[DEVICE_TIME_COL] / 1_000_000.0
ref["time_s"] = ref[REF_TIME_COL]

device["time_s"] -= device["time_s"].iloc[0]
ref["time_s"] -= ref["time_s"].iloc[0]

device = device.dropna(subset=[DEVICE_VOLUME_COL]).copy()
ref = ref.dropna(subset=[REF_VOLUME_COL]).copy()

t_min = max(
    device["time_s"].min(),
    ref["time_s"].min()
)

t_max = min(
    device["time_s"].max(),
    ref["time_s"].max()
)

tempo_comum = np.arange(
    t_min,
    t_max,
    DT
)

interp_dev = interp1d(
    device["time_s"],
    device[DEVICE_VOLUME_COL],
    bounds_error=False,
    fill_value=np.nan
)

interp_ref = interp1d(
    ref["time_s"],
    ref[REF_VOLUME_COL],
    bounds_error=False,
    fill_value=np.nan
)

sig_dev = interp_dev(tempo_comum)
sig_ref = interp_ref(tempo_comum)

mask = (
    ~np.isnan(sig_dev)
    &
    ~np.isnan(sig_ref)
)

sig_dev = sig_dev[mask]
sig_ref = sig_ref[mask]

tempo_sync = tempo_comum[mask]

s1 = (
    sig_dev - np.mean(sig_dev)
) / np.std(sig_dev)

s2 = (
    sig_ref - np.mean(sig_ref)
) / np.std(sig_ref)

corr = correlate(
    s1,
    s2,
    mode="full"
)

lags = np.arange(
    -len(s2) + 1,
    len(s1)
)

lag = lags[np.argmax(corr)]

delay = lag * DT

print(f"Delay encontrado: {delay:.4f} s")

ref["time_corr"] = ref["time_s"] + delay

interp_ref_sync = interp1d(
    ref["time_corr"],
    ref[REF_VOLUME_COL],
    bounds_error=False,
    fill_value=np.nan
)

sig_ref_sync = interp_ref_sync(tempo_comum)

mask = (
    ~np.isnan(sig_dev)
    &
    ~np.isnan(sig_ref_sync)
)

tempo_final = tempo_comum[mask]

vol_device = sig_dev[mask]
vol_ref = sig_ref_sync[mask]

ganho, offset = np.polyfit(
    vol_device,
    vol_ref,
    1
)

print()
print("========== CALIBRAÇÃO ==========")
print(f"Ganho  = {ganho:.6f}")
print(f"Offset = {offset:.6f} L")
print("================================")

vol_device_cal = (
    (ganho if APPLY_GAIN else 1) * vol_device
    + (offset if APPLY_OFFSET else 0)
)

duracao_total = (
    tempo_final[-1]
    - tempo_final[0]
)

tempo_central = (
    tempo_final[0]
    + duracao_total / 2
)

inicio_janela = (
    tempo_central
    - ANTES_CENTRO
)

fim_janela = (
    tempo_central
    + DEPOIS_CENTRO
)

mask_central = (
    (tempo_final >= inicio_janela)
    &
    (tempo_final <= fim_janela)
)

tempo_plot = tempo_final[mask_central]

vol_device_plot = vol_device[mask_central]
vol_device_cal_plot = vol_device_cal[mask_central]
vol_ref_plot = vol_ref[mask_central]

vol_media = (
    vol_device_cal_plot
    + vol_ref_plot
) / 2

corrcoef = np.corrcoef(
    vol_device_cal_plot,
    vol_ref_plot
)[0, 1]

rmse = np.sqrt(
    np.mean(
        (
            vol_device_cal_plot
            - vol_ref_plot
        ) ** 2
    )
)

bias = np.mean(
    vol_device_cal_plot
    - vol_ref_plot
)

print()
print("========== RESULTADOS ==========")
print(f"Correlação = {corrcoef:.4f}")
print(f"RMSE       = {rmse:.4f} L")
print(f"Bias       = {bias:.4f} L")
print("================================")

media_ba = (
    vol_device_cal_plot
    + vol_ref_plot
) / 2

diferenca_ba = (
    vol_device_cal_plot
    - vol_ref_plot
)

bias_ba = np.mean(
    diferenca_ba
)

std_ba = np.std(
    diferenca_ba,
    ddof=1
)

loa_sup = (
    bias_ba
    + 1.96 * std_ba
)

loa_inf = (
    bias_ba
    - 1.96 * std_ba
)

print()
print("========== BLAND-ALTMAN ==========")
print(f"Bias      = {bias_ba:.4f} L")
print(f"DP        = {std_ba:.4f} L")
print(f"LoA Sup   = {loa_sup:.4f} L")
print(f"LoA Inf   = {loa_inf:.4f} L")
print("==================================")

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=(16, 12)
)

ax1.plot(
    tempo_plot,
    vol_device_cal_plot,
    linewidth=2,
    label="Dispositivo"
)

ax1.plot(
    tempo_plot,
    vol_ref_plot,
    linewidth=2,
    label="Referência"
)

ax1.set_title(
    f"Volumes sincronizados e calibrados\n"
    f"r={corrcoef:.4f} | "
    f"RMSE={rmse:.4f} L | "
    f"Bias={bias:.4f} L"
)

ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Volume (L)")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.scatter(
    media_ba,
    diferenca_ba,
    alpha=0.5,
    s=10
)

ax2.axhline(
    bias_ba,
    linestyle="--",
    linewidth=2,
    label=f"Bias = {bias_ba:.4f} L"
)

ax2.axhline(
    loa_sup,
    linestyle="--",
    linewidth=2,
    label=f"+1.96σ = {loa_sup:.4f} L"
)

ax2.axhline(
    loa_inf,
    linestyle="--",
    linewidth=2,
    label=f"-1.96σ = {loa_inf:.4f} L"
)

ax2.set_title(
    "Bland-Altman após calibração"
)

ax2.set_xlabel(
    "Média dos volumes (L)"
)

ax2.set_ylabel(
    "Diferença (Calibrado - Referência) [L]"
)

ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()
