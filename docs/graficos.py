"""Gera os dois gráficos do README. Uso (na raiz do projeto, depois de main_v05.py --prova-2026): python docs/graficos.py"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from empresa import NOME_BENCH, RegrasRH, resultados_semanais
from main_ml import carregar
from ml.amostras import FIM_2026, prova_2026

SURF, INK, INK2, MUTED, GRID, BASE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
AZUL, LARANJA = "#2a78d6", "#eb6834"  # slots 1 e 2 da paleta de referência (validados)
REGUA, LUNA = "Régua (regressão logística)", "Luna sem calendário + bloqueio de shorts"
saida = Path("docs")
saida.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK,
                     "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF})

# ---------- Figura 1: patrimônio em 2026
spot, fu, feats, rot = carregar(ate=FIM_2026)
sem = prova_2026()
btc = resultados_semanais(spot, [], "1h", RegrasRH(), sem)[0][NOME_BENCH]
s = pd.read_csv("relatorios/v0.5_semanas.csv", index_col=0, parse_dates=True)
curvas = pd.DataFrame({"Régua": s[REGUA].reindex(sem), "Luna + bloqueio": s[LUNA].reindex(sem), "BTC": btc})
inicio = pd.DataFrame({c: [100.0] for c in curvas}, index=[sem[0]])
eq = pd.concat([inicio, 100 * (1 + curvas).cumprod().set_index(curvas.index + pd.Timedelta("7D"))])

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
estilos = {"BTC": (MUTED, "--"), "Luna + bloqueio": (LARANJA, "-"), "Régua": (AZUL, "-")}
for nome, (cor, ls) in estilos.items():
    ax.plot(eq.index, eq[nome], color=cor, lw=2, ls=ls, label=nome, solid_capstyle="round")
    ax.annotate(f"{nome}  {eq[nome].iloc[-1] - 100:+.0f}%", (eq.index[-1], eq[nome].iloc[-1]),
                xytext=(8, 0), textcoords="offset points", va="center", color=INK, fontsize=10.5)
ax.axhline(100, color=BASE, lw=1)
ax.grid(axis="y", color=GRID, lw=0.8)
for lado in ("top", "right", "left"):
    ax.spines[lado].set_visible(False)
ax.set_xlim(eq.index[0], eq.index[-1] + pd.Timedelta("75D"))
ax.set_ylabel("Patrimônio (começo de 2026 = 100)")
ax.set_title("Prova final em 2026: 46 semanas nunca vistas por nenhum bot", loc="left", fontsize=13.5, color=INK, pad=24)
ax.text(0, 1.02, "Cada semana começa e termina em dólar; custos de 0,15% por lado incluídos",
        transform=ax.transAxes, color=INK2, fontsize=10.5)
ax.legend(frameon=False, loc="lower left", ncol=3)
fig.tight_layout()
fig.savefig(saida / "prova_2026_patrimonio.png")
plt.close(fig)

# ---------- Figura 2: Sharpe por janela (a instabilidade)
j = pd.read_csv("relatorios/v0.5_sharpe_janelas.csv", index_col=0)
janelas = ["2021", "2022", "2023", "2024 (B)", "2025 (B)", "2026"]
dados = pd.DataFrame({"Régua": j.loc[REGUA, janelas], "Luna + bloqueio": j.loc[LUNA, janelas]}).astype(float)
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=200)
x = np.arange(len(janelas))
w = 0.36
for k, (nome, cor) in enumerate((("Régua", AZUL), ("Luna + bloqueio", LARANJA))):
    xs = x + (k - 0.5) * (w + 0.02)
    ax.bar(xs, dados[nome], width=w, color=cor, label=nome, edgecolor=SURF, linewidth=2)
    for xi, v in zip(xs, dados[nome]):
        ax.text(xi, v + (0.06 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=9, color=INK2)
ax.axhline(0, color=BASE, lw=1)
ax.axvspan(-0.5, 2.5, color="#f0efec", zorder=0)
ax.text(1, ax.get_ylim()[1] * 0.92, "Treino (2021-2023)", ha="center", color=INK2, fontsize=10)
ax.text(3.5, ax.get_ylim()[1] * 0.92, "Amostra B", ha="center", color=INK2, fontsize=10)
ax.text(5, ax.get_ylim()[1] * 0.92, "Prova final", ha="center", color=INK2, fontsize=10)
ax.set_xticks(x, janelas)
ax.set_ylabel("Sharpe anual da janela")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for lado in ("top", "right", "left"):
    ax.spines[lado].set_visible(False)
ax.set_title("O que parecia bom na amostra B não se repetiu em 2026", loc="left", fontsize=13.5, color=INK, pad=24)
ax.text(0, 1.02, "Sharpe anual por janela; cada janela fica fora da escolha de parâmetros daquele período",
        transform=ax.transAxes, color=INK2, fontsize=10.5)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(saida / "sharpe_por_janela.png")
plt.close(fig)
print(eq.iloc[-1].round(1).to_dict())
print(dados.round(2))
