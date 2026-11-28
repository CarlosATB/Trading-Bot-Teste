"""Amostras de semanas da v0.3.

- Sorteadas: as 20 semanas de 2024-2025 da prova original. JÁ FORAM VISTAS DUAS VEZES
  (v0.1 e v0.2), então não servem mais para decidir nada. Aparecem só como histórico.
- Amostra B: as outras semanas inteiras de 2024-2025 (as que NÃO foram sorteadas).
  Nenhum modelo foi ajustado com elas e nenhum resultado delas foi olhado. É a "outra
  amostra temporal" para conferir se a Luna repete o resultado e para comparar as frentes.
- Prova 2026: as semanas inteiras de 2026 até agora. Ficam guardadas para a prova final,
  rodada UMA vez, quando o Carlos liberar.
"""
from pathlib import Path

import pandas as pd

from empresa import semanas_do_periodo

REL = Path(__file__).resolve().parent.parent / "relatorios"
FIM_2026 = "2026-11-23"  # segunda-feira depois da última semana inteira disponível


def semanas_sorteadas():
    return list(pd.read_csv(REL / "semanas_sorteadas.csv", parse_dates=["semana"])["semana"])


def amostra_b():
    sorteadas = set(semanas_sorteadas())
    return [s for s in semanas_do_periodo("2024-01-01", "2025-12-29") if s not in sorteadas]


def prova_2026():
    return semanas_do_periodo("2026-01-05", FIM_2026)
