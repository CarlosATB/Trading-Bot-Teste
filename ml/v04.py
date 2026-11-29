"""Peças da v0.4: variantes controladas (uma mudança por vez) e regras simples.

Nenhuma variante altera a versão original: cada uma tem nome próprio e é comparada com ela.
"""
import numpy as np
import pandas as pd

from ml.features import colunas_padrao
from ml.modelos import Luna, Xavier

CALENDARIO = ("hora_sin", "hora_cos", "dia_sin", "dia_cos")
HORAS_ANO = 24 * 365


# ---------------------------------------------------------------- Frentes 2 e 4: sem calendário

class LunaSemCalendario(Luna):
    nome = "Luna sem calendário"
    descricao = "A mesma Luna da v0.2, só sem as features de hora e dia da semana."

    def selecionar_colunas(self, colunas):
        return [c for c in colunas_padrao(colunas) if c not in CALENDARIO]


class XavierSemCalendario(Xavier):
    nome = "Xavier [sharpe_dd] sem calendário"
    descricao = "O mesmo Xavier [sharpe_dd] da v0.3 (mesmos parâmetros), só sem hora e dia da semana."

    def selecionar_colunas(self, colunas):
        return [c for c in colunas_padrao(colunas) if c not in CALENDARIO]


# ---------------------------------------------------------------- Frente 1: filtro de volatilidade

def vol_anual(feats):
    return feats["vol_168h"] * np.sqrt(HORAS_ANO)


def piso_de_volatilidade(feats, percentil):
    """Percentil da volatilidade do ÚLTIMO ANO, calculado só com o passado (janela móvel até t)."""
    if percentil == 0:
        return pd.Series(0.0, index=feats.index)
    v = vol_anual(feats)
    return v.rolling(HORAS_ANO, min_periods=HORAS_ANO // 4).quantile(percentil / 100)


def aplicar_filtro_vol(dec, feats, percentil):
    """Bloqueia NOVAS entradas quando a volatilidade está abaixo do percentil do último ano
    (mercado parado/lateral). Operações já abertas seguem normalmente no simulador."""
    d = dec.copy()
    piso = piso_de_volatilidade(feats, percentil).reindex(d.index)
    parado = vol_anual(feats).reindex(d.index) < piso
    d.loc[parado, "lado"] = 0
    d.loc[parado, "tamanho"] = 0.0
    return d, parado


# ---------------------------------------------------------------- Frente 3: comitês simples

def comite_tendencia_vol(dec_luna, dec_regua, feats, limiar_queda):
    """Detector simples e explicável, só com o passado:
    - tendência de 6 semanas (ret_1008h) abaixo de -limiar_queda E volatilidade acima da mediana do
      último ano -> Régua (mercado caindo forte);
    - tendência de 6 semanas >= 0 -> Luna (alta ou lateral);
    - resto -> HOLD."""
    idx = dec_luna.index.intersection(dec_regua.index)
    t6 = np.exp(feats.loc[idx, "ret_1008h"]) - 1
    v = vol_anual(feats)
    vol_alta = (v > v.rolling(HORAS_ANO, min_periods=HORAS_ANO // 4).median()).reindex(idx)
    quem = pd.Series("HOLD", index=idx)
    quem[t6 >= 0] = "Luna"
    quem[(t6 <= -limiar_queda) & vol_alta] = "Régua"
    return _juntar(dec_luna, dec_regua, quem), quem


def comite_confianca(dec_luna, dec_regua):
    """Alternativa sem detector: a Luna decide primeiro; quando ela não quer operar
    (baixa confiança, ou vetada pelo meta), a Régua assume."""
    idx = dec_luna.index.intersection(dec_regua.index)
    quem = pd.Series(np.where(dec_luna.loc[idx, "lado"] != 0, "Luna", "Régua"), index=idx)
    return _juntar(dec_luna, dec_regua, quem), quem


def _juntar(dec_luna, dec_regua, quem):
    idx = quem.index
    dec = pd.DataFrame({"lado": 0, "tamanho": 0.0, "largura": dec_luna.loc[idx, "largura"]}, index=idx)
    for nome, d in (("Luna", dec_luna), ("Régua", dec_regua)):
        m = (quem == nome).to_numpy()
        dec.loc[idx[m], ["lado", "tamanho"]] = d.loc[idx[m], ["lado", "tamanho"]].to_numpy()
    dec["lado"] = dec["lado"].astype(int)
    return dec


# ---------------------------------------------------------------- robustez

def sem_as_melhores(ops, n):
    """Soma dos retornos das operações tirando as n melhores."""
    if not len(ops):
        return np.nan
    return ops["retorno"].sort_values(ascending=False).iloc[n:].sum()


def robustez_operacoes(ops):
    r = ops["retorno"]
    return pd.Series({
        "Operações": len(r),
        "Soma": r.sum(),
        "Sem a melhor": sem_as_melhores(ops, 1),
        "Sem as 5 melhores": sem_as_melhores(ops, 5),
        "Sem as 10 melhores": sem_as_melhores(ops, 10),
        "Mediana por operação": r.median(),
        "Média aparada 10%": r.sort_values().iloc[int(len(r) * .1): int(len(r) * .9)].mean() if len(r) > 10 else np.nan,
        "Acerto": (r > 0).mean(),
    })
