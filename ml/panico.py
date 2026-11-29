"""v0.5: Régua compradora de pânico.

Na v0.4 descobrimos que as melhores operações da Régua foram COMPRAS no meio do pânico:
preço no fundo da faixa da semana, funding negativo (muita gente vendida pagando para ficar
vendida) e volatilidade explodindo. Esta estratégia transforma isso numa regra simples e
explícita, sem Machine Learning, para não depender de ajuste fino:

    SINAL DE PÂNICO no fechamento do candle t, quando TODAS forem verdade:
      1. Preço perto do fundo da faixa das últimas 168h:  posicao_faixa_168h <= 0,20
      2. Funding negativo:                                funding < 0
      3. Volatilidade elevada: volatilidade anual acima do percentil 70 do último ano
         (percentil calculado só com o passado, numa janela móvel)

Os limites (0,20 e 70) foram fixados ANTES de rodar, a partir da v0.4. Não são otimizados.
Um teste de sensibilidade mostra o resultado com outros limites, só para ver se ele é robusto.

A regra para todos continua valendo: o sinal sozinho não manda comprar. As probabilidades de
bater o alvo, o stop ou o tempo vêm da frequência histórica dos sinais de pânico ANTERIORES à
semana (com rótulo já encerrado). A RegraParaTodos decide se o valor esperado, depois de custos,
tempo e risco, compensa, e define o tamanho. Só compra (nunca vende).
"""
import numpy as np
import pandas as pd

from ml.regra import RegraParaTodos, decidir
from ml.simulador import simular_semana
from ml.v04 import HORAS_ANO, vol_anual
from ml.walkforward import contexto_da_regra

UMA_SEMANA = pd.Timedelta("7D")


class CompradoraDePanico:
    nome = "Pânico (Régua compradora de pânico)"

    def __init__(self, faixa_max=0.20, vol_percentil=70, min_sinais=30):
        self.faixa_max, self.vol_percentil, self.min_sinais = faixa_max, vol_percentil, min_sinais
        if (faixa_max, vol_percentil) != (0.20, 70):
            self.nome = f"Pânico (faixa <= {faixa_max:.2f}, vol >= p{vol_percentil})"

    def sinal(self, feats):
        v = vol_anual(feats)
        piso = v.rolling(HORAS_ANO, min_periods=HORAS_ANO // 4).quantile(self.vol_percentil / 100)
        return ((feats["posicao_faixa_168h"] <= self.faixa_max) & (feats["funding"] < 0) & (v >= piso)).fillna(False)

    def probabilidades(self, sinal, rot, semana, idx):
        """Probabilidades para os candles da semana: frequência dos desfechos nos sinais passados."""
        passado = sinal & rot["valido"] & (rot["fim_rotulo"] <= semana) & (rot.index < semana)
        n = int(passado.sum())
        probs = pd.DataFrame({"p_baixa": 0.0, "p_tempo": 1.0, "p_alta": 0.0}, index=idx)  # sem sinal: nada
        if n < self.min_sinais:
            return probs, n
        y = rot.loc[passado, "rotulo"]
        # suavização de Laplace: com poucos exemplos, puxa para 1/3 cada
        freq = [(int((y == k).sum()) + 1) / (n + 3) for k in (-1, 0, 1)]
        com_sinal = sinal.reindex(idx).fillna(False).to_numpy()
        probs.loc[com_sinal, ["p_baixa", "p_tempo", "p_alta"]] = freq
        return probs, n


def operar_panico(estrategia, feats, rot, spot, funding, semanas, regra=RegraParaTodos(), horizonte=24):
    sinal = estrategia.sinal(feats)
    custo_lado = regra.taxa + regra.spread_slippage
    ret, ops, decs, info = {}, [], [], []
    for s in semanas:
        idx = feats.index[(feats.index >= s) & (feats.index < s + UMA_SEMANA)]
        if len(idx) < 160:
            continue
        probs, n_passado = estrategia.probabilidades(sinal, rot, s, idx)
        treino = rot["valido"] & (rot["fim_rotulo"] <= s) & (rot.index < s)
        ctx = contexto_da_regra(rot, feats, spot, s, treino)
        dec = decidir(probs, ctx, regra)
        dec.loc[dec["lado"] == -1, ["lado", "tamanho"]] = (0, 0.0)  # só compra
        dec["largura"] = ctx["largura"]
        precos = spot.loc[idx, ["abertura", "maxima", "minima", "fechamento"]]
        r, o = simular_semana(precos, dec, funding, custo_lado, horizonte)
        ret[s] = r
        for x in o:
            x["semana"] = s
        ops += o
        decs.append(dec)
        info.append({"semana": s, "sinais_na_semana": int(sinal.reindex(idx).sum()), "sinais_passados": n_passado})
    return pd.Series(ret, name=estrategia.nome), pd.DataFrame(ops), pd.concat(decs), pd.DataFrame(info)


def bloquear_shorts_contra_tendencia(dec, feats):
    """Luna v0.5: proíbe vendas quando a tendência de 6 semanas (ret_1008h) é de alta."""
    d = dec.copy()
    t6 = feats["ret_1008h"].reindex(d.index)
    bloqueia = (d["lado"] == -1) & (t6 >= 0)
    d.loc[bloqueia, ["lado", "tamanho"]] = (0, 0.0)
    return d, bloqueia
