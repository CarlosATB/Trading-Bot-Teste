"""Frente 3 (v0.3): detector de regime + comitê Luna / Régua / HOLD.

Cuidado central (pedido do Carlos): o comitê NÃO pode escolher quem opera olhando o retorno
futuro do BTC, nem olhando qual bot venceu em cada regime da prova.

Como foi feito:
1. Detector de regime independente: um modelo (LightGBM) que, a cada candle, estima a
   probabilidade de cada regime nas PRÓXIMAS 168 horas usando só features disponíveis naquele
   momento. Ele é treinado semana a semana só com o passado; os rótulos dele (o regime que
   de fato aconteceu) só entram no treino depois que a semana deles terminou (purging de 168h).
2. Regra do comitê, candle a candle:
     P(queda forte) >= limiar_queda          -> a Régua decide
     P(alta forte + alta moderada + lateral) >= limiar_alta -> a Luna decide
     senão                                   -> HOLD (fica de fora)
3. Os dois limiares de cada ano são escolhidos com os 2 anos ANTERIORES (aninhado).
4. Validação em períodos posteriores que não participaram da escolha (treino ano a ano,
   amostra B de 2024-2025 e, por último, 2026).
5. Para valer a pena, o comitê precisa superar a Luna sozinha, com custos e risco.
"""
import time

import numpy as np
import pandas as pd

from ml.features import colunas_padrao
from ml.regimes import REGIMES, classificar
from ml.simulador import simular_semana

UMA_SEMANA = pd.Timedelta("7D")
HORAS_FRENTE = 168
LIMIARES_ALTA = (0.5, 0.6, 0.7)
LIMIARES_QUEDA = (0.25, 0.35, 0.45)


def rotulo_regime_futuro(spot):
    """Regime das próximas 168h a partir do fechamento de cada candle (é o ALVO do detector)."""
    c = spot["fechamento"]
    ret = c.shift(-HORAS_FRENTE) / c - 1
    reg = pd.Series(classificar(ret), index=spot.index)
    reg[ret.isna()] = "nan"
    fim = spot.index + pd.Timedelta(hours=HORAS_FRENTE + 1)
    return reg, pd.Series(fim, index=spot.index)


class DetectorRegime:
    nome = "Detector de regime (LightGBM)"
    parametros = {"n_estimators": 200, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 500,
                  "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.6, "reg_lambda": 5.0}

    def treinar(self, X, y, peso):
        import lightgbm as lgb
        self.modelo = lgb.LGBMClassifier(objective="multiclass", n_jobs=-1, random_state=7, verbose=-1,
                                         **self.parametros)
        self.modelo.fit(X, y, sample_weight=peso)
        self.classes = list(self.modelo.classes_)
        return self

    def prever(self, X):
        p = self.modelo.predict_proba(X)
        out = np.zeros((len(X), len(REGIMES)))
        for j, k in enumerate(self.classes):
            out[:, k] = p[:, j]
        return out


def detectar_walkforward(spot, feats, semanas, meia_vida_dias=365, log=print):
    """Probabilidades de regime (fora da amostra) para cada candle das semanas pedidas."""
    cols = colunas_padrao(feats.columns)
    X = feats[cols].to_numpy()
    reg, fim = rotulo_regime_futuro(spot)
    reg = reg.reindex(feats.index)
    fim = fim.reindex(feats.index).to_numpy()
    codigo = {r: i for i, r in enumerate(REGIMES)}
    y = reg.map(codigo).to_numpy()
    valido = ~np.isnan(y)
    det = DetectorRegime()
    saidas, t0 = [], time.time()
    for k, s in enumerate(semanas):
        tr = valido & (fim <= np.datetime64(s)) & (feats.index < s)
        idade = (s - feats.index[tr]).days.to_numpy()
        det.treinar(X[tr], y[tr].astype(int), 0.5 ** (idade / meia_vida_dias))
        na = (feats.index >= s) & (feats.index < s + UMA_SEMANA)
        saidas.append(pd.DataFrame(det.prever(X[na]), index=feats.index[na], columns=REGIMES))
        if (k + 1) % 50 == 0 or k == len(semanas) - 1:
            log(f"    detector: {k + 1}/{len(semanas)} semanas ({time.time() - t0:.0f}s)")
    return pd.concat(saidas)


def decisoes_do_comite(dec_luna, dec_regua, p_regime, limiar_alta, limiar_queda):
    """Junta as decisões candle a candle. Devolve as decisões e quem estava no comando."""
    idx = dec_luna.index.intersection(dec_regua.index).intersection(p_regime.index)
    p = p_regime.loc[idx]
    p_fav = p["Alta forte"] + p["Alta moderada"] + p["Lateral"]
    p_qf = p["Queda forte"]
    quem = pd.Series("HOLD", index=idx)
    quem[p_fav >= limiar_alta] = "Luna"
    quem[p_qf >= limiar_queda] = "Régua"  # queda forte tem prioridade
    dec = pd.DataFrame({"lado": 0, "tamanho": 0.0, "largura": dec_luna.loc[idx, "largura"]}, index=idx)
    for nome, d in (("Luna", dec_luna), ("Régua", dec_regua)):
        m = quem == nome
        dec.loc[m, ["lado", "tamanho"]] = d.loc[idx[m.to_numpy()], ["lado", "tamanho"]].to_numpy()
    dec["lado"] = dec["lado"].astype(int)
    return dec, quem


def simular_comite(spot, funding, dec, semanas, custo_lado, horizonte=24):
    ret, ops = {}, []
    for s in semanas:
        idx = dec.index[(dec.index >= s) & (dec.index < s + UMA_SEMANA)]
        if len(idx) < 160:
            continue
        precos = spot.loc[idx, ["abertura", "maxima", "minima", "fechamento"]]
        r, o = simular_semana(precos, dec.loc[idx], funding, custo_lado, horizonte)
        ret[s] = r
        for x in o:
            x["semana"] = s
        ops += o
    return pd.Series(ret, name="Comitê (Luna + Régua + HOLD)"), pd.DataFrame(ops)


def escolher_limiares(spot, funding, dec_luna, dec_regua, p_regime, semanas_hist, custo_lado, horizonte=24):
    """Escolhe (limiar_alta, limiar_queda) pelo Sharpe semanal nas semanas do passado informadas."""
    melhor, melhor_sh = (LIMIARES_ALTA[-1], LIMIARES_QUEDA[-1]), -np.inf
    tabela = {}
    for la in LIMIARES_ALTA:
        for lq in LIMIARES_QUEDA:
            dec, _ = decisoes_do_comite(dec_luna, dec_regua, p_regime, la, lq)
            r, _ = simular_comite(spot, funding, dec, semanas_hist, custo_lado, horizonte)
            sh = r.mean() / r.std() * np.sqrt(52) if len(r) > 2 and r.std() > 0 else -np.inf
            tabela[(la, lq)] = sh
            if sh > melhor_sh:
                melhor, melhor_sh = (la, lq), sh
    return melhor, tabela


def precisao_do_detector(spot, p_regime, semanas):
    """Matriz de acertos do detector (regime previsto x regime que aconteceu), fora da amostra."""
    reg, _ = rotulo_regime_futuro(spot)
    idx = p_regime.index[np.isin(p_regime.index.to_period("W-SUN").start_time, semanas)]
    previsto = p_regime.loc[idx].idxmax(axis=1)
    real = reg.loc[idx]
    ok = real != "nan"
    return pd.crosstab(real[ok], previsto[ok], normalize="index").reindex(index=REGIMES, columns=REGIMES).fillna(0)
