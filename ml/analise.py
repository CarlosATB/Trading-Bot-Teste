"""Frentes 1 e 4 (v0.3): entender POR QUE um bot foi bem antes de mexer nele.

Perguntas da Frente 1 (Luna) e da Frente 4 (Régua):
- Quais features mais contribuíram? (SHAP para a Luna, coeficientes padronizados para a Régua)
- Quais operações foram responsáveis pelo resultado?
- O resultado depende de poucas semanas (ou poucas operações) excepcionais?
- Ele se repete em outra amostra de semanas?
"""
import numpy as np
import pandas as pd

from ml.regimes import REGIMES, classificar

FEATURES_NOVAS_V02 = ["ret_1008h", "dist_media_1000h", "eficiencia_24h", "eficiencia_168h",
                      "horas_positivas_168h", "queda_do_topo_168h", "alta_do_fundo_168h",
                      "inclinacao_168h", "media_72_acima_500"]
CLASSES = ["baixa", "tempo", "alta"]


def importancia_shap(modelo_lgbm, X, colunas):
    """Contribuição média absoluta (SHAP, calculado pelo próprio LightGBM) de cada feature."""
    contrib = modelo_lgbm.booster_.predict(X, pred_contrib=True)
    n = len(colunas) + 1
    partes = {cl: np.abs(contrib[:, i * n:(i + 1) * n - 1]).mean(axis=0) for i, cl in enumerate(CLASSES)}
    t = pd.DataFrame(partes, index=colunas)
    t["total"] = t.sum(axis=1)
    t["% do total"] = t["total"] / t["total"].sum()
    t["nova na v0.2"] = t.index.isin(FEATURES_NOVAS_V02)
    t = t.sort_values("total", ascending=False)
    t["posição"] = np.arange(1, len(t) + 1)
    return t


def coeficientes_logistica(pipeline, colunas):
    """Coeficientes da regressão logística (já padronizados pelo StandardScaler).
    Coluna 'baixa': positivo = a feature aumenta a chance de bater a barreira de baixo (short)."""
    lr = pipeline[-1]
    t = pd.DataFrame(lr.coef_.T, index=colunas, columns=[CLASSES[c] for c in lr.classes_])
    t["força_short"] = t["baixa"] - t["alta"]
    return t.reindex(t["força_short"].abs().sort_values(ascending=False).index)


def concentracao(ret_bot, bench):
    """O resultado depende de poucas semanas? Mostra o excesso médio tirando as melhores semanas."""
    exc = (ret_bot - bench).dropna().sort_values(ascending=False)
    rng = np.random.default_rng(7)
    boot = [rng.choice(exc.to_numpy(), len(exc)).mean() for _ in range(5000)]
    total = exc.sum()
    return pd.Series({
        "Semanas": len(exc),
        "Excesso médio": exc.mean(),
        "Sem a melhor semana": exc.iloc[1:].mean(),
        "Sem as 2 melhores": exc.iloc[2:].mean(),
        "Sem as 3 melhores": exc.iloc[3:].mean(),
        "Peso das 3 melhores no total": exc.iloc[:3].sum() / total if total > 0 else np.nan,
        "IC 95% do excesso (baixo)": np.percentile(boot, 2.5),
        "IC 95% do excesso (alto)": np.percentile(boot, 97.5),
        "Semanas ganhando do BTC": (exc > 0).mean(),
    })


def operacoes(ops, bench):
    """De onde veio o resultado: por lado (compra/venda), por regime, por motivo de saída,
    e quanto as 10 melhores operações pesam no total."""
    if ops is None or not len(ops):
        return {}
    o = ops.copy()
    o["regime"] = o["semana"].map(pd.Series(classificar(bench), index=bench.index))
    o["lado_txt"] = np.where(o["lado"] == 1, "compra", "venda (short)")
    agrup = lambda col: o.groupby(col)["retorno"].agg(["count", "sum", "mean", lambda x: (x > 0).mean()]) \
        .set_axis(["Operações", "Soma dos retornos", "Retorno médio", "Acerto"], axis=1)
    top = o.sort_values("retorno", ascending=False)
    soma = o["retorno"].sum()
    return {
        "por lado": agrup("lado_txt"),
        "por regime": agrup("regime").reindex(REGIMES),
        "por saída": agrup("motivo"),
        "10 melhores": top.head(10)[["entrada", "saida", "lado_txt", "tamanho", "retorno", "motivo", "regime"]],
        "resumo": pd.Series({"Operações": len(o), "Soma dos retornos": soma,
                             "Peso das 10 melhores": top.head(10)["retorno"].sum() / soma if soma > 0 else np.nan,
                             "Soma sem as 10 melhores": top.iloc[10:]["retorno"].sum()}),
    }
