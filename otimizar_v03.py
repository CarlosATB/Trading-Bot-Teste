"""Optuna da v0.3 (Frentes 2 e 4): validação nos DOIS anos anteriores e três objetivos.

Para operar o período P, os parâmetros são escolhidos treinando até o início de cada semestre
dos 2 anos anteriores e simulando as operações nesses semestres (4 janelas). Nada de P entra.

  2020    -> escolhido com 2018 e 2019
  2021    -> 2019 e 2020
  2022    -> 2020 e 2021
  2023    -> 2021 e 2022
  2024-25 -> 2022 e 2023   (amostra B)
  2026    -> 2024 e 2025   (prova final)

Objetivos comparados no Xavier (Frente 2):
  precisao  -> perda logarítmica das probabilidades (como na v0.1)
  sharpe    -> Sharpe das semanas simuladas (como na v0.2)
  sharpe_dd -> Sharpe - 2 x |queda máxima| das semanas simuladas (penaliza drawdown)

Régua 2 (Frente 4): busca em grade de C e l1_ratio, objetivo sharpe_dd.

Uso:
  python otimizar_v03.py --modelo Xavier --objetivo precisao
  python otimizar_v03.py --modelo Xavier --objetivo sharpe
  python otimizar_v03.py --modelo Xavier --objetivo sharpe_dd
  python otimizar_v03.py --modelo Regua2
Saída: relatorios/v0.3_params_<modelo>_<objetivo>.json
"""
import argparse
import itertools
import json
import sys
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss

from empresa import queda_maxima, semanas_do_periodo
from main_ml import HORIZONTE, REL, RAIZ, carregar
from ml.modelos import Regua2, Xavier
from ml.regra import RegraParaTodos, decidir
from ml.simulador import simular_semana
from ml.walkforward import contexto_da_regra, pesos_por_regime, regime_semanal_por_candle, unicidade
from otimizar import espaco

PERIODOS = {"2020": (2018, 2019), "2021": (2019, 2020), "2022": (2020, 2021), "2023": (2021, 2022),
            "2024-25": (2022, 2023), "2026": (2024, 2025)}
GRADE_REGUA2 = [{"C": c, "l1_ratio": l} for c, l in itertools.product((0.01, 0.05, 0.2), (0.2, 0.8))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", choices=["Xavier", "Regua2"], required=True)
    p.add_argument("--objetivo", choices=["precisao", "sharpe", "sharpe_dd"], default="sharpe_dd")
    p.add_argument("--tentativas", type=int, default=15)
    p.add_argument("--periodos", nargs="+", default=list(PERIODOS))
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    ate_2026 = "2026" in args.periodos
    from ml.amostras import FIM_2026
    spot, funding, feats, rot = carregar(ate=FIM_2026 if ate_2026 else None)
    classe = Xavier if args.modelo == "Xavier" else Regua2
    regra = RegraParaTodos()
    custo_lado = regra.taxa + regra.spread_slippage
    X = feats[classe().selecionar_colunas(feats.columns)].to_numpy()
    y = rot["rotulo"].to_numpy()
    u = unicidade(rot).to_numpy()
    fim = rot["fim_rotulo"].to_numpy()
    valido = rot["valido"].to_numpy()
    reg = regime_semanal_por_candle(spot).astype(str).to_numpy()

    def janela(params, ini, fim_b):
        """Treina até `ini`; devolve (retornos semanais simulados, perda logarítmica) em [ini, fim_b)."""
        tr = valido & (fim <= np.datetime64(ini))
        idade = (ini - rot.index[tr]).days.to_numpy()
        w = u[tr] * 0.5 ** (idade / 365) * pesos_por_regime(reg[tr])
        modelo = classe(**params).treinar(X[tr], y[tr], w / w.mean())
        va = valido & (rot.index >= ini) & (fim <= np.datetime64(fim_b))
        perda = log_loss(y[va] + 1, modelo.prever(X[va]), sample_weight=u[va], labels=[0, 1, 2])
        if args.objetivo == "precisao" and args.modelo == "Xavier":
            return [], perda
        rets = []
        for s in semanas_do_periodo(ini, fim_b):
            idx = (rot.index >= s) & (rot.index < s + pd.Timedelta("7D"))
            if idx.sum() < 160:
                continue
            probs = pd.DataFrame(modelo.prever(X[idx]), index=rot.index[idx], columns=["p_baixa", "p_tempo", "p_alta"])
            ctx = contexto_da_regra(rot, feats, spot, s, pd.Series(tr, index=rot.index))
            dec = decidir(probs, ctx, regra)
            dec["largura"] = ctx["largura"]
            r, _ = simular_semana(spot.loc[idx, ["abertura", "maxima", "minima", "fechamento"]], dec, funding,
                                  custo_lado, HORIZONTE)
            rets.append(r)
        return rets, perda

    def nota(params, anos):
        rets, perdas = [], []
        for ano in anos:
            for ini, fim_b in ((f"{ano}-01-01", f"{ano}-07-01"), (f"{ano}-07-01", f"{ano + 1}-01-01")):
                r, l = janela(params, pd.Timestamp(ini), pd.Timestamp(fim_b))
                rets += r
                perdas.append(l)
        if args.objetivo == "precisao" and args.modelo == "Xavier":
            return -float(np.mean(perdas))  # maior é melhor
        r = pd.Series(rets)
        sh = r.mean() / r.std(ddof=1) * np.sqrt(52) if r.std(ddof=1) > 0 else 0.0
        if args.objetivo == "sharpe":
            return float(sh)
        return float(sh - 2 * abs(queda_maxima((1 + r).cumprod())))

    obj = args.objetivo if args.modelo == "Xavier" else "sharpe_dd"
    arq = REL / f"v0.3_params_{args.modelo}_{obj}.json"
    saida = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {"por_periodo": {}, "tentativas": {}}
    t0 = time.time()
    for periodo in args.periodos:
        anos = PERIODOS[periodo]
        base = nota({}, anos)
        if args.modelo == "Xavier":
            estudo = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=7))
            estudo.optimize(lambda t: nota(espaco(t, "Xavier"), anos), n_trials=args.tentativas)
            melhor, melhor_nota, n = estudo.best_params, estudo.best_value, len(estudo.trials)
        else:
            notas = {json.dumps(g): nota(g, anos) for g in GRADE_REGUA2}
            chave = max(notas, key=notas.get)
            melhor, melhor_nota, n = json.loads(chave), notas[chave], len(GRADE_REGUA2)
        usar = melhor if melhor_nota > base else {}
        saida["por_periodo"][periodo] = usar
        saida["tentativas"][periodo] = n
        print(f"{args.modelo} [{obj}] {periodo} (validado em {anos}): padrão {base:+.3f} | melhor {melhor_nota:+.3f} "
              f"-> {'novos' if usar else 'padrão'} ({time.time() - t0:.0f}s)", flush=True)
        saida["tentativas_total"] = sum(saida["tentativas"].values())
        arq.write_text(json.dumps(saida, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Salvo em {arq}")


if __name__ == "__main__":
    main()
