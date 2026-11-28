"""v0.3: as quatro frentes do Carlos.

  Frente 1 - Luna como referência: entender por que ela melhorou (sem mexer nela).
  Frente 2 - Xavier em recuperação: validação em 2 anos e 3 objetivos comparados em várias janelas.
  Frente 3 - Comitê Luna + Régua + HOLD, com detector de regime que só usa o passado.
  Frente 4 - Régua 2: evolução independente da Régua, focada em short.

Amostras (ml/amostras.py):
  Treino 2021-2023, Amostra B (as 84 semanas de 2024-2025 que NÃO foram sorteadas) e,
  só com --prova-2026, a prova final em 2026. As 20 semanas sorteadas já foram vistas duas
  vezes e ficam de fora.

Antes, rode o Optuna (cada um grava seu JSON em relatorios/):
  python otimizar_v03.py --modelo Xavier --objetivo precisao
  python otimizar_v03.py --modelo Xavier --objetivo sharpe
  python otimizar_v03.py --modelo Xavier --objetivo sharpe_dd
  python otimizar_v03.py --modelo Regua2
Depois:
  python main_v03.py                 # treino + amostra B
  python main_v03.py --prova-2026    # + prova final de 2026 (rode UMA vez, no fim)
"""
import argparse
import hashlib
import json
import sys
import warnings

import numpy as np
import pandas as pd

from empresa import NOME_BENCH, RegrasRH, queda_maxima, resultados_semanais, semanas_do_periodo
from main_ml import CACHE_ML, ESTAGIO, HORIZONTE, K_BARREIRA, REL, TREINO, carregar, fmt
from ml import analise
from ml.amostras import FIM_2026, amostra_b, prova_2026
from ml.comite import (decisoes_do_comite, detectar_walkforward, escolher_limiares, precisao_do_detector,
                       simular_comite)
from ml.estatistica import dsr, sharpe
from ml.modelos import Luna, Regua, Regua2, Xavier
from ml.regimes import REGIMES, capture_ratio, downside_capture, tabela_por_regime
from ml.regra import RegraParaTodos
from ml.walkforward import operar, pesos_por_regime, prever_walkforward, regime_semanal_por_candle, unicidade

VERSAO = "v0.3"
OBJETIVOS_XAVIER = ("precisao", "sharpe", "sharpe_dd")


def periodo_de(s):
    return str(s.year) if s.year <= 2023 else ("2024-25" if s.year <= 2025 else "2026")


def ler_json(nome):
    arq = REL / nome
    return json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}


def cache_prev(rotulo, est, feats, rot, semanas, agenda_fn, regime):
    agenda = None if agenda_fn is None else {str(s): agenda_fn(s) for s in semanas}
    cols = est.selecionar_colunas(feats.columns)
    chave = hashlib.md5(json.dumps([VERSAO, rotulo, est.nome, est.parametros, agenda, cols, HORIZONTE, K_BARREIRA,
                                    [str(s) for s in semanas], str(feats.index[0])],
                                   sort_keys=True, default=str).encode()).hexdigest()[:10]
    arq = CACHE_ML / f"v03_{rotulo}_{chave}.pkl"
    if arq.exists():
        return pd.read_pickle(arq)
    print(f"  treinando {rotulo} em {len(semanas)} semanas (walk-forward)...", flush=True)
    prev = prever_walkforward(est, feats, rot, semanas, params_por_semana=agenda_fn, regime=regime)
    CACHE_ML.mkdir(parents=True, exist_ok=True)
    prev.to_pickle(arq)
    return prev


def resumo_amostra(ret, bench, n_tentativas):
    linhas = {}
    for nome in ret.columns:
        r = ret[nome].dropna()
        b = bench.reindex(r.index)
        curva = (1 + r).cumprod()
        linhas[nome] = {
            "Semanas": len(r),
            "Ganhou do Bench": (r > b).mean(),
            "Excesso médio": (r - b).mean(),
            "Retorno encadeado": curva.iloc[-1] - 1,
            "Queda máxima": queda_maxima(curva),
            "Sharpe (anual)": sharpe(r) * np.sqrt(52),
            "Capture": capture_ratio(r, b),
            "Downside": downside_capture(r, b),
            "DSR": dsr(r, n_tentativas),
        }
    t = pd.DataFrame(linhas).T
    for c in ("Capture", "Downside"):
        t[c] = t[c].map(lambda x: f"{x:+.0%}")
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prova-2026", action="store_true", help="roda também a prova final de 2026 (uma vez só)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")

    print("Carregando dados...", flush=True)
    spot, funding, feats, rot = carregar(ate=FIM_2026 if args.prova_2026 else None)
    regra, regras = RegraParaTodos(), RegrasRH()
    custo_lado = regra.taxa + regra.spread_slippage
    regime = regime_semanal_por_candle(spot)

    sem_wf = semanas_do_periodo(*ESTAGIO) + semanas_do_periodo(*TREINO)
    sem_b = amostra_b()
    sem_26 = prova_2026() if args.prova_2026 else []
    todas = sem_wf + sem_b + sem_26
    bench = resultados_semanais(spot, [], "1h", regras, todas)[0][NOME_BENCH]
    amostras = {"Treino 2021-2023": [s for s in sem_wf if s >= pd.Timestamp(TREINO[0])], "Amostra B 2024-2025": sem_b}
    if sem_26:
        amostras["Prova 2026"] = sem_26

    # tentativas de todas as versões entram no Deflated Sharpe
    n_tent = sum(json.loads(a.read_text(encoding="utf-8")).get("tentativas_total", 0)
                 for a in list(REL.glob("ml_parametros*.json")) + list(REL.glob("v0.3_params_*.json"))) + 20

    ret, ops, decs = {}, {}, {}

    # ---------------- Luna (igual à v0.2) e Régua original
    luna_ano = ler_json("ml_parametros.json").get("por_ano", {}).get("Luna", {})
    agenda_luna = lambda s: luna_ano.get(str(s.year) if s.year <= 2023 else "prova", {})
    prev_luna = cache_prev("Luna", Luna(), feats, rot, todas, agenda_luna, regime)
    candidatos = (0.35, 0.40, 0.45, 0.50)
    testes = {lim: operar(Luna(), prev_luna, feats, rot, spot, funding, todas, regra, HORIZONTE, limiar_meta=lim)[0]
              for lim in candidatos}

    def lim_do_ano(ano):  # veto do meta escolhido com o ano anterior (regra da v0.2)
        sh = {lim: r[r.index.year == ano - 1].mean() / r[r.index.year == ano - 1].std() for lim, r in testes.items()}
        return max(sh, key=lambda k: (np.nan_to_num(sh[k], nan=-9), -k))

    lim_luna = {2020: 0.5, 2021: lim_do_ano(2021), 2022: lim_do_ano(2022), 2023: lim_do_ano(2023),
                2024: lim_do_ano(2024), 2026: lim_do_ano(2026)}
    lim_luna[2025] = lim_luna[2024]  # 2024-2025 inteiro usa o limiar escolhido com 2023, como na v0.2
    r, o, d, _ = operar(Luna(), prev_luna, feats, rot, spot, funding, todas, regra, HORIZONTE,
                        limiar_meta=lambda s: lim_luna[s.year])
    ret[Luna.nome], ops[Luna.nome], decs["Luna"] = r, o, d

    prev_regua = cache_prev("Regua", Regua(), feats, rot, todas, None, regime)
    r, o, d, _ = operar(Regua(), prev_regua, feats, rot, spot, funding, todas, regra, HORIZONTE)
    ret[Regua.nome], ops[Regua.nome], decs["Régua"] = r, o, d

    # ---------------- Frente 2: Xavier com 3 objetivos
    for obj in OBJETIVOS_XAVIER:
        par = ler_json(f"v0.3_params_Xavier_{obj}.json").get("por_periodo")
        if par is None:
            print(f"  (pulando Xavier [{obj}]: rode antes otimizar_v03.py --modelo Xavier --objetivo {obj})")
            continue
        agenda = lambda s, par=par: par.get(periodo_de(s), {})
        prev = cache_prev(f"Xavier_{obj}", Xavier(), feats, rot, todas, agenda, regime)
        nome = f"Xavier [{obj}]"
        r, o, _, _ = operar(Xavier(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE)
        ret[nome], ops[nome] = r.rename(nome), o

    # ---------------- Frente 4: Régua 2
    par_r2 = ler_json("v0.3_params_Regua2_sharpe_dd.json").get("por_periodo")
    if par_r2 is not None:
        agenda = lambda s: par_r2.get(periodo_de(s), {})
        prev = cache_prev("Regua2", Regua2(), feats, rot, todas, agenda, regime)
        r, o, d, _ = operar(Regua2(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE)
        ret[Regua2.nome], ops[Regua2.nome] = r, o
    else:
        print("  (pulando Régua 2: rode antes otimizar_v03.py --modelo Regua2)")

    # ---------------- Frente 3: detector de regime + comitê
    arq_det = CACHE_ML / f"v03_detector_{hashlib.md5(str(todas).encode()).hexdigest()[:10]}.pkl"
    if arq_det.exists():
        p_reg = pd.read_pickle(arq_det)
    else:
        print("  treinando o detector de regime (walk-forward)...", flush=True)
        p_reg = detectar_walkforward(spot, feats, todas)
        p_reg.to_pickle(arq_det)
    historico = {"2021": [s for s in sem_wf if s.year == 2020],
                 "2022": [s for s in sem_wf if s.year in (2020, 2021)],
                 "2023": [s for s in sem_wf if s.year in (2021, 2022)],
                 "2024-25": [s for s in sem_wf if s.year in (2022, 2023)],
                 "2026": sem_b}
    limiares = {"2020": (0.6, 0.35)}
    for per, hist in historico.items():
        limiares[per], _ = escolher_limiares(spot, funding, decs["Luna"], decs["Régua"], p_reg, hist, custo_lado)
    partes, quem_todo = [], []
    for per, (la, lq) in limiares.items():
        d, q = decisoes_do_comite(decs["Luna"], decs["Régua"], p_reg, la, lq)
        m = np.array([periodo_de(s) == per for s in d.index.to_period("W-SUN").start_time])
        partes.append(d[m])
        quem_todo.append(q[m])
    dec_com = pd.concat(partes).sort_index()
    quem = pd.concat(quem_todo).sort_index()
    sem_com = [s for s in todas if s.year >= 2021]
    r, o = simular_comite(spot, funding, dec_com, sem_com, custo_lado, HORIZONTE)
    NOME_COM = r.name
    ret[NOME_COM], ops[NOME_COM] = r, o

    ret = pd.DataFrame(ret)
    print(f"\n(DSR leva em conta {n_tent} tentativas desde a v0.1. Acima de 95% é evidência forte.)")

    # ================= Tabelas por amostra
    for nome_am, sem in amostras.items():
        rr = ret.reindex(sem).dropna(how="all")
        b = bench.reindex(rr.index)
        print(f"\n=== {nome_am} ({len(rr)} semanas) ===")
        tab = resumo_amostra(rr, b, n_tent)
        print(fmt(tab.sort_values("Excesso médio", ascending=False)))
        tab.to_csv(REL / f"{VERSAO}_resumo_{nome_am.split()[0].lower()}_{nome_am.split()[-1]}.csv")
        reg = tabela_por_regime(rr, b)
        piv = reg.pivot(index="Regime", columns="Bot", values="Retorno médio").reindex(REGIMES)
        cont = reg.drop_duplicates("Regime").set_index("Regime").reindex(REGIMES)
        piv.index = [f"{i} (BTC {cont.loc[i, 'BTC médio']:+.1%}, {cont.loc[i, 'Semanas']:.0f} sem.)" for i in piv.index]
        print("Retorno médio por semana em cada regime:")
        print(piv.map(lambda x: f"{x:+.2%}").to_string())

    # ================= Frente 1: Luna
    print("\n\n######## FRENTE 1: LUNA COMO REFERÊNCIA ########")
    for nome_am, sem in amostras.items():
        rr = ret[Luna.nome].reindex(sem).dropna()
        c = analise.concentracao(rr, bench.reindex(rr.index))
        print(f"\nConcentração ({nome_am}):")
        print(c.map(lambda x: f"{x:+.2%}" if abs(x) < 5 else f"{x:.0f}").to_string())
    o_b = ops[Luna.nome][ops[Luna.nome]["semana"].isin(sem_b)]
    an = analise.operacoes(o_b, bench)
    for k in ("resumo", "por lado", "por regime", "por saída", "10 melhores"):
        print(f"\nOperações da Luna na amostra B, {k}:")
        print(an[k].to_string())
    # importância das features (SHAP) num modelo treinado até o fim de 2023
    cols = Luna().selecionar_colunas(feats.columns)
    corte = pd.Timestamp("2024-01-01")
    tr = rot["valido"] & (rot["fim_rotulo"] <= corte) & (rot.index < corte)
    idade = (corte - rot.index[tr]).days.to_numpy()
    w = unicidade(rot).to_numpy()[tr.to_numpy()] * 0.5 ** (idade / 365) * \
        pesos_por_regime(regime.reindex(rot.index).astype(str).to_numpy()[tr.to_numpy()])
    luna_23 = Luna(**luna_ano.get("prova", {})).treinar(feats.loc[tr, cols].to_numpy(), rot.loc[tr, "rotulo"].to_numpy(),
                                                        w / w.mean())
    idx_b = feats.index[np.isin(feats.index.to_period("W-SUN").start_time, sem_b)]
    imp = analise.importancia_shap(luna_23.modelo, feats.loc[idx_b, cols].to_numpy(), cols)
    print("\nFeatures que mais pesaram nas decisões da Luna (SHAP, amostra B), top 15:")
    print(imp.head(15)[["posição", "% do total", "nova na v0.2"]].to_string())
    print("\nAs 9 features novas da v0.2:")
    print(imp[imp["nova na v0.2"]][["posição", "% do total"]].to_string())
    print(f"Peso somado das 9 novas: {imp.loc[imp['nova na v0.2'], '% do total'].sum():.1%}")
    imp.to_csv(REL / f"{VERSAO}_luna_importancia.csv")

    # ================= Frente 2: Xavier
    print("\n\n######## FRENTE 2: XAVIER EM RECUPERAÇÃO ########")
    janelas = {"2021": [s for s in sem_wf if s.year == 2021], "2022": [s for s in sem_wf if s.year == 2022],
               "2023": [s for s in sem_wf if s.year == 2023], "2024 (B)": [s for s in sem_b if s.year == 2024],
               "2025 (B)": [s for s in sem_b if s.year == 2025]}
    if sem_26:
        janelas["2026"] = sem_26
    nomes_x = [c for c in ret.columns if c.startswith("Xavier")]
    if nomes_x:
        sh = pd.DataFrame({j: {n: sharpe(ret[n].reindex(s).dropna()) * np.sqrt(52) for n in nomes_x}
                           for j, s in janelas.items()})
        exc = pd.DataFrame({j: {n: (ret[n].reindex(s) - bench.reindex(s)).mean() for n in nomes_x}
                            for j, s in janelas.items()})
        print("\nSharpe anual por janela (cada janela fora da escolha dos parâmetros):")
        print(sh.map(lambda x: f"{x:+.2f}").to_string())
        print("\nExcesso médio por semana contra o BTC, por janela:")
        print(exc.map(lambda x: f"{x:+.2%}").to_string())
        vitorias = sh.idxmax().value_counts()
        print("\nJanelas vencidas (melhor Sharpe):", vitorias.to_dict())
        print("Sharpe mediano:", sh.median(axis=1).round(2).to_dict())
        sh.to_csv(REL / f"{VERSAO}_xavier_janelas_sharpe.csv")

    # ================= Frente 3: comitê
    print("\n\n######## FRENTE 3: COMITÊ LUNA + RÉGUA + HOLD ########")
    print("Limiares escolhidos (alta, queda) com os anos anteriores:", limiares)
    for nome_am, sem in amostras.items():
        q = quem[np.isin(quem.index.to_period("W-SUN").start_time, sem)]
        print(f"\n{nome_am}: quem comandou o tempo todo -> " +
              ", ".join(f"{k} {v:.0%}" for k, v in q.value_counts(normalize=True).items()))
        comp = {}
        for n in (NOME_COM, Luna.nome, Regua.nome):
            rr = ret[n].reindex(sem).dropna()
            bb = bench.reindex(rr.index)
            comp[n] = {"Sharpe": sharpe(rr) * np.sqrt(52), "Excesso médio": (rr - bb).mean(),
                       "Queda máxima": queda_maxima((1 + rr).cumprod())}
        bb = bench.reindex(sem).dropna()
        comp["BTC"] = {"Sharpe": sharpe(bb) * np.sqrt(52), "Excesso médio": 0.0, "Queda máxima": queda_maxima((1 + bb).cumprod())}
        comp = pd.DataFrame(comp).T
        print(comp.to_string(formatters={"Sharpe": "{:+.2f}".format, "Excesso médio": "{:+.2%}".format,
                                         "Queda máxima": "{:+.1%}".format}))
        supera = comp.loc[NOME_COM, "Sharpe"] > comp.loc[Luna.nome, "Sharpe"] and \
            comp.loc[NOME_COM, "Excesso médio"] > comp.loc[Luna.nome, "Excesso médio"]
        print(f"O comitê superou a Luna (Sharpe E excesso, com custos)? {'SIM' if supera else 'NÃO'}")
    print("\nAcerto do detector na amostra B (linha = regime que aconteceu; coluna = previsto):")
    print(precisao_do_detector(spot, p_reg, sem_b).map(lambda x: f"{x:.0%}").to_string())

    # ================= Frente 4: Régua 2
    print("\n\n######## FRENTE 4: RÉGUA EVOLUINDO SOZINHA ########")
    o_r = ops[Regua.nome]
    for nome_am, sem in amostras.items():
        an = analise.operacoes(o_r[o_r["semana"].isin(sem)], bench)
        if an:
            print(f"\nRégua original, {nome_am}: operações por regime")
            print(an["por regime"].to_string())
            print(an["resumo"].to_string())
    pipe_cols = Regua().selecionar_colunas(feats.columns)
    regua_23 = Regua().treinar(feats.loc[tr, pipe_cols].to_numpy(), rot.loc[tr, "rotulo"].to_numpy(), w / w.mean())
    coef = analise.coeficientes_logistica(regua_23.modelo, pipe_cols)
    print("\nO que puxa a Régua para o short (coeficientes padronizados, top 12):")
    print(coef.head(12).round(3).to_string())
    coef.to_csv(REL / f"{VERSAO}_regua_coeficientes.csv")
    if Regua2.nome in ret:
        comp = {}
        for j, s in janelas.items():
            for n in (Regua.nome, Regua2.nome):
                rr = ret[n].reindex(s).dropna()
                comp[(j, n.split(" (")[0])] = {"Sharpe": sharpe(rr) * np.sqrt(52),
                                                "Excesso médio": (rr - bench.reindex(rr.index)).mean()}
        comp = pd.DataFrame(comp).T
        print("\nRégua 2 contra a Régua original, por janela fora do treino:")
        print(comp.to_string(formatters={"Sharpe": "{:+.2f}".format, "Excesso médio": "{:+.2%}".format}))

    ret.to_csv(REL / f"{VERSAO}_semanas.csv")
    pd.concat(ops, names=["bot"]).to_csv(REL / f"{VERSAO}_operacoes.csv")
    if args.prova_2026:
        reg_arq = REL / "registro_da_prova.csv"
        antigas = [pd.read_csv(reg_arq)] if reg_arq.exists() else []
        nova = pd.DataFrame({"quando": [pd.Timestamp.now()], "parametros": ["v0.3 prova 2026"]})
        pd.concat(antigas + [nova]).to_csv(reg_arq, index=False)
    print(f"\nTabelas em {REL}. Lembrete: resultado passado não garante resultado futuro.")


if __name__ == "__main__":
    main()
