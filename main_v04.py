"""v0.4: experimentos controlados, uma mudança por vez, sempre comparados com a versão original.

  Frente 1 - Régua original: as 10 melhores operações, filtro de volatilidade para laterais
             e teste de robustez sem as melhores operações. A Régua original não muda.
  Frente 2 - Luna: versão sem as features de calendário (hora e dia), comparada com a original,
             e investigação das vendas (short). Sem Optuna.
  Frente 3 - Comitê: detector simples (tendência de 6 semanas + volatilidade) e a alternativa
             "Régua quando a Luna não quer operar", comparados com a Régua sozinha.
  Frente 4 - Xavier [sharpe_dd]: mesmos parâmetros da v0.3, só sem calendário. Sem novas tentativas.

Amostras: treino 2021-2023 e amostra B (84 semanas de 2024-2025). A prova 2026 continua guardada.
Uso: python main_v04.py
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

from empresa import NOME_BENCH, RegrasRH, queda_maxima, resultados_semanais, semanas_do_periodo
from main_ml import ESTAGIO, HORIZONTE, REL, TREINO, carregar, fmt
from main_v03 import cache_prev, ler_json, periodo_de, resumo_amostra
from ml import analise
from ml.amostras import amostra_b
from ml.comite import simular_comite
from ml.estatistica import sharpe
from ml.modelos import Luna, Regua, Xavier
from ml.regimes import REGIMES, classificar, tabela_por_regime
from ml.regra import RegraParaTodos
from ml.v04 import (LunaSemCalendario, XavierSemCalendario, aplicar_filtro_vol, comite_confianca,
                    comite_tendencia_vol, robustez_operacoes, vol_anual)
from ml.walkforward import operar, regime_semanal_por_candle

VERSAO = "v0.4"
PERCENTIS = (0, 20, 35, 50)          # filtro de volatilidade (0 = sem filtro)
LIMIARES_T6 = (0.05, 0.10, 0.15)     # queda de 6 semanas para a Régua assumir no comitê simples


def sh_anual(r):
    r = r.dropna()
    return sharpe(r) * np.sqrt(52) if len(r) > 2 else np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")
    print("Carregando dados...", flush=True)
    spot, funding, feats, rot = carregar()
    regra = RegraParaTodos()
    custo_lado = regra.taxa + regra.spread_slippage
    regime = regime_semanal_por_candle(spot)

    sem_wf = semanas_do_periodo(*ESTAGIO) + semanas_do_periodo(*TREINO)
    sem_b = amostra_b()
    todas = sem_wf + sem_b
    bench = resultados_semanais(spot, [], "1h", RegrasRH(), todas)[0][NOME_BENCH]
    sem_treino = [s for s in sem_wf if s >= pd.Timestamp(TREINO[0])]
    amostras = {"Treino 2021-2023": sem_treino, "Amostra B 2024-2025": sem_b}
    janelas = {"2021": [s for s in sem_wf if s.year == 2021], "2022": [s for s in sem_wf if s.year == 2022],
               "2023": [s for s in sem_wf if s.year == 2023], "2024 (B)": [s for s in sem_b if s.year == 2024],
               "2025 (B)": [s for s in sem_b if s.year == 2025]}
    historico = {"2020": [], "2021": [s for s in sem_wf if s.year == 2020],
                 "2022": [s for s in sem_wf if s.year in (2020, 2021)],
                 "2023": [s for s in sem_wf if s.year in (2021, 2022)],
                 "2024-25": [s for s in sem_wf if s.year in (2022, 2023)]}
    n_tent = sum(json.loads(a.read_text(encoding="utf-8")).get("tentativas_total", 0)
                 for a in list(REL.glob("ml_parametros*.json")) + list(REL.glob("v0.3_params_*.json"))) + 20 + 12

    ret, ops, decs = {}, {}, {}

    # ---------------- Luna original e Luna sem calendário (mesma receita da v0.2/v0.3)
    luna_ano = ler_json("ml_parametros.json").get("por_ano", {}).get("Luna", {})
    agenda_luna = lambda s: luna_ano.get(str(s.year) if s.year <= 2023 else "prova", {})
    for classe, rotulo in ((Luna, "Luna"), (LunaSemCalendario, "LunaSemCalendario")):
        prev = cache_prev(rotulo, classe(), feats, rot, todas, agenda_luna, regime)
        testes = {lim: operar(classe(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE, limiar_meta=lim)[0]
                  for lim in (0.35, 0.40, 0.45, 0.50)}

        def lim_do_ano(ano, testes=testes):
            sh = {lim: r[r.index.year == ano - 1].mean() / r[r.index.year == ano - 1].std() for lim, r in testes.items()}
            return max(sh, key=lambda k: (np.nan_to_num(sh[k], nan=-9), -k))

        lim = {2020: 0.5, 2021: lim_do_ano(2021), 2022: lim_do_ano(2022), 2023: lim_do_ano(2023), 2024: lim_do_ano(2024)}
        lim[2025] = lim[2024]
        r, o, d, _ = operar(classe(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE,
                            limiar_meta=lambda s, lim=lim: lim[s.year])
        ret[classe.nome], ops[classe.nome], decs[classe.nome] = r, o, d

    # ---------------- Régua original
    prev_regua = cache_prev("Regua", Regua(), feats, rot, todas, None, regime)
    r, o, d, _ = operar(Regua(), prev_regua, feats, rot, spot, funding, todas, regra, HORIZONTE)
    ret[Regua.nome], ops[Regua.nome], decs[Regua.nome] = r, o, d

    # ---------------- Frente 1: Régua + filtro de volatilidade (percentil escolhido com os 2 anos anteriores)
    def sim(dec, semanas, nome):
        rr, oo = simular_comite(spot, funding, dec, semanas, custo_lado, HORIZONTE)
        return rr.rename(nome), oo

    escolha_pct, testes_pct = {}, {}
    for pct in PERCENTIS:
        d_f, _ = aplicar_filtro_vol(decs[Regua.nome], feats, pct)
        testes_pct[pct] = sim(d_f, todas, f"pct{pct}")[0]
    for per, hist in historico.items():
        if not hist:
            escolha_pct[per] = 0
            continue
        sh = {pct: sh_anual(r.reindex(hist)) for pct, r in testes_pct.items()}
        escolha_pct[per] = max(sh, key=lambda k: (np.nan_to_num(sh[k], nan=-9), -k))
    NOME_RF = "Régua + filtro de volatilidade"
    partes = []
    for per, pct in escolha_pct.items():
        d_f, _ = aplicar_filtro_vol(decs[Regua.nome], feats, pct)
        semana_de = d_f.index.to_period("W-SUN").start_time
        partes.append(d_f[np.array([periodo_de(s) == per for s in semana_de])])
    r, o = sim(pd.concat(partes).sort_index(), todas, NOME_RF)
    ret[NOME_RF], ops[NOME_RF] = r, o

    # ---------------- Frente 3: comitês simples
    dl, dr = decs[Luna.nome], decs[Regua.nome]
    escolha_t6, testes_t6 = {}, {}
    for lt in LIMIARES_T6:
        d_c, _ = comite_tendencia_vol(dl, dr, feats, lt)
        testes_t6[lt] = sim(d_c, todas, f"t6_{lt}")[0]
    for per, hist in historico.items():
        sh = {lt: sh_anual(r.reindex(hist)) for lt, r in testes_t6.items()} if hist else {}
        escolha_t6[per] = max(sh, key=lambda k: (np.nan_to_num(sh[k], nan=-9), k)) if sh else 0.10
    NOME_CS = "Comitê simples (tendência 6 sem + vol)"
    partes, quem_cs = [], []
    for per, lt in escolha_t6.items():
        d_c, q = comite_tendencia_vol(dl, dr, feats, lt)
        m = np.array([periodo_de(s) == per for s in d_c.index.to_period("W-SUN").start_time])
        partes.append(d_c[m])
        quem_cs.append(q[m])
    sem_com = [s for s in todas if s.year >= 2021]
    r, o = sim(pd.concat(partes).sort_index(), sem_com, NOME_CS)
    ret[NOME_CS], ops[NOME_CS] = r, o
    quem_cs = pd.concat(quem_cs).sort_index()

    NOME_CC = "Comitê confiança (Luna, senão Régua)"
    d_cc, quem_cc = comite_confianca(dl, dr)
    r, o = sim(d_cc, sem_com, NOME_CC)
    ret[NOME_CC], ops[NOME_CC] = r, o

    # comitê da v0.3, só como referência
    v03 = REL / "v0.3_semanas.csv"
    if v03.exists():
        s03 = pd.read_csv(v03, index_col=0, parse_dates=True)
        col = [c for c in s03.columns if c.startswith("Comitê")]
        if col:
            ret["Comitê v0.3 (detector LightGBM)"] = s03[col[0]]

    # ---------------- Frente 4: Xavier [sharpe_dd] com e sem calendário (mesmos parâmetros)
    par = ler_json("v0.3_params_Xavier_sharpe_dd.json").get("por_periodo", {})
    agenda_x = lambda s: par.get(periodo_de(s), {})
    for classe, rotulo, nome in ((Xavier, "Xavier_sharpe_dd", "Xavier [sharpe_dd]"),
                                 (XavierSemCalendario, "XavierSemCalendario", XavierSemCalendario.nome)):
        prev = cache_prev(rotulo, classe(), feats, rot, todas, agenda_x, regime)
        r, o, _, _ = operar(classe(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE)
        ret[nome], ops[nome] = r.rename(nome), o

    ret = pd.DataFrame(ret)
    print(f"\n(DSR leva em conta {n_tent} tentativas desde a v0.1.)")

    # ================= Tabelas gerais
    for nome_am, sem in amostras.items():
        rr = ret.reindex(sem).dropna(how="all", axis=0)
        print(f"\n=== {nome_am} ({len(rr)} semanas) ===")
        tab = resumo_amostra(rr, bench.reindex(rr.index), n_tent)
        print(fmt(tab.sort_values("Excesso médio", ascending=False)))
        tab.to_csv(REL / f"{VERSAO}_resumo_{nome_am.split()[0].lower()}.csv")
    sh_jan = pd.DataFrame({j: {n: sh_anual(ret[n].reindex(s)) for n in ret.columns} for j, s in janelas.items()})
    sh_jan["Janelas positivas"] = (sh_jan > 0).sum(axis=1)
    print("\nSharpe anual por janela:")
    print(sh_jan.map(lambda x: f"{x:+.2f}" if isinstance(x, float) else str(x)).to_string())
    sh_jan.to_csv(REL / f"{VERSAO}_sharpe_janelas.csv")

    # ================= Frente 1
    print("\n\n######## FRENTE 1: RÉGUA ORIGINAL ########")
    o_r = ops[Regua.nome].copy()
    o_r["regime"] = o_r["semana"].map(pd.Series(classificar(bench), index=bench.index))
    entrada_candle = o_r["entrada"] - pd.Timedelta("1h")
    ctx_cols = ["posicao_faixa_168h", "dist_media_168h", "ls_contas", "funding_z", "negocios_z", "ret_1008h"]
    ctx = feats.reindex(entrada_candle)[ctx_cols].reset_index(drop=True)
    ctx["vol_anual"] = vol_anual(feats).reindex(entrada_candle).to_numpy()
    top = pd.concat([o_r.reset_index(drop=True), ctx], axis=1).sort_values("retorno", ascending=False).head(10)
    top["lado"] = np.where(top["lado"] == 1, "compra", "venda")
    print("\nAs 10 melhores operações da Régua (treino + amostra B), com o contexto na entrada:")
    print(top[["entrada", "lado", "tamanho", "retorno", "motivo", "horas", "regime"] + ctx_cols + ["vol_anual"]]
          .round(3).to_string(index=False))
    print("\nComparação com a média de todas as operações (contexto na entrada):")
    todas_ctx = pd.concat([o_r.reset_index(drop=True), ctx], axis=1)
    print(pd.DataFrame({"10 melhores": top[ctx_cols + ["vol_anual"]].mean(),
                        "todas": todas_ctx[ctx_cols + ["vol_anual"]].mean()}).round(3).to_string())
    print("\nPercentil do filtro escolhido em cada período (0 = sem filtro):", escolha_pct)
    for nome_am, sem in amostras.items():
        rob = pd.DataFrame({n: robustez_operacoes(ops[n][ops[n]["semana"].isin(sem)]) for n in (Regua.nome, NOME_RF)})
        print(f"\nRobustez sem as melhores operações, {nome_am}:")
        print(rob.round(4).to_string())
        reg = tabela_por_regime(ret[[Regua.nome, NOME_RF]].reindex(sem), bench.reindex(sem))
        print("Retorno médio por semana em cada regime:")
        print(reg.pivot(index="Regime", columns="Bot", values="Retorno médio").reindex(REGIMES)
              .map(lambda x: f"{x:+.2%}").to_string())

    # ================= Frente 2
    print("\n\n######## FRENTE 2: LUNA ########")
    for nome_am, sem in amostras.items():
        reg = tabela_por_regime(ret[[Luna.nome, LunaSemCalendario.nome]].reindex(sem), bench.reindex(sem))
        print(f"\nLuna x Luna sem calendário, {nome_am}, retorno médio por semana em cada regime:")
        print(reg.pivot(index="Regime", columns="Bot", values="Retorno médio").reindex(REGIMES)
              .map(lambda x: f"{x:+.2%}").to_string())
    o_l = ops[Luna.nome].copy()
    o_l["regime"] = o_l["semana"].map(pd.Series(classificar(bench), index=bench.index))
    o_l["funding_entrada"] = feats["funding"].reindex(o_l["entrada"] - pd.Timedelta("1h")).to_numpy()
    o_l["tendencia_6sem"] = (np.exp(feats["ret_1008h"].reindex(o_l["entrada"] - pd.Timedelta("1h"))) - 1).to_numpy()
    for nome_am, sem in amostras.items():
        v = o_l[o_l["semana"].isin(sem) & (o_l["lado"] == -1)]
        c = o_l[o_l["semana"].isin(sem) & (o_l["lado"] == 1)]
        print(f"\nVendas (short) da Luna, {nome_am}: {len(v)} operações, soma {v['retorno'].sum():+.1%}, "
              f"acerto {(v['retorno'] > 0).mean():.0%} | compras: {len(c)}, soma {c['retorno'].sum():+.1%}, "
              f"acerto {(c['retorno'] > 0).mean():.0%}")
        if len(v):
            print("  vendas por regime:")
            print(v.groupby("regime")["retorno"].agg(["count", "sum", "mean"]).reindex(REGIMES).round(4).to_string())
            print("  vendas por motivo de saída:")
            print(v.groupby("motivo")["retorno"].agg(["count", "sum", "mean"]).round(4).to_string())
            v = v.assign(tendencia=np.where(v["tendencia_6sem"] >= 0, "contra a tendência (6 sem. em alta)",
                                            "a favor (6 sem. em queda)"))
            print("  vendas contra ou a favor da tendência de 6 semanas:")
            print(v.groupby("tendencia")["retorno"].agg(["count", "sum", "mean"]).round(4).to_string())

    # ================= Frente 3
    print("\n\n######## FRENTE 3: COMITÊ ########")
    print("Queda mínima de 6 semanas escolhida em cada período (comitê simples):", escolha_t6)
    for nome_am, sem in amostras.items():
        comp = {}
        for n in (NOME_CS, NOME_CC, "Comitê v0.3 (detector LightGBM)", Regua.nome, Luna.nome):
            if n not in ret:
                continue
            rr = ret[n].reindex(sem).dropna()
            comp[n] = {"Sharpe": sh_anual(rr), "Excesso médio": (rr - bench.reindex(rr.index)).mean(),
                       "Queda máxima": queda_maxima((1 + rr).cumprod())}
        comp = pd.DataFrame(comp).T
        print(f"\n{nome_am}:")
        print(comp.to_string(formatters={"Sharpe": "{:+.2f}".format, "Excesso médio": "{:+.2%}".format,
                                         "Queda máxima": "{:+.1%}".format}))
        for n in (NOME_CS, NOME_CC):
            ganha = comp.loc[n, "Sharpe"] > comp.loc[Regua.nome, "Sharpe"] and \
                comp.loc[n, "Excesso médio"] > comp.loc[Regua.nome, "Excesso médio"]
            print(f"  {n} superou a Régua sozinha (Sharpe E excesso)? {'SIM' if ganha else 'NÃO'}")
        for n, q in ((NOME_CS, quem_cs), (NOME_CC, quem_cc)):
            qq = q[np.isin(q.index.to_period("W-SUN").start_time, sem)]
            print(f"  {n}: " + ", ".join(f"{k} {v:.0%}" for k, v in qq.value_counts(normalize=True).items()))
    # quando o detector simples chama a Régua, que tipo de semana era?
    sem_reg = pd.Series(classificar(bench), index=bench.index)
    chamadas = quem_cs[quem_cs == "Régua"]
    tipo = sem_reg.reindex(chamadas.index.to_period("W-SUN").start_time).value_counts(normalize=True)
    print("\nQuando o detector simples passou o comando para a Régua, a semana era:")
    print(tipo.reindex(REGIMES).fillna(0).map(lambda x: f"{x:.0%}").to_string())

    # ================= Frente 4
    print("\n\n######## FRENTE 4: XAVIER (experimento controlado) ########")
    for nome_am, sem in amostras.items():
        for n in ("Xavier [sharpe_dd]", XavierSemCalendario.nome):
            rr = ret[n].reindex(sem).dropna()
            print(f"{nome_am} | {n}: Sharpe {sh_anual(rr):+.2f}, excesso {(rr - bench.reindex(rr.index)).mean():+.2%}")

    ret.to_csv(REL / f"{VERSAO}_semanas.csv")
    pd.concat(ops, names=["bot"]).to_csv(REL / f"{VERSAO}_operacoes.csv")
    print(f"\nTabelas em {REL}. Lembrete: resultado passado não garante resultado futuro.")


if __name__ == "__main__":
    main()
