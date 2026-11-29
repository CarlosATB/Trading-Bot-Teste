"""v0.5: Régua compradora de pânico e Luna sem calendário com bloqueio de shorts.

  1. Pânico (prioridade máxima): regra simples (fundo da faixa + funding negativo + volatilidade
     alta), comparada com a Régua original, que não muda. Inclui um teste de sensibilidade dos
     limites, só para ver se o resultado é robusto (não para escolher limites).
  2. Luna sem calendário vira a referência experimental. Variante: bloquear vendas quando a
     tendência de 6 semanas é de alta. As duas são comparadas.
  3. Comitê e Xavier: pausados.

Uso:
  python main_v05.py                                  # treino 2021-2023 + amostra B
  python main_v05.py --prova-2026 --candidatos ...    # prova final de 2026 (UMA vez), só os candidatos
"""
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd

from empresa import NOME_BENCH, RegrasRH, queda_maxima, resultados_semanais, semanas_do_periodo
from main_ml import ESTAGIO, HORIZONTE, REL, TREINO, carregar, fmt
from main_v03 import cache_prev, ler_json, resumo_amostra
from ml.amostras import FIM_2026, amostra_b, prova_2026
from ml.comite import simular_comite
from ml.estatistica import sharpe
from ml.modelos import Luna, Regua
from ml.panico import CompradoraDePanico, bloquear_shorts_contra_tendencia, operar_panico
from ml.regimes import REGIMES, classificar, tabela_por_regime
from ml.regra import RegraParaTodos
from ml.v04 import LunaSemCalendario, robustez_operacoes
from ml.walkforward import operar, regime_semanal_por_candle

VERSAO = "v0.5"
NOME_LB = "Luna sem calendário + bloqueio de shorts"
SENSIBILIDADE = [(f, v) for f in (0.10, 0.20, 0.30) for v in (60, 70, 80)]


def sh_anual(r):
    r = r.dropna()
    return sharpe(r) * np.sqrt(52) if len(r) > 2 else np.nan


def rodar_luna(classe, rotulo, feats, rot, spot, funding, todas, regra, regime):
    """Mesma receita da v0.2/v0.4: parâmetros por ano e veto do meta escolhido com o ano anterior."""
    luna_ano = ler_json("ml_parametros.json").get("por_ano", {}).get("Luna", {})
    agenda = lambda s: luna_ano.get(str(s.year) if s.year <= 2023 else "prova", {})
    prev = cache_prev(rotulo, classe(), feats, rot, todas, agenda, regime)
    testes = {lim: operar(classe(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE, limiar_meta=lim)[0]
              for lim in (0.35, 0.40, 0.45, 0.50)}

    def lim_do_ano(ano):
        sh = {lim: r[r.index.year == ano - 1].mean() / r[r.index.year == ano - 1].std() for lim, r in testes.items()}
        return max(sh, key=lambda k: (np.nan_to_num(sh[k], nan=-9), -k))

    lim = {2020: 0.5, 2021: lim_do_ano(2021), 2022: lim_do_ano(2022), 2023: lim_do_ano(2023), 2024: lim_do_ano(2024)}
    lim[2025] = lim[2024]
    lim[2026] = lim_do_ano(2026)
    return operar(classe(), prev, feats, rot, spot, funding, todas, regra, HORIZONTE,
                  limiar_meta=lambda s: lim[s.year])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prova-2026", action="store_true")
    p.add_argument("--candidatos", nargs="+", default=[],
                   help="nomes (ou começo dos nomes) dos bots que vão para a prova 2026")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.filterwarnings("ignore")

    print("Carregando dados...", flush=True)
    spot, funding, feats, rot = carregar(ate=FIM_2026 if args.prova_2026 else None)
    regra = RegraParaTodos()
    custo_lado = regra.taxa + regra.spread_slippage
    regime = regime_semanal_por_candle(spot)
    sem_wf = semanas_do_periodo(*ESTAGIO) + semanas_do_periodo(*TREINO)
    sem_b = amostra_b()
    sem_26 = prova_2026() if args.prova_2026 else []
    todas = sem_wf + sem_b + sem_26
    bench = resultados_semanais(spot, [], "1h", RegrasRH(), todas)[0][NOME_BENCH]
    amostras = {"Treino 2021-2023": [s for s in sem_wf if s >= pd.Timestamp(TREINO[0])],
                "Amostra B 2024-2025": sem_b}
    janelas = {"2021": [s for s in sem_wf if s.year == 2021], "2022": [s for s in sem_wf if s.year == 2022],
               "2023": [s for s in sem_wf if s.year == 2023], "2024 (B)": [s for s in sem_b if s.year == 2024],
               "2025 (B)": [s for s in sem_b if s.year == 2025]}
    if sem_26:
        amostras["Prova 2026"] = sem_26
        janelas["2026"] = sem_26
    n_tent = sum(json.loads(a.read_text(encoding="utf-8")).get("tentativas_total", 0)
                 for a in list(REL.glob("ml_parametros*.json")) + list(REL.glob("v0.3_params_*.json"))) + 20 + 12 + 11

    ret, ops = {}, {}
    # ---------------- referências
    r, o, _, _ = operar(Regua(), cache_prev("Regua", Regua(), feats, rot, todas, None, regime),
                        feats, rot, spot, funding, todas, regra, HORIZONTE)
    ret[Regua.nome], ops[Regua.nome] = r, o
    r, o, _, _ = rodar_luna(Luna, "Luna", feats, rot, spot, funding, todas, regra, regime)
    ret[Luna.nome], ops[Luna.nome] = r, o

    # ---------------- 1. Pânico
    panico = CompradoraDePanico()
    r, o, _, info = operar_panico(panico, feats, rot, spot, funding, todas, regra, HORIZONTE)
    ret[panico.nome], ops[panico.nome] = r, o
    sens = {}
    for f, v in SENSIBILIDADE:
        e = CompradoraDePanico(f, v)
        rs, os_, _, _ = operar_panico(e, feats, rot, spot, funding, todas, regra, HORIZONTE)
        sens[(f, v)] = (rs, os_)

    # ---------------- 2. Luna sem calendário, com e sem bloqueio de shorts
    r, o, d_lsc, _ = rodar_luna(LunaSemCalendario, "LunaSemCalendario", feats, rot, spot, funding, todas, regra, regime)
    ret[LunaSemCalendario.nome], ops[LunaSemCalendario.nome] = r, o
    d_lb, bloqueados = bloquear_shorts_contra_tendencia(d_lsc, feats)
    r, o = simular_comite(spot, funding, d_lb, todas, custo_lado, HORIZONTE)
    ret[NOME_LB], ops[NOME_LB] = r.rename(NOME_LB), o

    ret = pd.DataFrame(ret)
    print(f"\n(DSR leva em conta {n_tent} tentativas desde a v0.1.)")

    if args.prova_2026 and args.candidatos:
        # a prova 2026 só é "aberta" para os candidatos escolhidos; os outros ficam de fora
        for c in ret.columns:
            if not any(c.startswith(x) for x in args.candidatos):
                ret.loc[ret.index.isin(sem_26), c] = np.nan
                ops[c] = ops[c][~ops[c]["semana"].isin(sem_26)] if len(ops[c]) else ops[c]
    amostras_sens = {k: v for k, v in amostras.items() if k != "Prova 2026"}
    for nome_am, sem in amostras.items():
        rr = ret.reindex(sem).dropna(how="all").dropna(how="all", axis=1)
        print(f"\n=== {nome_am} ({len(rr)} semanas) ===")
        tab = resumo_amostra(rr, bench.reindex(rr.index), n_tent)
        print(fmt(tab.sort_values("Excesso médio", ascending=False)))
        tab.to_csv(REL / f"{VERSAO}_resumo_{nome_am.split()[0].lower()}.csv")
        reg = tabela_por_regime(rr, bench.reindex(rr.index))
        print("Retorno médio por semana em cada regime:")
        print(reg.pivot(index="Regime", columns="Bot", values="Retorno médio").reindex(REGIMES)
              .map(lambda x: f"{x:+.2%}").to_string())
    sh_jan = pd.DataFrame({j: {n: sh_anual(ret[n].reindex(s)) for n in ret.columns} for j, s in janelas.items()})
    sh_jan["Janelas positivas"] = (sh_jan > 0).sum(axis=1)
    print("\nSharpe anual por janela:")
    print(sh_jan.map(lambda x: f"{x:+.2f}" if isinstance(x, float) else str(x)).to_string())
    sh_jan.to_csv(REL / f"{VERSAO}_sharpe_janelas.csv")

    # ================= 1. Pânico em detalhe
    print("\n\n######## 1. RÉGUA COMPRADORA DE PÂNICO ########")
    info["ano"] = info["semana"].dt.year
    o_p = ops[panico.nome].copy()
    o_p["ano"] = pd.to_datetime(o_p["semana"]).dt.year if len(o_p) else []
    resumo_ano = info.groupby("ano")["sinais_na_semana"].sum().to_frame("Candles com sinal")
    if len(o_p):
        resumo_ano["Operações"] = o_p.groupby("ano").size()
        resumo_ano["Soma dos retornos"] = o_p.groupby("ano")["retorno"].sum()
        resumo_ano["Acerto"] = o_p.groupby("ano")["retorno"].apply(lambda x: (x > 0).mean())
    print("Sinais e operações por ano:")
    print(resumo_ano.fillna(0).round(4).to_string())
    for nome_am, sem in amostras.items():
        rob = pd.DataFrame({n: robustez_operacoes(ops[n][ops[n]["semana"].isin(sem)])
                            for n in (Regua.nome, panico.nome) if len(ops[n])})
        print(f"\nRobustez sem as melhores operações, {nome_am}:")
        print(rob.round(4).to_string())
    if len(o_p):
        o_p["regime"] = o_p["semana"].map(pd.Series(classificar(bench), index=bench.index))
        print("\nOperações do Pânico por regime da semana (todas as amostras):")
        print(o_p.groupby("regime")["retorno"].agg(["count", "sum", "mean", lambda x: (x > 0).mean()])
              .set_axis(["Operações", "Soma", "Média", "Acerto"], axis=1).reindex(REGIMES).round(4).to_string())
        print("\nOperações do Pânico por motivo de saída:")
        print(o_p.groupby("motivo")["retorno"].agg(["count", "sum", "mean"]).round(4).to_string())
    print("\nTeste de sensibilidade (Sharpe anual; os limites oficiais são faixa 0,20 e p70):")
    linhas = {}
    for (f, v), (rs, os_) in sens.items():
        linhas[f"faixa <= {f:.2f}, vol >= p{v}"] = {
            **{nome_am: sh_anual(rs.reindex(sem)) for nome_am, sem in amostras_sens.items()},
            "Operações (total)": len(os_)}
    sens_t = pd.DataFrame(linhas).T
    print(sens_t.to_string(formatters={c: "{:+.2f}".format for c in amostras_sens} | {"Operações (total)": "{:.0f}".format}))
    sens_t.to_csv(REL / f"{VERSAO}_panico_sensibilidade.csv")

    # ================= 2. Luna
    print("\n\n######## 2. LUNA SEM CALENDÁRIO: COM E SEM BLOQUEIO DE SHORTS ########")
    for nome_am, sem in amostras.items():
        m = np.isin(bloqueados.index.to_period("W-SUN").start_time, sem)
        o1 = ops[LunaSemCalendario.nome]
        o1 = o1[o1["semana"].isin(sem)]
        v = o1[o1["lado"] == -1]
        print(f"\n{nome_am}: candles com venda bloqueada: {int(bloqueados[m].sum())} | vendas da Luna sem calendário: "
              f"{len(v)}, soma {v['retorno'].sum():+.1%}")
        comp = {}
        for n in (LunaSemCalendario.nome, NOME_LB, Luna.nome):
            rr = ret[n].reindex(sem).dropna()
            comp[n] = {"Sharpe": sh_anual(rr), "Excesso médio": (rr - bench.reindex(rr.index)).mean(),
                       "Queda máxima": queda_maxima((1 + rr).cumprod())}
        print(pd.DataFrame(comp).T.to_string(formatters={"Sharpe": "{:+.2f}".format, "Excesso médio": "{:+.2%}".format,
                                                         "Queda máxima": "{:+.1%}".format}))

    ret.to_csv(REL / f"{VERSAO}_semanas.csv")
    pd.concat(ops, names=["bot"]).to_csv(REL / f"{VERSAO}_operacoes.csv")
    if args.prova_2026:
        reg_arq = REL / "registro_da_prova.csv"
        antigas = [pd.read_csv(reg_arq)] if reg_arq.exists() else []
        nova = pd.DataFrame({"quando": [pd.Timestamp.now()],
                             "parametros": [f"v0.5 prova 2026: {', '.join(args.candidatos) or 'todos'}"]})
        pd.concat(antigas + [nova]).to_csv(reg_arq, index=False)
    print(f"\nTabelas em {REL}. Lembrete: resultado passado não garante resultado futuro.")


if __name__ == "__main__":
    main()
