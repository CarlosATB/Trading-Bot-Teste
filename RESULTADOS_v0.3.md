# Terceiro resultado (v0.3)

**Resumo:** a v0.3 testou as quatro frentes numa amostra nova, as 84 semanas de 2024 e 2025 que nunca tinham sido vistas (**amostra B**). O resultado foi duro e útil:

- **A Luna não repetiu a v0.2.** Na amostra B ela perdeu do BTC por 0,84% por semana. O bom resultado da prova sorteada provavelmente foi sorte, como a "chance de ser sorte" de 13% já indicava.
- **O comitê superou a Luna** nas duas amostras, com custos. Mas o detector de regime não consegue prever o regime (acerta quase como um sorteio), e na amostra B o comitê ficou praticamente igual à Régua sozinha.
- **O Xavier [Sharpe + drawdown] foi o mais consistente** dos três objetivos, mas ficou negativo em 4 das 5 janelas.
- **A Régua 2 piorou** em relação à Régua original nas 5 janelas.
- **A Régua original é o bot mais robusto até aqui:** Sharpe positivo em 4 das 5 janelas. A vantagem dela nas quedas, porém, depende de poucas operações.

Nenhum bot está pronto para a prova final de 2026, que continua guardada.

## O que o Carlos mudou

| Frente | Mudança | Como foi implementada |
|---|---|---|
| Amostras | Validar fora das semanas já vistas | **Amostra B**: as 84 semanas de 2024-2025 que não foram sorteadas. **Prova 2026**: guardada, não rodou. As 20 sorteadas, já vistas duas vezes, saíram das decisões. |
| 1. Luna | Referência, sem mexer nela | Rodada exatamente como na v0.2. Análise de SHAP das features, das operações, da concentração em poucas semanas e do resultado na amostra B. |
| 2. Xavier | Validar em 2 anos e comparar objetivos | Os parâmetros de cada período são escolhidos com os 2 anos anteriores. Três objetivos comparados em 5 janelas: precisão, Sharpe e Sharpe - 2 × queda máxima. |
| 3. Comitê | Luna + Régua + HOLD, sem olhar o futuro | Um detector de regime (LightGBM) estima, só com dados até aquele candle, o regime das próximas 168h. Queda forte provável: a Régua opera. Alta ou lateral provável: a Luna opera. No resto, HOLD. Os limiares de cada ano são escolhidos com os 2 anos anteriores. |
| 4. Régua 2 | Linha própria, sem mexer na Régua | 11 features de short (queda rápida, rompimento de fundo, funding lotado, OI subindo com o preço caindo, candle de liquidação...) e regularização elastic-net, escolhida com os 2 anos anteriores. |
| Lucas e Tereza | Demitidos | Retirados do plano. |

A regra para todos, os custos (0,15% por lado) e as regras do RH não mudaram.

## Amostra B: 84 semanas nunca vistas (2024 e 2025)

| Bot | Semanas ganhando do BTC | Diferença média por semana | Sharpe anual | Queda máxima | Capture (altas) | Downside (quedas) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **Comitê** (Luna + Régua + HOLD) | 42% | -0,47% | +0,31 | -23,5% | +7% | 0% |
| **Régua** (original) | 43% | -0,48% | +0,31 | **-18,5%** | +6% | 0% |
| **Luna** | 43% | -0,84% | -0,41 | -31,7% | -6% | +3% |
| Xavier [Sharpe + drawdown] | 45% | -0,86% | -0,46 | -22,0% | -10% | -2% |
| Xavier [Sharpe] | 40% | -1,08% | -1,62 | -35,1% | -8% | +13% |
| Xavier [precisão] | 43% | -1,09% | -1,50 | -35,7% | -11% | +9% |
| Régua 2 | 40% | -1,28% | -1,70 | -47,0% | -9% | +22% |
| *BTC (buy and hold)* | – | – | *+0,76* | *-37,5%* | *100%* | *100%* |

Nesse período o BTC subiu bem (Sharpe +0,76), e nenhum bot ganhou dele na média.

## Treino: 2021 a 2023 (156 semanas)

| Bot | Diferença média por semana | Retorno no período | Sharpe anual | Queda máxima |
|---|:-:|:-:|:-:|:-:|
| Régua (original) | **+0,11%** | +48,3% | +0,57 | -62,2% |
| **Comitê** | +0,08% | **+48,9%** | **+0,64** | -40,1% |
| Luna | -0,06% | +20,4% | +0,37 | **-37,9%** |
| Xavier [precisão] | -0,20% | -2,9% | +0,08 | -32,9% |
| Xavier [Sharpe + drawdown] | -0,63% | -49,5% | -0,89 | -57,6% |
| Xavier [Sharpe] | -0,82% | -63,9% | -1,17 | -70,2% |
| Régua 2 | -1,00% | -74,9% | -1,13 | -80,1% |
| *BTC* | – | *-19,8%* | *+0,20* | *-78,9%* |

## Frente 1: por que a Luna melhorou na v0.2?

**Ela repete o resultado em outra amostra? Não.**

| Amostra | Semanas | Diferença média por semana | Intervalo de 95% | Semanas ganhando |
|---|:-:|:-:|:-:|:-:|
| Prova sorteada (v0.2) | 20 | +0,05% | – | 65% |
| Treino 2021-2023 | 156 | -0,06% | -1,53% a +1,37% | 50% |
| **Amostra B** | 84 | **-0,84%** | -2,30% a +0,59% | 43% |

**Depende de poucas semanas?** Tirando as 3 melhores semanas, a diferença média na amostra B cai de -0,84% para -1,40%.

**Quais operações deram o resultado?** Na amostra B, as compras empataram (soma -0,9%) e as vendas (short) perderam (soma -15,9%). Ela ganhou nas semanas de alta forte (+20,4%) e lateral (+10,0%), e perdeu nas de alta moderada (-26,6%) e queda forte (-16,4%). As 10 melhores operações foram todas compras que bateram no alvo.

**Quais features mais pesaram?** As 9 features novas da v0.2 somam 18,7% do peso total (SHAP). A melhor delas, `alta_do_fundo_168h`, ficou em 4º lugar. Mas a feature de maior peso foi `dia_sin`, o dia da semana. Isso é um sinal de alerta: o modelo pode estar decorando padrões de calendário que não se repetem. As razões long/short dos futuros (`top_ls_posicoes`, `ls_contas`) vêm em seguida.

## Frente 2: Xavier em recuperação

Sharpe anual em cada janela (cada uma fora da escolha dos parâmetros):

| Objetivo | 2021 | 2022 | 2023 | 2024 (B) | 2025 (B) | Mediana | Janelas vencidas |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Precisão | **+0,32** | **+0,50** | -1,17 | -1,64 | -1,35 | -1,17 | 2 |
| Sharpe | -1,21 | -1,38 | -1,27 | -1,78 | -1,44 | -1,38 | 0 |
| **Sharpe + drawdown** | -1,08 | -0,77 | **-0,92** | **-1,11** | **+0,33** | **-0,92** | **3** |

O Sharpe + drawdown é o mais consistente: venceu 3 de 5 janelas e tem a melhor mediana. Ainda assim, ficou negativo em 4 das 5 janelas. Otimizar só o Sharpe foi o pior nas 5 janelas, o que confirma o overfitting visto na v0.2.

## Frente 3: comitê Luna + Régua + HOLD

| Amostra | Quem comandou | Comitê: Sharpe / diferença média | Luna: Sharpe / diferença média | Superou a Luna? |
|---|---|:-:|:-:|:-:|
| Treino 2021-2023 | Luna 73%, Régua 20%, HOLD 7% | +0,64 / +0,08% | +0,37 / -0,06% | **sim** |
| Amostra B | Luna 81%, HOLD 13%, Régua 6% | +0,31 / -0,47% | -0,41 / -0,84% | **sim** |

O critério combinado foi cumprido: o comitê superou a Luna em Sharpe e na diferença média, com custos. **Mas há um porém importante:** o detector de regime não sabe prever o regime. Na amostra B, quando a semana foi de queda forte, ele apontou queda forte só 11% das vezes, perto do que um sorteio daria (20%). O ganho do comitê parece vir de ele trocar uma parte da Luna pela Régua e pelo HOLD, e não de prever o regime. Na amostra B, ele ficou praticamente igual à Régua sozinha.

## Frente 4: Régua evoluindo sozinha

**O que faz a Régua acertar nas quedas?** Os coeficientes mostram uma estratégia de reversão: ela vende quando o preço está no alto da faixa das últimas 168h (`posicao_faixa_168h`), quando muita gente está comprada (`ls_contas`, `funding_z`) e quando o número de negócios dispara (`negocios_z`).

**Depende de poucas operações? Sim.**
- No treino, a soma das operações foi +57%, e as 10 melhores respondem por 54% disso. Nas semanas de queda forte, ela somou +108% com 61% de acerto.
- Na amostra B, a soma foi +14%. Sem as 10 melhores operações, ficaria em -15%.

**A Régua 2 melhorou? Não.** Ela perdeu da Régua original nas 5 janelas, por exemplo 2024: -2,03 contra +0,49 de Sharpe. As features de short e o elastic-net pioraram o modelo. A Régua 2 dessa forma fica arquivada, e a Régua original continua intocada.

## O que aprendemos

1. **Uma prova de 20 semanas é pouco.** O "melhor resultado" da v0.2 não se repetiu em 84 semanas novas. Daqui para frente, a amostra B é a régua principal.
2. **A Régua original é o candidato mais sólido.** Ela teve Sharpe positivo em 4 das 5 janelas e a menor queda máxima na amostra B. A vantagem dela é concentrada em poucas vendas nas quedas.
3. **O detector de regime precisa melhorar antes de o comitê ser levado a sério.** Ele não acerta o regime.
4. **Xavier:** fica com o objetivo Sharpe + drawdown, ainda sem resultado positivo.
5. **Alerta na Luna:** o dia da semana é a feature mais forte dela, o que é um forte candidato a padrão decorado.
6. **Ainda não há evidência de habilidade.** O Deflated Sharpe ficou abaixo de 3% para todos, já descontando 535 tentativas desde a v0.1.

## Sugestões para a v0.4

1. Luna: testar sem as features de calendário (dia e hora) e ver se ela fica mais estável.
2. Comitê: um detector mais simples e explicável (tendência de 6 semanas + volatilidade) no lugar do LightGBM, ou trocar o detector por "Régua quando a Luna não tem confiança".
3. Régua: trabalhar na Régua original, que funciona. Reduzir as perdas nas semanas laterais (soma de -40,5% no treino) com um filtro de volatilidade, em vez de adicionar features.
4. Prova 2026: guardar até algum bot ganhar do BTC na amostra B.

Detalhes completos: [`relatorios/saida_v0.3.txt`](relatorios/saida_v0.3.txt). Versões anteriores: [v0.2](RESULTADOS_v0.2.md) e [v0.1](RESULTADOS.md).

> Resultado passado não garante resultado futuro. Projeto de estudo, sem dinheiro real.
