# Quinto resultado (v0.5)

> **Atualização:** a prova 2026 já foi rodada e os dois candidatos foram reprovados. Veja [RESULTADOS_prova_2026.md](RESULTADOS_prova_2026.md).

**Resumo:**

- **A "Luna sem calendário + bloqueio de shorts" teve o melhor resultado do projeto até aqui.** Na amostra B, ela fez Sharpe +1,07, acima do BTC (+0,76), com queda máxima de só 14,5%, contra 37,5% do BTC. Foi positiva em 4 de 5 janelas e melhorou também no treino. Ainda perde do BTC no retorno médio por semana (-0,19%), porque fica de fora em parte das altas.
- **A Régua compradora de pânico não fez nenhuma operação, e isso é um resultado.** A regra para todos vetou todas as entradas: no histórico, quando os três sinais apareceram juntos, o preço bateu o stop tantas vezes quanto o alvo. Depois dos custos, o valor esperado ficou perto de zero ou negativo. Isso vale para os 9 limites testados.
- **Atenção:** o bloqueio de shorts nasceu de uma observação feita na amostra B (v0.4). Por isso, o resultado dele na amostra B precisa ser confirmado na **prova 2026** antes de valer alguma coisa.

## O que o Carlos mudou

| # | Mudança | Como foi implementada |
|---|---|---|
| 1 | Régua compradora de pânico (prioridade máxima) | Uma regra simples, sem Machine Learning. O sinal acende quando três condições acontecem juntas: preço nos 20% mais baixos da faixa das últimas 168h, funding negativo e volatilidade acima do percentil 70 do último ano (só com o passado). As probabilidades de alvo, stop e tempo vêm da frequência dos sinais anteriores, e a regra para todos decide se compensa. Só compra. Os limites foram fixados antes de rodar. A Régua original não mudou. |
| 1b | Teste de sensibilidade | A mesma estratégia com faixa ≤ 0,10 / 0,20 / 0,30 e volatilidade ≥ p60 / p70 / p80. Serve só para ver se o resultado se sustenta, não para escolher limites. |
| 2 | Luna sem calendário como referência experimental | Igual à v0.4. |
| 2b | Bloquear shorts contra a tendência de 6 semanas | Nenhuma venda quando o retorno das últimas 6 semanas é positivo. É a mesma Luna sem calendário, com só essa mudança. |
| 3 | Comitê | Pausado. |
| 4 | Xavier | Pausado. |

## Amostra B: 84 semanas (2024 e 2025)

| Bot | Diferença média por semana | Retorno no período | Sharpe anual | Queda máxima | Capture (altas) | Downside (quedas) |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **Luna sem calendário + bloqueio** | **-0,19%** | **+39,7%** | **+1,07** | **-14,5%** | **+9%** | **-10%** |
| Luna sem calendário | -0,47% | +6,9% | +0,28 | -21,1% | -5% | -15% |
| Régua (original) | -0,48% | +8,1% | +0,31 | -18,5% | +6% | 0% |
| Luna (original) | -0,84% | -20,9% | -0,41 | -31,7% | -6% | +3% |
| Pânico | não operou | 0% | – | 0% | – | – |
| *BTC (buy and hold)* | – | – | *+0,76* | *-37,5%* | *100%* | *100%* |

## Treino: 2021 a 2023 (156 semanas)

| Bot | Diferença média por semana | Retorno no período | Sharpe anual | Queda máxima |
|---|:-:|:-:|:-:|:-:|
| Régua (original) | **+0,11%** | **+48,3%** | **+0,57** | -62,2% |
| Luna (original) | -0,06% | +20,4% | +0,37 | -37,9% |
| **Luna sem calendário + bloqueio** | -0,16% | +7,1% | +0,22 | **-32,6%** |
| Luna sem calendário | -0,39% | -27,2% | -0,36 | -38,2% |
| Pânico | não operou | 0% | – | 0% |
| *BTC* | – | *-19,8%* | *+0,20* | *-78,9%* |

### Sharpe anual por janela

| Bot | 2021 | 2022 | 2023 | 2024 (B) | 2025 (B) | Positivas |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| **Luna sem calendário + bloqueio** | +0,81 | +0,04 | -0,30 | **+0,96** | **+1,17** | **4 de 5** |
| Régua (original) | +1,28 | +1,03 | -1,35 | +0,49 | +0,13 | 4 de 5 |
| Luna sem calendário | -0,33 | +0,74 | -1,14 | +0,09 | +0,58 | 3 de 5 |
| Luna (original) | +1,53 | -0,13 | -0,51 | -0,60 | -0,15 | 1 de 5 |

## 1. Régua compradora de pânico: por que ela não operou?

O sinal acendeu em 285 candles entre 2020 e 2025 (182 deles em 2022). Mas a regra para todos olha o que aconteceu depois dos sinais anteriores, e o que se viu foi um cara ou coroa:

| Começo do ano | Sinais anteriores | Bateu o stop | Deu o tempo | Bateu o alvo | Valor esperado da compra (após custos) |
|---|:-:|:-:|:-:|:-:|:-:|
| 2022 | 27 (menos de 30: não opera) | 47% | 3% | 50% | +0,54% |
| 2023 | 209 | 39% | 23% | 38% | -0,18% |
| 2024 | 245 | 35% | 32% | 34% | -0,19% |
| 2025 | 272 | 32% | 32% | 36% | +0,09%, abaixo do mínimo de retorno/risco |

Ou seja, "comprar o pânico" como regra fixa não tem vantagem. As grandes compras da Régua dependem de alguns poucos momentos extremos (crash de mar/2020, Luna/Terra, FTX), e a combinação simples de faixa, funding e volatilidade não separa esses momentos dos outros sinais. O teste de sensibilidade deu o mesmo com os 9 limites: nenhuma operação. A Régua original continua sendo o bot mais sólido entre os de regra simples.

## 2. Luna sem calendário: com e sem bloqueio de shorts

| Amostra | Candles com venda bloqueada | Vendas sem bloqueio (soma) | Sharpe sem bloqueio | **Sharpe com bloqueio** |
|---|:-:|:-:|:-:|:-:|
| Treino 2021-2023 | 589 | -12,1% | -0,36 | **+0,22** |
| Amostra B | 437 | -9,2% | +0,28 | **+1,07** |

O bloqueio melhorou as duas amostras, e não só a amostra B. Ele cortou as perdas nas semanas de alta moderada (de -1,81% para -0,73% por semana na amostra B) e deixou a Luna ganhar mais nas altas fortes (de +0,65% para +1,28%). O preço disso é ganhar menos nas quedas fortes, porque ela vende menos.

## O que aprendemos

1. **A Luna sem calendário + bloqueio é o melhor candidato até aqui:** Sharpe acima do BTC na amostra B, menos da metade da queda máxima e 4 de 5 janelas positivas.
2. **Uma regra simples tirada das melhores operações não basta.** O pânico explica as melhores operações da Régua, mas não prevê quais pânicos vão virar lucro.
3. **A regra para todos funcionou:** ela impediu a estratégia de pânico de operar num sinal sem vantagem.
4. **Cuidado com o otimismo:** o bloqueio foi sugerido olhando a amostra B. Só a prova 2026 pode confirmar que ele vale de verdade.
5. **Ainda não há evidência estatística forte.** O Deflated Sharpe da melhor Luna foi 3%, descontando 558 tentativas desde a v0.1.

## Sugestões para a v0.6

1. **Prova 2026 agora, com 2 candidatos:** a Luna sem calendário + bloqueio e a Régua original, uma única vez. É o próximo passo mais importante, porque confirma (ou derruba) o que a amostra B sugeriu.
2. **Se a Luna passar na prova 2026:** começar o paper trading na testnet da Binance com ela, sem mudar nada.
3. **Se não passar:** voltar para a Régua original e investigar se dá para reconhecer os pânicos "verdadeiros" com informação que existe no momento (liquidações, open interest despencando).
4. **Arquivar a estratégia de pânico com regra fixa.**

Detalhes completos: [`relatorios/saida_v0.5.txt`](relatorios/saida_v0.5.txt). Versões anteriores: [v0.4](RESULTADOS_v0.4.md), [v0.3](RESULTADOS_v0.3.md), [v0.2](RESULTADOS_v0.2.md) e [v0.1](RESULTADOS.md).

> Resultado passado não garante resultado futuro. Projeto de estudo, sem dinheiro real.
