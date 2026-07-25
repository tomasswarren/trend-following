# Guia Final — Retrospectiva e Próximos Passos

Este documento fecha o projeto com uma leitura crítica do que foi feito nas cinco fases —
não é uma análise nova, é uma síntese honesta do que já está registrado em
[`LOG_DIVERGENCIAS.md`](log_divergencias.html) e [`AUDITORIA.md`](auditoria.html), organizada
em três perguntas: o que pecou, o que deve melhorar, e o que olhar à frente. O espírito é o
mesmo do "Caminho 3" da agenda de pesquisa: reportar o que não funcionou ou não pôde ser
feito é tão importante quanto reportar o que funcionou.

## O que pecou

<div class="callout pecou">

**Universo estreito e sem Europa.** Os 13 instrumentos cobrem EUA, Japão, câmbio e
commodities — mas nenhum índice de ações ou bond soberano europeu, porque o yfinance só
oferece contratos listados em bolsas americanas (CME/CBOT/NYMEX/COMEX). Isso afasta o
universo do Moskowitz et al. (2012) original (58 contratos, múltiplos mercados
desenvolvidos) de um jeito que nenhuma escolha metodológica consegue compensar — é uma
limitação de dado, não de método.

**Fonte única sem rollover documentado.** yfinance entrega séries contínuas já prontas, mas
a metodologia de rollover da Yahoo não é pública. Isso foi uma decisão explícita do usuário
(simplicidade e reprodutibilidade sobre profundidade histórica), mas é uma fragilidade real:
não sabemos exatamente como a Yahoo trata a data de troca de contrato, e o cross-check contra
o TurtleTrader (Fase 1) mostrou correlação de só 0,81 e 0,74 para petróleo e libra — divergência
material, não um detalhe.

**Resultado estatisticamente frágil.** O Sharpe anualizado do modelo canônico (≈0,36) tem
intervalo de confiança de 95% (Newey-West) que toca valores próximos de zero. O DSR do
melhor sinal testado (0,91) fica abaixo do limiar de 0,95 da agenda. Isso não é uma falha de
implementação — é o resultado honesto de replicar o modelo numa amostra menor e mais recente
do que a original (2000-2026 vs. 1985-2009 do paper, universo de 13 vs. 58 contratos).

**H4 (condicionalidade) não confirmada.** O modelo condicionado por regime não reduziu
CVaR/drawdown em relação ao modelo base — o drawdown máximo do condicionado (-25,0%) foi
pior que o do base (-23,0%). O mecanismo de proteção (desconto de posição por duração de
tendência) parece cortar tendências ainda saudáveis sem necessariamente evitar os piores
dias, algo consistente com o achado de que γ do estado `tendencia` é sistematicamente menor
que 1 (tendências não ficam mais frágeis com o tempo nesta amostra).

**Amostras pequenas para o hazard do estado `crash`.** Cada instrumento tem só 5-30 sojourns
completos de crash (contra 126-194 de tendência/neutro) — o ajuste de máxima verossimilhança
do Weibull para esse estado é bem mais incerto, e o próprio sinal de $\gamma$ (>1 ou <1) saiu
misto entre os 13 instrumentos, sem um padrão único para reportar com confiança.

**Uma etapa do protocolo de boas práticas ainda não foi executada.** O checklist de
`Backtesting_TrendFollowing_Melhores_Praticas.pdf` (Seção 12) lista 11 etapas — este projeto
cobre a maioria; a Etapa 8 (teste de permutação de Monte Carlo) foi implementada na
[Fase 6](notebooks/fase6_robustez_reamostragem.html), junto com três técnicas de reamostragem
adicionais (comprimento mínimo de backtest, bootstrap em blocos, CPCV) não previstas no
checklist original mas pesquisadas para o mesmo objetivo. A Etapa 4 (modelagem de custo de
transação) continua pendente, por falta de escopo na sessão, não por decisão metodológica
deliberada — é uma lacuna real, não uma divergência documentada.

</div>

## O que deve melhorar

<div class="callout melhorar">

**Correção de teste múltiplo mais rigorosa se o grid crescer.** O DSR usado em H1 assume
N=3 tentativas nominais (binário, tanh, cúbico), sem ajustar para a correlação entre elas
(Apêndice A.3 de Bailey & López de Prado, 2014) — foi uma escolha conservadora (documentada),
mas se este projeto testar mais variantes no futuro, o ajuste de N efetivo por correlação
deveria ser implementado, não continuar sendo aproximado pela contagem nominal.

**Custo de transação explícito.** Nenhuma fase deste projeto desconta custo de corretagem,
slippage ou impacto de mercado do retorno bruto — o protocolo de boas práticas (Seção 10) é
enfático que trend-following é especialmente vulnerável a isso (a estratégia compra
ativos que já estão subindo, o que tende a piorar a execução). Todos os números de Sharpe/
CAGR reportados neste projeto são antes de custo — provavelmente otimistas.

**Revisar a regra de "estado predominante do portfólio".** A Fase 5 define o estado do dia
como `crash` se qualquer um dos 13 instrumentos estiver crashando — uma escolha razoável mas
não testada contra alternativas (ex.: exigir uma fração mínima de instrumentos em crash, não
só um). Vale testar a sensibilidade do painel de regime a essa regra.

**Sensibilidade de janela mais ampla.** O Newey-West usa 12 lags (ligado ao horizonte de
formação do sinal) e o walk-forward usa passo de 1 ano — ambos checados com um gráfico de
sensibilidade pontual (Fase 2 e Fase 3), mas nunca com uma varredura sistemática combinando
múltiplas escolhas simultaneamente.

</div>

## O que olhar à frente

<div class="callout futuro">

**Teste de permutação de Monte Carlo, comprimento mínimo de backtest, bootstrap em blocos e
CPCV** — implementados na [Fase 6](notebooks/fase6_robustez_reamostragem.html), adicionada
depois deste guia ter sido escrito pela primeira vez. Ver lá os resultados e a interpretação
completa; esta lista deixa de listá-los como pendência.

**Extensão de universo/histórico.** Se uma fonte gratuita cobrindo Europa/Ásia com
profundidade histórica maior aparecer no futuro (o TurtleTrader está congelado desde 2002,
mas pode haver outras fontes), vale reconstruir o universo mais próximo do Moskowitz
original.

**Re-especificação do estado de crash.** O gatilho atual (vol > percentil 90 E skew <
percentil 10, simultâneos) é raro por construção — menos de 1% dos dias na maioria dos
instrumentos. Vale testar critérios menos conjuntivos (ex.: só vol alta, ou um score
contínuo em vez de um indicador binário) para ver se capturam melhor os drawdowns reais do
portfólio.

**Comparação com momentum de corte transversal.** Este projeto só estuda TSMOM (momentum de
série temporal, por ativo). Momentum de corte transversal (comprar os "vencedores" e vender
os "perdedores" relativos dentro do mesmo universo, no mesmo período) é um fenômeno
relacionado mas estatisticamente distinto — compará-los explicitamente seria uma extensão
natural.

</div>

## Uma nota final

Cada um dos pontos acima já estava, em algum grau, registrado ao longo do projeto — este
guia só os reúne num único lugar, de propósito, para que ninguém precise garimpar cinco
notebooks e dois logs para responder "o que vocês não fizeram, e por quê". Isso é
deliberado: um projeto de pesquisa que só mostra o que funcionou é menos confiável do que um
que documenta, com a mesma clareza, os limites do que foi construído.
