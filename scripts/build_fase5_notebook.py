"""Gera notebooks/fase5_painel_portfolio.ipynb (mesmo padrão dos builders anteriores)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(r"""# Fase 5 — Painel de Portfólio

Esta fase não vem da agenda original (que termina na [Fase 4](fase4_eixo_complementar.html)) —
foi pedida pelo usuário após uma auditoria completa das Fases 1-4 (ver
[Auditoria](../auditoria.html)), porque as métricas e visualizações de performance até ali (uma
curva de patrimônio + 3 números por fase) são insuficientes para avaliar a estratégia com o
rigor de um **tearsheet** profissional — o tipo de relatório de uma página que gestores de
fundos sistemáticos usam para resumir o comportamento de risco e retorno de uma estratégia de
forma padronizada e comparável.

## Por que um Sharpe sozinho não conta a história toda

As fases anteriores reportaram, repetidamente, o Sharpe anualizado como métrica central de
avaliação. O Sharpe é útil e é o padrão da literatura acadêmica que este projeto replica, mas
ele tem uma limitação prática importante: é uma média de retorno dividida por um
desvio-padrão, e essa razão **não diz nada sobre a experiência de carregar a estratégia no
tempo** — quão fundo e por quanto tempo o patrimônio caiu antes de se recuperar, se os
retornos são simetricamente distribuídos ou dominados por poucos dias extremos, se a
estratégia "sangra" devagar em long-only ruim ou cai abruptamente. Um investidor real sente
drawdown e tempo de recuperação de forma muito mais visceral do que sente um desvio-padrão
anualizado. Esta fase constrói o conjunto de métricas e gráficos que a indústria usa
especificamente para capturar esses aspectos.

**Metodologia pesquisada especificamente para esta fase** (ver
[`LOG_DIVERGENCIAS.md`](../log_divergencias.html)): o conjunto de métricas e gráficos abaixo
segue o padrão dos tearsheets de `pyfolio` (Quantopian) e `QuantStats`, as duas referências
mais citadas para relato de performance de estratégias sistemáticas em Python, mais o padrão
de relato condicionado a regime da literatura de "crisis alpha" (Kaminski & Greyserman, 2014;
Kaminski/AlphaSimplex, 2020) — discutida em detalhe mais abaixo. Fórmulas implementadas
diretamente em [`src/metrics.py`](../src/metrics.py), cada uma citada antes de usada.

## As três séries comparadas, e por que cada uma

- **Base**: modelo canônico da [Fase 2](fase2_replicacao.html) (sinal binário + vol-scaling),
  calibrado a 10% vol-alvo — a especificação central deste projeto.
- **Condicionado**: modelo da [Fase 4](fase4_eixo_complementar.html) (regra de
  condicionalidade de regime aplicada), mesmo vol-alvo — testa se a redução adaptativa de
  posição por regime, vista isoladamente na Fase 4, se sustenta num painel de métricas mais
  amplo.
- **Benchmark**: a variante "vol-scaling isolada, sem sinal direcional" já construída na
  [Fase 2](fase2_replicacao.html) — confirmado com o usuário como benchmark de comparação, e
  não é uma escolha arbitrária: é **exatamente** o portfólio que resulta de manter todos os
  instrumentos sempre comprados (nunca vendidos), com posições dimensionadas só por paridade
  de risco, sem nenhum componente de tendência. Comparar a estratégia completa contra esse
  benchmark responde a pergunta central que a decomposição da Fase 2 já levantou: o
  componente direcional de tendência agrega valor *acima* do que a simples paridade de risco
  buy-and-hold já entregaria? Um benchmark de índice de mercado tradicional (ex.: S&P 500)
  seria menos informativo aqui, porque misturaria a questão "tendência funciona?" com a
  questão completamente diferente "esse portfólio multi-ativo supera ações americanas?" — o
  benchmark escolhido isola exatamente a pergunta que interessa. Calibrado ao mesmo vol-alvo
  para uma comparação de risco equivalente.""")

code(r"""import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import yaml

from src.replication import calibrate_c, load_universe_prices, unscaled_portfolio_returns
from src.returns import load_decisions
from src.conditionality import build_conditioned_and_base_returns, portfolio_predominant_state
from src import metrics

with open(REPO_ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
    universe = yaml.safe_load(f)
with open(REPO_ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
decisions = load_decisions()
vol_alvo = params["fase2_replicacao_dirigida"]["vol_alvo_anual"]

RAW_DIR = REPO_ROOT / "data" / "raw"
prices = load_universe_prices(universe, decisions)
raw_data = {t: pd.read_csv(RAW_DIR / f"{t.replace('=', '_')}.csv", index_col=0, parse_dates=True) for t in prices}""")

code(r"""resultado = build_conditioned_and_base_returns(prices, raw_data, params, decisions)
r_base = resultado["retorno_base"]
r_condicionado = resultado["retorno_condicionado"]

r_benchmark_nao_escalado, _ = unscaled_portfolio_returns(prices, usar_sinal=False, usar_vol_scaling=True)
c_bench = calibrate_c(r_benchmark_nao_escalado, vol_alvo)
r_benchmark = c_bench * r_benchmark_nao_escalado

series = {"base": r_base, "condicionado": r_condicionado, "benchmark": r_benchmark}
print({nome: (len(r), r.index.min().date(), r.index.max().date()) for nome, r in series.items()})""")

md(r"""## Estatísticas de resumo

Cada métrica abaixo é definida em [`src/metrics.py`](../src/metrics.py), seguindo as
convenções do pyfolio/QuantStats. Antes de olhar a tabela, vale entender o que cada uma
pergunta especificamente — elas não são redundantes entre si, cada uma captura um aspecto
diferente do comportamento da estratégia:

- **CAGR** (*Compound Annual Growth Rate*): a taxa de crescimento anual composta que, aplicada
  repetidamente, levaria do patrimônio inicial ao patrimônio final observado — "que taxa fixa
  anual teria produzido este mesmo resultado". Diferente da média aritmética de retornos, o
  CAGR já incorpora o efeito de composição (juros sobre juros), então é a medida correta de
  "retorno médio" quando se fala de crescimento de patrimônio ao longo de vários anos.
- **Vol anual**: o desvio-padrão dos retornos diários, anualizado (multiplicado pela raiz de
  252) — a medida de dispersão convencional, sem distinguir ganhos de perdas.
- **Sharpe anual**: retorno médio anualizado sobre volatilidade anualizada — a métrica central
  já usada nas fases anteriores, repetida aqui para comparação lado a lado.
- **Sortino**: como o Sharpe, mas o denominador usa só o desvio-padrão dos retornos **abaixo**
  de um limiar mínimo aceitável (aqui, zero) — a "downside deviation". A lógica por trás é que
  um investidor não se importa com volatilidade *positiva* (dias muito bons não são um risco a
  penalizar); o Sortino corrige essa assimetria que o Sharpe ignora, tratando só a variação
  para baixo como "risco" de fato.
- **Calmar**: CAGR dividido pelo valor absoluto do drawdown máximo — responde "quanto retorno
  anualizado a estratégia gera para cada unidade da pior perda de pico a vale já sofrida?". É
  uma métrica popular entre CTAs porque penaliza diretamente o pior cenário histórico, que é
  frequentemente o que mais importa na prática para decisões de alocação de capital.
- **Omega**: a razão entre a soma de todos os ganhos acima de um limiar e a soma de todas as
  perdas abaixo dele (Keating & Shadwick, 2002) — ao contrário do Sharpe e do Sortino, que só
  usam média e desvio-padrão (os dois primeiros momentos estatísticos), o Omega usa a
  distribuição inteira de retornos, capturando também assimetria e caudas sem precisar
  estimar separadamente skewness e curtose.
- **Skewness / Kurtosis (crua)**: assimetria e "peso de cauda" da distribuição de retornos
  diários — relevantes aqui porque a [Fase 1](fase1_fundacao.html) e a
  [Fase 3](fase3_eixo_principal.html) já documentaram que retornos de trend-following são
  tipicamente não-normais (dominados por poucos eventos extremos), o que afeta a
  interpretação de qualquer métrica baseada em suposição de normalidade.
- **Tail ratio**: valor absoluto do percentil 95 dividido pelo percentil 5 dos retornos —
  compara literalmente "quão gorda" é a cauda direita (ganhos extremos) contra a cauda
  esquerda (perdas extremas); acima de 1 indica caudas positivas mais pronunciadas que
  negativas.
- **VaR (Value at Risk) vs. CVaR (Conditional VaR)**: o VaR de 95% é o retorno no percentil 5
  da distribuição — "há 5% de chance de perder pelo menos este valor num dia". O CVaR (também
  chamado *Expected Shortfall*) vai um passo além: é a **média** dos retornos que já estão
  além desse percentil — "dado que estamos entre os piores 5% dos dias, qual é a perda média
  esperada?". O CVaR é considerado uma medida de risco de cauda mais informativa que o VaR
  porque o VaR não diz nada sobre *quão ruim* pode ser além do limiar (dois portfólios podem
  ter o mesmo VaR de 95% com perdas de cauda radicalmente diferentes; o CVaR distingue os
  dois). Ambos calculados aqui de forma **histórica** (percentil empírico da amostra), não
  paramétrica (não assume nenhuma forma de distribuição, como normal) — mais apropriado dado
  que já se sabe que os retornos não são normais.
- **Max drawdown**: a maior queda percentual entre um pico e o vale subsequente da curva de
  patrimônio — a pior experiência acumulada possível vivida por um investidor real em algum
  momento da amostra.
- **Ulcer Index** (Martin & McCann, 1989): a raiz quadrada da média dos drawdowns ao quadrado
  ao longo de toda a série — diferente do drawdown máximo (que só olha o pior momento único),
  o Ulcer Index penaliza tanto a **profundidade** quanto a **duração** de todos os episódios de
  drawdown, não só o pior. O nome vem da ideia de que um drawdown longo e raso pode causar
  tanto desconforto ("úlcera") para um investidor quanto um drawdown curto e profundo — o
  índice tenta capturar esse desconforto acumulado, não só o ponto extremo.
- **Win rate**: fração de dias com retorno positivo — uma métrica intuitiva, mas que sozinha
  pode enganar (uma estratégia pode ter win rate baixo e ainda ser lucrativa, se os ganhos nos
  dias vencedores forem muito maiores que as perdas nos dias perdedores — por isso ela deve
  ser lida junto com o payoff ratio, abaixo).
- **Payoff ratio**: o ganho médio nos dias positivos dividido pela perda média (em módulo) nos
  dias negativos — complementa o win rate; uma estratégia de trend-following clássica
  tipicamente tem win rate moderado/baixo mas payoff ratio alto (poucos dias muito bons
  compensam muitos dias pequenos ruins).
- **Gain-to-pain** (Schwager): a soma de todos os retornos dividida pela soma de todas as
  perdas em módulo — "quanta dor total (soma de perdas) foi necessária para gerar cada unidade
  de retorno total líquido?".
- **Stability (R²)**: o R² de uma regressão linear do logaritmo do patrimônio acumulado contra
  o tempo — mede quão "suave" e consistente é a trajetória de crescimento; um R² próximo de 1
  indica uma curva de patrimônio log-linear (crescimento composto estável), um R² baixo indica
  uma trajetória mais irregular, ainda que o CAGR final possa ser o mesmo.""")

code(r"""tabela_resumo = pd.DataFrame({nome: metrics.summary_table(r) for nome, r in series.items()})
tabela_resumo""")

md(r"""**Interpretação da tabela**: o benchmark (vol-scaling isolada, sem sinal direcional)
fica muito próximo do modelo base em quase todas as métricas — Sharpe, Sortino, Calmar
similares — reforçando, agora com um conjunto de métricas muito mais amplo do que só o Sharpe,
o achado central já levantado na [Fase 2](fase2_replicacao.html): a maior parte do desempenho
"canônico" vem da paridade de risco entre instrumentos, não do componente direcional de
tendência. O modelo condicionado (Fase 4) não se destaca de forma consistente do modelo base
em nenhuma dimensão de risco de cauda (Ulcer Index, CVaR, max drawdown) — reforçando, com um
painel muito mais completo, o resultado já visto na Fase 4 de que H4 não foi confirmada.""")

md(r"""## Curva de patrimônio

Base, condicionado e benchmark, mesmo vol-alvo — comparação de risco equivalente, mesma
lógica de escala log já usada nas fases anteriores para tornar comparável o crescimento
percentual em diferentes níveis de patrimônio.""")

code(r"""fig, ax = plt.subplots(figsize=(11, 4))
for nome, r in series.items():
    equity = (1 + r).cumprod()
    ax.plot(equity.index, equity.values, label=nome, linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Patrimônio (base 1.0, escala log)")
ax.set_title("Curva de patrimônio (escala log) — base, condicionado, benchmark")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""## Curva underwater (drawdown a partir do pico)

Um gráfico "underwater" mostra, a cada instante, quão abaixo do pico histórico anterior o
patrimônio está (sempre ≤ 0, já que no próprio pico o valor é 0% de drawdown) — é a forma mais
direta de visualizar a duração e a profundidade de cada episódio de perda, complementando a
curva de patrimônio (que mostra crescimento) com uma visão focada especificamente em risco de
queda.""")

code(r"""fig, ax = plt.subplots(figsize=(11, 3.5))
for nome, r in series.items():
    dd = metrics.drawdown_series(r)
    ax.plot(dd.index, dd.values, label=nome, linewidth=1)
ax.axhline(0, color="black", linewidth=0.5, label="patrimônio no pico (0% de drawdown)")
ax.set_ylabel("drawdown (fração do pico anterior)")
ax.set_title("Underwater — drawdown a partir do pico anterior")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""## Sharpe e volatilidade rolantes (janela de 12 meses)

Métricas de amostra completa (como a tabela de resumo acima) escondem variação temporal — o
Sharpe de 25 anos pode ser resultado de poucos anos excelentes e muitos anos medianos, ou de
um desempenho consistente o tempo todo; os dois padrões produzem o mesmo Sharpe agregado mas
têm implicações práticas muito diferentes. Calcular o Sharpe e a volatilidade numa janela
móvel de 252 dias (aproximadamente 1 ano de pregão) revela essa variação temporal.""")

code(r"""fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for nome, r in series.items():
    ax1.plot(r.index, metrics.rolling_sharpe(r).values, label=nome, linewidth=1)
    ax2.plot(r.index, metrics.rolling_vol(r).values, label=nome, linewidth=1)
ax1.set_title("Sharpe rolante (252 dias)")
ax1.set_ylabel("Sharpe anualizado (janela de 12 meses)")
ax1.axhline(0, color="black", linewidth=0.5)
ax1.legend(fontsize=8)
ax2.set_title("Volatilidade rolante (252 dias)")
ax2.set_ylabel("vol anualizada (janela de 12 meses)")
ax2.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este par de gráficos**: no painel de cima, cada linha mostra o Sharpe
calculado só com os últimos 252 dias até aquele ponto — picos e vales indicam períodos de
desempenho melhor/pior que a média de amostra completa, não visíveis na tabela de resumo. No
painel de baixo, a volatilidade rolante deveria ficar próxima de 10% (o vol-alvo) na maior
parte do tempo para base e condicionado — desvios temporários acima ou abaixo indicam que o
mecanismo de calibração de $c$ (uma constante única para toda a amostra) não consegue manter a
volatilidade realizada perfeitamente estável dia a dia, só em média ao longo de todo o
período.""")

md(r"""## Retornos mensais — modelo condicionado

Heatmap ano × mês, retorno anual em barras, e distribuição de retornos mensais. Estas três
visualizações, no formato ano/mês, são um padrão de tearsheet (aparecem quase idênticas em
pyfolio e QuantStats) porque permitem inspecionar rapidamente se há sazonalidade (um mês
específico consistentemente melhor ou pior) ou concentração de resultado em poucos anos.""")

code(r"""retorno_mensal = (1 + r_condicionado).resample("M").prod() - 1
tabela_mensal = retorno_mensal.to_frame("retorno")
tabela_mensal["ano"] = tabela_mensal.index.year
tabela_mensal["mes"] = tabela_mensal.index.month
heatmap_dados = tabela_mensal.pivot(index="ano", columns="mes", values="retorno")

fig, ax = plt.subplots(figsize=(11, 0.4 * len(heatmap_dados) + 1))
im = ax.imshow(heatmap_dados.values, cmap="RdYlGn", aspect="auto",
               vmin=-heatmap_dados.abs().max().max(), vmax=heatmap_dados.abs().max().max())
ax.set_xticks(range(12))
ax.set_xticklabels(["jan","fev","mar","abr","mai","jun","jul","ago","set","out","nov","dez"])
ax.set_yticks(range(len(heatmap_dados)))
ax.set_yticklabels(heatmap_dados.index)
for i in range(heatmap_dados.shape[0]):
    for j in range(heatmap_dados.shape[1]):
        v = heatmap_dados.values[i, j]
        if not np.isnan(v):
            ax.text(j, i, f"{v*100:.1f}", ha="center", va="center", fontsize=6)
ax.set_title("Retorno mensal (%) — modelo condicionado")
cbar = fig.colorbar(im, ax=ax, shrink=0.6)
cbar.set_label("retorno mensal (%, verde=positivo, vermelho=negativo)")
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este heatmap**: cada célula é o retorno composto daquele mês específico
(número dentro da célula, em %); a cor segue a mesma escala (verde para positivo, vermelho
para negativo, intensidade proporcional à magnitude) — a barra de cores à direita, agora
rotulada, é a legenda dessa escala. Um heatmap sem nenhum padrão visual óbvio de coluna (mês)
consistentemente mais verde ou mais vermelha é evidência informal contra sazonalidade mensal
forte nesta estratégia.""")

code(r"""retorno_anual = (1 + r_condicionado).resample("A").prod() - 1
fig, ax = plt.subplots(figsize=(11, 3))
cores_barras = ["steelblue" if v >= 0 else "crimson" for v in retorno_anual.values]
ax.bar(retorno_anual.index.year, retorno_anual.values, color=cores_barras)
ax.axhline(0, color="black", linewidth=0.5)
ax.set_ylabel("retorno anual composto")
ax.set_title("Retorno anual — modelo condicionado")
handles = [plt.Rectangle((0,0),1,1, color="steelblue", label="ano com retorno positivo"),
           plt.Rectangle((0,0),1,1, color="crimson", label="ano com retorno negativo")]
ax.legend(handles=handles, fontsize=8)
fig.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(retorno_mensal.values * 100, bins=30, color="steelblue", label="retorno mensal (%)")
ax.axvline(0, color="black", linewidth=0.5, label="0% (ponto de equilíbrio)")
ax.set_xlabel("retorno mensal (%)")
ax.set_ylabel("frequência (número de meses)")
ax.set_title("Distribuição de retornos mensais (%) — modelo condicionado")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler estes dois gráficos**: no gráfico de barras, azul marca anos com retorno
composto positivo e vermelho anos com retorno negativo — a legenda agora identifica
explicitamente essa convenção de cor (antes implícita). No histograma, cada barra conta quantos
meses, entre todos os meses da amostra, tiveram um retorno dentro daquela faixa percentual —
uma distribuição concentrada perto de zero com caudas é o padrão típico de retorno mensal de
qualquer estratégia financeira; o interesse aqui é comparar visualmente a simetria das duas
caudas (ligado à assimetria/skewness já reportada na tabela de resumo).""")

md(r"""## Piores janelas de drawdown — modelo condicionado

Complementa o gráfico underwater com uma tabela textual das cinco piores janelas de perda:
quando cada uma começou (pico), quando atingiu o fundo, quantos dias durou a queda, e quantos
dias levou para recuperar o patrimônio ao nível do pico anterior (`NaN` se a recuperação ainda
não aconteceu até o fim da amostra disponível).""")

code(r"""metrics.drawdown_duration_recovery(r_condicionado, top_n=5)""")

md(r"""**Como ler esta tabela**: `profundidade` é o tamanho do pior drawdown daquele episódio
(negativo, em fração do pico); `duracao_dias` conta do pico até o fundo; `recuperacao_dias`
conta do fundo até o patrimônio recuperar o pico anterior. Episódios com `recuperacao_dias`
alto (centenas de dias) indicam que, mesmo quando a estratégia eventualmente se recupera, o
tempo de espera até isso acontecer pode ser longo — informação que nem o Sharpe nem o CAGR
capturam diretamente, mas que é altamente relevante para a experiência prática de manter a
estratégia ao longo do tempo.""")

md(r"""## Exposição bruta ao longo do tempo

Soma de $|peso|$ por instrumento, por mês — uma medida de quão "alavancado" o portfólio está
em cada momento (quanto maior a soma dos valores absolutos das posições, maior o volume total
de capital nocional comprometido, mesmo que posições compradas e vendidas se cancelem em
termos de exposição líquida direcional).""")

code(r"""exp_base = metrics.gross_exposure(resultado["pesos_base"])
exp_cond = metrics.gross_exposure(resultado["pesos_condicionado"])

fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(exp_base.index, exp_base.values, label="base", linewidth=1)
ax.plot(exp_cond.index, exp_cond.values, label="condicionado", linewidth=1)
ax.set_ylabel("exposição bruta (soma de |peso| por instrumento)")
ax.set_title("Exposição bruta (soma de |peso| por instrumento)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Interpretação**: a linha `condicionado` deve ficar sistematicamente abaixo (ou igual
a) da linha `base`, já que a regra de condicionalidade da Fase 4 só reduz posições (multiplica
por um fator entre 0 e 1), nunca aumenta — o tamanho da diferença entre as duas linhas em cada
período é, na prática, o quanto de exposição a Fase 4 estava efetivamente removendo do
portfólio naquele momento específico.""")

md(r"""## Painel de regime — métricas condicionadas a cada estado

### A literatura de "crisis alpha"

Kaminski & Greyserman (2014), no livro *"Trend Following with Managed Futures"*, e trabalhos
subsequentes da AlphaSimplex (Kaminski, 2020) cunham e popularizam o termo **"crisis alpha"**
para descrever uma propriedade específica historicamente observada em estratégias de
trend-following: diferente da maioria dos ativos de risco (ações, crédito), que tendem a cair
juntos justamente quando mais se precisaria de proteção (crises), estratégias de
trend-following bem construídas tendem a **entregar retorno positivo justamente durante essas
crises** — porque uma crise financeira é, quase por definição, um período de tendência forte e
sustentada (quedas rápidas e prolongadas em ações, alta do dólar, fuga para bonds soberanos), e
é exatamente esse tipo de movimento que uma estratégia de momentum de série temporal está
desenhada para capturar, em qualquer direção. A forma padrão de testar essa tese
empiricamente na literatura não é olhar o Sharpe de amostra completa, mas **condicionar** as
métricas de desempenho ao regime de mercado vigente — exatamente o que este painel faz,
usando o indicador de regime de 3 estados já construído na
[Fase 4](fase4_eixo_complementar.html).

`agenda_pesquisa.pdf`, Fase 4, define 3 estados por instrumento (tendência/crash/neutro), mas
a agenda nunca definiu como agregar 13 indicadores individuais (um por instrumento) num único
estado de **portfólio** — essa agregação é necessária para relatar métricas de portfólio
condicionadas a um regime único, mas é uma decisão de design desta fase, não da agenda
original.

**Decisão de agregação própria desta fase** (documentada em
[`LOG_DIVERGENCIAS.md`](../log_divergencias.html), não vem da agenda): o estado do
*portfólio* em cada dia é `crash` se qualquer instrumento estiver em crash naquele dia
(prioridade ao estado mais raro/urgente — a lógica é que um crash em qualquer parte do
universo já é motivo de cautela para o portfólio como um todo, mesmo que os outros 12
instrumentos estejam calmos); caso contrário, é o mais frequente entre `tendencia` e `neutro`
entre os instrumentos com dado disponível naquele dia (uma regra de maioria simples entre os
dois estados "normais").""")

code(r"""estado_portfolio = portfolio_predominant_state(resultado["regimes_por_ticker"])
print(estado_portfolio.value_counts())

linhas_regime = []
for estado in ["tendencia", "crash", "neutro"]:
    dias = estado_portfolio[estado_portfolio == estado].index
    for nome, r in [("base", r_base), ("condicionado", r_condicionado)]:
        r_estado = r.reindex(dias).dropna()
        linhas_regime.append({
            "estado": estado, "modelo": nome, "n_dias": len(r_estado),
            "retorno_anual": r_estado.mean() * 252,
            "vol_anual": r_estado.std() * np.sqrt(252),
            "sharpe_anual": (r_estado.mean() / r_estado.std()) * np.sqrt(252),
            "max_drawdown_no_periodo": metrics.max_drawdown(r_estado) if len(r_estado) > 5 else np.nan,
        })

painel_regime = pd.DataFrame(linhas_regime).set_index(["estado", "modelo"])
painel_regime""")

md(r"""**Como ler esta tabela**: para cada um dos 3 estados de portfólio e cada um dos 2
modelos (base, condicionado), a tabela recalcula retorno anualizado, volatilidade, Sharpe e
drawdown máximo **usando só os dias em que o portfólio esteve naquele estado específico** —
uma espécie de "Sharpe condicional". Comparar a linha `tendencia` com a linha `neutro` testa
diretamente a tese de crisis alpha/momentum: a estratégia deveria performar consideravelmente
melhor quando o mercado está em tendência clara.""")

code(r"""fig, ax = plt.subplots(figsize=(11, 4))
for estado, cor in {"tendencia": "steelblue", "crash": "crimson", "neutro": "gray"}.items():
    dias = estado_portfolio[estado_portfolio == estado].index
    r_estado_cond = r_condicionado.reindex(dias).dropna().sort_index()
    if len(r_estado_cond) > 5:
        cum = (1 + r_estado_cond).cumprod()
        ax.plot(range(len(cum)), cum.values, label=f"{estado} (n={len(cum)})", color=cor, linewidth=1)
ax.set_title("Retorno acumulado dentro de cada estado (dias reordenados sequencialmente, modelo condicionado)")
ax.set_xlabel("dias decorridos no estado (não é uma linha do tempo contínua)")
ax.set_ylabel("patrimônio acumulado hipotético (base 1.0, só dias daquele estado)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico, com cuidado**: o eixo X **não é uma linha do tempo contínua**
— cada linha concatena só os dias em que o portfólio esteve naquele estado específico,
ignorando todos os dias intermediários em outros estados (por isso o rótulo explícito no
eixo). É uma forma de visualizar "se um investidor pudesse isolar e empilhar só os dias de
tendência da história toda, um atrás do outro, que trajetória de patrimônio hipotética
resultaria?" — útil para comparar visualmente a inclinação (retorno médio) e a suavidade
(volatilidade) de cada regime lado a lado, mas não deve ser lido como uma simulação de
investimento real (que exigiria estar exposto também aos outros dois estados intercalados).

**Interpretação do painel de regime**: nos dias em que o portfólio está predominantemente
em `tendencia`, ambos os modelos entregam Sharpe muito mais alto do que a média geral —
exatamente o que a literatura de crisis alpha prevê, e uma confirmação qualitativa (dentro dos
dados deste projeto) da lógica por trás da tese de Kaminski & Greyserman. Nos dias em
`neutro`, o Sharpe fica negativo para os dois modelos — quando a força da tendência é fraca, o
sinal não tem vantagem, e a estratégia essencialmente carrega custo de oportunidade sem
compensação. Nos dias de `crash` do portfólio (definido como "algum instrumento crashando"), o
modelo condicionado não supera o base — consistente com o resultado já documentado na
[Fase 4](fase4_eixo_complementar.html) (H4 não confirmada): descontar posição por duração de
tendência penaliza também instrumentos que não estão de fato em crash naquele dia, sem
necessariamente evitar a perda dos que estão. Isso é uma diferença importante em relação à
tese "pura" de crisis alpha: o valor da estratégia aqui parece vir mais de capturar tendências
sustentadas em geral do que especificamente de um comportamento protetor durante os episódios
mais agudos de crash — uma nuance que só aparece ao condicionar as métricas por regime, não ao
olhar o Sharpe de amostra completa.""")

md(r"""## Síntese da Fase 5

- Painel completo de métricas (CAGR, Sortino, Calmar, Omega, tail ratio, VaR/CVaR 95%/99%,
  drawdown + duração + recuperação, win rate, payoff ratio, gain-to-pain, Ulcer Index,
  estabilidade) para base, condicionado e benchmark, no padrão pyfolio/QuantStats.
- O benchmark (vol-scaling isolada, sem sinal) continua muito próximo do modelo base em
  Sharpe e nas demais métricas — consistente com o achado da [Fase 2](fase2_replicacao.html)
  (a maior parte do retorno vem da escala por volatilidade, não do sinal direcional).
- Painel de regime, motivado pela literatura de "crisis alpha" (Kaminski & Greyserman, 2014),
  confirma que o valor da estratégia está concentrado nos dias de tendência clara — mas não
  encontra evidência clara de comportamento protetor específico durante os dias de crash do
  portfólio como um todo, e a condicionalidade da [Fase 4](fase4_eixo_complementar.html) não
  melhora esse quadro — consistente com H4 não confirmada.

Isso encerra o conjunto de cinco fases deste projeto. Um guia final de retrospectiva crítica —
o que pecou, o que deve melhorar, e o que olhar à frente — está disponível em
[`GUIA_FINAL.md`](../guia_final.html), sintetizando os achados de todas as fases e da
auditoria num único documento de encerramento.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = "notebooks/fase5_painel_portfolio.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito em {out_path} com {len(cells)} células.")
