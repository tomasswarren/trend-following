"""Gera notebooks/fase1_fundacao.ipynb a partir de células definidas aqui.

Não é parte do pipeline de pesquisa — é só a ferramenta usada para montar o notebook
narrado da Fase 1 de forma reprodutível (evita editar o .ipynb célula por célula à mão).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(r"""# Fase 1 — Fundação: Dados, Limpeza e Caracterização Empírica

Projeto TSMOM (Time Series Momentum), mercados desenvolvidos, dados gratuitos.

## O que é "momentum" e por que este projeto existe

**Momentum** é o nome que a literatura de finanças dá a um padrão empírico incômodo para a
teoria de mercados eficientes: ativos que subiram recentemente tendem, em média, a continuar
subindo por mais algum tempo, e ativos que caíram tendem a continuar caindo — antes de, em
horizontes mais longos, reverter. Existem duas famílias distintas de estratégias de momentum,
e é fácil confundi-las:

- **Momentum de corte transversal** (*cross-sectional momentum*, Jegadeesh & Titman, 1993):
  compara ativos *entre si* no mesmo instante — compra os "vencedores" relativos e vende os
  "perdedores" relativos dentro de um universo, independentemente de o mercado como um todo
  estar subindo ou caindo.
- **Momentum de série temporal** (*time series momentum*, TSMOM — Moskowitz, Ooi & Pedersen,
  2012, o paper fundacional deste projeto): compara o retorno recente de **cada ativo com o
  seu próprio passado**, não com os outros ativos. Se o retorno dos últimos 12 meses de um
  contrato futuro foi positivo, a estratégia fica comprada nele; se foi negativo, fica
  vendida — não importa o que os outros 12 instrumentos do universo estão fazendo. É esse
  fenômeno, e só esse, que este projeto replica e estende.

A distinção importa porque as duas estratégias podem ter fontes de retorno e comportamento em
crise completamente diferentes, mesmo compartilhando a palavra "momentum". TSMOM é o que a
indústria de *Commodity Trading Advisors* (CTAs) e fundos de "trend following" praticam há
décadas — e é notável, entre outras coisas, por historicamente entregar retorno positivo
justamente nos períodos em que ações e títulos caem juntos (crises de 2000, 2008, 2020), um
comportamento que a literatura chama de **"crisis alpha"** e que volta a aparecer na Fase 4
deste projeto.

**Por que momentum existiria?** A literatura oferece duas famílias de explicação, não
mutuamente exclusivas: explicações **comportamentais** (investidores subreagem a notícias
novas, ajustando suas crenças devagar demais — o preço "termina de reagir" ao longo de vários
meses — ou super-reagem em cadeia por efeitos de manada e disposição a realizar ganhos cedo
demais) e explicações **baseadas em risco** (o retorno de momentum seria compensação por
carregar um risco sistemático específico, ligado por exemplo a mudanças de regime
macroeconômico). Este projeto não tenta arbitrar entre essas explicações — segue a tradição
empírica da literatura de TSMOM, que documenta o fenômeno e o testa estatisticamente, sem
depender de uma teoria específica sobre sua origem.

## As quatro fases da agenda, e por que essa ordem

A agenda de pesquisa (`agenda_pesquisa.pdf`) organiza o projeto em quatro fases que **dependem
umas das outras em cascata** — não é possível pular a Fase 1 e ir direto para o modelo, porque
qualquer erro de dado ou de caracterização aqui contamina tudo o que vem depois:

1. **Fase 1 (esta)** — Fundação: os dados brutos são confiáveis? Uma série de preço de
   futuro "contínua" tem descontinuidades artificiais de rolagem de contrato que parecem
   tendência mas não são. Outliers de erro de dado inflam artificialmente a volatilidade e o
   Sharpe. Sem resolver isso primeiro, qualquer resultado das fases seguintes seria construído
   sobre areia.
2. **Fase 2** — Replicação Dirigida: implementar o modelo *exatamente* como Moskowitz et al.
   (2012) descrevem, nos nossos dados, e ver se o fenômeno aparece.
3. **Fase 3** — Eixo Principal: testar três extensões ao modelo canônico (forma do sinal,
   horizonte, e controle estatístico contra "enxergar padrão onde só há ruído").
4. **Fase 4** — Eixo Complementar: será que o modelo se comporta diferente em crise? Um
   indicador de regime e uma regra de redução de posição condicionada a ele.

A agenda chama a estratégia geral de "Caminho 3 — Replicação dirigida com extensão marginal":
em vez de assumir que o resultado do paper original vai se repetir nos nossos dados
específicos (universo menor, período mais recente, só fontes gratuitas), o projeto *testa*
se replica — e trata a divergência, quando aparece, como um resultado a ser reportado, não
como um erro a ser escondido ou uma falha de implementação a ser "consertada" até bater com o
paper original. Esse princípio aparece o tempo todo nas cinco fases: toda vez que uma escolha
de dado ou de método diverge do protocolo ideal, ela é registrada em
[`LOG_DIVERGENCIAS.md`](../LOG_DIVERGENCIAS.md) com o motivo, a alternativa rejeitada, e o
impacto — nunca silenciada.

## O que esta fase especificamente resolve

Implementa `agenda_pesquisa.pdf`, Seção 2: construção de série contínua para os contratos de
futuros, detecção de outliers, e caracterização empírica (autocorrelação e coeficiente de
Hurst) para o universo de 13 instrumentos confirmado com o usuário. Cada uma dessas três
tarefas existe por um motivo concreto, explicado na seção correspondente abaixo.

**Universo e parâmetros**: carregados de `config/universe.yaml` e `config/params.yaml`, não
hardcoded — trocar o universo ou os parâmetros não exige reescrever este notebook.""")

code(r"""import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.continuous import build_continuous_from_contracts, compare_sources, load_turtletrader_contracts
from src.outliers import plot_outlier_candidates, screen_outlier_candidates, summarize_candidates
from src.characterize import compute_acf_profile, compute_hurst_dfa, interpret_hurst, plot_acf_profile
from src.returns import apply_confirmed_price_removals, compute_returns, load_decisions

with open(REPO_ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
    universe = yaml.safe_load(f)
with open(REPO_ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
decisions = load_decisions()

RAW_DIR = REPO_ROOT / "data" / "raw"

tickers = [item["ticker"] for classe in universe["instrumentos"].values() for item in classe]
print(f"Universo confirmado: {len(tickers)} instrumentos")
print(tickers)""")

md(r"""## Coleta de dados

O universo (13 instrumentos: 2 índices de ações, 2 bonds soberanos, 5 pares de câmbio, 4
commodities — ver `config/universe.yaml` para a lista completa e o raciocínio de cada
escolha) foi definido em uma sessão de planejamento anterior e confirmado explicitamente com
o usuário, junto com a fonte de dado.

Fonte primária: **yfinance** (decisão do usuário — ver `LOG_DIVERGENCIAS.md`, entrada
"Fonte de dados: yfinance como fonte única"). Essa escolha não foi óbvia: as instruções
originais do projeto pediam Stooq e TurtleTrader.com como fontes primárias, com yfinance
reservado só para conferência cruzada. Só depois de testar as três fontes na prática — Stooq
bloqueava download automatizado atrás de um desafio anti-robô, TurtleTrader tinha dado real
mas congelado desde 2002 — é que yfinance foi promovido a fonte única, abrindo mão de
profundidade histórica em troca de simplicidade e de ter os 13 instrumentos completos até o
presente. A coleta já foi executada por `src/sources/yfinance_source.py`; esta célula só
carrega o resultado e confere que não há lacuna de cobertura silenciosa.""")

code(r"""resumo_paths = sorted(RAW_DIR.glob("_resumo_coleta_*.csv"))
resumo = pd.read_csv(resumo_paths[-1])
resumo""")

md(r"""## Construção da série contínua

### Por que um futuro não pode ser só "o preço de um contrato"

Um contrato futuro tem vencimento — geralmente alguns meses. Uma série de preços útil para
pesquisa precisa cobrir décadas, então é preciso **encadear** sucessivos contratos (o corrente,
depois o próximo, e assim por diante) numa única série "contínua". O problema é que, no dia da
troca de contrato, o preço do novo contrato tipicamente difere do preço do contrato antigo —
por causa de custo de carrego, expectativa de juros, sazonalidade (em commodities), ou
simplesmente o formato da curva a termo (contango ou backwardation). Se essa diferença não for
tratada, ela aparece na série como um salto de preço que não corresponde a nenhum movimento
real de mercado — e um sinal de tendência calculado sobre essa série fica contaminado por
saltos artificiais bem na data de cada rolagem.

`Backtesting_TrendFollowing_Melhores_Praticas.pdf` (Seção 2.1) documenta quatro métodos de
construção, cada um com um problema conhecido: **sem ajuste** (só concatenar — claramente
errado, os saltos contaminam qualquer sinal); **ajuste retroativo por diferença absoluta**
("método Panama" — desloca a série toda por uma constante aditiva a cada rolagem; preserva a
variação em pontos, mas pode levar preços históricos distantes a valores negativos sem
significado econômico); **ajuste proporcional** (multiplica por uma razão, como ajuste de
*split* de ações — evita preço negativo, mas ainda distorce nível de preço ao longo de
décadas); e **encadeamento de retornos** (acumula os *retornos* de cada segmento de contrato,
não os níveis de preço — não serve para olhar suporte/resistência em nível de preço, mas é o
método mais limpo quando o sinal é construído sobre retorno passado, que é exatamente o caso
do TSMOM).

### A fórmula que a agenda especifica

`agenda_pesquisa.pdf`, Seção 2.2, especifica exatamente o método de encadeamento de retorno
percentual (o quarto da lista acima, o mais adequado para este projeto):

> Em dia sem roll: $r_t = \dfrac{P^{proximo}_t - P^{proximo}_{t-1}}{P^{proximo}_{t-1}}$
>
> No dia do roll: $r_t = \dfrac{P^{seguinte}_t - P^{proximo}_{t-1}}{P^{proximo}_{t-1}}$

Onde "próximo" é o contrato usado no dia anterior e "seguinte" é o novo contrato da frente —
no dia da troca, o preço de HOJE do contrato novo é comparado ao preço de ONTEM do contrato
antigo, o que garante que o salto de rolagem em si nunca aparece como um retorno na série.

**Divergência registrada**: o pipeline principal deste projeto **não aplica essa fórmula** —
usa a série contínua já pronta do yfinance (rollover da Yahoo, cuja metodologia exata não é
pública), por decisão explícita do usuário, documentada em `LOG_DIVERGENCIAS.md`. A fórmula
acima *é* implementada em `src/continuous.py`, mas só para um propósito: um cross-check —
comparar, no período em que as duas fontes se sobrepõem (2000-2002), a série do yfinance
contra uma construção própria, feita exatamente com essa fórmula, a partir dos contratos
individuais gratuitos do TurtleTrader.com/hpd, disponível para 3 dos 13 instrumentos (ouro,
petróleo WTI, libra esterlina).""")

code(r"""crosscheck_results = {}
for item in universe["cross_check_turtletrader"]:
    ticker = item["ticker_yfinance"]
    tt_dir = RAW_DIR / "turtletrader_crosscheck" / ticker.replace("=", "_")
    contracts = load_turtletrader_contracts(tt_dir)
    tt_returns = build_continuous_from_contracts(contracts)

    yf_df = pd.read_csv(RAW_DIR / f"{ticker.replace('=', '_')}.csv", index_col=0, parse_dates=True)
    yf_price = apply_confirmed_price_removals(yf_df["Close"], ticker, decisions)
    yf_returns = compute_returns(yf_price)

    aligned = compare_sources(yf_returns, tt_returns)
    crosscheck_results[ticker] = aligned

    print(f"{ticker}: n_dias_sobrepostos={len(aligned)}  "
          f"correlacao={aligned.attrs['correlacao']:.4f}  "
          f"desvio_abs_medio={aligned.attrs['desvio_absoluto_medio']:.6f}  "
          f"periodo={aligned.index.min().date()}..{aligned.index.max().date()}")""")

code(r"""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (ticker, aligned) in zip(axes, crosscheck_results.items()):
    cum = (1 + aligned).cumprod()
    ax.plot(cum.index, cum["yfinance"], label="yfinance (fonte usada no projeto)", linewidth=1.2)
    ax.plot(cum.index, cum["turtletrader"], label="TurtleTrader, com rollover próprio (só conferência)", linewidth=1.2, linestyle="--")
    ax.set_title(f"{ticker}\ncorrelação entre as duas séries de retorno = {aligned.attrs['correlacao']:.3f}")
    ax.set_ylabel("patrimônio acumulado (base 1.0)")
    ax.legend(fontsize=7)
fig.suptitle("Cross-check: retorno acumulado, yfinance vs. construção própria (TurtleTrader), 2000-2002", y=1.03)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico**: cada painel compara duas curvas de patrimônio hipotéticas
(partindo de 1,0) para o mesmo instrumento, construídas a partir de duas fontes de dado
independentes, no único período em que ambas existem (2000-2002) — a linha cheia usa a série
pronta do yfinance, a tracejada usa a fórmula de rollover da agenda aplicada aos contratos
individuais do TurtleTrader. Se as duas fontes concordassem perfeitamente sobre como fazer o
rollover, as curvas seriam idênticas.

**Interpretação**: a correlação entre as duas séries de *retorno* diário é muito alta para o
ouro (0,99), mas material e sensivelmente menor para petróleo (0,81) e libra (0,74) — apesar
de a correlação ser alta, as curvas de patrimônio *acumulado* claramente divergem visualmente
ao longo do tempo, porque pequenas diferenças diárias na forma de tratar a rolagem se
acumulam. Isso não é um erro a esconder — é uma diferença real entre a metodologia de rollover
da Yahoo e a nossa própria construção, provavelmente concentrada em como cada uma trata a data
exata de troca de contrato em mercados mais líquidos/voláteis. Fica registrado como uma
limitação da decisão de usar a série pronta do yfinance como fonte única (ver
`LOG_DIVERGENCIAS.md`).""")

md(r"""## Detecção de outliers

### Por que não dá para simplesmente "limpar" a série

Existe uma tentação natural, ao ver um retorno diário de +900% ou um preço negativo, de
simplesmente remover o ponto e seguir em frente. O problema é que a Seção 11 do protocolo de
boas práticas (`Backtesting_TrendFollowing_Melhores_Praticas.pdf`) documenta algo específico
sobre trend-following: ao contrário de estratégias de *carry* ou de valor, cujo retorno se
acumula de forma suave, **o retorno de trend-following é historicamente dominado por um
número pequeno de tendências grandes e prolongadas** — crises, choques de política monetária,
bolhas. Um backtest que remove mecanicamente todo retorno extremo corre o risco de remover
exatamente os eventos que dão à estratégia sua razão de existir. A distinção que a agenda pede
não é "extremo vs. normal" — é **"erro de dado" vs. "evento real"**, e só o primeiro deve ser
removido.

`agenda_pesquisa.pdf`, Seção 2.3:

> O critério padrão da literatura é winsorizar retornos além de cinco desvios padrão da
> distribuição histórica. Contudo, esse critério deve ser verificado visualmente para cada
> série, não aplicado mecanicamente. A distinção relevante é entre outlier que é erro de
> dado — que deve ser removido — e outlier que é evento real — que deve ser mantido.

O critério de 5 desvios-padrão serve só para **triagem** — ele aponta candidatos a examinar,
não decide sozinho. As células abaixo sinalizam candidatos (usando os retornos já com as
correções confirmadas aplicadas — ver seção seguinte) — nenhum candidato é removido *nesta*
passagem além do que já foi explicitamente decidido e registrado em
`config/outlier_decisions.yaml`.""")

code(r"""n_std = params["fase1_fundacao"]["outliers"]["criterio_triagem_desvios_padrao"]
returns_by_ticker = {}
candidates_by_ticker = {}
price_by_ticker = {}

for ticker in tickers:
    df = pd.read_csv(RAW_DIR / f"{ticker.replace('=', '_')}.csv", index_col=0, parse_dates=True)
    price = apply_confirmed_price_removals(df["Close"], ticker, decisions)
    returns = compute_returns(price)
    candidates = screen_outlier_candidates(returns, n_std=n_std)

    price_by_ticker[ticker] = price
    returns_by_ticker[ticker] = returns
    candidates_by_ticker[ticker] = candidates

contagem = pd.Series({t: c.sum() for t, c in candidates_by_ticker.items()}, name="n_candidatos_outlier")
contagem.to_frame()""")

md(r"""### Gráficos por instrumento

Cada par de painéis abaixo mostra, para um instrumento: **em cima**, o preço com os
candidatos a outlier marcados em vermelho; **embaixo**, o retorno diário, com os mesmos dias
marcados. A ideia de olhar os dois juntos é permitir avaliar visualmente se o candidato faz
sentido como evento real (um salto isolado, sem quebra estrutural na série de preço) ou como
erro de dado (um valor visivelmente destoante dos vizinhos, sem contrapartida em nenhuma
notícia de mercado).""")

code(r"""for ticker in tickers:
    fig = plot_outlier_candidates(
        price_by_ticker[ticker], returns_by_ticker[ticker], candidates_by_ticker[ticker], ticker
    )
    plt.show()
    plt.close(fig)""")

code(r"""for ticker in tickers:
    tab = summarize_candidates(price_by_ticker[ticker], returns_by_ticker[ticker], candidates_by_ticker[ticker])
    if len(tab):
        print(f"=== {ticker}: top candidatos ===")
        print(tab.head(5).to_string())
        print()""")

md(r"""## Decisões de outlier confirmadas

Os candidatos acima foram checados um a um — para os casos mais extremos, isso significou
pesquisar notícia de mercado da data exata, não confiar só na inspeção visual. Três ações
foram confirmadas e estão registradas em `config/outlier_decisions.yaml` (motivo completo e
alternativa rejeitada em cada entrada):

1. **`6J=F`, 2001-12-17 — erro de dado, removido.** Preço registrado (0,000783) é exatamente
   1/10 do valor esperado pelos vizinhos imediatos (0,00786) — erro de casa decimal, sem
   nenhum evento de mercado documentado nessa data. Tratado como observação faltante, não
   interpolado (interpolar inventaria um valor que não existiu).
2. **`CL=F`, 2020-04-20/21 — evento real (WTI a preço negativo pela primeira vez na
   história), mantido.** Confirmado por múltiplas fontes de notícia — o colapso de demanda por
   petróleo na pandemia, combinado com capacidade de armazenamento físico esgotada, levou o
   contrato futuro perto do vencimento a fechar em -37,63 dólares. Esse é exatamente o tipo de
   evento raro e extremo que a Seção 11 do protocolo descreve como a própria razão de ser do
   retorno de trend-following — removê-lo destruiria informação real. O único ajuste feito foi
   técnico, não de conteúdo: a fórmula de retorno convencional inverte o sinal do dia seguinte
   porque o preço do dia anterior é negativo (dividir por um número negativo troca o sinal do
   resultado) — corrigido de forma geral em `src/returns.py`
   ($r_t = (P_t - P_{t-1}) / |P_{t-1}|$), não como uma exceção *hardcoded* só para este
   instrumento e esta data.
3. **Todos os demais candidatos — eventos reais confirmados, mantidos sem ajuste**: crise
   financeira de 2008, crash da COVID-19 (março de 2020), reunião do BCE de dezembro de 2015
   para o EUR (o mercado esperava mais estímulo do que o anunciado, e o EUR disparou), rali
   histórico e crash da prata em janeiro de 2026 (indicação de um novo presidente do Federal
   Reserve mais hawkish, somada a aumento de margem na CME, desencadeou liquidações em
   cascata), e o choque da tarifa do cobre em julho de 2025 (anúncio de tarifa de 50%, depois
   parcialmente revertido para cátodo refinado) — todos verificados por pesquisa de notícia
   nesta sessão, não assumidos.

A célula abaixo mostra o antes/depois da correção nos dois casos que precisaram de
intervenção — para deixar claro, numericamente, o que cada correção realmente mudou.""")

code(r"""raw_6j = pd.read_csv(RAW_DIR / "6J_F.csv", index_col=0, parse_dates=True)["Close"]
raw_6j_returns = raw_6j.pct_change().dropna()
print("6J=F — retorno máximo absoluto ANTES da correção:", f"{raw_6j_returns.abs().max():.4f}")
print("6J=F — retorno máximo absoluto DEPOIS da correção:", f"{returns_by_ticker['6J=F'].abs().max():.4f}")
print()

raw_cl = pd.read_csv(RAW_DIR / "CL_F.csv", index_col=0, parse_dates=True)["Close"]
raw_cl_returns = raw_cl.pct_change()
print("CL=F, 2020-04-21 — retorno com fórmula convencional (sinal errado):",
      f"{raw_cl_returns.loc['2020-04-21']:.4f}")
print("CL=F, 2020-04-21 — retorno com fórmula segura a zero (sinal correto):",
      f"{returns_by_ticker['CL=F'].loc['2020-04-21']:.4f}")""")

md(r"""## Caracterização empírica — Autocorrelação (ACF)

### O que autocorrelação mede, e por que ela é o diagnóstico central desta fase

Autocorrelação mede o quanto o valor de uma série em um instante ajuda a prever o valor da
mesma série $k$ períodos depois. Para uma série de retornos financeiros, essa é literalmente a
pergunta que decide se uma estratégia de tendência tem chance de funcionar: se o retorno de
hoje tende a ser seguido por retornos de mesmo sinal nos próximos dias (autocorrelação
positiva), há **persistência** — a base estatística de que "o que subiu recentemente tende a
continuar subindo". Se o retorno de hoje tende a ser seguido por retornos de sinal oposto
(autocorrelação negativa), há **reversão à média** — o oposto do que uma estratégia de
momentum precisa. Se não há padrão nenhum, a série se comporta como um **passeio aleatório**
(*random walk*), e nenhuma das duas estratégias tem vantagem.

`agenda_pesquisa.pdf`, Seção 2.4, formaliza isso:

> $\rho_k = \dfrac{\mathrm{Cov}(r_t, r_{t-k})}{\mathrm{Var}(r_t)}$, para $k = 1, \dots, 252$.
> Se $\rho_k > 0$ para lags pequenos, há persistência nessa escala. Se $\rho_k < 0$, há
> reversão.

Calcular esse coeficiente para $k$ de 1 a 252 dias (aproximadamente um ano de pregões) dá o
**perfil completo** de em qual escala de tempo, se alguma, cada ativo exibe cada regime — não
é uma pergunta de "sim ou não", é uma pergunta de "em qual horizonte".""")

code(r"""acf_by_ticker = {ticker: compute_acf_profile(returns_by_ticker[ticker]) for ticker in tickers}

for ticker in tickers:
    fig = plot_acf_profile(acf_by_ticker[ticker], ticker)
    plt.show()
    plt.close(fig)""")

md(r"""**Como ler estes gráficos**: cada barra é o valor de $\rho_k$ para um lag $k$
específico (em dias). Barras acima de zero indicam persistência naquele lag específico;
abaixo de zero, reversão. Para a maioria dos 13 instrumentos, o padrão visual é ruído
oscilando perto de zero, sem um sinal dominante e consistente em nenhum lag — o que já é, em
si, informação: não há um horizonte diário óbvio de persistência forte para explorar
diretamente via autocorrelação simples. Isso não invalida a premissa de momentum de *série
temporal*, que opera sobre retornos acumulados de 12 meses, uma escala muito mais longa do
que a que esse diagnóstico de curto prazo (dias) consegue capturar isoladamente — os dois
diagnósticos respondem perguntas diferentes, e a Fase 3 (H2) volta a essa distinção com mais
profundidade.""")

md(r"""## Caracterização empírica — Hurst via Detrended Fluctuation Analysis (DFA)

### Generalizando a autocorrelação para múltiplas escalas ao mesmo tempo

O coeficiente de Hurst resolve uma limitação da ACF: em vez de olhar lag por lag, ele resume
"quão persistente" uma série é numa única estatística que combina o comportamento em várias
escalas de tempo simultaneamente, explorando como a variabilidade acumulada de uma série
cresce com o horizonte de observação. Para um passeio aleatório puro, essa variabilidade
cresce proporcionalmente à raiz quadrada do tempo; se cresce mais rápido que isso, há
persistência (tendências reais se acumulando); se cresce mais devagar, há reversão (a série
"se corrige" antes do que o acaso preveria).

`agenda_pesquisa.pdf`, Seção 2.4: "O coeficiente de Hurst generaliza isso [a ACF] para
múltiplas escalas. O estimador por Detrended Fluctuation Analysis é mais robusto do que o R/S
clássico": $H > 0{,}5 \Rightarrow$ persistência; $H < 0{,}5 \Rightarrow$ anti-persistência;
$H = 0{,}5 \Rightarrow$ random walk.

O estimador **R/S clássico** (*rescaled range*, Hurst original, 1951, desenvolvido para
estudar as cheias do rio Nilo) é conhecido por ser sensível a tendências determinísticas e
quebras estruturais na série — problemas comuns em preços financeiros que cobrem décadas e
múltiplos regimes de mercado. O **DFA** (Peng et al., 1994) resolve isso dividindo a série em
janelas, removendo uma tendência local (polinomial) de cada janela antes de medir a
flutuação, o que o torna mais robusto a esse tipo de não-estacionariedade — por isso a agenda
pede especificamente o DFA, não o R/S.""")

code(r"""linhas = []
for ticker in tickers:
    rho = acf_by_ticker[ticker]
    h = compute_hurst_dfa(returns_by_ticker[ticker])
    linhas.append({
        "ticker": ticker,
        "n_obs": len(returns_by_ticker[ticker]),
        "rho_1": rho.loc[1],
        "rho_5": rho.loc[5],
        "rho_22": rho.loc[22],
        "hurst_dfa": h,
        "interpretacao": interpret_hurst(h),
    })

benchmark_empirico = pd.DataFrame(linhas).set_index("ticker")
benchmark_empirico""")

md(r"""**Como ler esta tabela**: `rho_1`, `rho_5` e `rho_22` são a autocorrelação em 1, 5 e
22 dias (aproximadamente um dia, uma semana e um mês de pregão) — uma leitura rápida do
perfil completo de ACF plotado acima, nesses três horizontes específicos. `hurst_dfa` é o
coeficiente único que resume a persistência em múltiplas escalas.

**Interpretação**: este é o "benchmark empírico por ativo e escala de tempo" que a agenda pede
como saída da Fase 1 (Seção 6, Estrutura Completa). Ele alimenta diretamente a Fase 2
(replicação do modelo canônico, que assume um horizonte de 12 meses fixo) e a Fase 3, H2
(comparação com o horizonte endógeno derivado do decaimento de $\rho_k$). Valores de Hurst
próximos de 0,5 não invalidam a premissa de momentum de série temporal — a agenda já
antecipa, no Caminho 3, que parte do trabalho é verificar o que replica e o que não replica
nos dados disponíveis, e um Hurst de curto prazo perto de 0,5 é perfeitamente compatível com
uma estratégia que explora persistência num horizonte de 12 *meses*, não de poucos dias.

**Nota de auditoria (adicionada em revisão posterior)**: o $\rho_1=-0{,}205$ do `CL=F` é
inteiramente dominado por um único evento — excluindo apenas a janela de 10 dias em torno do
preço negativo do WTI em 2020-04-20 (ver seção de outliers acima), $\rho_1$ cai para
$-0{,}017$, essencialmente random walk como os demais instrumentos. Isso não é um erro de
cálculo (checado independentemente contra `pandas.Series.autocorr`, resultado idêntico) — é
uma demonstração de que um único evento real e extremo pode dominar uma estatística de
autocorrelação de amostra completa mesmo em ~6.500 observações. Fica registrado como
limitação de interpretação, não escondido: qualquer leitura de "CL=F tem reversão de curto
prazo" a partir desse número isolado seria enganosa.""")

md(r"""## Síntese da Fase 1

- Universo confirmado: 13 instrumentos (2 índices, 2 bonds soberanos, 5 pares de câmbio, 4
  commodities), fonte única yfinance, 2000-2026.
- Série contínua: usa a construção pronta do yfinance, não uma regra de rollover própria —
  divergência registrada e parcialmente validada por cross-check contra TurtleTrader em 3
  instrumentos (correlação alta em ouro, moderada em petróleo e libra).
- Outliers: candidatos sinalizados por instrumento, checkpoint **resolvido** — uma remoção de
  erro de dado confirmada (`6J=F`), uma correção de fórmula de retorno confirmada (`CL=F`),
  todos os demais candidatos confirmados como evento real e mantidos (ver
  `config/outlier_decisions.yaml`).
- Caracterização empírica (ACF + Hurst/DFA) calculada para todo o universo, já com as
  correções de retorno aplicadas — tabela `benchmark_empirico` acima é o insumo direto da
  Fase 2.

**Próximo checkpoint antes da Fase 2** (ver `LOG_DIVERGENCIAS.md` e `config/params.yaml`):
número de lags do kernel de Bartlett no estimador de Newey-West.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = "notebooks/fase1_fundacao.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito em {out_path} com {len(cells)} células.")
