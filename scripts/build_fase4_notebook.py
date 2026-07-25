"""Gera notebooks/fase4_eixo_complementar.ipynb (mesmo padrão dos builders anteriores)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(r"""# Fase 4 — Eixo Complementar: Regime, Crashes e Condicionalidade

Implementa `agenda_pesquisa.pdf`, Seção 5: indicador de regime de crash (HAR-RV +
CrashRisk), modelo semi-Markov de 3 estados, regra de condicionalidade, e avaliação de H4.

## Por que esta fase existe: o problema de "momentum crash"

As Fases [2](fase2_replicacao.html) e [3](fase3_eixo_principal.html) tratam a estratégia como
um objeto único, com um Sharpe médio ao longo de toda a amostra. Mas a literatura de
trend-following documenta um padrão importante que uma média de amostra completa esconde: o
desempenho de estratégias de momentum **não é uniforme no tempo** — ele tende a ser
particularmente bom durante tendências sustentadas e particularmente ruim em reversões
abruptas logo após uma tendência forte (o fenômeno que a literatura chama de "momentum
crash" — Daniel & Moskowitz, 2016, documentam episódios como esse para momentum de corte
transversal em ações; Barroso & Santa-Clara, 2015, propõem gerenciar o risco desse fenômeno
escalando posições pela volatilidade recente do próprio sinal de momentum). A pergunta natural
é: se o modelo "sabe" de alguma forma em que regime de mercado está — tendência sustentada,
reversão/crash, ou neutro — será que reduzir a posição adaptativamente antes ou durante um
regime de crash melhora o perfil de risco da estratégia, sem sacrificar tanto retorno?

Esta fase constrói exatamente essa peça: um indicador que estima, dia a dia e por
instrumento, em qual desses três regimes o mercado provavelmente está, e testa se usar esse
indicador para reduzir posição (a "regra de condicionalidade", H4) de fato melhora o
comportamento de cauda do portfólio.

**Cinco checkpoints foram confirmados com o usuário antes desta fase** (proxy de RV sem dado
intradiário, janela do CrashRisk, definição dos 3 estados, interpretação de "EM online",
escopo por instrumento) — ver [`LOG_DIVERGENCIAS.md`](../LOG_DIVERGENCIAS.md) para o
raciocínio completo, incluindo a interpretação de $P(\text{tendência}_t)$ como probabilidade
de sobrevivência da tendência atual (não uma probabilidade de estado latente).""")

code(r"""import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yaml

from src.replication import load_universe_prices
from src.returns import load_decisions, apply_confirmed_price_removals, compute_returns
from src.regime import parkinson_rv, fit_har_rv
from src.conditionality import compute_instrument_regime, build_conditioned_and_base_returns
from src.statistics import annualize_sharpe, newey_west_sharpe_se

with open(REPO_ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
    universe = yaml.safe_load(f)
with open(REPO_ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
decisions = load_decisions()
p4 = params["fase4_eixo_complementar"]

RAW_DIR = REPO_ROOT / "data" / "raw"
prices = load_universe_prices(universe, decisions)
tickers = list(prices.keys())
raw_data = {t: pd.read_csv(RAW_DIR / f"{t.replace('=', '_')}.csv", index_col=0, parse_dates=True) for t in tickers}""")

md(r"""## Indicador de regime de crash

### Por que volatilidade realizada tem "memória" em múltiplas escalas (HAR-RV)

O modelo **HAR-RV** (*Heterogeneous Autoregressive model of Realized Volatility*), proposto
por Fulvio Corsi (2009), parte de uma observação empírica robusta sobre volatilidade
financeira: ela não seria bem descrita como um processo de memória curta (só o dia anterior
importa) nem de memória infinitamente longa — ela se comporta como se diferentes tipos de
participante de mercado operassem em horizontes diferentes (um "mercado heterogêneo": traders
de curtíssimo prazo reagem à volatilidade de ontem, gestores de médio prazo reagem à
volatilidade média da última semana, alocadores de mais longo prazo reagem à média do último
mês), e a volatilidade de amanhã carrega a marca de todos esses horizontes simultaneamente.
Corsi mostrou que uma regressão simples da volatilidade de hoje contra três médias móveis
passadas — diária, semanal (5 dias) e mensal (22 dias) — captura essa estrutura de memória
múltipla surpreendentemente bem, sem precisar dos modelos GARCH de memória longa
matematicamente mais complexos (e mais difíceis de estimar de forma estável).

`agenda_pesquisa.pdf`, Seção 5.1:

> $RV_t = \alpha + \beta_d \cdot RV_{t-1} + \beta_w \cdot \overline{RV}_{t-5,t-1} + \beta_m
> \cdot \overline{RV}_{t-22,t-1} + \varepsilon_t$
>
> $CrashRisk_t = \mathbb{1}[Vol_t > Vol_{90\%}] \cdot \mathbb{1}[Skew_t < Skew_{10\%}]$

### Por que o estimador de Parkinson, e não o desvio-padrão de retornos de fechamento

A fórmula do HAR-RV pressupõe uma medida de "volatilidade realizada" ($RV_t$) diária — a
formulação original de Corsi usa dados intradiários de alta frequência (retornos de 5 em 5
minutos, por exemplo), que somados ao quadrado ao longo do dia dão uma estimativa muito
precisa da variância realizada naquele dia específico. Esse tipo de dado intradiário não está
disponível nas fontes gratuitas usadas neste projeto (checkpoint confirmado com o usuário —
ver `LOG_DIVERGENCIAS.md`). O estimador de **Parkinson** (1980) é a alternativa de menor custo
de dado que ainda usa mais informação do que um simples desvio-padrão de retornos de
fechamento: ele explora a amplitude entre a máxima e a mínima do dia (dados de "High" e "Low",
disponíveis no yfinance para todos os instrumentos), que carrega informação sobre a variação
de preço *dentro* do dia que o preço de fechamento sozinho não capta (dois dias podem fechar
com o mesmo retorno, mas um deles pode ter oscilado violentamente intradia e voltado à origem
— o desvio-padrão de retornos de fechamento não distingue os dois casos, o range High/Low
distingue). A fórmula:

$$RV_t = \frac{1}{4\ln 2}\left(\ln\frac{High_t}{Low_t}\right)^2$$

A constante $1/(4\ln 2)$ é um fator de normalização que torna o estimador não-enviesado sob a
suposição de que o preço segue um movimento browniano geométrico contínuo dentro do dia — sem
essa constante, o estimador teria a escala errada relativa à variância verdadeira. $Vol_t$
reaproveita o desvio de 60 dias já padrão no projeto (o mesmo usado no dimensionamento de
posição desde a [Fase 2](fase2_replicacao.html)); $Skew_t$ (assimetria da distribuição de
retornos) em janela de 60 dias; os percentis 90%/10% usados no gatilho de `CrashRisk` são
calculados de forma **expansiva** (usando só dados até aquele ponto no tempo, nunca dados
futuros — evita look-ahead bias, o erro de usar informação que só existiria em retrospecto).""")

code(r"""linhas_har = []
regimes_por_ticker = {}
for ticker in tickers:
    price_limpo = apply_confirmed_price_removals(prices[ticker], ticker, decisions)
    regime = compute_instrument_regime(price_limpo, raw_data[ticker]["High"], raw_data[ticker]["Low"], params)
    regimes_por_ticker[ticker] = regime

    har = fit_har_rv(regime["rv"].dropna())
    linhas_har.append({"ticker": ticker, **har, "n_dias_crash": int(regime["crash_risk"].sum())})

resumo_har = pd.DataFrame(linhas_har).set_index("ticker")
resumo_har""")

md(r"""**Como ler esta tabela**: `beta_d`, `beta_w` e `beta_m` são os três coeficientes de
memória do HAR-RV — diário, semanal e mensal, respectivamente — estimados por regressão OLS
para cada instrumento separadamente (validado contra `statsmodels` de forma independente
durante a auditoria deste projeto, resultado idêntico). `n_dias_crash` é a contagem bruta de
dias em que o gatilho `CrashRisk` disparou para aquele instrumento.

**Interpretação HAR-RV**: o componente semanal ($\beta_w$) tipicamente domina os
demais na maioria dos instrumentos — padrão clássico da literatura de volatilidade realizada
(persistência de médio prazo mais forte que o componente puramente diário), consistente com o
achado original de Corsi (2009) mesmo usando o proxy de Parkinson em vez de dados
intradiários de alta frequência. Dias com CrashRisk=1 são raros (< 1% da amostra na maioria dos
instrumentos) — é um regime extremo por construção (exige vol alta E assimetria negativa
simultaneamente, não uma condição sozinha).""")

md(r"""### Visualizando o regime ao longo do tempo, sobreposto ao preço

O gráfico abaixo é o mais denso desta fase: para cada um dos 13 instrumentos, mostra a série
de preço (linha preta) com o fundo colorido de acordo com o estado de regime estimado naquele
dia — azul para tendência, cinza para neutro, vermelho para crash.""")

code(r"""fig, axes = plt.subplots(len(tickers), 1, figsize=(11, 2.2 * len(tickers)), sharex=False)
cores = {"tendencia": "steelblue", "neutro": "lightgray", "crash": "crimson"}
for ax, ticker in zip(axes, tickers):
    price_limpo = apply_confirmed_price_removals(prices[ticker], ticker, decisions)
    regime = regimes_por_ticker[ticker]
    idx_comum = price_limpo.index.intersection(regime["states"].index)

    ax.plot(price_limpo.loc[idx_comum].index, price_limpo.loc[idx_comum].values, color="black", linewidth=0.6, label="preço")
    for estado, cor in cores.items():
        mask = regime["states"].loc[idx_comum] == estado
        ax2 = ax.twinx()
        ax2.fill_between(idx_comum, 0, 1, where=mask.values, color=cor, alpha=0.15, transform=ax2.get_xaxis_transform())
        ax2.set_yticks([])
    ax.set_title(ticker, fontsize=9, loc="left")
    ax.set_ylabel("preço", fontsize=7)

legend_handles = [mpatches.Patch(color=cor, alpha=0.4, label=estado) for estado, cor in cores.items()]
legend_handles.append(plt.Line2D([0], [0], color="black", linewidth=0.6, label="preço de fechamento"))
fig.legend(handles=legend_handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.005), fontsize=9)
fig.suptitle("Indicador de regime sobreposto à série de preço, por instrumento", y=1.02)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico**: a legenda no topo identifica as três cores de fundo (estado
`tendencia`, `neutro`, `crash`) e a linha preta (preço de fechamento) — cada um dos 13
subpainéis é um instrumento diferente, com seu próprio eixo de preço. Trechos com fundo
vermelho (`crash`) tendem a se concentrar visualmente em torno de eventos já identificados na
[Fase 1](fase1_fundacao.html) (crise de 2008, COVID-19 em 2020), o que é uma checagem de
sanidade qualitativa razoável do indicador: ele está de fato disparando perto de eventos de
mercado conhecidos, não em datas aleatórias.""")

md(r"""## Modelo semi-Markov (3 estados)

### Por que "semi"-Markov, e não Markov comum

Um modelo de Markov comum assume que a probabilidade de transição entre estados depende só do
estado atual, nunca de há quanto tempo o processo está naquele estado — essa é a chamada
propriedade "sem memória" (*memoryless*) que define uma cadeia de Markov. Isso é uma suposição
conveniente matematicamente, mas pouco realista para regimes de mercado: existe uma intuição
forte, tanto na prática de trading quanto na literatura acadêmica, de que uma tendência que já
dura 18 meses tem uma probabilidade diferente de continuar amanhã do que uma tendência que
começou há 2 semanas — a *duração* em si carrega informação. Um modelo **semi-Markov**
generaliza o modelo de Markov comum exatamente para permitir essa dependência de duração: a
probabilidade de sair de um estado pode depender de há quanto tempo o processo já está nele,
não só de qual estado é.

Essa dependência de duração é capturada por uma **função de hazard** (ou "taxa de risco"): a
probabilidade instantânea de o estado terminar no próximo instante, dado que já durou até
agora. A agenda especifica um hazard de Weibull:

`agenda_pesquisa.pdf`, Seção 5.2: $h(d) = \lambda\gamma d^{\gamma-1}$

O parâmetro $\gamma$ (forma da distribuição de Weibull) é o que determina a direção da
dependência de duração: para $\gamma>1$, o hazard **cresce** com a duração $d$ — quanto mais
tempo o estado já durou, maior a chance dele terminar no próximo instante ("fadiga" ou
"envelhecimento": tendências ficam mais vulneráveis quanto mais duram). Para $\gamma<1$, o
hazard **decresce** com a duração — quanto mais tempo o estado já durou, *menor* a chance dele
terminar agora ("consolidação": uma tendência que já provou ser duradoura tende a continuar
sendo). Para $\gamma=1$, o modelo se reduz exatamente a um processo sem memória de duração
(hazard constante), ou seja, ao caso Markov comum — o modelo semi-Markov de Weibull contém o
Markov comum como caso particular.

O ajuste é feito por **máxima verossimilhança (MLE)** diretamente sobre os *sojourns*
completos de cada estado — um "sojourn" é uma permanência ininterrupta em um mesmo estado, do
início ao fim (ex.: 47 dias consecutivos em `tendencia` antes de mudar para `neutro`). Este
diagnóstico usa a amostra completa para cada instrumento; o ajuste efetivamente usado na regra
de condicionalidade abaixo é reestimado mensalmente com janela expansiva (só dados até aquele
ponto), não este de amostra completa — para não vazar informação futura para a decisão de
posição.""")

code(r"""from src.semi_markov import completed_sojourns, fit_weibull_hazard_mle

linhas_weibull = []
for ticker in tickers:
    sojourns = completed_sojourns(regimes_por_ticker[ticker]["states"])
    for estado in ["tendencia", "neutro", "crash"]:
        fit = fit_weibull_hazard_mle(sojourns.get(estado, []))
        if fit is not None:
            linhas_weibull.append({
                "ticker": ticker, "estado": estado, "n_sojourns": len(sojourns.get(estado, [])),
                "lambda": fit["lambda"], "gamma": fit["gamma"],
            })
resumo_weibull = pd.DataFrame(linhas_weibull).set_index(["ticker", "estado"])
resumo_weibull""")

md(r"""**Como ler esta tabela**: `n_sojourns` é quantas permanências completas naquele estado
existem na amostra para aquele instrumento (mais sojourns = estimativa de $\gamma$ mais
confiável). `gamma` é o parâmetro de forma discutido acima — o número central de interesse
para interpretar se a duração importa e em qual direção.

**Interpretação**: $\gamma$ do estado `tendencia` fica **consistentemente abaixo de 1 nos 13
instrumentos** (0,54–0,68, amostras de 126–192 sojourns cada) — tendências que já duram mais
não parecem mais vulneráveis à reversão nesta amostra; se qualquer coisa, o padrão é de
"consolidação" (hazard decrescente), não de "fadiga". Esse é um resultado empírico que diverge
da narrativa ilustrativa da agenda para $\gamma>1$, mas é reportado como está (Caminho 3) — a
agenda usa esse valor apenas como exemplo pedagógico da mecânica do modelo, não como uma
previsão a ser confirmada, e os dados aqui apontam consistentemente na direção oposta. Já o
estado `crash` é **misto** (7 de 12 instrumentos com $\gamma<1$, 5 com $\gamma>1$) — e como
cada instrumento tem só 5–30 sojourns de crash completos (contra 126–194 para
tendência/neutro), essas estimativas individuais de $\gamma$ para o crash são bem mais
incertas (amostras pequenas de eventos raros produzem estimativas de MLE com variância alta);
não há um padrão único para reportar com confiança nesta amostra.""")

md(r"""## Regra de condicionalidade e avaliação de H4

### A lógica da regra: reduzir posição quando a tendência está "frágil" ou em crash confirmado

Com o indicador de regime e o modelo de duração em mãos, a pergunta de H4 é direta: será que
usar essa informação para *reduzir* posição adaptativamente melhora o perfil de risco do
portfólio? A regra de condicionalidade combina dois sinais num único fator de escala aplicado
ao peso base de cada instrumento:

`agenda_pesquisa.pdf`, Seção 5.3: $w^{\text{condicionado}}_{i,t} = w^{\text{base}}_{i,t}
\cdot f(P(\text{tendência}_t), CrashRisk_t)$, com $f = P(\text{tendência}_t)\cdot(1 -
CrashRisk_t)$.

$P(\text{tendência}_t)$ é a **probabilidade de sobrevivência** da tendência atual — derivada
diretamente do hazard de Weibull ajustado acima: quanto maior a duração já acumulada do estado
atual e quanto mais alto o hazard correspondente a essa duração, menor essa probabilidade de
sobrevivência (checkpoint confirmado: interpretada como probabilidade de sobrevivência de um
estado observável via as regras de regime, não como uma probabilidade de estado latente de um
modelo de Markov oculto — uma distinção técnica importante que está documentada em detalhe em
`LOG_DIVERGENCIAS.md`). O termo $(1-CrashRisk_t)$ simplesmente zera a posição (ou reduz
drasticamente, dependendo de como $CrashRisk_t$ é tratado) no dia em que o gatilho de crash
está ativo. O resultado é uma posição que se reduz suavemente conforme a tendência atual
"envelhece" (segundo o modelo de duração) e cai abruptamente em dias de crash confirmado.

Seção 5.4 — **H4 é confirmada se** o modelo condicionado tem CVaR e drawdown
*materialmente menores* que o modelo base, com Sharpe/DSR out-of-sample que não seja
*substancialmente menor* — ou seja, o teste não é "o condicionado tem Sharpe melhor", é "o
condicionado reduz risco de cauda sem custar caro demais em retorno ajustado ao risco". Os
dois modelos abaixo são calibrados ao mesmo vol-alvo de 10% a.a. (mesma constante $c$ da
[Fase 2](fase2_replicacao.html)) para uma comparação de risco em escala equivalente — sem essa
calibração comum, um CVaR menor poderia significar simplesmente "essa variante tem menos risco
absoluto no geral", não "essa variante gerencia melhor o risco de cauda relativo ao seu
próprio nível de risco".""")

code(r"""resultado_h4 = build_conditioned_and_base_returns(prices, raw_data, params, decisions)
r_base = resultado_h4["retorno_base"]
r_cond = resultado_h4["retorno_condicionado"]

def cvar_95(r, nivel=0.05):
    var = r.quantile(nivel)
    return r[r <= var].mean()

def max_drawdown(r):
    cum = (1 + r).cumprod()
    pico = cum.cummax()
    dd = cum / pico - 1
    return dd.min()

linhas_h4 = []
for nome, r in [("base", r_base), ("condicionado", r_cond)]:
    nw = newey_west_sharpe_se(r, lags=params["fase2_replicacao_dirigida"]["newey_west_lags"])
    ann = annualize_sharpe(nw["sharpe"], nw["se_newey_west"])
    linhas_h4.append({
        "modelo": nome, "vol_anual_realizada": r.std() * np.sqrt(252),
        "sharpe_anual": ann["sharpe_anual"], "se_anual": ann["se_anual"],
        "CVaR_95": cvar_95(r), "max_drawdown": max_drawdown(r),
    })
resumo_h4 = pd.DataFrame(linhas_h4).set_index("modelo")
resumo_h4""")

md(r"""**Como ler esta tabela**: `CVaR_95` (*Conditional Value at Risk*, também chamado
*Expected Shortfall*) é a média dos retornos diários nos piores 5% dos dias — ou seja,
"quando as coisas vão mal (pior 1 em cada 20 dias), qual é a perda média esperada?" — uma
medida de risco de cauda mais informativa que o desvio-padrão sozinho, porque foca
especificamente no comportamento nos cenários ruins, não na variação típica. `max_drawdown` é
a maior queda percentual entre um pico e o vale subsequente da curva de patrimônio acumulado —
a pior experiência que um investidor real teria vivido, do topo ao fundo, em algum momento da
amostra.""")

code(r"""fig, ax = plt.subplots(figsize=(11, 4))
for nome, r in [("base", r_base), ("condicionado", r_cond)]:
    cum = (1 + r).cumprod()
    ax.plot(cum.index, cum.values, label=nome, linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Patrimônio (base 1.0, escala log)")
ax.set_title("H4 — curva de patrimônio, modelo base vs. condicionado (mesmo vol-alvo)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Avaliação de H4**: com os números da tabela acima (Sharpe anual 0,363 base vs. 0,354
condicionado; CVaR 95% -1,44% vs. -1,46%; drawdown máximo -23,0% vs. -25,0%), **H4 não é
confirmada** nesta amostra — o Sharpe não caiu substancialmente (critério satisfeito), mas o
CVaR ficou praticamente igual e o drawdown máximo do modelo condicionado é **pior**, não
melhor, que o do modelo base. Isso não invalida o mecanismo de condicionalidade em si, mas
indica que, com a definição observável de estados usada aqui, a proteção contra cauda não
superou o modelo base neste universo específico.

Duas hipóteses não testadas ficam registradas para investigação futura (ver também
[`GUIA_FINAL.md`](../guia_final.html)): o gatilho de `CrashRisk` (vol alta E skew negativo
simultâneos) é raro demais (< 1% dos dias na maioria dos instrumentos) para capturar a maioria
dos drawdowns reais do portfólio — um drawdown pode se desenrolar por semanas sem que o
gatilho binário dispare em nenhum dia individual daquele período; e o desconto de posição por
duração da tendência (via sobrevivência Weibull) pode estar cortando tendências ainda boas sem
necessariamente evitar os dias de maior perda — compatível com o $\gamma<1$ do estado
`tendencia` encontrado acima: se a tendência empiricamente **não** fica mais frágil com o
tempo (o oposto do que $\gamma>1$ implicaria), descontar posição por duração tende a reduzir
retorno sem reduzir risco de cauda proporcionalmente, porque a premissa por trás do desconto
(tendências mais longas são mais arriscadas) não se confirma nos dados.""")

md(r"""**Nota de auditoria (adicionada após a Fase 6)**: bootstrap em blocos sobre a diferença
condicionado-vs-base confirma, agora com intervalo de confiança, que nem a diferença de retorno
médio nem a diferença de CVaR são estatisticamente distinguíveis de zero — reforçando "H4 não
confirmada" com uma medida de incerteza que faltava aqui. Mas a validação cruzada purgada
combinatória (CPCV) aplicada à mesma comparação revelou uma nuance que a comparação pontual
acima não capturava: a *mediana* do Sharpe fora da amostra, olhando para muitas janelas de
teste possíveis, é mais alta para o condicionado (0,347) do que para o base (0,265), com o
condicionado à frente em 62,5% das combinações testadas. Isso não contradiz a conclusão acima
— CVaR/drawdown (risco de cauda) e Sharpe (retorno ajustado ao risco) são perguntas diferentes,
e só a primeira foi testada nesta fase — mas mostra que a condicionalidade pode ter um efeito
modesto e não conclusivo sobre o perfil de retorno fora da amostra, mesmo sem reduzir
claramente a cauda. Ver [Fase 6, seção R4](fase6_robustez_reamostragem.html) para a análise
completa.""")

md(r"""## Síntese da Fase 4

- HAR-RV ajustado por instrumento com o proxy de Parkinson — padrão de persistência
  semanal dominante, como esperado da literatura (Corsi, 2009).
- CrashRisk é um regime raro (<1% dos dias na maioria dos instrumentos) por construção.
- Semi-Markov: $\gamma$ do estado `tendencia` fica consistentemente abaixo de 1 nos 13
  instrumentos — divergência da narrativa ilustrativa da agenda, reportada como achado, não
  escondida. $\gamma$ do estado `crash` é misto e menos confiável (poucos sojourns por
  instrumento).
- H4: **não confirmada** — Sharpe não caiu substancialmente, mas CVaR ficou praticamente
  igual e o drawdown máximo do modelo condicionado foi pior que o do modelo base.

Isso conclui as quatro fases da agenda operacional de pesquisa original. A pergunta que fica
em aberto — "o portfólio se comporta bem o suficiente, de forma geral, e como ele se compara a
um benchmark simples?" — motivou a [Fase 5](fase5_painel_portfolio.html), adicionada depois de
uma reavaliação completa de todo o trabalho das quatro fases (ver [Auditoria](../auditoria.html)),
com um painel de métricas de portfólio no padrão da indústria (pyfolio/QuantStats) e uma
comparação explícita de desempenho condicionado a cada regime de mercado.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = "notebooks/fase4_eixo_complementar.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito em {out_path} com {len(cells)} células.")
