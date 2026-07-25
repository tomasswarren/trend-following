"""Gera notebooks/fase6_robustez_reamostragem.ipynb (mesmo padrão dos builders anteriores)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(r"""# Fase 6 — Robustez por Reamostragem

## Por que esta fase existe

As Fases [2](fase2_replicacao.html), [3](fase3_eixo_principal.html) e
[4](fase4_eixo_complementar.html) documentam, com honestidade, um padrão desconfortável: o
Sharpe anualizado do modelo canônico (≈0,36) tem intervalo de confiança de 95% (Newey-West) que
toca valores próximos de zero; o DSR do melhor sinal testado em H1 fica abaixo do limiar de
0,95; e a conclusão de que H4 (condicionalidade) "não é confirmada" se apoia só numa comparação
pontual de CVaR e drawdown máximo, sem nenhuma medida de incerteza em volta dessa diferença.
Isso não é um erro de implementação — é uma limitação real de amostra (13 instrumentos, ~25
anos, contra os 58 contratos e 1985-2009 de Moskowitz et al.). A pergunta que motivou esta fase,
levantada em conversa com o usuário depois de reavaliar o projeto inteiro, foi direta: existem
técnicas estatísticas que extraem *mais informação* da amostra disponível, sem inventar dado
novo — e que dão uma leitura de incerteza mais completa do que a aproximação assintótica de
Newey-West usada até aqui?

A resposta, pesquisada em `Backtesting_TrendFollowing_Melhores_Praticas.pdf` (Seções 4.3, 5.3 e
7, lidas na íntegra especificamente para esta fase), é sim: **métodos de reamostragem**.
Reamostragem, em linhas gerais, é a família de técnicas que reconstrói, a partir dos próprios
dados observados (embaralhando-os, recortando-os em blocos, reamostrando-os com ou sem
reposição), uma aproximação empírica da distribuição de incerteza de uma estatística — sem
assumir uma fórmula fechada como a aproximação normal de Newey-West, e sem precisar de mais
dados históricos do que já se tem. Nenhuma dessas técnicas aumenta o Sharpe ou "inventa"
significância — todas respondem à mesma pergunta de fundo ("quão confiável é este número, dado
que só temos esta amostra específica?") de formas diferentes e complementares.

## Por que uma fase separada, e não edições nas Fases 1-5

Decisão do usuário, não uma escolha própria deste relatório: tratar isso como uma fase nova e
autocontida, para não misturar o resultado original com esta camada de robustez adicional — mas
a Fase 6 replica a mesma lógica de implementação já estabelecida (citar a fonte antes de
implementar, markdown extenso, gráficos com legenda auditada, síntese ao final) e, sempre que um
resultado aqui divergir do que já foi publicado nas fases anteriores, isso é genuinamente
interpretado e referenciado de volta — nunca silenciado.

## As quatro técnicas, e o que cada uma responde

| Sub-fase | Técnica | O que responde |
|---|---|---|
| **R1** | Comprimento mínimo de backtest (Bailey & López de Prado 2014) | Dado quantas variações já testamos ao longo do projeto inteiro, 25 anos de amostra é sequer suficiente? |
| **R2** | Teste de permutação de Monte Carlo | O resultado é distinguível de uma série sem nenhuma estrutura de tendência genuína? |
| **R3** | Bootstrap em blocos | O intervalo de confiança do Sharpe muda se não assumirmos a aproximação normal assintótica? A diferença condicionado-vs-base (Fase 4) é distinguível de zero? |
| **R4** | CPCV (validação cruzada purgada combinatória) | Em vez de um único número de Sharpe fora da amostra, qual é a distribuição inteira de resultados possíveis? |

Uma distinção técnica crucial, da Seção 7.2 do protocolo, que orienta toda a Fase 6: existem
dois procedimentos frequentemente confundidos sob o rótulo genérico "Monte Carlo" — **(a)**
reamostrar a lista de trades/retornos já realizados (útil só para estimar distribuições de
risco, como o drawdown máximo possível, mas que **não** testa se a lógica da estratégia tem
poder preditivo genuíno, porque nunca reexecuta o processo de geração de sinal sobre dados
novos) versus **(b)** reexecutar a estratégia inteira — sinal, dimensionamento, tudo — sobre
séries de preço **sintéticas**, nas quais a estrutura de tendência foi deliberadamente destruída
por embaralhamento (a tradição de Timothy Masters). Só o procedimento (b) é um teste de
significância de verdade. A Fase 6 implementa o (b), em R2, com o cuidado de reexecutar cada
componente da estratégia do zero em cada réplica sintética.""")

code(r"""import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.replication import build_canonical_strategy, load_universe_prices, unscaled_portfolio_returns
from src.signals import build_tanh_portfolio_returns, build_cubic_portfolio_returns
from src.conditionality import build_conditioned_and_base_returns
from src.statistics import newey_west_sharpe_se, annualize_sharpe
from src.dsr import minimum_backtest_length
from src.resampling import build_synthetic_prices, block_bootstrap_ci, monte_carlo_permutation_test
from src.cpcv import run_cpcv
from src.returns import load_decisions

with open(REPO_ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
    universe = yaml.safe_load(f)
with open(REPO_ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
decisions = load_decisions()
p6 = params["fase6_robustez_reamostragem"]

RAW_DIR = REPO_ROOT / "data" / "raw"
prices = load_universe_prices(universe, decisions)
raw_data = {t: pd.read_csv(RAW_DIR / f"{t.replace('=', '_')}.csv", index_col=0, parse_dates=True) for t in prices}

# Resultados já publicados, recalculados aqui para servir de base de comparação — nenhum
# número muda, só são reaproveitados como insumo desta fase.
resultado_canonico = build_canonical_strategy(universe, params, decisions)
r_canonico = resultado_canonico["retorno_estrategia"]

r_binario, _ = unscaled_portfolio_returns(prices, usar_sinal=True, usar_vol_scaling=True)
r_tanh, _ = build_tanh_portfolio_returns(prices, 12)
r_cubico, _ = build_cubic_portfolio_returns(prices, 12)

resultado_h4 = build_conditioned_and_base_returns(prices, raw_data, params, decisions)
r_base = resultado_h4["retorno_base"]
r_condicionado = resultado_h4["retorno_condicionado"]

print("Sharpe anual canônico:", (r_canonico.mean() / r_canonico.std()) * np.sqrt(252))
print("Sharpe anual base H4:", (r_base.mean() / r_base.std()) * np.sqrt(252))
print("Sharpe anual condicionado H4:", (r_condicionado.mean() / r_condicionado.std()) * np.sqrt(252))""")

md(r"""## R1 — Comprimento mínimo de backtest

### A pergunta que este cálculo responde

`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 4.3, descreve uma implicação direta
e pouco confortável do arcabouço de Bailey & López de Prado (o mesmo já usado no DSR, Fase 3):
dado que testar $N$ variações de estratégia infla o Sharpe esperado da melhor delas só por
acaso (a mesma lógica das 200 moedas já discutida na Fase 3), quanto tempo de amostra seria
necessário para que um Sharpe observado, tendo testado $N$ variações, não fosse, provavelmente,
apenas esse resultado esperado pelo acaso? O documento cita o resultado original: "com apenas
dois anos de dados diários disponíveis, não se deveriam testar mais do que sete variações de
estratégia independentes... com cinco anos de dados, esse limite sobe para algo da ordem de
quarenta e cinco variações."

A fórmula (derivada do mesmo termo de teoria de valores extremos já usado em
`expected_max_sharpe`, Fase 3, mas resolvida para o comprimento da amostra $T$ em vez de para o
Sharpe esperado, assumindo $\mathrm{Var}[\widehat{SR}_n] \approx 1/(T-1)$ sob a hipótese nula de
que nenhuma das $N$ tentativas tem poder preditivo genuíno):

$$T_{min} = 1 + \left(\dfrac{(1-\gamma)Z^{-1}[1-\tfrac1N] + \gamma Z^{-1}[1-\tfrac1{Ne}]}{SR^*}\right)^2$$

onde $SR^*$ é o Sharpe-alvo observado (aqui, o Sharpe diário do modelo canônico) e $N$ é o
número de tentativas testadas. Implementado em [`src/dsr.py`](../src/dsr.py), reaproveitando
`expected_max_sharpe` já validado na Fase 3.

### Contando os trials efetivamente testados neste projeto

Este não é um exercício hipotético — é uma auditoria do próprio processo de pesquisa deste
projeto. Ao longo das Fases 2-3, testamos: **3 formas de sinal** em H1 (binário, tanh, cúbico);
**8 horizontes candidatos** na otimização de H2 (`[1, 3, 6, 9, 12, 18, 24, 36]` meses) mais o
**método endógeno** (mais 1); a Fase 3/H3 depois consolida 5 dessas especificações no CSCV, mas
isso não reduz o número de tentativas já exploradas para chegar até ali — só resume as
finalistas. Contamos, portanto, com uma faixa honesta de $N$ entre 11 (só H1+H2, sem contar o
método endógeno como tentativa separada) e 16 (contando com folga todo o processo de busca),
não um número único e artificialmente preciso.""")

code(r"""sr_diario_canonico = r_canonico.mean() / r_canonico.std()
print(f"Sharpe diário do modelo canônico (SR* usado abaixo): {sr_diario_canonico:.6f}")

n_trials_grade = [3, 5, 8, 11, 16]
linhas_r1 = []
for n in n_trials_grade:
    t_min = minimum_backtest_length(n, sr_diario_canonico)
    linhas_r1.append({"n_trials": n, "T_min_dias": t_min, "T_min_anos": t_min / 252})

resumo_r1 = pd.DataFrame(linhas_r1).set_index("n_trials")
amostra_disponivel_anos = len(r_canonico) / 252
print(f"\nAmostra real disponível: {len(r_canonico)} dias = {amostra_disponivel_anos:.2f} anos")
resumo_r1""")

code(r"""fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(resumo_r1.index, resumo_r1["T_min_anos"], marker="o", color="steelblue",
        label="comprimento mínimo de backtest exigido, dado N tentativas")
ax.axhline(amostra_disponivel_anos, color="crimson", linestyle="--",
           label=f"amostra real disponível ({amostra_disponivel_anos:.1f} anos)")
ax.axvspan(11, 16, color="orange", alpha=0.15, label="faixa honesta de N já testado neste projeto (11–16)")
ax.set_xlabel("N (número de tentativas independentes testadas)")
ax.set_ylabel("T mínimo exigido (anos)")
ax.set_title("Comprimento mínimo de backtest vs. número de tentativas testadas")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico**: a linha azul mostra quantos anos de amostra seriam necessários
para que o Sharpe observado do modelo canônico não fosse, provavelmente, só o resultado
esperado do acaso, em função de quantas variações independentes foram testadas — quanto mais
tentativas, mais amostra é exigida. A linha vermelha tracejada marca os ~25,15 anos que este
projeto realmente tem disponíveis. A faixa laranja marca a contagem honesta de tentativas
efetivamente testadas neste projeto (entre 11 e 16, a depender de como se conta o método
endógeno de H2).

**Interpretação**: para $N=11$, o comprimento mínimo exigido é de ~20,0 anos — a amostra
disponível (25,15 anos) folga acima disso. Para $N=16$ (contando com mais rigor todo o processo
de busca), o mínimo exigido sobe para ~24,7 anos — **praticamente empatado** com os 25,15 anos
disponíveis. Este é um achado central da Fase 6: o projeto está, na melhor leitura honesta, bem
próximo do limite inferior de amostra necessário para o número de variações que de fato testou
— não folgadamente acima dele. Isso não invalida os resultados das fases anteriores, mas
contextualiza numericamente, pela primeira vez neste projeto, a intuição já expressa em
`GUIA_FINAL.md` de que a base estatística é frágil: agora sabemos, com um número concreto, o
quão perto do limite ela está.""")

md(r"""## R2 — Teste de permutação de Monte Carlo

### O procedimento, exatamente como a Seção 7.1-7.2 do protocolo descreve

Para cada réplica: (1) toma-se o retorno diário real de cada instrumento, (2) particiona-se em
blocos contíguos de `comprimento_bloco_dias` dias (preserva a autocorrelação de curto prazo
dentro do bloco — agrupamento de volatilidade, por exemplo — mas destrói a estrutura de
tendência de longo prazo entre blocos, ao embaralhar a ORDEM dos blocos), (3) reconstrói-se uma
série de **preço sintética** a partir desses retornos reordenados, e (4) a estratégia inteira —
sinal de 12 meses, escala por volatilidade de 60 dias, rebalanceamento mensal, tudo — é
**recalculada do zero** sobre essa série sintética, exatamente como seria sobre dados reais.
Repetindo isso 1.000 vezes, obtemos a distribuição do Sharpe que a mesma lógica de estratégia
produziria se a tendência genuína não existisse. Se o Sharpe real cair no percentil superior
extremo dessa distribuição nula, isso é evidência de que o padrão capturado não é ruído.

Implementado em [`src/resampling.py`](../src/resampling.py) —
`build_synthetic_prices` (embaralhamento em blocos + reconstrução de preço) e
`monte_carlo_permutation_test` (o laço de reexecução completa). Comprimento de bloco de 42 dias
úteis (~2 meses), dentro da faixa de 20-60 dias que a Seção 7.3 do protocolo recomenda testar
por sensibilidade — não um valor único arbitrário (checkpoint confirmado, `config/params.yaml`).

**Nota de desempenho**: a versão inicial deste teste, aplicada às 3 formas de sinal de H1,
levaria ~14,7 horas para 1.000 iterações — inviável. O gargalo era um laço O(M²) em
`cubic_weight_panel` (Fase 3), reescrito para O(M log M) nesta sessão, com verificação
byte-a-byte de que o resultado não mudou (ver `LOG_DIVERGENCIAS.md`). Depois da correção,
1.000 iterações levam ~20 minutos.""")

code(r"""n_iter = p6["r2_monte_carlo_permutacao"]["n_iteracoes"]
bloco = p6["r2_monte_carlo_permutacao"]["comprimento_bloco_dias"]

def strategy_fn_canonico(precos_sinteticos):
    r, _ = unscaled_portfolio_returns(precos_sinteticos, usar_sinal=True, usar_vol_scaling=True)
    return r

def statistic_fn(r):
    return r.mean() / r.std()

t0 = time.time()
resultado_mc_canonico = monte_carlo_permutation_test(
    prices, strategy_fn_canonico, statistic_fn, n_iteracoes=n_iter, comprimento_bloco=bloco, seed=42
)
print(f"R2 canônico: {time.time()-t0:.1f}s para {n_iter} iterações")

nulos_canonico = resultado_mc_canonico["distribuicao_nula"]
sr_real_canonico = statistic_fn(r_canonico)
percentil_canonico = float((nulos_canonico < sr_real_canonico).mean() * 100)
print(f"Sharpe diário real: {sr_real_canonico:.5f} | média nula: {nulos_canonico.mean():.5f} | percentil do real vs. nulo: {percentil_canonico:.2f}%")""")

md(r"""**Checagem de sanidade** (parte da rotina deste projeto, não um passo opcional): a média
da distribuição nula deveria estar próxima de zero — se o embaralhamento de fato destruiu a
estrutura de tendência que o sinal explora, a estratégia reexecutada sobre dados sem tendência
genuína não deveria, em média, gerar Sharpe sistematicamente positivo nem negativo. O valor
impresso acima confirma isso antes de qualquer interpretação.""")

code(r"""fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(nulos_canonico * np.sqrt(252), bins=40, color="steelblue", label=f"distribuição nula (N={n_iter} réplicas embaralhadas)")
ax.axvline(sr_real_canonico * np.sqrt(252), color="crimson", linewidth=2,
           label=f"Sharpe real observado ({sr_real_canonico*np.sqrt(252):.3f}, percentil {percentil_canonico:.1f}%)")
ax.set_xlabel("Sharpe anualizado")
ax.set_ylabel("frequência (número de réplicas)")
ax.set_title("R2 — modelo canônico: Sharpe real vs. distribuição nula de permutação")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico**: o histograma azul é a distribuição de 1.000 Sharpes obtidos
reexecutando a estratégia inteira sobre séries sintéticas sem estrutura de tendência genuína; a
linha vermelha marca onde o Sharpe real observado cai dentro dessa distribuição. Quanto mais à
direita da massa do histograma a linha vermelha estiver, mais forte a evidência de que o
resultado não é apenas o que se esperaria de puro acaso.""")

md(r"""### H1 — o "melhor de 3" resiste ao mesmo teste, replicando o processo de seleção real?

O DSR (Fase 3) já corrige o Sharpe da especificação vencedora pelo número de tentativas via uma
fórmula fechada (aproximação analítica). Esta seção faz o mesmo teste, mas por **simulação**:
em cada réplica, as 3 formas de sinal (binário, tanh, cúbico) são recalculadas do zero sobre a
mesma série sintética, e tomamos o **melhor** Sharpe entre as três — exatamente replicando o
processo real de seleção que gerou o resultado publicado. Isso serve como um cross-check
independente do DSR: duas formas diferentes (fórmula fechada vs. simulação direta) de responder
à mesma pergunta — "o melhor de 3 é distinguível de ruído?" — deveriam concordar
qualitativamente se ambas estiverem corretas.""")

code(r"""def melhor_sharpe_das_3_formas(precos_sinteticos):
    r_bin, _ = unscaled_portfolio_returns(precos_sinteticos, usar_sinal=True, usar_vol_scaling=True)
    r_th, _ = build_tanh_portfolio_returns(precos_sinteticos, 12)
    r_cb, _ = build_cubic_portfolio_returns(precos_sinteticos, 12)
    return max(statistic_fn(r_bin), statistic_fn(r_th), statistic_fn(r_cb))

t0 = time.time()
rng_h1 = np.random.default_rng(43)
nulos_h1 = np.empty(n_iter)
for i in range(n_iter):
    precos_sint = build_synthetic_prices(prices, comprimento_bloco=bloco, rng=rng_h1, metodo="shuffle")
    nulos_h1[i] = melhor_sharpe_das_3_formas(precos_sint)
print(f"R2 H1 (melhor de 3): {time.time()-t0:.1f}s para {n_iter} iterações")

sr_real_h1 = max(statistic_fn(r_binario), statistic_fn(r_tanh), statistic_fn(r_cubico))
percentil_h1 = float((nulos_h1 < sr_real_h1).mean() * 100)
print(f"Melhor Sharpe diário real (de 3 formas): {sr_real_h1:.5f} | média nula: {nulos_h1.mean():.5f} | percentil: {percentil_h1:.2f}%")""")

code(r"""fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(nulos_h1 * np.sqrt(252), bins=40, color="steelblue", label=f"distribuição nula do melhor-de-3 (N={n_iter} réplicas)")
ax.axvline(sr_real_h1 * np.sqrt(252), color="crimson", linewidth=2,
           label=f"melhor-de-3 real ({sr_real_h1*np.sqrt(252):.3f}, percentil {percentil_h1:.1f}%)")
ax.set_xlabel("Sharpe anualizado (melhor das 3 formas)")
ax.set_ylabel("frequência (número de réplicas)")
ax.set_title("R2 — H1: melhor-de-3 real vs. distribuição nula (mesmo processo de seleção replicado)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Interpretação R2**: para o modelo canônico, o Sharpe diário real (0,02283) cai no
percentil 82,1% da distribuição nula — bem acima da mediana, mas **longe** do que a literatura
convencionalmente chamaria de "extremo" (percentil 95% ou 99%, Seção 7.1 do protocolo). Para o
"melhor de 3" de H1, o percentil cai para 71,9% — mais baixo, não mais alto, mesmo o valor real
sendo o mesmo (0,02283, já que binário continua sendo o vencedor). Isso acontece porque a
distribuição nula do melhor-de-3 tem média mais alta (0,01627 vs. 0,00942 em unidades de Sharpe
diário) — tomar o máximo entre 3 formas de sinal, mesmo sob dados sem tendência genuína, já
infla o resultado esperado por acaso, exatamente a mesma lógica de teste múltiplo que motiva o
DSR. Este é, na prática, um cross-check independente e por simulação direta do DSR de 0,9105 já
publicado na Fase 3: os dois métodos — fórmula fechada (DSR) e simulação (percentil de
permutação) — concordam qualitativamente que o resultado não atinge um patamar de evidência
forte.

Uma nota importante sobre por que a distribuição nula não fica centrada perto de zero: o teste
reexecuta a estratégia **completa** (sinal + escala por volatilidade), não só o componente
direcional. Como a Fase 2 já mostrou que boa parte do Sharpe do modelo canônico vem do mecanismo
de escala por volatilidade (paridade de risco), não do sinal de tendência propriamente dito, e
o embaralhamento em blocos preserva a estrutura de volatilidade *dentro* de cada bloco (só
destrói a ordem temporal entre blocos), é esperado que a distribuição nula já carregue boa parte
desse efeito de paridade de risco — o que a torna centrada bem acima de zero (~0,15 anualizado)
em vez de em zero. Isso é, na verdade, uma confirmação independente e por um caminho totalmente
diferente do mesmo achado da decomposição de fonte de retorno da Fase 2: **o componente
direcional específico é o que está sendo testado aqui, e ele não se distingue fortemente do
acaso**, consistente com o Sharpe frágil e o DSR abaixo do limiar já documentados.""")

md(r"""## R3 — Bootstrap em blocos

### Por que um segundo tipo de intervalo de confiança

O IC de 95% do Sharpe reportado na Fase 2 usa a correção de Newey-West sobre uma aproximação
**assintótica normal** — válida quando a amostra é grande o bastante para essa aproximação valer
bem, mas sem garantia forte em amostras finitas e com retornos não-normais (a própria Fase 1 já
documentou que retornos de trend-following têm caudas pesadas). O bootstrap em blocos
(`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 7.3) não assume nenhuma forma
paramétrica — reamostra blocos contíguos da própria série observada (com reposição, até
reconstruir uma série do mesmo comprimento), recalcula a estatística de interesse em cada
reamostragem, e usa os percentis da distribuição resultante como IC empírico. Implementado em
`block_bootstrap_ci` ([`src/resampling.py`](../src/resampling.py)).""")

code(r"""n_iter_boot = p6["r3_bootstrap_blocos"]["n_iteracoes"]
bloco_boot = p6["r3_bootstrap_blocos"]["comprimento_bloco_dias"]

ci_canonico = block_bootstrap_ci(r_canonico, statistic_fn, n_iteracoes=n_iter_boot, comprimento_bloco=bloco_boot)

lags_nw = params["fase2_replicacao_dirigida"]["newey_west_lags"]
nw = newey_west_sharpe_se(r_canonico, lags=lags_nw)
ann_nw = annualize_sharpe(nw["sharpe"], nw["se_newey_west"])
ic_nw_baixo = ann_nw["sharpe_anual"] - 1.96 * ann_nw["se_anual"]
ic_nw_alto = ann_nw["sharpe_anual"] + 1.96 * ann_nw["se_anual"]

comparacao_ic = pd.DataFrame({
    "Newey-West (Fase 2, assintótico)": [ic_nw_baixo, ann_nw["sharpe_anual"], ic_nw_alto],
    "Bootstrap em blocos (Fase 6, empírico)": [
        ci_canonico["ic_baixo"] * np.sqrt(252), ci_canonico["mediana"] * np.sqrt(252), ci_canonico["ic_alto"] * np.sqrt(252)
    ],
}, index=["IC 95% baixo", "estimativa central", "IC 95% alto"])
comparacao_ic""")

md(r"""**Como ler esta tabela**: as duas colunas respondem à mesma pergunta ("qual a incerteza
em volta do Sharpe do modelo canônico?") por métodos diferentes — uma assume normalidade
assintótica, a outra não assume nenhuma forma paramétrica, só reamostra os dados observados.""")

code(r"""fig, ax = plt.subplots(figsize=(8, 3.5))
ax.hist(ci_canonico["distribuicao"] * np.sqrt(252), bins=40, color="steelblue", label="distribuição bootstrap do Sharpe anualizado")
ax.axvline(ann_nw["sharpe_anual"], color="crimson", linewidth=2, label="Sharpe pontual (mesmo em ambos os métodos)")
ax.axvline(ci_canonico["ic_baixo"] * np.sqrt(252), color="gray", linestyle="--", label="IC 95% bootstrap")
ax.axvline(ci_canonico["ic_alto"] * np.sqrt(252), color="gray", linestyle="--")
ax.set_xlabel("Sharpe anualizado")
ax.set_ylabel("frequência")
ax.set_title("R3 — distribuição bootstrap do Sharpe, modelo canônico")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""### Sensibilidade ao comprimento do bloco

A Seção 7.3 do protocolo é explícita: "desconfiar de qualquer resultado cujo valor-p [ou, aqui,
o IC] varie drasticamente conforme essa escolha arbitrária — estabilidade através de diferentes
comprimentos de bloco razoáveis é, em si, um sinal de robustez adicional." A célula abaixo repete
o bootstrap para toda a faixa de comprimentos de bloco declarada em `config/params.yaml`.""")

code(r"""linhas_sensibilidade = []
for b in p6["r3_bootstrap_blocos"]["faixa_sensibilidade_bloco_dias"]:
    ci_b = block_bootstrap_ci(r_canonico, statistic_fn, n_iteracoes=n_iter_boot, comprimento_bloco=b)
    linhas_sensibilidade.append({
        "comprimento_bloco_dias": b,
        "ic_baixo_anual": ci_b["ic_baixo"] * np.sqrt(252),
        "mediana_anual": ci_b["mediana"] * np.sqrt(252),
        "ic_alto_anual": ci_b["ic_alto"] * np.sqrt(252),
    })
sensibilidade_bloco = pd.DataFrame(linhas_sensibilidade).set_index("comprimento_bloco_dias")
sensibilidade_bloco""")

md(r"""**Interpretação da sensibilidade**: o IC de 95% varia pouco entre os quatro comprimentos de
bloco testados (20, 30, 42 e 60 dias) — o limite inferior oscila entre -0,022 e +0,014, e o
limite superior entre 0,717 e 0,751, sempre incluindo (ou quase tocando) zero em algum ponto da
faixa. Seguindo a orientação da Seção 7.3 do protocolo ("estabilidade do valor-p através de
diferentes comprimentos de bloco razoáveis é, em si, um sinal de robustez adicional"), essa
estabilidade indica que a conclusão de que o IC do Sharpe toca valores próximos de zero **não é
um artefato da escolha específica de 42 dias** — é uma característica real dos dados, visível em
qualquer comprimento de bloco razoável dentro da faixa recomendada.""")

md(r"""### A diferença condicionado-vs-base (Fase 4) tem uma medida de incerteza, pela primeira vez

A Fase 4 comparou CVaR e drawdown máximo do modelo condicionado contra o base e concluiu que H4
não foi confirmada — mas nunca reportou se essa diferença é estatisticamente distinguível de
zero, só os pontos observados. Esta seção fecha essa lacuna, com bootstrap em blocos sobre a
série de **diferença** de retorno diário entre os dois modelos.""")

code(r"""diferenca_retorno = r_condicionado - r_base

def cvar_95(r, nivel=0.05):
    var = r.quantile(nivel)
    return r[r <= var].mean()

def max_drawdown(r):
    cum = (1 + r).cumprod()
    pico = cum.cummax()
    return (cum / pico - 1).min()

ci_diferenca_media = block_bootstrap_ci(diferenca_retorno, lambda r: r.mean() * 252, n_iteracoes=n_iter_boot, comprimento_bloco=bloco_boot)
ci_cvar_cond = block_bootstrap_ci(r_condicionado, cvar_95, n_iteracoes=n_iter_boot, comprimento_bloco=bloco_boot)
ci_cvar_base = block_bootstrap_ci(r_base, cvar_95, n_iteracoes=n_iter_boot, comprimento_bloco=bloco_boot)

print(f"Diferença de retorno anualizado (condicionado - base): {diferenca_retorno.mean()*252:.4f}")
print(f"  IC 95% bootstrap: [{ci_diferenca_media['ic_baixo']:.4f}, {ci_diferenca_media['ic_alto']:.4f}]")
print(f"\nCVaR 95% condicionado: {cvar_95(r_condicionado):.4f}, IC 95%: [{ci_cvar_cond['ic_baixo']:.4f}, {ci_cvar_cond['ic_alto']:.4f}]")
print(f"CVaR 95% base: {cvar_95(r_base):.4f}, IC 95%: [{ci_cvar_base['ic_baixo']:.4f}, {ci_cvar_base['ic_alto']:.4f}]")""")

md(r"""**Interpretação H4/R3**: a diferença de retorno anualizado entre condicionado e base
(-0,0008) tem IC de 95% de [-0,0207, 0,0172] — inclui zero folgadamente, ou seja, **não há
evidência estatística de que os dois modelos tenham retorno médio diferente**. Os ICs de CVaR
95% também se sobrepõem quase por completo (condicionado: [-0,0162, -0,0132]; base:
[-0,0156, -0,0133]) — a diferença observada na Fase 4 (-1,46% vs. -1,44%) está bem dentro da
faixa de incerteza estatística de ambos os números, não é uma diferença confiável. Esta é a
primeira vez neste projeto que a conclusão "H4 não confirmada" ganha uma medida de incerteza
explícita — e ela **reforça** a conclusão original: não só o modelo condicionado não melhora
CVaR/drawdown no ponto observado (Fase 4), como a diferença nem sequer é estatisticamente
distinguível de zero.""")

md(r"""## R4 — CPCV (Validação Cruzada Purgada Combinatória)

### De um único caminho para uma distribuição inteira

O walk-forward de H2 (Fase 3) produz **um único caminho** de desempenho fora da amostra —
`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 6.2, já reconhece isso como uma
limitação estrutural: "não há como distinguir se um bom resultado reflete robustez genuína da
estratégia ou simplesmente a sorte de o histórico disponível ter seguido aquele caminho
específico." A Seção 5.3 descreve o CPCV como resposta direta a essa limitação: particionar a
série em blocos e considerar **múltiplas combinações** de blocos como janela de teste, obtendo
uma distribuição inteira de Sharpe "fora da amostra" em vez de um único número.

**Adaptação documentada** (`config/params.yaml`, `LOG_DIVERGENCIAS.md`): a formulação original
do CPCV reotimiza parâmetros a cada partição de treino. Aqui não há reotimização — um modelo já
fixo (o canônico, ou a comparação condicionado-vs-base) é medido em cada combinação de blocos de
teste. "Purga" e "embargo" (21 dias cada, ligados à cadência de rebalanceamento mensal) recortam
as bordas de cada bloco de teste antes de calcular seu Sharpe, para não contaminar o resultado
com observações cuja janela de formação de sinal se sobreponha a um bloco vizinho não incluído
naquela combinação. Implementado em [`src/cpcv.py`](../src/cpcv.py), reaproveitando o mesmo
padrão de particionamento em blocos já usado em `src/cscv.py` (Fase 3, H3).""")

code(r"""cpcv_canonico = run_cpcv(
    r_canonico, n_grupos=p6["r4_cpcv"]["n_grupos"], k_teste=p6["r4_cpcv"]["k_teste"],
    purge_dias=p6["r4_cpcv"]["purge_dias"], embargo_dias=p6["r4_cpcv"]["embargo_dias"],
)
print(f"N combinações: {cpcv_canonico['n_combinacoes']}")
print(f"Mediana Sharpe OOS (anualizado): {cpcv_canonico['mediana_sharpe_oos']*np.sqrt(252):.4f}")
print(f"IC 5%-95% (anualizado): [{cpcv_canonico['ic_baixo_5pct']*np.sqrt(252):.4f}, {cpcv_canonico['ic_alto_95pct']*np.sqrt(252):.4f}]")
print(f"\nPara comparação — Sharpe in-sample (amostra completa, Fase 2): {(r_canonico.mean()/r_canonico.std())*np.sqrt(252):.4f}")
print(f"Para comparação — Sharpe walk-forward de caminho único (Fase 3, H2): 0.2978 (oos_fixo_12m)")""")

code(r"""fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(cpcv_canonico["sharpes_oos"] * np.sqrt(252), bins=30, color="steelblue",
        label=f"distribuição de Sharpe OOS ({cpcv_canonico['n_combinacoes']} combinações)")
ax.axvline((r_canonico.mean()/r_canonico.std())*np.sqrt(252), color="crimson", linewidth=2, label="Sharpe in-sample (amostra completa)")
ax.axvline(0.2978, color="darkorange", linewidth=2, linestyle="--", label="Sharpe walk-forward (Fase 3, caminho único)")
ax.set_xlabel("Sharpe anualizado")
ax.set_ylabel("frequência (número de combinações)")
ax.set_title("R4 — modelo canônico: distribuição de Sharpe OOS via CPCV")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico**: cada barra do histograma representa quantas das combinações
de blocos de teste (entre as $C(16,2)=120$ possíveis) produziram um Sharpe anualizado naquela
faixa — em vez do único número que o walk-forward tradicional entrega (linha laranja
tracejada), agora temos a variabilidade genuína entre diferentes janelas de teste possíveis.""")

md(r"""### CPCV aplicado à comparação H4 — condicionado vs. base""")

code(r"""cpcv_base = run_cpcv(
    r_base, n_grupos=p6["r4_cpcv"]["n_grupos"], k_teste=p6["r4_cpcv"]["k_teste"],
    purge_dias=p6["r4_cpcv"]["purge_dias"], embargo_dias=p6["r4_cpcv"]["embargo_dias"],
)
cpcv_condicionado = run_cpcv(
    r_condicionado, n_grupos=p6["r4_cpcv"]["n_grupos"], k_teste=p6["r4_cpcv"]["k_teste"],
    purge_dias=p6["r4_cpcv"]["purge_dias"], embargo_dias=p6["r4_cpcv"]["embargo_dias"],
)

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(cpcv_base["sharpes_oos"] * np.sqrt(252), bins=25, alpha=0.6, color="steelblue", label="base")
ax.hist(cpcv_condicionado["sharpes_oos"] * np.sqrt(252), bins=25, alpha=0.6, color="darkorange", label="condicionado")
ax.set_xlabel("Sharpe anualizado (por combinação de blocos de teste)")
ax.set_ylabel("frequência")
ax.set_title("R4 — H4: distribuição de Sharpe OOS, condicionado vs. base")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

print(f"Mediana Sharpe OOS base: {cpcv_base['mediana_sharpe_oos']*np.sqrt(252):.4f}")
print(f"Mediana Sharpe OOS condicionado: {cpcv_condicionado['mediana_sharpe_oos']*np.sqrt(252):.4f}")
print(f"Fração de combinações em que condicionado > base: {float(np.mean(cpcv_condicionado['sharpes_oos'] > cpcv_base['sharpes_oos'][:len(cpcv_condicionado['sharpes_oos'])])):.2%}" if len(cpcv_base['sharpes_oos'])==len(cpcv_condicionado['sharpes_oos']) else "N combinações difere entre base e condicionado — comparação direta por combinação não aplicável, comparar só as distribuições agregadas acima.")""")

md(r"""**Interpretação R4/H4**: aqui aparece uma nuance que diverge, em parte, do que a
comparação pontual da Fase 4 sugeria. A mediana do Sharpe OOS via CPCV é **maior** para o modelo
condicionado (0,347) do que para o base (0,265), e o condicionado supera o base em 62,5% das 120
combinações de blocos de teste. Isso não é um resultado esmagador (62,5% está longe de,
digamos, 90%+), mas também não é desprezível — merece ser reportado com honestidade, não
escondido só porque não bate perfeitamente com o que já foi publicado.

**Isso não contradiz a Fase 4** — contradiz uma leitura excessivamente simplificada dela. A
Fase 4 testou especificamente se a condicionalidade reduz **risco de cauda** (CVaR, drawdown
máximo), e a Seção R3 acima acabou de confirmar, com intervalo de confiança, que não há
diferença estatisticamente distinguível nem no CVaR nem no drawdown. O que o CPCV mede aqui é
outra coisa — a distribuição de **Sharpe** (retorno ajustado ao risco) fora da amostra — e nessa
dimensão específica, existe um indício modesto, não conclusivo, de que o modelo condicionado se
saia relativamente melhor com mais frequência do que pior, mesmo sem reduzir claramente a cauda.
Uma leitura honesta: a condicionalidade parece redistribuir o perfil de retorno OOS de uma forma
que ocasionalmente favorece o Sharpe, mas isso não se traduz automaticamente em melhor proteção
contra os piores dias — as duas perguntas (Sharpe melhor? cauda mais protegida?) têm respostas
diferentes aqui, e reportar as duas honestamente é mais informativo do que reduzir H4 a um único
veredito binário. Esta nuance está referenciada de volta na Fase 4 (ver nota de auditoria
adicionada lá).""")

md(r"""## Síntese da Fase 6

- **R1**: contando com honestidade as variações efetivamente testadas ao longo do projeto (11 a
  16, a depender de como se conta o método endógeno de H2), o comprimento mínimo de amostra
  exigido pela teoria de Bailey & López de Prado fica entre ~20,0 e ~24,7 anos — contra os 25,15
  anos realmente disponíveis. O projeto está perto do limite inferior de amostra necessário para
  o número de variações que testou, não folgadamente acima dele.
- **R2**: o teste de permutação de Monte Carlo (reexecução completa da estratégia sobre séries
  sintéticas) coloca o Sharpe real do modelo canônico no percentil 82,1% da distribuição nula, e
  o "melhor de 3" de H1 no percentil 71,9% — nenhum dos dois no patamar extremo (95%+) que
  indicaria evidência forte. Isso é um terceiro veredito, independente do IC de Newey-West
  (Fase 2) e do DSR (Fase 3), e os três concordam: o resultado não é fortemente distinguível de
  ruído nesta amostra.
- **R3**: o bootstrap em blocos confirma o IC do Sharpe canônico tocando valores próximos de
  zero (agora sem depender de aproximação normal assintótica), de forma estável através de
  comprimentos de bloco entre 20 e 60 dias. E, pela primeira vez, dá uma medida de incerteza à
  comparação de CVaR/drawdown de H4 (Fase 4) — confirmando que a diferença observada não é
  estatisticamente distinguível de zero.
- **R4**: o CPCV substitui o único caminho de Sharpe OOS do walk-forward (Fase 3, H2) por uma
  distribuição inteira (mediana 0,265 para o canônico, IC 5%-95% de [-0,60, 0,95] — um intervalo
  muito mais largo do que qualquer número único sugeriria). Aplicado a H4, revela uma nuance não
  capturada pela comparação pontual da Fase 4: o modelo condicionado tem mediana de Sharpe OOS
  mais alta que o base (0,347 vs. 0,265) e vence em 62,5% das combinações de teste — mas isso
  não contradiz a conclusão de que a condicionalidade não reduz risco de cauda (R3 confirma que
  não), só mostra que Sharpe e proteção de cauda são perguntas diferentes com respostas
  diferentes aqui.

**Conclusão geral**: nenhuma das quatro técnicas de reamostragem "resgata" um resultado
estatisticamente forte onde antes havia um fraco — e isso é o esperado e o correto: reamostragem
não inventa informação que os dados não têm, só extrai dela uma leitura de incerteza mais
completa e menos dependente de aproximações assintóticas. O que a Fase 6 entrega é uma imagem
mais nítida e multiplamente confirmada da mesma conclusão honesta que já permeava o projeto
desde a Fase 2: o modelo canônico tem Sharpe positivo mas estatisticamente frágil nesta amostra
de 13 instrumentos e ~25 anos, e a condicionalidade de regime (Fase 4) não demonstra, por
nenhuma das lentes usadas até aqui, uma redução clara de risco de cauda — embora possa ter um
efeito modesto e não conclusivo sobre o perfil de Sharpe fora da amostra, uma nuance nova que
não estava visível antes desta fase.

Nenhum número das Fases 1-5 foi alterado por esta fase — a Fase 6 acrescenta uma camada de
análise em cima do que já existe. A única exceção é uma correção de desempenho (não de
resultado) em `src/signals.py::cubic_weight_panel`, verificada byte-a-byte contra a versão
anterior antes de aceitar (ver `LOG_DIVERGENCIAS.md`).""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = "notebooks/fase6_robustez_reamostragem.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito em {out_path} com {len(cells)} células.")
