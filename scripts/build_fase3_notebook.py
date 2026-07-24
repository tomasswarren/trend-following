"""Gera notebooks/fase3_eixo_principal.ipynb (mesmo padrão dos builders anteriores)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(r"""# Fase 3 — Eixo Principal: Sinal, Horizonte e Validação

Implementa `agenda_pesquisa.pdf`, Seção 4: **H1** (sinal não-linear vs. binário), **H2**
(horizonte endógeno vs. fixo) e **H3** (combinação de H1+H2 sob controle de CSCV/PBO).

## Por que testar exatamente estes três aspectos, e não outros

O modelo canônico replicado na [Fase 2](fase2_replicacao.html) faz três escolhas de design
que a literatura de trend-following discute ativamente como pontos de melhoria potencial, e
esta fase testa cada uma isoladamente:

1. **A forma do sinal é binária** ($+1$/$-1$) — ela ignora completamente a *magnitude* do
   retorno passado. Um instrumento que subiu 2% em 12 meses recebe o mesmo peso direcional que
   um que subiu 80%. Existe uma tese na literatura (detalhada abaixo, Lempérière et al. 2014)
   de que isso pode não ser ideal — **H1** testa formas de sinal que usam a magnitude.
2. **O horizonte de formação do sinal é fixo em 12 meses**, um número escolhido por convenção
   histórica (é o que Moskowitz et al. usaram, e o que a indústria de CTAs tipicamente
   monitora), não derivado estatisticamente dos próprios dados. **H2** testa se um horizonte
   estimado empiricamente a partir da persistência dos dados (a meia-vida da autocorrelação,
   já calculada na [Fase 1](fase1_fundacao.html)) funciona melhor.
3. **Nenhuma das duas extensões acima, isoladamente, prova nada sobre overfitting** — se H1
   testa 3 formas de sinal e H2 testa 3 horizontes, e se escolhe o "melhor" de cada grupo, isso
   por si só já introduz um viés de seleção que precisa ser quantificado. **H3** aplica esse
   controle estatístico à combinação das duas extensões.

Cinco checkpoints foram confirmados com o usuário antes desta fase (horizonte fixo em H1,
grade de horizontes candidatos, janela de walk-forward, regressão do sinal cúbico) — ver
[`LOG_DIVERGENCIAS.md`](../LOG_DIVERGENCIAS.md). Um sexto ponto (o escopo exato da grade de
especificações combinada no CSCV) foi documentado como decisão de escopo, não confirmado
previamente — sinalizado explicitamente na Seção H3 abaixo.""")

code(r"""import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.replication import calibrate_c, load_universe_prices, unscaled_portfolio_returns
from src.signals import build_tanh_portfolio_returns, build_cubic_portfolio_returns
from src.horizon import (
    best_horizon_in_sample, endogenous_horizons_in_sample, portfolio_returns_for_horizon, run_walk_forward,
)
from src.statistics import annualize_sharpe, newey_west_sharpe_se
from src.dsr import deflated_sharpe_ratio
from src.cscv import run_cscv
from src.returns import load_decisions

with open(REPO_ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
    universe = yaml.safe_load(f)
with open(REPO_ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
decisions = load_decisions()
p3 = params["fase3_eixo_principal"]
lags_nw = params["fase2_replicacao_dirigida"]["newey_west_lags"]

prices = load_universe_prices(universe, decisions)""")

md(r"""## H1 — sinal não-linear versus sinal binário

### A motivação: o achado de saturação de Lempérière et al. (2014)

Lempérière, Deremble, Seager, Potters & Bouchaud (2014), *"Two Centuries of Trend Following"*,
testam formas de sinal alternativas ao binário simples num painel de séries de preço que cobre
mais de 200 anos de dados (ações, bonds, câmbio, commodities). Um dos achados centrais do
paper é que a relação entre a *magnitude* do retorno passado e o retorno esperado futuro não é
linear — ela **satura**: uma tendência muito forte não produz um sinal proporcionalmente mais
forte, o retorno esperado futuro cresce com a magnitude da tendência passada só até um certo
ponto, depois disso mais magnitude não ajuda (e possivelmente até atrapalha, por reversão). Um
sinal binário já captura implicitamente uma forma extrema dessa saturação (qualquer magnitude
positiva vira $+1$, não importa quão grande), mas um sinal como $\tanh$ (tangente hiperbólica)
generaliza essa ideia de forma suave: cresce quase linearmente perto de zero, mas se achata
(satura) para tendências muito fortes, em vez de saltar abruptamente de $-1$ para $+1$. A
questão empírica que H1 testa é se essa forma intermediária — nem puramente binária, nem
puramente linear — melhora o Sharpe nos nossos dados.

`agenda_pesquisa.pdf`, Seção 4.1, especifica duas formas alternativas ao sinal binário:

> Sinal com tanh: $w_{i,t} = \dfrac{c}{\sigma_{i,t}} \tanh\!\left(\dfrac{r_{i,t-h,t}}{\sigma_{i,t}\sqrt{h}}\right)$
>
> Sinal com polinômio cúbico: peso proporcional a $a\hat\varphi_{i,t} - b\hat\varphi_{i,t}^3$,
> onde $\hat\varphi_{i,t}$ é a força da tendência normalizada e $a,b$ são estimados por
> regressão usando apenas dados passados.

O argumento do $\tanh$ ($r_{i,t-h,t}/(\sigma_{i,t}\sqrt{h})$) é o retorno de formação
normalizado pela volatilidade e pela raiz do horizonte — essa normalização é o que torna a
magnitude comparável entre instrumentos com volatilidades muito diferentes (sem ela, um
instrumento naturalmente mais volátil sempre pareceria ter "tendências mais fortes", mesmo sem
nenhuma vantagem real). O polinômio cúbico é uma segunda forma de capturar não-linearidade,
desta vez ajustando os coeficientes $a$ (termo linear) e $b$ (termo cúbico, que gera o efeito
de saturação/reversão para valores extremos) diretamente aos dados via regressão, em vez de
impor a forma funcional fixa do $\tanh$.

Leituras documentadas em [`src/signals.py`](../src/signals.py) (e `LOG_DIVERGENCIAS.md`): $h$
fixo em 12 meses (checkpoint confirmado, isola a forma do sinal do efeito de horizonte testado
em H2 — testar as duas coisas ao mesmo tempo tornaria impossível saber qual mudança causou
qual efeito); $\hat\varphi_{i,t}$ é o mesmo argumento normalizado do tanh; $a,b$ são globais
(sem índice $i$, ou seja, os mesmos coeficientes valem para todos os 13 instrumentos, não um
par por instrumento — evita overfitting instrumento-a-instrumento com dados limitados),
estimados em painel expansivo mensal (só usando dados disponíveis até aquele mês, nunca dados
futuros).""")

code(r"""h_months = p3["h1_sinal_nao_linear"]["horizonte_h_meses"]

r_binario, _ = unscaled_portfolio_returns(prices, usar_sinal=True, usar_vol_scaling=True)
r_tanh, _ = build_tanh_portfolio_returns(prices, h_months)
r_cubico, extra_cubico = build_cubic_portfolio_returns(prices, h_months)

h1_retornos = {"binario_12m": r_binario, "tanh_12m": r_tanh, "cubico_12m": r_cubico}

linhas_h1 = []
for nome, r in h1_retornos.items():
    nw = newey_west_sharpe_se(r, lags=lags_nw)
    ann = annualize_sharpe(nw["sharpe"], nw["se_newey_west"])
    linhas_h1.append({
        "especificacao": nome, "n_obs": len(r),
        "periodo_inicio": r.index.min().date(), "periodo_fim": r.index.max().date(),
        "sharpe_anual": ann["sharpe_anual"], "se_anual": ann["se_anual"],
    })
resumo_h1 = pd.DataFrame(linhas_h1).set_index("especificacao")
resumo_h1""")

md(r"""**Como ler esta tabela**: cada linha é uma forma de sinal diferente, mas com o mesmo
horizonte de formação (12 meses) e o mesmo mecanismo de escala por volatilidade da Fase 2 —
isso isola o efeito da *forma funcional* do sinal, mantendo tudo o mais constante.

**Nota de auditoria (adicionada em revisão posterior)**: os retornos de
`h1_retornos` não são escalados por $c$ (Sharpe é invariante a isso, ver [Fase 2](fase2_replicacao.html)) — mas
`binario_12m` e `tanh_12m` têm dias com retorno não-escalado abaixo de -100% (peso
$1/\sigma$ multiplicado por retornos extremos como o do WTI em 2020-04-20), o que quebra o
produto acumulado. Por isso, só para este gráfico, cada especificação é calibrada ao mesmo
vol-alvo de 10% a.a. antes de acumular (mesmo ajuste aplicado na Fase 2).""")

code(r"""vol_alvo = params["fase2_replicacao_dirigida"]["vol_alvo_anual"]
fig, ax = plt.subplots(figsize=(11, 4))
for nome, r in h1_retornos.items():
    c_esp = calibrate_c(r, vol_alvo)
    cum = (1 + c_esp * r).cumprod()
    ax.plot(cum.index, cum.values, label=nome, linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Patrimônio (base 1.0, escala log)")
ax.set_title(f"H1 — curva de patrimônio por forma de sinal (cada uma a {vol_alvo:.0%} vol-alvo, escala log)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""### Por que uma única comparação de Sharpe não basta aqui: o problema do teste múltiplo

Imagine 20 pessoas jogando uma moeda honesta 10 vezes cada, e alguém relata só o resultado de
quem tirou mais caras. Esse resultado vai parecer impressionante — 8 ou 9 caras em 10 jogadas
— mesmo que a moeda seja perfeitamente honesta e nenhuma das 20 pessoas tenha nenhuma
habilidade especial. O problema não está em nenhuma jogada individual: está em **relatar só a
melhor de várias tentativas**, sem contar quantas tentativas foram feitas. Isso é exatamente a
armadilha estatística que Bailey & López de Prado (2014) formalizam para backtests financeiros:
testar múltiplas especificações de estratégia e reportar só a de melhor Sharpe é
estruturalmente idêntico ao exemplo da moeda — mesmo que nenhuma das especificações tenha
qualquer habilidade preditiva real, a melhor dentre várias tentativas vai parecer boa só por
acaso, e essa "sorte de seleção" cresce com o número de tentativas.

Este projeto testa 3 formas de sinal em H1 (binário, tanh, cúbico) — um número pequeno, mas
ainda assim um número de tentativas que precisa ser contabilizado, não ignorado. É exatamente
para isso que existe o **Deflated Sharpe Ratio (DSR)**: ele pergunta não "o Sharpe da melhor
especificação é positivo?", mas "o Sharpe da melhor especificação é maior do que se esperaria
que a melhor de $N$ especificações *sem nenhuma habilidade real* atingisse só por acaso?".

### Deflated Sharpe Ratio (DSR)

Implementado a partir do **paper primário** (Bailey & López de Prado, 2014), não da paráfrase
da agenda — ver `LOG_DIVERGENCIAS.md`, entrada "Fórmula do DSR" (a paráfrase da agenda divergia
do paper original na estrutura do numerador e no uso de $T$ vs. $T-1$; a implementação segue o
paper, com a divergência documentada, seguindo a regra do projeto de citar a fonte primária
antes de implementar):

> $\hat{SR}_0 = \sqrt{V[\{\widehat{SR}_n\}]}\left((1-\gamma)Z^{-1}\!\left[1-\tfrac1N\right] +
> \gamma Z^{-1}\!\left[1-\tfrac1{Ne}\right]\right)$
>
> $\widehat{DSR} = Z\!\left[\dfrac{(\hat{SR}-\hat{SR}_0)\sqrt{T-1}}{\sqrt{1-\hat\gamma_3\hat{SR}+\frac{\hat\gamma_4-1}{4}\hat{SR}^2}}\right]$

Lendo por partes: $\hat{SR}_0$ é o Sharpe **esperado da melhor entre $N$ tentativas**, sob a
hipótese nula de que nenhuma das $N$ especificações tem habilidade real (é a formalização
matemática do exemplo da moeda) — ele depende de $N$ (quantas tentativas), da variância entre
os Sharpes das $N$ tentativas, e de $\gamma$ (a constante de Euler-Mascheroni, que aparece
porque a distribuição do máximo de $N$ variáveis aleatórias tem uma forma específica, do tipo
Gumbel). $\widehat{DSR}$ então transforma o quanto o Sharpe observado supera esse "Sharpe
esperado só por sorte" numa probabilidade (via a função normal padrão $Z[\cdot]$), com uma
correção adicional no denominador para a assimetria ($\gamma_3$) e curtose ($\gamma_4$) dos
retornos — porque a distribuição de um Sharpe estimado deixa de ser aproximadamente normal
quando os retornos subjacentes têm caudas pesadas ou assimetria (que é exatamente o caso de
estratégias de tendência, cujo retorno vem de poucos eventos extremos, como discutido na
[Fase 1](fase1_fundacao.html)).

$N=3$ (as três formas de sinal testadas) — nominal, não ajustado por correlação entre as
tentativas (ver nota em `config/params.yaml`: como as três usam os mesmos dados subjacentes,
essa é a escolha conservadora, não a otimista — tratar as 3 tentativas como mais
correlacionadas do que $N=3$ nominal sugere tornaria o limiar de evidência ainda mais difícil
de superar, então usar $N=3$ sem ajuste é a leitura mais generosa possível para a estratégia,
não um viés contra ela).""")

code(r"""sharpes_diarios_h1 = {nome: r.mean() / r.std() for nome, r in h1_retornos.items()}
melhor_h1 = max(sharpes_diarios_h1, key=sharpes_diarios_h1.get)

resultado_dsr = deflated_sharpe_ratio(h1_retornos[melhor_h1], sharpes_diarios_h1)
print(f"Especificação selecionada (maior Sharpe IS): {melhor_h1}")
for k, v in resultado_dsr.items():
    print(f"  {k}: {v}")
print(f"\nDSR >= 0.95 (evidência forte, agenda Seção 4.1)? {resultado_dsr['dsr'] >= 0.95}")""")

md(r"""**Como ler esta saída**: `dsr` é a probabilidade (entre 0 e 1) de que o Sharpe da
especificação vencedora seja genuinamente maior do que zero, já descontando o efeito de ter
escolhido a melhor entre 3 tentativas — não é o mesmo número que o Sharpe da tabela acima, é
uma métrica de confiança estatística sobre esse Sharpe. A agenda define 0,95 como limiar de
"evidência forte" (análogo a um teste de hipótese com 95% de confiança).

**Interpretação H1**: o sinal binário original continua sendo a melhor das três formas
nesta amostra — nem o tanh nem o cúbico melhoram o Sharpe. O DSR fica abaixo de 0,95, ou
seja, mesmo o melhor dos três não passa no critério de evidência forte da agenda uma vez
corrigido por múltiplos testes e não-normalidade — consistente com o achado da
[Fase 2](fase2_replicacao.html) de que o resultado geral é estatisticamente frágil nesta
amostra estreita. Isso não significa que o achado de saturação de Lempérière et al. (2014)
esteja errado em geral — o painel deles cobre 200+ anos e dezenas de mercados, uma escala de
dados muito maior do que os 13 instrumentos e ~25 anos disponíveis aqui; significa que, com os
dados especificamente disponíveis para este projeto, não há evidência suficiente para
distinguir as três formas de sinal.""")

md(r"""## H2 — horizonte endógeno versus horizonte fixo

### Por que testar um horizonte diferente de 12 meses

O horizonte de 12 meses do modelo canônico não vem de uma otimização estatística sobre os
dados — é o horizonte que a indústria de CTAs e o próprio paper de Moskowitz et al. (2012)
adotaram por convenção (aproximadamente um ano é um horizonte natural para capturar ciclos
macroeconômicos e de política monetária). A pergunta natural é: será que um horizonte
derivado *diretamente da estrutura de persistência dos próprios dados* (em vez de importado
por convenção) funciona melhor? A [Fase 1](fase1_fundacao.html) já estimou, para cada
instrumento, a meia-vida da autocorrelação via ajuste de decaimento exponencial — H2 usa
exatamente essa mesma lógica para derivar um horizonte de sinal "endógeno" (calculado a partir
dos dados) e compara seu desempenho com o horizonte fixo de 12 meses.

`agenda_pesquisa.pdf`, Seção 4.2: a autocorrelação de lag $k$ é modelada como um decaimento
exponencial, $\hat\rho_k = \alpha e^{-\lambda k}$, e a meia-vida (o lag em que a
autocorrelação cai pela metade do valor inicial) é $h^* = \ln(2)/\lambda$ — a mesma
transformação matemática usada para meia-vida de decaimento radioativo ou de concentração de
droga no corpo, aplicada aqui à "memória" estatística da série de retornos.

### A lógica da validação walk-forward (Pardo, 2008)

Comparar especificações só *dentro da amostra* (in-sample) tem um problema óbvio: qualquer
especificação com mais graus de liberdade (mais parâmetros livres, mais horizontes candidatos
testados) tende a parecer melhor apenas por ter mais chances de se ajustar ao ruído específico
daquela amostra — não porque generalize melhor. Robert Pardo, em *"The Evaluation and
Optimization of Trading Strategies"* (2008), formaliza a prática de **validação walk-forward**
como resposta a esse problema: dividir a amostra em uma sequência de janelas, otimizar
(escolher hiperparâmetros) só usando dados até um certo ponto, testar o resultado dessa
otimização apenas no período **seguinte**, nunca visto durante a otimização, e então avançar a
janela e repetir. O Sharpe relatado ao final é calculado só sobre os retornos *out-of-sample*
concatenados de todas as janelas — nunca sobre o período usado para escolher o hiperparâmetro.
Isso simula, de forma realista, como a estratégia teria se comportado se o hiperparâmetro
tivesse sido escolhido em tempo real, sem acesso ao futuro.

Checkpoints confirmados com o usuário antes de implementar: grade de horizontes candidatos,
janela inicial de 5 anos, passo de 1 ano (ver `LOG_DIVERGENCIAS.md`) — cada um desses era um
grau de liberdade que a agenda não especificava numericamente.""")

code(r"""resultado_wf = run_walk_forward(prices, params)

linhas_h2 = []
for nome in ["oos_fixo_12m", "oos_fixo_otimizado", "oos_endogeno"]:
    r = resultado_wf[nome]
    linhas_h2.append({
        "especificacao": nome, "n_obs_oos": len(r),
        "periodo_inicio": r.index.min().date(), "periodo_fim": r.index.max().date(),
        "sharpe_anual_oos": (r.mean() / r.std()) * np.sqrt(252),
    })
resumo_h2 = pd.DataFrame(linhas_h2).set_index("especificacao")
resumo_h2""")

md(r"""**Como ler esta tabela**: `oos_fixo_12m` é o modelo canônico da Fase 2, mas medido só
nos trechos out-of-sample da validação walk-forward (não a amostra completa) — é o benchmark
de comparação. `oos_fixo_otimizado` reescolhe, a cada janela, o melhor horizonte fixo dentre
uma grade de candidatos, só usando dados até aquele ponto. `oos_endogeno` usa a meia-vida
estimada por instrumento como horizonte, recalculada a cada janela.

**Nota de auditoria (adicionada em revisão posterior)**: mesmo motivo da nota
anterior — as séries OOS não são escaladas por $c$, então o gráfico abaixo calibra cada
variante ao mesmo vol-alvo de 10% a.a. só para tornar a curva de patrimônio interpretável
(a comparação de Sharpe da tabela acima não precisa disso).""")

code(r"""fig, ax = plt.subplots(figsize=(11, 4))
for nome in ["oos_fixo_12m", "oos_fixo_otimizado", "oos_endogeno"]:
    r = resultado_wf[nome]
    c_esp = calibrate_c(r, vol_alvo)
    cum = (1 + c_esp * r).cumprod()
    ax.plot(cum.index, cum.values, label=nome, linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Patrimônio (base 1.0, escala log)")
ax.set_title(f"H2 — curva de patrimônio out-of-sample (walk-forward), cada variante a {vol_alvo:.0%} vol-alvo")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

resultado_wf["historico_fold"][["h_otimizado_meses", "n_instrumentos_endogeno", "mediana_h_endogeno_meses"]]""")

md(r"""**Como ler esta segunda tabela**: cada linha é uma janela (fold) da validação
walk-forward — `h_otimizado_meses` é o horizonte fixo escolhido para aquela janela específica
(pode variar de fold para fold, já que é reotimizado a cada vez), e `mediana_h_endogeno_meses`
é a mediana, entre os 13 instrumentos, do horizonte endógeno (meia-vida) estimado naquela
janela.

**Interpretação H2**: o horizonte fixo de 12 meses supera tanto o fixo-otimizado
quanto o endógeno nesta validação out-of-sample. O horizonte endógeno mediano fica em torno
de 1 mês na maioria dos folds — muito mais curto que 12 meses. Isso não é necessariamente um
sinal de que o modelo canônico está "errado": a meia-vida $h^*$ é estimada sobre a ACF de
**retornos diários**, que mede a persistência de curtíssimo prazo do retorno em si — um
fenômeno estatisticamente distinto da tendência de médio/longo prazo em **nível de preço**
que o sinal de 12 meses explora (essa mesma distinção conceitual entre os dois diagnósticos já
havia sido antecipada na [Fase 1](fase1_fundacao.html), ao discutir os perfis de ACF: a
maioria dos instrumentos mostrou autocorrelação diária próxima de zero, o que já sugeria que um
horizonte derivado dessa autocorrelação de curto prazo tenderia a ser curto). Comparar os dois
diretamente mistura duas escalas de persistência diferentes; a agenda define $h^*$ dessa forma
(Seção 2.4/4.2), então o resultado é reportado como está, não ajustado para "consertar" essa
divergência conceitual.""")

md(r"""## H3 — combinação de H1 e H2 com controle de overfitting (CSCV/PBO)

### Generalizando a analogia da moeda: CSCV testa o *processo de escolha*, não só a especificação vencedora

O DSR (H1) corrige o Sharpe de uma única especificação vencedora pelo número de tentativas.
O **CSCV** (*Combinatorially Symmetric Cross-Validation*) e a **PBO** (*Probability of
Backtest Overfitting*), de Bailey, Borwein, López de Prado & Zhu (2015), respondem a uma
pergunta relacionada mas diferente: se o processo de escolha (testar várias especificações e
escolher a de melhor desempenho in-sample) fosse repetido em muitas divisões diferentes dos
mesmos dados em "treino" e "teste", **com que frequência a especificação vencedora no treino
acaba tendo desempenho abaixo da mediana no teste?** Se isso acontece com frequência alta, é
sinal de que o processo de seleção está, em grande parte, capturando ruído específico da
amostra de treino (overfitting), não uma vantagem real que se sustenta fora dela.

`agenda_pesquisa.pdf`, Seção 4.3, e `Backtesting_TrendFollowing_Melhores_Praticas.pdf`,
Seção 4.4 — implementado a partir do **paper primário** (Bailey, Borwein, López de Prado &
Zhu, 2015), Algoritmo 2.3, passo a passo: particionar a série de retornos de cada
especificação em $S=16$ blocos contíguos; formar todas as $\binom{16}{8}=12870$ formas
possíveis de escolher 8 desses 16 blocos como "treino" (os 8 restantes viram "teste") — o nome
"combinatorialmente simétrico" vem exatamente de considerar todas as combinações possíveis,
não uma divisão treino/teste arbitrária única; para cada uma das 12870 combinações, calcular o
Sharpe de cada especificação no treino e no teste, identificar qual especificação teve o
melhor Sharpe no treino, e verificar em que percentil do teste ela ficou; a PBO é a fração das
12870 combinações em que essa especificação "vencedora no treino" ficou **abaixo da mediana**
no teste — ou seja, em que a escolha baseada em treino teria sido pior que aleatória na
metade das vezes.

**Escopo da grade combinada** (documentado, não confirmado previamente — ver
`LOG_DIVERGENCIAS.md`): um produto cruzado completo de todas as formas de sinal × todos os
horizontes seria caro demais computacionalmente (a regressão do sinal cúbico levaria minutos
por horizonte candidato, e o CSCV já precisa rodar 12870 combinações). Em vez disso, usamos as
5 especificações não-redundantes que H1 e H2 já produziram, cada uma com sua série de retorno
de amostra completa: binário-12m, tanh-12m, cúbico-12m, fixo-otimizado, endógeno — as
especificações mais relevantes que este projeto efetivamente considerou, não uma grade
exaustiva de todas as combinações teoricamente possíveis.""")

code(r"""h_otimizado, sharpes_grade = best_horizon_in_sample(
    prices, p3["h2_horizonte_endogeno"]["horizontes_candidatos_otimizacao_meses"], ate_data=None
)
r_otimizado = portfolio_returns_for_horizon(prices, h_otimizado, ate_data=None)

horizontes_endogenos = endogenous_horizons_in_sample(prices, ate_data=None)
r_endogeno = portfolio_returns_for_horizon(prices, horizontes_endogenos, ate_data=None)

especificacoes_cscv = {
    "binario_12m": r_binario,
    "tanh_12m": r_tanh,
    "cubico_12m": r_cubico,
    "fixo_otimizado": r_otimizado,
    "endogeno": r_endogeno,
}
M = pd.DataFrame(especificacoes_cscv).dropna()
print(f"Horizonte fixo-otimizado (amostra completa): {h_otimizado} meses")
print(f"Matriz M para o CSCV: {M.shape[0]} observações x {M.shape[1]} especificações, "
      f"{M.index.min().date()}..{M.index.max().date()}")""")

code(r"""S = p3["cscv"]["num_subamostras_S"]
resultado_cscv = run_cscv(M, S=S)
print(f"S = {S} subamostras")
print(f"PBO = {resultado_cscv['pbo']:.4f}")
print(f"Prob[perda OOS] = {resultado_cscv['prob_perda_oos']:.4f}")
print(f"N combinações = {resultado_cscv['n_combinacoes']}")
print(f"PBO < 0.10 (evidência forte, agenda Seção 4.3)? {resultado_cscv['pbo'] < 0.10}")""")

md(r"""**Como ler esta saída**: `PBO` é a fração de combinações treino/teste, entre as
12870 possíveis, em que a especificação vencedora no treino ficou abaixo da mediana no teste
— quanto menor, melhor (menos indício de overfitting no processo de escolha).
`Prob[perda OOS]` é uma métrica relacionada: a fração de combinações em que a especificação
vencedora no treino teve *Sharpe negativo* no teste (não só abaixo da mediana, mas
genuinamente ruim). A agenda define PBO < 0,10 como limiar de evidência forte contra
overfitting.""")

code(r"""fig, (ax_hist, ax_scatter) = plt.subplots(1, 2, figsize=(12, 4))

ax_hist.hist(resultado_cscv["logits"], bins=40, color="steelblue", label="distribuição dos logits $\\lambda_c$")
ax_hist.axvline(0, color="crimson", linestyle="--", label="limiar (logit=0 → perda de posto IS→OOS)")
ax_hist.set_title(f"Distribuição dos logits (PBO={resultado_cscv['pbo']:.3f})")
ax_hist.set_xlabel(r"$\lambda_c$")
ax_hist.legend(fontsize=7)

pares = resultado_cscv["pares_sharpe_is_oos"]
ax_scatter.scatter(pares[:, 0], pares[:, 1], s=4, alpha=0.3, color="steelblue", label="uma das 12870 combinações treino/teste")
ax_scatter.axhline(0, color="gray", linewidth=0.5, label="Sharpe OOS = 0")
ax_scatter.set_xlabel("Sharpe IS (especificação vencedora)")
ax_scatter.set_ylabel("Sharpe OOS (mesma especificação)")
ax_scatter.set_title("Degradação de performance IS -> OOS")
ax_scatter.legend(fontsize=7)

fig.tight_layout()
plt.show()""")

md(r"""**Como ler este par de gráficos**: no painel esquerdo, cada uma das 12870 combinações
contribui um valor de logit $\lambda_c$ — um logit positivo significa que a especificação
vencedora no treino ficou *acima* da mediana no teste (bom sinal), negativo significa o
contrário; a PBO é literalmente a fração da área do histograma à esquerda da linha vermelha
(logit=0). No painel direito, cada ponto é uma combinação específica: eixo X é o Sharpe da
especificação vencedora medido no bloco de treino daquela combinação, eixo Y é o Sharpe da
*mesma* especificação medida no bloco de teste correspondente — se os pontos formassem uma
diagonal ascendente clara, isso indicaria que o desempenho in-sample prevê bem o desempenho
out-of-sample; uma nuvem dispersa sem relação clara (como se vê aqui) é o padrão esperado
quando as especificações são parecidas entre si e nenhuma tem uma vantagem real muito forte.

**Interpretação H3**: a PBO ficou abaixo do limiar de 0,10 da agenda — evidência de
que, entre as 5 especificações consideradas, escolher a "vencedora" com base no desempenho
in-sample não é uma aposta tipicamente ruim fora da amostra (a probabilidade de perda OOS da
especificação escolhida também é baixa). Isso parece contradizer, à primeira vista, o
resultado mais fraco do DSR/Newey-West nas Fases 2-3 — mas são perguntas diferentes: DSR e
Newey-West perguntam "esse Sharpe é distinguível de zero?"; a PBO pergunta "entre estas 5
alternativas específicas, a escolha do vencedor in-sample é uma aposta enviesada?". Uma PBO
baixa com Sharpe absoluto fraco/não-significativo é uma combinação plausível: as 5
especificações são bastante parecidas entre si (todas derivam do mesmo modelo canônico), o
que naturalmente reduz o espaço para reversão de ranking IS→OOS — não há, entre elas, uma
especificação "armadilha" com desempenho in-sample artificialmente inflado por ruído.""")

md(r"""## Síntese da Fase 3

- **H1**: sinal binário permanece o melhor das três formas testadas; DSR (0,95 de exigência)
  não é atingido mesmo pela melhor especificação — resultado frágil, não um "não funciona". A
  tese de saturação de Lempérière et al. (2014) não encontra suporte adicional nestes dados
  específicos, mas o painel deles é ordens de magnitude maior (200+ anos, dezenas de mercados).
- **H2**: horizonte fixo de 12 meses supera as alternativas em walk-forward out-of-sample; o
  horizonte endógeno (baseado em ACF diária) mede um fenômeno de escala diferente do sinal de
  12 meses, o que provavelmente explica seu desempenho mais fraco.
- **H3**: PBO ficou abaixo do limiar de 0,10 da agenda para a grade de 5 especificações
  consideradas (valor exato impresso na célula acima) — baixo risco relativo de overfitting
  na escolha entre elas, ainda que nenhuma isoladamente tenha Sharpe fortemente distinguível
  de zero.

Em conjunto, as três hipóteses reforçam um padrão consistente já observado desde a
[Fase 2](fase2_replicacao.html): o modelo canônico simples (sinal binário, horizonte de 12
meses) não é superado por nenhuma das extensões testadas — mas o resultado como um todo, em
qualquer uma dessas especificações, é estatisticamente frágil na amostra estreita disponível
para este projeto. A [Fase 4](fase4_eixo_complementar.html) muda de eixo: em vez de testar
mais formas do mesmo modelo, testa se o comportamento do modelo muda sistematicamente entre
regimes de mercado (tendência, crash, neutro).

**Nenhum checkpoint pendente identificado para a Fase 4** no momento — os hiperparâmetros de
HAR-RV, CrashRisk e semi-Markov já vêm com valores especificados pela agenda
(`config/params.yaml`); qualquer novo ponto em aberto será levantado quando a Fase 4
começar.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = "notebooks/fase3_eixo_principal.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito em {out_path} com {len(cells)} células.")
