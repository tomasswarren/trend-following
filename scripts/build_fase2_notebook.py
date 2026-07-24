"""Gera notebooks/fase2_replicacao.ipynb a partir de células definidas aqui (mesmo padrão de
scripts/build_fase1_notebook.py)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src):
    cells.append(nbf.v4.new_markdown_cell(src))

def code(src):
    cells.append(nbf.v4.new_code_cell(src))


md(r"""# Fase 2 — Replicação Dirigida

## O que significa "replicar" um resultado acadêmico

Replicar não é reexecutar o código do autor original sobre os mesmos dados — isso seria só
conferir aritmética. Replicação **dirigida**, no sentido em que este projeto usa o termo,
significa implementar a *mesma especificação* (mesmas fórmulas, mesma lógica de
posicionamento, mesma métrica de avaliação) descrita no paper original, mas aplicada a um
conjunto de dados diferente do original — universo menor, período mais recente, só fontes
gratuitas — e então **reportar honestamente se o fenômeno aparece ou não** nesses dados
específicos. `agenda_pesquisa.pdf`, Seção 3.1, é explícito sobre esse objetivo:

> "A replicação verifica se o fenômeno documentado pela literatura existe nos dados
> específicos utilizados — e se não existe, por quê."

Essa é uma escolha metodológica deliberada (a agenda chama de "Caminho 3 — Replicação dirigida
com extensão marginal", ver [Fase 1](fase1_fundacao.html)): o objetivo não é forçar o resultado
de Moskowitz, Ooi & Pedersen (2012) a aparecer nos nossos dados a qualquer custo — seria fácil,
por exemplo, ajustar hiperparâmetros até o Sharpe subir, mas isso seria *data snooping*, não
replicação. O objetivo é implementar a especificação exata do paper e deixar o resultado falar
por si, seja ele qual for. Essa fase é onde essa promessa é testada pela primeira vez.

**Três detalhes que a agenda não especificava numericamente foram confirmados com o usuário
antes desta fase** (frequência de $R_t$, método de calibração de $c$, lags de Newey-West) — ver
[`LOG_DIVERGENCIAS.md`](../LOG_DIVERGENCIAS.md) para o raciocínio completo de cada um. Esse
padrão — parar e perguntar em vez de escolher sozinho — se repete ao longo de todo o projeto
toda vez que a literatura deixa um grau de liberdade em aberto.""")

code(r"""import sys
from pathlib import Path

REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.replication import (
    build_canonical_strategy, calibrate_c, load_universe_prices, unscaled_portfolio_returns,
)
from src.statistics import annualize_sharpe, newey_west_sharpe_se, long_run_variance_bartlett
from src.returns import load_decisions

with open(REPO_ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
    universe = yaml.safe_load(f)
with open(REPO_ROOT / "config" / "params.yaml", encoding="utf-8") as f:
    params = yaml.safe_load(f)
decisions = load_decisions()
p2 = params["fase2_replicacao_dirigida"]
p2""")

md(r"""## O modelo canônico de Moskowitz, Ooi & Pedersen (2012)

### A ideia central: paridade de risco entre instrumentos, direcionada por um sinal de 12 meses

O paper de Moskowitz et al. (2012), *"Time Series Momentum"* (Journal of Financial Economics),
testou 58 contratos futuros líquidos (índices de ações, bonds, câmbio, commodities) de 1965 a
2009 e documentou que o retorno dos últimos 12 meses de cada instrumento, tomado isoladamente,
prevê o sinal do retorno do mês seguinte — consistentemente através de praticamente todos os
58 instrumentos e décadas testadas. A regra de posicionamento que eles usam para monetizar
esse achado combina dois ingredientes:

1. **Um sinal direcional binário**: olha só para os últimos 12 meses de retorno de um
   instrumento e pergunta se o sinal foi positivo ou negativo — não importa a magnitude, só a
   direção.
2. **Um dimensionamento de posição por paridade de risco** (*risk parity*): cada instrumento
   entra na carteira com um tamanho de posição inversamente proporcional à sua própria
   volatilidade recente, para que cada um contribua aproximadamente o mesmo *risco* ao
   portfólio — sem isso, instrumentos naturalmente mais voláteis (como petróleo) dominariam o
   resultado do portfólio, e instrumentos mais calmos (como bonds soberanos) seriam
   irrelevantes, ainda que ambos tivessem o mesmo sinal de tendência.

`agenda_pesquisa.pdf`, Seção 3.2, formaliza essa combinação:

> $w_{i,t} = \dfrac{c}{\sigma_{i,t}} \cdot \mathrm{sign}(r_{i,t-12,t-1})$
>
> onde $\sigma_{i,t}$ é o desvio padrão dos retornos diários dos últimos 60 dias
> (anualizado) e $c$ é calibrado para que o portfólio tenha volatilidade-alvo de 10% ao ano.
> O retorno da estratégia é $R_t = \sum_i w_{i,t} \cdot r_{i,t+1}$, com rebalanceamento
> mensal.

Lendo termo a termo: $\mathrm{sign}(r_{i,t-12,t-1})$ é $+1$ se o instrumento $i$ subiu nos
últimos 12 meses (contando até o mês anterior, para não usar informação do mês corrente) e
$-1$ se caiu — a estratégia fica comprada em quem subiu, vendida em quem caiu.
$1/\sigma_{i,t}$ é o ajuste de paridade de risco: quanto mais volátil o instrumento
recentemente, menor a posição alocada nele. $c$ é uma única constante, igual para todos os
instrumentos e todo o período, calibrada uma vez para que a *soma* de todas essas posições
produza um portfólio com 10% de volatilidade anualizada — sem essa calibração, a escala
absoluta do portfólio seria arbitrária (dependeria de quantos instrumentos estão no universo e
de suas volatilidades típicas), e comparações de Sharpe entre diferentes especificações
perderiam sentido.

Note que este é exatamente o **momentum de série temporal** descrito na
[Fase 1](fase1_fundacao.html): o sinal de cada instrumento depende só do seu próprio passado
($r_{i,t-12,t-1}$), nunca do desempenho relativo de outros instrumentos no mesmo instante.

Implementação em [`src/replication.py`](../src/replication.py), com as três decisões
confirmadas com o usuário: $R_t$ diário com peso atualizado mensalmente (o sinal e a
volatilidade só são recalculados uma vez por mês, mas o retorno realizado é diário — assim o
portfólio não fica "cego" a 30 dias de variação de preço entre rebalanceamentos), $c$
constante única calibrada in-sample (não uma calibração diferente por sub-período, o que
seria uma forma de otimização retroativa), e cada instrumento entra no portfólio só quando tem
12 meses + 60 dias de histórico disponíveis (sem inventar dado para os períodos anteriores —
um instrumento simplesmente não existe no portfólio até ter histórico suficiente para calcular
seu sinal e sua volatilidade).""")

code(r"""resultado = build_canonical_strategy(universe, params, decisions)
retorno_estrategia = resultado["retorno_estrategia"]
pesos = resultado["pesos_mensais_nao_escalados"]

print(f"c calibrado: {resultado['c_calibrado']:.6f}")
print(f"Período: {retorno_estrategia.index.min().date()} .. {retorno_estrategia.index.max().date()}")
print(f"N observações diárias: {len(retorno_estrategia)}")
print(f"Vol anualizada realizada: {retorno_estrategia.std() * np.sqrt(252):.4f} (alvo: {p2['vol_alvo_anual']})")""")

md(r"""**Como ler esta saída**: `c calibrado` é a constante única de escala mencionada acima —
o fato de a vol anualizada *realizada* bater com o alvo de 10% confirma que a calibração
funcionou como esperado (essa é uma checagem de sanidade, não um resultado interessante em
si — o valor de $c$ é escolhido justamente para forçar essa igualdade).

### Composição do portfólio ao longo do tempo

Cada instrumento só entra quando tem histórico suficiente para sinal (12 meses) e
volatilidade (60 dias) — o universo cresce ao longo do tempo, não é constante desde o
primeiro dia. Isso é relevante para interpretar qualquer estatística de período inicial: nos
primeiros meses da amostra, o portfólio é dominado por poucos instrumentos, então sua
volatilidade realizada de curto prazo pode divergir mais do alvo de 10% do que depois, quando
o universo já está completo.""")

code(r"""n_ativos_por_mes = pesos.notna().sum(axis=1)
fig, ax = plt.subplots(figsize=(11, 3))
ax.step(n_ativos_por_mes.index, n_ativos_por_mes.values, where="post", color="steelblue", label="n instrumentos ativos")
ax.set_title("Número de instrumentos ativos no portfólio, por mês")
ax.set_ylabel("n instrumentos")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

cobertura = pesos.notna().sum().rename("n_meses_ativo").to_frame()
cobertura["primeiro_mes_ativo"] = pesos.apply(lambda col: col.first_valid_index())
cobertura.sort_values("primeiro_mes_ativo")""")

md(r"""## Curva de patrimônio

Visualização obrigatória da Fase 2 (Seção 5 das Instruções de Projeto). Uma "curva de
patrimônio" (*equity curve*) simula quanto 1 unidade monetária investida no início da amostra
valeria ao longo do tempo, seguindo exatamente a estratégia — é a forma mais direta de ver,
de forma acumulada, o efeito composto de cada retorno diário do portfólio. A escala
logarítmica no eixo Y é uma convenção da indústria: numa escala log, um mesmo ganho ou perda
*percentual* (ex.: dobrar de valor) sempre ocupa a mesma distância vertical, não importa em
qual nível de patrimônio ele acontece — o que torna comparável visualmente um período inicial
de baixo patrimônio com um período posterior de patrimônio maior.""")

code(r"""equity = (1 + retorno_estrategia).cumprod()
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(equity.index, equity.values, color="steelblue", linewidth=1, label="patrimônio acumulado (vol-alvo 10% a.a.)")
ax.set_yscale("log")
ax.set_title("Curva de patrimônio — modelo canônico (vol-alvo 10% a.a.), escala log")
ax.set_ylabel("Patrimônio (base 1.0, escala log)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""## Decomposição de fonte de retorno

### Por que essa checagem é necessária, não opcional

`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 8.2 e Etapa 3 do checklist
(Seção 12), levanta um ponto que é fácil de não perceber ao olhar só o Sharpe final: o modelo
canônico combina **dois** mecanismos (sinal direcional + escala por volatilidade) num único
número. É perfeitamente possível que a maior parte — ou até quase todo — o Sharpe reportado
venha só do mecanismo de escala por volatilidade (que é, essencialmente, uma forma de paridade
de risco entre ativos, nada relacionado com prever direção de preço), e não do componente
direcional que dá nome à estratégia ("tendência"). Esse é precisamente o achado de Kim, Tse &
Wald (referenciado no protocolo de boas práticas, resumo em
[`references/BIBLIOGRAFIA.md`](../references/BIBLIOGRAFIA.md) — paper original não obtido em
fonte gratuita): parte relevante do desempenho de estratégias de "trend following" clássicas
vem do efeito de rebalanceamento por volatilidade (*volatility-managed portfolios*), não do
sinal de tendência propriamente dito.

A forma de testar isso é rodar três variantes lado a lado e comparar:

1. **Sinal puro** — sem escala por volatilidade ($w_{i,t} = \mathrm{sign}(r_{i,t-12,t-1})$):
   isola o componente direcional, todo instrumento entra com o mesmo tamanho nominal de
   posição, não importa sua volatilidade.
2. **Escala por volatilidade isolada** — sempre comprado, sem sinal direcional
   ($w_{i,t} = 1/\sigma_{i,t}$): isola o efeito de paridade de risco puro, sem nenhuma
   informação de tendência — se essa variante sozinha já tiver Sharpe alto, é sinal de que o
   "momentum" não é a fonte principal do resultado.
3. **Completa** — a combinação das duas (já calculada acima).

Como a razão de Sharpe (retorno médio dividido por desvio-padrão) é invariante a um
reescalonamento positivo uniforme do portfólio inteiro, as três variantes podem ser comparadas
diretamente sem precisar calibrar um $c$ separado para cada uma — multiplicar todos os pesos
de uma variante por uma constante positiva não muda seu Sharpe.""")

code(r"""prices = load_universe_prices(universe, decisions)

variantes = {
    "1. Sinal puro (sem vol-scaling)": dict(usar_sinal=True, usar_vol_scaling=False),
    "2. Vol-scaling isolada (sem sinal)": dict(usar_sinal=False, usar_vol_scaling=True),
    "3. Completa (sinal + vol-scaling)": dict(usar_sinal=True, usar_vol_scaling=True),
}

linhas_decomp = []
retornos_variantes = {}
for nome, flags in variantes.items():
    r, _ = unscaled_portfolio_returns(prices, **flags)
    retornos_variantes[nome] = r
    nw = newey_west_sharpe_se(r, lags=p2["newey_west_lags"])
    ann = annualize_sharpe(nw["sharpe"], nw["se_newey_west"])
    linhas_decomp.append({
        "variante": nome,
        "periodo_inicio": r.index.min().date(),
        "sharpe_anual": ann["sharpe_anual"],
        "se_anual": ann["se_anual"],
        "n_obs": len(r),
    })

decomposicao = pd.DataFrame(linhas_decomp).set_index("variante")
decomposicao""")

md(r"""**Como ler esta tabela**: `sharpe_anual` e `se_anual` (erro-padrão, explicado em
detalhe na seção de Newey-West abaixo) são calculados separadamente para cada uma das três
variantes — comparar a linha 1 com a linha 2 é o teste direto da hipótese de Kim, Tse & Wald.

**Nota de auditoria (adicionada em revisão posterior)**: a comparação de Sharpe acima
não precisa de $c$ calibrado (razão de Sharpe é invariante a reescalonamento). Mas para
*visualizar* a curva de patrimônio, usar os retornos brutos não-escalados quebra o gráfico —
a variante 2 (vol-scaling isolada) tem dias com retorno diário não-escalado abaixo de -100%
(ex.: -1111% em 2020-04-20, herdado do peso $1/\sigma$ multiplicado pelo retorno extremo do
WTI naquele dia — ver [Fase 1](fase1_fundacao.html), seção de outliers), o que torna o produto
acumulado ($\prod(1+r_t)$) matematicamente sem sentido (o patrimônio "vira negativo" e oscila
de forma absurda, sem interpretação econômica). Por isso, só para este gráfico, cada variante
é calibrada ao mesmo vol-alvo de 10% a.a. (mesmo `calibrate_c` usado no modelo canônico) antes
de acumular — isso não muda a comparação de Sharpe (que já foi feita acima, sobre os retornos
não calibrados), só torna a curva de patrimônio visualmente interpretável.""")

code(r"""vol_alvo = p2["vol_alvo_anual"]
fig, ax = plt.subplots(figsize=(11, 4))
for nome, r in retornos_variantes.items():
    c_variante = calibrate_c(r, vol_alvo)
    cum = (1 + c_variante * r).cumprod()
    ax.plot(cum.index, cum.values, label=nome, linewidth=1)
ax.set_yscale("log")
ax.set_ylabel("Patrimônio (base 1.0, escala log)")
ax.set_title(f"Curva de patrimônio por variante (cada uma calibrada a {vol_alvo:.0%} vol-alvo — só para visualização)")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Interpretação**: a variante 2 (vol-scaling isolada, sempre comprado, sem nenhum
componente direcional de tendência) já entrega quase o mesmo Sharpe anualizado que a
estratégia completa, enquanto o sinal puro sozinho é sensivelmente mais fraco. Isso replica,
nos nossos dados, exatamente a advertência de Kim, Tse & Wald: parte relevante do desempenho
"canônico" não vem do componente direcional de tendência, vem do próprio mecanismo de
alocação de risco paritário entre instrumentos de volatilidades diferentes. Isso não invalida
o modelo — o mecanismo de risco parity é um ingrediente legítimo e deliberado da especificação
de Moskowitz et al. (2012), não um artefato acidental — mas muda a interpretação do que ele
está realmente capturando: menos "prever direção de preço" e mais "harmonizar risco entre
ativos heterogêneos, com um leve viés direcional por cima". Fica registrado como um resultado
central desta fase, não um detalhe de rodapé.""")

md(r"""## Teste de robustez — Newey-West

### O que é o Sharpe, e por que ele sozinho não basta

A razão de Sharpe é o retorno médio de uma estratégia dividido pelo seu desvio-padrão de
retorno (ambos anualizados) — uma medida de retorno por unidade de risco assumido. Um Sharpe
de 1,0 significa, grosso modo, que a estratégia entrega um retorno anual igual à sua própria
volatilidade anual. O problema é que o Sharpe é uma estimativa calculada sobre uma amostra
finita de retornos históricos — ele tem incerteza estatística, exatamente como qualquer média
amostral tem. Reportar só o Sharpe pontual, sem nenhuma medida de quão precisa é essa
estimativa, é como reportar uma altitude sem margem de erro do altímetro: dois Sharpes iguais
podem ter graus de confiança completamente diferentes dependendo do tamanho da amostra e do
comportamento estatístico dos retornos.

### Por que autocorrelação exige um ajuste especial no erro-padrão

O erro-padrão *convencional* de um Sharpe (o usado se os retornos fossem i.i.d. — independentes
e identicamente distribuídos) subestima a incerteza real quando os retornos têm
autocorrelação, porque cada nova observação autocorrelacionada carrega menos informação nova
do que uma observação verdadeiramente independente traria — tratar retornos correlacionados
como se fossem cada um uma amostra independente infla artificialmente a quantidade de
"informação efetiva" na amostra, e portanto subestima o erro-padrão verdadeiro. O estimador de
**Newey-West** (também chamado de erro-padrão HAC — *heteroskedasticity and autocorrelation
consistent*) corrige isso explicitamente, usando um kernel (de Bartlett, neste caso) que dá
peso decrescente a autocorrelações em lags crescentes, para estimar a verdadeira "variância de
longo prazo" da série, não só sua variância instantânea.

`agenda_pesquisa.pdf`, Seção 3.3:

> $SE[\hat{SR}] = \sqrt{\dfrac{1}{T}\left(1 + \dfrac{\hat{\mu}^2}{2\hat{\sigma}^2}\right)
> \hat{V}_{NW}}$
>
> onde $\hat{V}_{NW}$ é a variância de longo prazo estimada com kernel de Bartlett.

Lida em [`src/statistics.py`](../src/statistics.py) como a razão entre a variância de longo
prazo (ajustada por autocorrelação via Newey-West) e a variância amostral simples — reduz-se à
aproximação clássica de Lo (2002) para retornos i.i.d. quando não há autocorrelação
($\hat{V}_{NW} = 1$, ou seja, o ajuste desaparece exatamente quando não é necessário, o que é
uma checagem de sanidade da implementação). Lags = 12 (checkpoint confirmado, ligado ao
horizonte de formação de 12 meses do sinal — a lógica é que se o sinal olha 12 meses para
trás, a autocorrelação induzida por essa janela de formação compartilhada entre observações
consecutivas do portfólio pode se estender por um período comparável).""")

code(r"""lags = p2["newey_west_lags"]
nw = newey_west_sharpe_se(retorno_estrategia, lags=lags)
ann = annualize_sharpe(nw["sharpe"], nw["se_newey_west"])

ic_baixo = ann["sharpe_anual"] - 1.96 * ann["se_anual"]
ic_alto = ann["sharpe_anual"] + 1.96 * ann["se_anual"]

print(f"V_NW (razão de inflação de variância por autocorrelação): {nw['v_nw']:.3f}")
print(f"Sharpe anualizado: {ann['sharpe_anual']:.3f}")
print(f"Erro-padrão (Newey-West, {lags} lags), anualizado: {ann['se_anual']:.3f}")
print(f"Intervalo de confiança aproximado 95%: [{ic_baixo:.3f}, {ic_alto:.3f}]")""")

md(r"""**Como ler esta saída**: `V_NW` é o fator multiplicativo de correção sobre a variância
simples — um valor acima de 1 indica que a autocorrelação está de fato inflando a incerteza
real acima do que a fórmula i.i.d. ingênua sugeriria. O intervalo de confiança aproximado usa
a aproximação normal padrão (Sharpe estimado ± 1,96 erros-padrão) — "aproximado" porque a
distribuição exata de um Sharpe estimado não é normal em amostras finitas, só se aproxima de
normal assintoticamente; a Fase 3 (Deflated Sharpe Ratio) volta a esse ponto com uma correção
mais completa para não-normalidade.

### O erro-padrão depende da escolha de lags — o próximo gráfico testa essa dependência

Um risco de qualquer estimador com um hiperparâmetro (aqui, o número de lags do kernel de
Bartlett) é que o resultado pareça sólido só por causa da escolha específica desse parâmetro.
O gráfico abaixo recalcula o erro-padrão de Newey-West para uma faixa ampla de números de
lags, para checar se a conclusão é sensível a essa escolha ou razoavelmente estável.""")

code(r"""lags_testados = list(range(0, 25))
ses = [annualize_sharpe(nw["sharpe"], newey_west_sharpe_se(retorno_estrategia, lags=l)["se_newey_west"])["se_anual"]
       for l in lags_testados]

fig, ax = plt.subplots(figsize=(9, 3.5))
ax.plot(lags_testados, ses, marker="o", markersize=3, color="steelblue", label="SE anualizado do Sharpe (Newey-West)")
ax.axvline(lags, color="crimson", linestyle="--", label=f"lags confirmado = {lags}")
ax.set_xlabel("número de lags (kernel de Bartlett)")
ax.set_ylabel("SE anualizado do Sharpe")
ax.set_title("Sensibilidade do erro-padrão de Newey-West ao número de lags")
ax.legend(fontsize=8)
fig.tight_layout()
plt.show()""")

md(r"""**Como ler este gráfico**: cada ponto azul é o erro-padrão anualizado recalculado com
um número diferente de lags no kernel de Bartlett; a linha vermelha tracejada marca o valor de
12 lags efetivamente usado no resultado reportado acima. Se a curva azul fosse muito instável
perto dessa linha (subindo ou descendo abruptamente de um lag para o próximo), isso indicaria
que a conclusão depende fragilmente de uma escolha arbitrária de hiperparâmetro.

**Interpretação**: o Sharpe anualizado da réplica ficou em torno de 0,36 — bem abaixo
dos ~0,7-1,0 tipicamente reportados por Moskowitz et al. (2012) na amostra original
(1985-2009, 58 contratos). O intervalo de confiança de 95% ajustado por Newey-West inclui
valores próximos de zero, ou seja, **o resultado não é fortemente distinguível de ausência de
retorno ajustado ao risco** nesta amostra específica (universo estreito de 13 instrumentos,
2000-2026, com Europa ausente em índices e bonds — ver [`GUIA_FINAL.md`](../guia_final.html)
para a discussão completa dessa limitação). O gráfico de sensibilidade mostra que essa
conclusão não é artefato da escolha específica de 12 lags — o erro-padrão é razoavelmente
estável através de diferentes números de lags razoáveis, ou seja, a fragilidade do resultado
não é um artefato de escolha de hiperparâmetro, é uma característica real dos dados.

Isso é exatamente o tipo de resultado que o Caminho 3 da agenda antecipa: a replicação nos
nossos dados específicos pode divergir do paper original, e essa divergência — não uma cópia
do resultado original — é o que fica registrado. Um Sharpe mais fraco e um IC que toca zero
não é uma falha de implementação; é uma resposta honesta à pergunta "esse fenômeno replica
nestes dados", e a resposta, aqui, é "parcialmente, e com incerteza estatística
substancial".""")

md(r"""## Síntese da Fase 2

- Modelo canônico implementado exatamente como especificado (Seção 3.2), com as três
  decisões de implementação confirmadas e documentadas.
- Sharpe anualizado ≈ 0,36, com IC 95% (Newey-West, 12 lags) que toca valores próximos de
  zero — mais fraco e menos conclusivo do que a amostra original de Moskowitz et al. (2012).
- Decomposição de fonte de retorno (protocolo de boas práticas, Etapa 3) mostra que a maior
  parte do Sharpe vem da escala por volatilidade, não do sinal direcional — replica a
  advertência de Kim, Tse & Wald nos nossos dados.

Essas duas conclusões — resultado estatisticamente frágil, e dominado pelo mecanismo de
paridade de risco mais do que pelo componente direcional — moldam diretamente a agenda da
[Fase 3](fase3_eixo_principal.html): H1 testa se uma forma de sinal diferente (não-linear em
vez de binária) captura melhor o componente direcional; H3 (CSCV/PBO) testa se o processo de
escolher entre especificações, feito com cuidado o suficiente, ainda produz um resultado
estatisticamente confiável dado o tamanho pequeno da amostra.

**Próximo checkpoint antes da Fase 3**: nenhum ainda identificado além dos já registrados em
`config/params.yaml` (horizonte do sinal tanh em H1, horizonte fixo por otimização em H2) —
esses serão resolvidos quando a Fase 3 começar.""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.9"},
}

out_path = "notebooks/fase2_replicacao.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Notebook escrito em {out_path} com {len(cells)} células.")
