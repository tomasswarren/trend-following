# Log de Divergências e Decisões

Registro de toda escolha feita por falta de informação simétrica ao que os papers originais
(Moskowitz et al. 2012, Lempérière et al. 2014, Baltas & Kosowski 2013) tinham disponível, ou
por limitação das fontes gratuitas usadas neste projeto. Cada entrada diz o que o ideal seria,
o que foi possível, e por quê — nada aqui é escondido ou normalizado como equivalente ao
original. Ver também `references/BIBLIOGRAFIA.md` para o status de obtenção de cada paper.

---

## 2026-07-25 — Otimização de desempenho em `cubic_weight_panel` (sem mudança de resultado)

**Contexto**: a Fase 6 (robustez por reamostragem) precisa reexecutar a estratégia inteira
milhares de vezes (teste de permutação de Monte Carlo). Um piloto de 5 iterações da versão H1
(3 formas de sinal) levou 264s (52,8s/iteração) — extrapolando para 1.000 iterações, ~14,7
horas, inviável.

**Diagnóstico**: `src/signals.py::cubic_weight_panel` reconstruía, para cada um dos ~300 fins
de mês, o painel pooled inteiro varrendo em Python puro todo o histórico anterior de cada um
dos 13 instrumentos — complexidade O(M²·K), a única das três formas de sinal com esse padrão
(binário e tanh não têm regressão nenhuma).

**Decisão** (confirmada com o usuário antes de tocar código já usado pela Fase 3 — ver
histórico de checkpoint): reescrever a função para O(M·K·log M), pré-ordenando os pares
(phi, retorno seguinte) por instrumento e usando corte por busca binária (`Index.searchsorted`)
em vez de reconstruir a lista a cada mês. A lógica estatística (quais pares entram em cada
regressão mensal, e a própria regressão OLS) não muda — só a forma de montar o painel.

**Verificação antes de aceitar**: comparação byte-a-byte entre a versão antiga e a nova sobre
os dados reais do universo — `pesos_cubico` e `coeficientes_ab` idênticos (diferença máxima
exatamente 0,0, não só `np.allclose`); Sharpe diário do sinal cúbico recalculado bate com o
valor publicado na Fase 3 (0,149578 anualizado). Nenhum número já publicado muda. Ganho medido:
~95x mais rápido na função isolada; o piloto completo de H1 (3 formas) caiu de 52,8s para
1,19s por iteração — 1.000 iterações passam de ~14,7h para ~20min.

---

## 2026-07-24 — Fonte de dados: yfinance como fonte única (não apenas cross-check)

**O que a agenda/protocolo previam**: `agenda_pesquisa.pdf` (Seção 2.2) e
`Backtesting_TrendFollowing_Melhores_Praticas.pdf` (Seção 2.1) descrevem a construção da
série contínua como trabalho do pesquisador, a partir de contratos individuais, com uma regra
de rollover explícita e documentada (ajuste por retorno percentual). As Instruções de Projeto
do usuário (Seção 3) listavam Stooq e TurtleTrader.com como fontes primárias, com yfinance
reservado explicitamente para cross-check, "nunca como única fonte para um resultado final".

**O que foi encontrado ao testar as fontes**:
- **Stooq** (stooq.com e stooq.pl): todo o site está atrás de um desafio JavaScript de
  prova-de-trabalho anti-bot, confirmado em todos os endpoints testados (incluindo o link
  direto de CSV). Um navegador real passa pelo desafio; download programático via
  curl/requests não. Contornar isso seria bypass de bot-detection, que este projeto não faz.
- **TurtleTrader.com/hpd**: gratuito e real, contrato individual (exatamente o formato
  necessário para rollover próprio), mas testado em 4 instrumentos (ouro, petróleo, libra,
  dollar index) e todos param exatamente em 2002 — a base está congelada há mais de duas
  décadas.
- **yfinance**: entrega séries contínuas já construídas pela Yahoo (rollover próprio, não
  documentado publicamente), 2000-2026, para todos os instrumentos candidatos testados.

**Decisão do usuário** (perguntado explicitamente, ver transcrição da sessão): usar yfinance
como fonte única, do início ao fim da série, para simplicidade e reprodutibilidade —
abrindo mão de (a) profundidade histórica adicional que o TurtleTrader daria pré-2000, e
(b) uma metodologia de rollover conhecida/documentada por nós.

**Consequência prática**: `src/continuous.py` NÃO constrói a série contínua principal do
pipeline — ele existe só para comparar (cross-check) a série do yfinance contra uma
construção própria a partir do TurtleTrader, nos 3 instrumentos e na janela (2000-2002) em
que ambas as fontes se sobrepõem. Resultado desse cross-check: correlação de 0.99 (ouro),
0.81 (petróleo) e 0.74 (libra) entre as duas construções — a divergência em petróleo e libra
é material e está documentada, não escondida (ver notebook da Fase 1).

---

## 2026-07-24 — Universo final: sem Europa em índices de ações e bonds soberanos

**O que o Moskowitz et al. (2012) original tinha**: 58 contratos, incluindo índices e bonds
de múltiplos mercados desenvolvidos (EUA, Reino Unido, Alemanha, Japão, Austrália, etc.).

**O que o yfinance cobre**: só contratos listados em bolsas americanas (CME/CBOT/NYMEX/COMEX)
têm ticker "=F". Não há Euro Stoxx 50, DAX, Euro-Bund ou JGB disponíveis.

**Decisão do usuário**: aprovar o universo final de 13 instrumentos mesmo com essa lacuna —
índices restritos a EUA (S&P 500) e Japão (Nikkei 225), bonds soberanos restritos a EUA
(10Y Note, 30Y Bond). Câmbio (5 pares) e commodities (4) têm cobertura normal. Ver
`config/universe.yaml` para a lista completa e o raciocínio.

---

## 2026-07-24 — Nikkei 225 cotado em dólar (NKD=F), não em iene (NIY=F)

**Trade-off**: NKD=F mantém todos os 13 instrumentos na mesma unidade (USD), simplificando a
agregação do portfólio. NIY=F isolaria o retorno "puro" do índice acionário japonês em moeda
local, mais fiel à metodologia de retorno-em-moeda-local do Moskowitz et al. (2012), mas
ficaria em unidade diferente dos outros 12 instrumentos.

**Decisão do usuário**: usar NKD=F (dólar). Consequência: o retorno do Nikkei nesta série
embute a variação cambial USD/JPY, não é o retorno "puro" do índice de ações japonês.

---

## 2026-07-24 — Papers não encontrados em fonte gratuita legítima

Ver `references/BIBLIOGRAFIA.md`, seção "Lacunas", para a lista completa (White 2000, Hansen
2005 — encontrado mas download com timeout de rede nesta sessão, Kim/Tse/Wald 2016, Romano &
Wolf 2005). Onde uma fórmula do código se apoia nesses papers, a referência citada é a seção
correspondente de `Backtesting_TrendFollowing_Melhores_Praticas.pdf`, que já resume o
conteúdo relevante — não o artigo primário indisponível.

---

## 2026-07-24 — Decisões de outlier confirmadas (checkpoint resolvido)

Candidatos sinalizados em `notebooks/fase1_fundacao.ipynb` (triagem de 5 desvios-padrão),
checados um a um. Decisões e ações em `config/outlier_decisions.yaml`; resumo:

- **`6J=F` (JPY/USD), 2001-12-17 — erro de dado, removido.** O preço registrado (0,000783)
  é exatamente 1/10 do valor esperado pelos vizinhos imediatos (2001-12-14: 0,007857;
  2001-12-18: 0,007860) — erro clássico de casa decimal. Produzia dois retornos artificiais
  (-90% em 12/17, +904% em 12/18). Nenhuma fonte de notícia confirma evento de mercado nessa
  data para JPY/USD. Tratado como observação faltante (`src/returns.py:
  apply_confirmed_price_removals`), não interpolado. Alternativa rejeitada: manter o valor e
  aceitar os dois retornos distorcidos.
- **`CL=F` (WTI), 2020-04-20/21 — evento real, mantido, com correção de fórmula.** Em
  2020-04-20 o WTI fechou negativo pela primeira vez na história (confirmado por múltiplas
  fontes de notícia — CNBC, Mining.com, S&P Global). O retorno percentual convencional
  $r_t = (P_t - P_{t-1})/P_{t-1}$ inverte o sinal em 2020-04-21 porque $P_{t-1}$ é negativo:
  o preço subiu de -37,63 para 10,01 (recuperação real), mas a fórmula convencional reporta
  -126,6% em vez de +126,6%. Corrigido de forma geral (não hardcoded para este
  instrumento/data) em `src/returns.py`: $r_t = (P_t - P_{t-1}) / |P_{t-1}|$ — só muda o
  resultado quando $P_{t-1} < 0$, o que neste universo só ocorre nesta janela do CL=F.
- **Todos os demais candidatos — eventos reais confirmados por pesquisa de notícia nesta
  sessão, mantidos sem nenhum ajuste**: crise financeira de 2008 (ES=F, NKD=F, 6A=F, 6C=F,
  HG=F, out/2008), crash da COVID-19 (ES=F, NKD=F, ZB=F, 6B=F, 6C=F, mar/2020), reunião do
  BCE de dez/2015 (6E=F), rali histórico e crash da prata em jan/2026 até US$121,67 e depois
  -31,4% após indicação de Kevin Warsh ao Fed (SI=F), choque da tarifa de 50% sobre cobre em
  jul/2025 — alta de +13% no anúncio, queda de -22% a -27% após isenção do cátodo refinado
  (HG=F).

**Impacto na caracterização empírica**: todas as tabelas de ACF/Hurst do notebook usam os
retornos já corrigidos (`src/returns.compute_clean_returns`), não os retornos brutos.

---

## 2026-07-24 — Critério de outlier: desvio-padrão estático, não janela móvel

`agenda_pesquisa.pdf` (Seção 2.3) especifica "cinco desvios padrão da distribuição
histórica" para triagem de outliers, mas não diz se esse desvio-padrão é calculado sobre a
amostra completa (estático) ou uma janela móvel. `src/outliers.py` usa o desvio-padrão da
amostra completa — a leitura mais literal de "distribuição histórica" — distinto do desvio de
60 dias usado no dimensionamento de posição (Seção 3.2, esse sim uma janela móvel
explicitamente especificada). Isso é só triagem: nenhum candidato é removido automaticamente,
cada um é decidido visualmente (ver notebook da Fase 1).

---

## 2026-07-24 — Três checkpoints da Fase 2 confirmados

`agenda_pesquisa.pdf`, Seção 3.2-3.3, deixa três detalhes de implementação em aberto.
Confirmados com o usuário antes de escrever qualquer código da Fase 2:

1. **Frequência de R_t**: a agenda diz "rebalanceamento mensal" mas não especifica se a série
   de retorno analisada é mensal ou diária com peso fixo dentro do mês. Decisão: **diária,
   peso atualizado mensalmente** (sinal de 12 meses e vol de 60 dias recalculados no fim de
   cada mês, peso resultante aplicado aos retornos diários do mês seguinte) — dá mais
   observações para os testes estatísticos das Fases 3-4, ao custo de introduzir
   autocorrelação dentro do mês pelo peso fixo.
2. **Calibração de c**: a agenda diz "c é calibrado para que o portfólio tenha
   volatilidade-alvo de 10% ao ano" sem especificar o método. Decisão: **constante única,
   calibrada in-sample** (usa a vol anualizada realizada de toda a amostra do portfólio não
   escalado) — mais simples, adequado a uma replicação fiel do modelo canônico; usa
   informação da amostra inteira mas só afeta escala, não direção das posições. Alternativa
   rejeitada: c dinâmico via vol ex-ante rolling (mais realista, sem look-ahead, mas não é o
   que a agenda pede nesta fase de replicação direta).
3. **Lags de Newey-West**: **12**, pela ligação direta com o horizonte de formação de 12
   meses do sinal binário desta fase.

Registrado em `config/params.yaml` (`fase2_replicacao_dirigida`).

---

## 2026-07-24 — Resultado da Fase 2: replicação mais fraca que o original, dirigida por vol-scaling

Não é uma divergência de decisão, é um resultado de replicação (o que o Caminho 3 da agenda
pede para ser registrado como achado, não escondido):

- Sharpe anualizado do modelo canônico ≈ 0,36, com IC 95% (Newey-West, 12 lags) tocando
  valores próximos de zero — bem abaixo dos ~0,7-1,0 tipicamente reportados por Moskowitz et
  al. (2012) na amostra original (1985-2009, 58 contratos vs. os 13 aqui, 2000-2026).
- Decomposição de fonte de retorno (`Backtesting_TrendFollowing_Melhores_Praticas.pdf`,
  Seção 8.2/Etapa 3): a variante "vol-scaling isolada, sem sinal direcional" (Sharpe ≈ 0,37)
  entrega quase o mesmo resultado que a estratégia completa (Sharpe ≈ 0,36), enquanto o
  "sinal puro, sem vol-scaling" é mais fraco (Sharpe ≈ 0,27). Isso replica, nos nossos dados,
  a advertência de Kim, Tse & Wald (paper não obtido em fonte gratuita — ver
  `references/BIBLIOGRAFIA.md` — mas resumida no protocolo de boas práticas): parte
  relevante do desempenho "canônico" vem do mecanismo de alocação de risco paritário entre
  instrumentos, não do componente direcional de tendência propriamente dito.

Hipóteses não testadas para a diferença de magnitude vs. o paper original (candidatas para
investigação em fases futuras, não decididas aqui): universo mais estreito (13 vs. 58
contratos, sem Europa em índices/bonds), amostra começando em 2000-2001 em vez de 1985, e o
período pós-2000 sendo historicamente mais desafiador para trend-following do que décadas
anteriores (ver `Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 9).

---

## 2026-07-24 — Quatro checkpoints da Fase 3 (H1/H2) confirmados

Confirmados com o usuário antes de escrever código da Fase 3:

1. **Horizonte do sinal tanh/cúbico em H1**: fixo em 12 meses (igual ao modelo canônico da
   Fase 2), para isolar o efeito da forma do sinal (H1) do efeito de horizonte (H2, testado
   separadamente).
2. **Grade de horizontes candidatos para H2** ("horizonte fixo escolhido por otimização
   histórica"): {1, 3, 6, 9, 12, 18, 24, 36} meses — mesmo conjunto usado como exemplo em
   `Backtesting_TrendFollowing_Melhores_Praticas.pdf`, Seção 3.
3. **Janela de walk-forward (H2)**: inicial de 5 anos, passo de 1 ano — segue o exemplo de
   Pardo citado no protocolo de boas práticas (Seção 6.1).
4. **Regressão do sinal cúbico**: OLS expansivo (sem look-ahead), reestimado mensalmente,
   *pooled* entre instrumentos — os coeficientes $a,b$ na fórmula da agenda não têm índice
   $i$ (só $\hat\varphi_{i,t}$ tem), o que indica que são parâmetros globais, não por
   instrumento.

Registrado em `config/params.yaml` (`fase3_eixo_principal.h1_sinal_nao_linear` e
`h2_horizonte_endogeno`).

---

## 2026-07-24 — Fórmula do DSR: divergência entre a agenda e o paper primário

Ao ler `references/bailey_lopezdeprado_2014_deflated_sharpe_ratio.pdf` (obtido nesta sessão)
para citar a fórmula antes de implementar — regra do projeto — percebi que a versão
apresentada em `agenda_pesquisa.pdf`, Seção 4.1, é uma paráfrase que difere em dois pontos da
Equação 2 do paper original:

- A agenda escreve o numerador como $\hat{SR} - (1-\gamma)\overline{SR}$; o paper original
  usa $\hat{SR} - \hat{SR}_0$ diretamente, onde $\hat{SR}_0$ **já incorpora** o fator
  $(1-\gamma)$ internamente (Equação 2 do paper: $\hat{SR}_0 = \sqrt{V[\{\widehat{SR}_n\}]}
  \left((1-\gamma)Z^{-1}[1-\frac1N] + \gamma Z^{-1}[1-\frac1{Ne}]\right)$) — multiplicar
  $\overline{SR}$ de novo por $(1-\gamma)$, como a agenda sugere, dobraria esse fator.
- A agenda usa $\sqrt{1/T}$ multiplicando o denominador inteiro; o paper original usa
  $\sqrt{T-1}$ multiplicando o numerador — equivalentes a menos de $T$ vs. $T-1$
  (irrelevante para amostras grandes), mas não literalmente idênticas.

**Decisão**: implementar exatamente a Equação 2 do paper primário (`src/dsr.py`), não a
paráfrase da agenda — é exatamente para isso que a regra "citar antes de implementar"
existe: permitir auditar e corrigir esse tipo de divergência de transcrição antes que ela
vire código. A fórmula implementada e sua fonte estão documentadas em
`notebooks/fase3_eixo_principal.ipynb`.

---

## 2026-07-24 — Escopo da grade combinada para o CSCV (H3)

A agenda pede para "combinar H1 e H2" sob controle do CSCV, mas não enumera exatamente quais
especificações entram nessa grade — um produto cruzado completo (3 formas de sinal × 3
variantes de horizonte = 9 especificações) exigiria reestimar o sinal cúbico (regressão em
painel, ~50s cada) para múltiplos horizontes, o que é computacionalmente caro e não
parece ser literalmente o que a agenda pede.

**Decisão** (documentada, não confirmada previamente com o usuário — sinalizar se quiser
outro escopo): usar as 5 especificações não-redundantes que H1 e H2 já produziram, cada uma
com sua série de retorno de amostra completa (não a série walk-forward, que já tem sua
própria disciplina de out-of-sample separada — CSCV faz sua própria divisão IS/OOS
internamente):
1. Binário, 12m (linha de base — igual à Fase 2)
2. Tanh, 12m
3. Cúbico, 12m
4. Fixo-otimizado (horizonte escolhido por Sharpe in-sample de amostra completa, dentre
   {1,3,6,9,12,18,24,36} meses)
5. Endógeno (half-life por instrumento, de amostra completa)

Alinhadas às datas em comum (2001-12-31 a 2026-07-24, 6212 observações — limitado pelo
aquecimento do sinal cúbico).

---

## 2026-07-24 — Cinco checkpoints da Fase 4 confirmados

1. **Proxy de RV sem dado intradiário**: estimador de Parkinson,
   $RV_t = \frac{1}{4\ln 2}\left(\ln\frac{High_t}{Low_t}\right)^2$, usando High/Low que já
   temos no OHLC bruto de cada instrumento — mais eficiente que retorno ao quadrado.
2. **Janela de CrashRisk**: $Vol_t$ reaproveita o desvio de 60 dias já padrão no projeto
   desde a Fase 2; $Skew_t$ também em janela de 60 dias; percentis 90%/10% calculados de
   forma **expansiva** (todo o histórico até $t-1$, sem look-ahead), não em janela móvel.
3. **Definição dos 3 estados do semi-Markov**: construídos de forma **observável**
   (determinística), não latente — `crash` quando `CrashRisk_t=1`; `tendencia` quando
   `CrashRisk_t=0` e $|\hat\varphi_{i,t}|$ (força de tendência normalizada, mesma do H1) supera
   a mediana expansiva histórica de $|\hat\varphi|$ até $t-1$; `neutro` caso contrário. O
   limiar da mediana não introduz hiperparâmetro extra.
4. **"EM online" reinterpretado**: como os estados são observáveis (decisão 3), não há
   variável latente a inferir — não existe E-step. O que a agenda chama de "estimação por EM"
   é implementado como **MLE direto** dos parâmetros Weibull $(\lambda,\gamma)$ sobre os
   sojourns (durações de permanência) já completos de cada estado, reestimado mensalmente com
   janela expansiva (mesma cadência do resto do pipeline) — essa é uma simplificação
   consequente da decisão 3, não uma omissão silenciosa.
5. **Escopo do regime — por instrumento, não por portfólio**: a fórmula de condicionalidade
   escreve $CrashRisk_t$ e $P(\text{tendência}_t)$ sem índice $i$, sugerindo um estado único
   de mercado; mas o estimador de Parkinson (decisão 1) exige High/Low, que só existe por
   instrumento — uma série de retorno de portfólio sintética não tem "máxima/mínima do dia".
   Decisão: 1 modelo semi-Markov por instrumento (13 no total), lendo a ausência do índice
   $i$ na notação da agenda como simplificação de escrita, não como especificação literal de
   um estado único compartilhado — consistente com o resto do modelo, que já é inteiramente
   por instrumento (sinal, vol-scaling).

**Interpretação de $P(\text{tendência}_t)$** (decorrência das decisões 3-4, documentada, não
perguntada separadamente): não é "probabilidade do estado atual ser tendência" (isso seria
trivial/determinístico, já que o estado é observável) — é a **probabilidade de a tendência
atual persistir**, usando a função de sobrevivência do hazard: se o estado em $t$ é
`tendencia` com duração $d$, $P(\text{tendência}_t) = 1 - h_{\text{tendencia}}(d)$; caso
contrário, $P(\text{tendência}_t) = 0$. Isso opera exatamente o mecanismo que a agenda
descreve para $\gamma>1$: quanto mais longa a tendência já em curso, menor a probabilidade
de persistência, menor o tamanho de posição condicionado.

Registrado em `config/params.yaml` (`fase4_eixo_complementar`).

---

## 2026-07-24 — Resultado da Fase 4: H4 não confirmada

Resultado de replicação (Caminho 3), não uma divergência de decisão:

- $\gamma$ do estado `tendencia` do semi-Markov fica consistentemente abaixo de 1 nos 13
  instrumentos (0,54–0,68) — tendências mais longas não parecem mais vulneráveis à reversão
  nesta amostra, ao contrário da narrativa ilustrativa de $\gamma>1$ na agenda (Seção 5.2).
  $\gamma$ do estado `crash` é misto (7 de 12 instrumentos com $\gamma<1$) e menos confiável
  (5-30 sojourns por instrumento, contra 126-194 de tendência/neutro).
- **H4 (Seção 5.4) não confirmada**: modelo condicionado vs. base, ambos a 10% vol-alvo —
  Sharpe anual 0,354 vs. 0,363 (não caiu substancialmente, critério satisfeito), mas CVaR 95%
  praticamente igual (-1,46% vs. -1,44%) e drawdown máximo **pior** (-25,0% vs. -23,0%).
- Hipóteses não testadas para a causa: (a) o gatilho de CrashRisk (vol alta E skew negativo
  simultâneos) é raro (<1% dos dias) e pode não coincidir com os dias de maior perda real do
  portfólio; (b) o desconto de posição por duração da tendência (via sobrevivência Weibull)
  pode cortar tendências ainda saudáveis sem evitar os piores dias — consistente com
  $\gamma<1$: se a tendência não fica mais frágil com o tempo, descontar por duração reduz
  retorno sem reduzir proporcionalmente o risco de cauda.

---

## 2026-07-24 — Auditoria das Fases 1-4 (segunda passada de verificação)

Ver `AUDITORIA.md` para o relatório completo. Resumo: 3 bugs de visualização encontrados e
corrigidos (curvas de patrimônio de variantes não-escaladas explodindo numericamente por
compounding de retorno abaixo de -100% — Fases 2 e 3, 3 gráficos no total), 1 nota de
interpretação adicionada (Fase 1, fragilidade do $\rho_1$ do CL=F a um único evento), 1
limpeza de código morto (Fase 3). **Nenhuma correção mudou qualquer número de
Sharpe/DSR/PBO/CVaR/drawdown já reportado** — todos os bugs eram de visualização, não de
estatística.

---

## 2026-07-24 — Fase 5: Painel de Portfólio (não vem da agenda original)

Pedida pelo usuário após a auditoria das Fases 1-4, porque as métricas/visualizações de
performance até então eram insuficientes. Decisões confirmadas:

1. **Benchmark**: a variante "vol-scaling isolada, sem sinal direcional" já calculada na
   Fase 2 — long-only, risk-parity entre os 13 instrumentos, calibrada ao mesmo vol-alvo de
   10% a.a. Confirmado como bem fundamentado: é o mesmo benchmark que Moskowitz et al. (2012)
   usam (buy-and-hold passivo do mesmo universo).
2. **Conjunto de métricas**: pesquisado especificamente (WebSearch) contra os tearsheets
   padrão de `pyfolio` (Quantopian) e `QuantStats` — CAGR, Sortino, Calmar, Omega, skew,
   curtose, tail ratio, VaR/CVaR 95%/99%, drawdown + duração + recuperação, win rate, payoff
   ratio, gain-to-pain, Ulcer Index, estabilidade (R² do log-patrimônio), exposição bruta.
   Implementado em `src/metrics.py`.
3. **Painel de regime "3 a 3"**: tabela com métricas (retorno anual, vol, Sharpe, max
   drawdown) para cada um dos 3 estados (tendência/crash/neutro) × 2 versões do modelo
   (base/condicionado).
4. **"Estado predominante do portfólio" por dia** (decisão de agregação própria desta fase,
   não pedida pela agenda, que define estado por instrumento): `crash` se qualquer
   instrumento estiver em crash naquele dia (prioridade ao estado mais raro/urgente);
   caso contrário, o mais frequente entre `tendencia`/`neutro` entre os instrumentos com dado
   disponível. Resultado: crash em 17,7% dos dias do portfólio (bem mais frequente que a taxa
   de crash de qualquer instrumento isolado, ~1%), porque basta 1 de 13 instrumentos crashar.

**Achado do painel de regime**: nos dias de `tendencia` do portfólio, Sharpe ≈ 1,7-1,7 (base
e condicionado); nos dias de `neutro`, Sharpe ≈ -0,85 para ambos (retorno acumulado dentro do
estado efetivamente CAI pela metade ao longo da amostra); nos dias de `crash`, o modelo
condicionado (Sharpe 0,10) performa pior que o base (Sharpe 0,28) — mais uma confirmação de
que a condicionalidade da Fase 4 não protege claramente contra os dias de crash agregados do
portfólio (consistente com H4 não confirmada).

Registrado em `config/params.yaml` não se aplica aqui (Fase 5 não tem hiperparâmetros da
agenda) — decisões documentadas só aqui e nos docstrings de `src/metrics.py` e
`src/conditionality.py::portfolio_predominant_state`.

---

## Hiperparâmetros ainda não fixados (fases futuras)

Nenhum item pendente no momento.
