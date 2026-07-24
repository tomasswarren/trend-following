# Auditoria das Fases 1-4

Segunda passada de verificação, independente da construção original: reler cada notebook,
reconferir cada fórmula citada contra o PDF de referência, extrair e olhar cada gráfico
embutido (não confiar no código sem checar visualmente), re-derivar pelo menos uma
estatística-chave por fase de forma independente, e checar que todo número citado em texto
markdown bate com o que a célula de código correspondente realmente produz.

Metodologia usada em detalhe: `plans/` (histórico de sessão) — resumida aqui é só o
resultado. Três problemas reais foram encontrados e corrigidos nesta passada; um deles
(Fase 4, já corrigido durante a própria construção) é citado para registro completo.

---

## Fase 1 — Fundação

**Checado**: fórmula de ACF ($\rho_k$) e citação do Hurst/DFA (Seção 2.4) conferem com
`agenda_pesquisa.pdf`. As 27 imagens embutidas (13 gráficos de outlier, 13 perfis de ACF, 1
cross-check yfinance vs. TurtleTrader) foram extraídas e inspecionadas visualmente — todas
plausíveis, sem artefato de renderização. `compute_acf_profile` foi re-derivado
independentemente contra `pandas.Series.autocorr(lag=1)` para `CL=F`: bate a 5 casas decimais.

**Achado**: $\rho_1=-0{,}205$ do `CL=F` é inteiramente dominado por um único evento —
excluindo a janela de 10 dias em torno do preço negativo do WTI (2020-04-20), $\rho_1$ cai
para $-0{,}017$ (essencialmente random walk, como os demais 12 instrumentos). Não é um erro
de cálculo — é uma demonstração real de que um único evento extremo pode dominar uma
estatística de autocorrelação de amostra completa mesmo com ~6.500 observações. **Adicionada
nota de auditoria ao notebook** (`notebooks/fase1_fundacao.ipynb`, célula de interpretação
do benchmark empírico) alertando que essa leitura isolada de $\rho_1$ não deve ser
interpretada como "reversão de curto prazo" do petróleo.

**Nota separada (fora do notebook, só desta conversa)**: um resumo verbal que dei ao usuário
ao final da Fase 1 afirmava que `6J=F` (Hurst=0,80) e `CL=F` ($\rho_1=+0{,}23$) eram "os dois
únicos instrumentos com sinal de momentum claro". Essa afirmação vinha de uma execução
*anterior* à correção de outliers e ficou desatualizada — a tabela final do notebook (que já
reflete as correções) mostra os 13 instrumentos como "próximo de random walk". O notebook em
si nunca teve essa afirmação por escrito (o texto do notebook é qualitativo e permanece
correto); só a comunicação verbal precisa dessa correção, feita agora.

**Veredito**: confirmado, com uma nota de interpretação adicionada.

---

## Fase 2 — Replicação Dirigida

**Checado**: fórmula do peso canônico e do erro-padrão de Newey-West (Seção 3.2-3.3) conferem
com a agenda. Todos os números em texto markdown batem com as saídas de código (Sharpe 0,363,
SE 0,188, IC 95% [-0,006, 0,731], $\hat V_{NW}=0{,}888$, decomposição 0,267/0,366/0,363).

**Bug real encontrado e corrigido**: o gráfico "Curva de patrimônio por variante" (decomposição
sinal puro / vol-scaling isolada / completa) estava com o eixo Y explodindo até $10^{-257}$ —
completamente ilegível. Causa: os retornos não-escalados ($c=1$) de duas das três variantes
têm dias com retorno diário abaixo de -100% (ex.: -1111% em 2020-04-20, herdado do peso
$1/\sigma$ multiplicado pelo retorno extremo do WTI), o que torna o produto acumulado
($\prod(1+r_t)$) matematicamente sem sentido — o patrimônio "vira negativo" e o gráfico oscila
de forma absurda. A comparação de Sharpe reportada na tabela **estava correta o tempo todo**
(Sharpe é invariante a reescalonamento, não depende de acumular o produto) — só a
visualização estava quebrada. **Corrigido**: cada variante agora é calibrada ao mesmo vol-alvo
de 10% a.a. (mesma função `calibrate_c` já usada no modelo canônico) antes de plotar a curva
acumulada. Notebook reexecutado, gráfico confirmado correto após a correção, HTML reexportado.

**Veredito**: um bug de visualização corrigido (não afetava nenhum número reportado). Notebook
e builder script (`scripts/build_fase2_notebook.py`) atualizados.

---

## Fase 3 — Eixo Principal

**Checado**: fórmula do DSR re-conferida contra o paper primário (Bailey & López de Prado,
2014) — já tinha sido corrigida durante a construção original ao notar que a paráfrase da
agenda divergia do paper (ver `LOG_DIVERGENCIAS.md`). Fórmula do CSCV/PBO re-conferida contra
o paper primário (Bailey, Borwein, López de Prado & Zhu, 2015) — algoritmo implementado bate
exatamente com a Seção 2.2 do paper (partição em S blocos, $\binom{16}{8}=12870$
combinações, logit da posição relativa OOS). O gráfico de histograma de logits + degradação
IS→OOS foi inspecionado visualmente e é consistente com o padrão esperado (a maioria dos
logits positivos, PBO=0,058 batendo com a proporção visual de barras à esquerda de zero).

**Mesmo bug da Fase 2, encontrado em mais dois lugares**: o gráfico "H1 — curva de patrimônio
por forma de sinal" (binário/tanh/cúbico) e o gráfico "H2 — curva de patrimônio
out-of-sample" (walk-forward) tinham exatamente o mesmo problema de compounding de retorno
não-escalado (eixo Y chegando a $10^{-198}$ e $10^{-174}$ respectivamente). Mesma causa, mesma
correção: calibrar cada variante ao vol-alvo de 10% a.a. só para a visualização, sem alterar
nenhuma comparação de Sharpe/DSR/PBO já reportada (valores re-executados e confirmados
idênticos: DSR=0,9105, PBO=0,0578). Notebooks e `scripts/build_fase3_notebook.py`
corrigidos, reexecutados e reexportados.

**Limpeza adicional**: uma variável morta (`ann`) no código da tabela H2, calculada com uma
fórmula de erro-padrão que não fazia sentido (erro-padrão da média, não do Sharpe) e nunca
usada em lugar nenhum, foi removida — não afetava nenhum resultado reportado, mas era código
morto e confuso.

**Veredito**: dois bugs de visualização (mesma causa-raiz da Fase 2) corrigidos, mais uma
limpeza de código morto. Nenhum número estatístico reportado mudou.

---

## Fase 4 — Eixo Complementar

**Checado**: fórmulas do HAR-RV, CrashRisk e hazard de Weibull re-conferidas contra a agenda.
`fit_har_rv` re-derivado independentemente contra `statsmodels.OLS` para `ES=F`: coeficientes
e $R^2$ idênticos a 6 casas decimais. O gráfico de 13 subpainéis (regime sobreposto ao preço)
foi inspecionado visualmente — faixas vermelhas (crash) concentradas nos períodos de crise já
conhecidos (2008, 2020, 2025-2026), sem artefato de renderização. O gráfico de curva de
patrimônio H4 (base vs. condicionado) já usava `calibrate_c` desde a construção original —
não sofria do bug das Fases 2-3, confirmado visualmente correto.

**Achado já corrigido durante a própria construção** (registrado aqui para o rastro
completo): a primeira leitura dos resultados do semi-Markov afirmava que $\gamma$ do estado
`crash` "tende a superar 1" antes de checar os 13 valores individualmente — na verdade é misto
(7 de 12 instrumentos com $\gamma<1$). Essa correção já foi aplicada ao notebook antes de
fechar a Fase 4 (ver `LOG_DIVERGENCIAS.md`, entrada "Resultado da Fase 4").

**Veredito**: confirmado, sem novo problema encontrado nesta passada (o único erro desta fase
já tinha sido pego e corrigido antes do fechamento original).

---

## Resumo de correções aplicadas nesta auditoria

| # | Fase | Tipo | O quê | Impacto em resultados reportados |
|---|---|---|---|---|
| 1 | 1 | Nota de interpretação | $\rho_1$ do CL=F dominado por 1 evento | Nenhum (nota adicionada, número já estava correto) |
| 2 | 2 | Bug de visualização | Curva de patrimônio da decomposição explodindo numericamente | Nenhum (Sharpe já estava correto; só o gráfico estava ilegível) |
| 3 | 3 | Bug de visualização (2 gráficos) | Mesma causa-raiz do #2, em H1 e H2 | Nenhum (DSR/PBO/Sharpe confirmados idênticos após a correção) |
| 4 | 3 | Limpeza | Variável morta com fórmula de SE incorreta, nunca usada | Nenhum |
| 5 | 4 | (já corrigido antes) | Interpretação errada do $\gamma$ do estado crash | Já documentado em `LOG_DIVERGENCIAS.md` |

Nenhuma correção desta auditoria mudou qualquer número de Sharpe, DSR, PBO, CVaR ou drawdown
já reportado ao usuário — os bugs encontrados eram todos de visualização (compounding de
retorno não-escalado) ou de comunicação verbal (achado desatualizado), não de estatística.
