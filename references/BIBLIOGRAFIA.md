# Bibliografia — status de obtenção

Índice de todos os papers citados em `agenda_pesquisa.pdf` e
`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, com status de obtenção via fontes
gratuitas e legítimas (site do autor, SSRN, arXiv, publisher de acesso aberto). Nenhum PDF
foi obtido de fonte paga ou de repositório de legalidade duvidosa (academia.edu/ResearchGate
não foram usados como fonte de download, mesmo aparecendo em buscas, porque exigem login e a
autorização de redistribuição do upload não é verificável).

## Obtidos (salvos em `references/`)

| # | Paper | Uso no projeto | Arquivo | Fonte |
|---|---|---|---|---|
| 1 | Moskowitz, Ooi, Pedersen (2012) — *Time Series Momentum* | Modelo canônico (Fase 2, peso de posição, sinal binário 12m) | `moskowitz_ooi_pedersen_2012_time_series_momentum.pdf` | [NYU Stern (site do autor)](https://w4.stern.nyu.edu/facdir/lpederse/papers/TimeSeriesMomentum.pdf) |
| 2 | Bailey & López de Prado (2014) — *The Deflated Sharpe Ratio* | DSR (Fase 3, H1) | `bailey_lopezdeprado_2014_deflated_sharpe_ratio.pdf` | [davidhbailey.com](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf) |
| 3 | Bailey, Borwein, López de Prado, Zhu (2015/2017) — *The Probability of Backtest Overfitting* | CSCV/PBO (Fase 3, H1+H2) | `bailey_borwein_lopezdeprado_zhu_2015_probability_backtest_overfitting.pdf` | [davidhbailey.com](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf) |
| 4 | Bailey, Borwein, López de Prado, Zhu (2014) — *Pseudo-Mathematics and Financial Charlatanism* | Intuição de teste múltiplo / overfitting (protocolo de boas práticas, Seção 3-4) | `bailey_borwein_lopezdeprado_zhu_2014_pseudo_mathematics_charlatanism.pdf` | [Notices of the AMS (acesso aberto)](https://www.ams.org/notices/201405/rnoti-p458.pdf) |
| 5 | Hurst, Ooi, Pedersen (2017) — *A Century of Evidence on Trend-Following Investing* | Evidência de longuíssimo prazo (protocolo, Seção 11) | `hurst_ooi_pedersen_2017_century_of_evidence_trend_following.pdf` | [mirror AQR](https://static.twentyoverten.com/593e8a9e7299b471eaecf644/SkLoGL67M/A-Century-of-Evidence-on-Trend-Following-Investing.pdf) |
| 6 | Lempérière, Deremble, Seager, Potters, Bouchaud (2014) — *Two Centuries of Trend Following* | Caminho 3 da agenda (o que replica/não replica); evidência de dois séculos | `lemperiere_deremble_seager_potters_bouchaud_2014_two_centuries_trend_following.pdf` | [arXiv:1404.3274](https://arxiv.org/pdf/1404.3274) |
| 7 | Baltas & Kosowski (2013) — *Momentum Strategies in Futures Markets and Trend-Following Funds* | Contexto de CTAs / momentum em futuros (citado nas instruções do usuário) | `baltas_kosowski_2013_momentum_futures_trend_following_funds.pdf` | [EFMA 2012 conference paper](https://www.efmaefm.org/0efmameetings/efma%20annual%20meetings/2012-Barcelona/papers/BK_MOMF_Full.pdf) |

## Lacunas — não encontrados em fonte gratuita legítima

Reportado como limitação, conforme a regra do projeto de nunca contornar com fonte paga ou
substituir silenciosamente:

| Paper | Uso no projeto | Onde só existe | Nota |
|---|---|---|---|
| White (2000) — *A Reality Check for Data Snooping*, Econometrica 68(5) | Fundamento do teste múltiplo (protocolo, Seção 3.2) | Econometrica / Wiley (pago) | Nenhuma versão de working paper de acesso aberto foi localizada. O conteúdo é resumido no protocolo de boas práticas (Seção 3.2) o suficiente para citar a lógica; a fórmula original não será implementada a partir do artigo primário. |
| Hansen (2005) — *A Test for Superior Predictive Ability*, JBES 23(4) | Extensão do teste de White (protocolo, Seção 3.2) | JBES / Taylor & Francis (pago); versão SSRN (Brown Univ. WP 01-06, abstract_id=264569) e repositório da UNC (cdr.lib.unc.edu) existem mas não responderam a tentativas de download automatizado nesta sessão (timeout de rede) | Tentar novamente depois; se persistir, tratar como lacuna permanente. |
| Kim, Tse, Wald (2016) — *Time Series Momentum and Volatility Scaling*, J. Financial Markets 30 | Advertência metodológica sobre atribuição sinal vs. escala por volatilidade (protocolo, Seção 8.2) | ScienceDirect (pago); SSRN abstract_id=2786955 sem PDF de download livre | O conteúdo essencial (achado de que o alfa vem majoritariamente da escala por volatilidade) já está resumido no protocolo de boas práticas e será citado a partir dali. |
| Romano & Wolf (2005) — *Stepwise Multiple Testing as Formalized Data Snooping*, Econometrica 73 | Extensão stepwise do teste de White/Hansen (protocolo, Seção 3.2, nota lateral) | Econometrica / Wiley (pago) | Mencionado no protocolo apenas como referência lateral; não é uma fórmula central da agenda, então a lacuna tem baixo impacto. |

## Não aplicável — livros sem versão gratuita

| Obra | Nota |
|---|---|
| Pardo, R. (2008). *The Evaluation and Optimization of Trading Strategies*, 2ª ed. Wiley. | Livro comercial, sem versão gratuita legal. A metodologia walk-forward que ele descreve está resumida com fidelidade suficiente no protocolo de boas práticas (Seção 6.1), que será a referência citada no código. |
| López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. | Livro comercial. O capítulo de CV purgada/purgada combinatória está resumido no protocolo (Seção 5), que será a referência citada. |

## Observação metodológica

Para os itens na tabela de lacunas, qualquer fórmula ou procedimento do código que se apoie
neles cita, em vez do artigo primário indisponível, a seção correspondente de
`Backtesting_TrendFollowing_Melhores_Praticas.pdf`, que já resume o conteúdo relevante. Isso é
registrado aqui, não escondido — consistente com a regra de "documentar divergência, não
escondê-la".
