"""Gera index.html — a porta de entrada do site. Reconstruído a partir daqui (não editado à
mão) para compartilhar o mesmo template visual (`site_template.py`) do resto do site."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_template import wrap_page  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

BODY = """
<p>Projeto de pesquisa acadêmica: replicação e extensão do modelo de <em>Time Series
Momentum</em> (TSMOM) de Moskowitz, Ooi &amp; Pedersen (2012), em mercados desenvolvidos,
usando só dados gratuitos. Seis fases, cada uma com um notebook narrado e executado —
código, resultado e interpretação lado a lado, nunca só um número solto.</p>

<h2>Fases</h2>

<a class="fase" href="notebooks/fase1_fundacao.html">
  <span class="status pronto">pronto</span>
  <h2>Fase 1 — Fundação</h2>
  <p>Coleta de dados, construção de série contínua, detecção de outliers, autocorrelação
  (ACF) e coeficiente de Hurst. Universo de 13 instrumentos, fonte yfinance, 2000-2026.</p>
</a>

<a class="fase" href="notebooks/fase2_replicacao.html">
  <span class="status pronto">pronto</span>
  <h2>Fase 2 — Replicação Dirigida</h2>
  <p>Modelo canônico de Moskowitz et al. (2012) implementado exatamente como especificado,
  decomposição de fonte de retorno, e teste de robustez com erro-padrão de Newey-West.</p>
</a>

<a class="fase" href="notebooks/fase3_eixo_principal.html">
  <span class="status pronto">pronto</span>
  <h2>Fase 3 — Eixo Principal</h2>
  <p>H1: sinal não-linear (tanh/cúbico) vs. binário, com Deflated Sharpe Ratio. H2: horizonte
  endógeno (meia-vida) vs. fixo, com validação walk-forward. H3: CSCV/PBO contra overfitting.</p>
</a>

<a class="fase" href="notebooks/fase4_eixo_complementar.html">
  <span class="status pronto">pronto</span>
  <h2>Fase 4 — Eixo Complementar</h2>
  <p>Indicador de regime de crash (HAR-RV + Parkinson), modelo semi-Markov de 3 estados por
  instrumento, regra de condicionalidade e avaliação de H4 (não confirmada).</p>
</a>

<a class="fase" href="notebooks/fase5_painel_portfolio.html">
  <span class="status pronto">pronto</span>
  <h2>Fase 5 — Painel de Portfólio</h2>
  <p>Tearsheet completo no padrão pyfolio/QuantStats — CAGR, Sortino, Calmar, Omega, VaR/CVaR,
  drawdowns, heatmap mensal, e painel de performance condicionada a cada regime de mercado.</p>
</a>

<a class="fase" href="notebooks/fase6_robustez_reamostragem.html">
  <span class="status pronto">pronto</span>
  <h2>Fase 6 — Robustez por Reamostragem</h2>
  <p>Comprimento mínimo de backtest, teste de permutação de Monte Carlo (reexecução completa
  da estratégia sobre séries sintéticas), bootstrap em blocos e CPCV — quatro técnicas de
  reamostragem para extrair mais informação de incerteza da amostra disponível, sem inventar
  dado novo.</p>
</a>

<h2>Documentação do processo</h2>

<a class="fase" href="auditoria.html">
  <h2>Auditoria</h2>
  <p>Segunda passada de verificação das Fases 1-4: fórmulas reconferidas contra os PDFs,
  todos os gráficos inspecionados visualmente, estatísticas re-derivadas de forma
  independente. Três bugs de visualização encontrados e corrigidos.</p>
</a>

<a class="fase" href="log_divergencias.html">
  <h2>Log de Divergências e Decisões</h2>
  <p>Todo desvio do protocolo original e toda decisão de design não especificada pela
  agenda — com o raciocínio completo, a alternativa rejeitada, e o porquê.</p>
</a>

<a class="fase" href="guia_final.html">
  <h2>Guia Final</h2>
  <p>Retrospectiva crítica: o que pecou, o que deve melhorar, e o que olhar à frente.</p>
</a>
"""


def main():
    pagina = wrap_page(
        "TSMOM — Mercados Desenvolvidos, Dados Gratuitos",
        BODY,
        subtitle="Replicação e extensão do Time Series Momentum de Moskowitz, Ooi & Pedersen (2012) — 5 fases, dados 100% gratuitos.",
    )
    out_path = REPO_ROOT / "index.html"
    out_path.write_text(pagina, encoding="utf-8")
    print(f"gerado: {out_path}")


if __name__ == "__main__":
    main()
