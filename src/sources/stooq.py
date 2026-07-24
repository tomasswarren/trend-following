"""Stooq NÃO é usado neste projeto — mantido apenas como registro do porquê.

Confirmado em 2026-07-24: stooq.com e stooq.pl bloqueiam qualquer requisição programática
(curl, requests) atrás de um desafio JavaScript de prova-de-trabalho anti-bot, site-wide,
em todos os endpoints testados (incluindo o link direto de download de CSV). Um navegador
real consegue passar pelo desafio (é assim que a Stooq distingue humano de script), mas isso
tornaria o pipeline de coleta não reprodutível via código — contrário ao requisito de
replicabilidade dinâmica do projeto. Contornar esse desafio programaticamente seria
bypass de bot-detection, que este projeto não faz.

Decisão (confirmada com o usuário): usar yfinance como fonte primária. Ver
LOG_DIVERGENCIAS.md e config/universe.yaml para o raciocínio completo.
"""

raise NotImplementedError(
    "Stooq não é uma fonte utilizável neste projeto — bloqueado por anti-bot "
    "(proof-of-work JS), confirmado em 2026-07-24. Ver docstring deste módulo e "
    "LOG_DIVERGENCIAS.md. Use src/sources/yfinance_source.py."
)
