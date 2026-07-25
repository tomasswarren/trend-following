"""Injeta uma barra de navegação consistente em qualquer HTML do site (gerado pelo
`nbconvert` ou por `render_markdown_pages.py`) — roda como último passo depois de cada
exportação. Não altera nenhum conteúdo do notebook/página, só insere um <nav> logo após
<body ...> e um pouco de CSS/JS isolado por classe para não colidir com o estilo do Jupyter.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PAGINAS = [
    ("Índice", "index.html"),
    ("Fase 1 — Fundação", "notebooks/fase1_fundacao.html"),
    ("Fase 2 — Replicação", "notebooks/fase2_replicacao.html"),
    ("Fase 3 — Eixo Principal", "notebooks/fase3_eixo_principal.html"),
    ("Fase 4 — Eixo Complementar", "notebooks/fase4_eixo_complementar.html"),
    ("Fase 5 — Painel", "notebooks/fase5_painel_portfolio.html"),
    ("Fase 6 — Reamostragem", "notebooks/fase6_robustez_reamostragem.html"),
    ("Auditoria", "auditoria.html"),
    ("Log de Divergências", "log_divergencias.html"),
    ("Guia Final", "guia_final.html"),
]

NAV_CSS = """
<style id="tsmom-nav-css">
  body { padding-top: 44px !important; }
  #tsmom-nav {
    position: fixed; top: 0; left: 0; right: 0; z-index: 99999;
    display: flex; flex-wrap: wrap; align-items: center; gap: 2px;
    padding: 6px 10px; font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif;
    font-size: 0.82rem; background: #1f2937; box-shadow: 0 1px 4px rgba(0,0,0,0.3);
  }
  #tsmom-nav a {
    color: #d1d5db; text-decoration: none; padding: 4px 9px; border-radius: 5px;
    white-space: nowrap;
  }
  #tsmom-nav a:hover { background: #374151; color: #fff; }
  #tsmom-nav a.tsmom-atual { background: #2563eb; color: #fff; font-weight: 600; }
</style>
"""


def build_nav_html(prefixo: str, arquivo_atual: str) -> str:
    links = []
    for nome, caminho in PAGINAS:
        href = prefixo + caminho
        classe = ' class="tsmom-atual"' if caminho.endswith(arquivo_atual) else ""
        links.append(f'<a href="{href}"{classe}>{nome}</a>')
    return NAV_CSS + f'<nav id="tsmom-nav">{"".join(links)}</nav>'


def injetar(caminho_html: Path, prefixo: str) -> None:
    texto = caminho_html.read_text(encoding="utf-8")
    if 'id="tsmom-nav"' in texto:
        # já injetado antes (reexportação) — remove o bloco antigo primeiro
        texto = re.sub(
            r'<style id="tsmom-nav-css">.*?</style>\s*<nav id="tsmom-nav">.*?</nav>',
            "", texto, flags=re.DOTALL,
        )

    nome_arquivo = caminho_html.name
    nav_html = build_nav_html(prefixo, nome_arquivo)

    match = re.search(r"(<body[^>]*>)", texto, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"Não encontrei <body> em {caminho_html}")
    posicao = match.end()
    texto = texto[:posicao] + nav_html + texto[posicao:]
    caminho_html.write_text(texto, encoding="utf-8")


def main():
    repo_root = Path(__file__).resolve().parents[1]

    arquivos_raiz = ["index.html", "auditoria.html", "log_divergencias.html", "guia_final.html"]
    for nome in arquivos_raiz:
        caminho = repo_root / nome
        if caminho.exists():
            injetar(caminho, prefixo="")
            print(f"nav injetada: {nome}")

    for _, caminho_rel in PAGINAS:
        if caminho_rel.startswith("notebooks/"):
            caminho = repo_root / caminho_rel
            if caminho.exists():
                injetar(caminho, prefixo="../")
                print(f"nav injetada: {caminho_rel}")


if __name__ == "__main__":
    main()
