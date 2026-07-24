"""Renderiza AUDITORIA.md e LOG_DIVERGENCIAS.md para HTML, com o mesmo template visual do
site (`site_template.py`) — os `.md` continuam sendo a fonte da verdade, o HTML é gerado a
partir deles, nunca editado à mão.

Cuidado técnico: o parser Markdown (mistune) trata `\{`, `\}` etc. como escapes de pontuação
e removeria a barra invertida, quebrando fórmulas LaTeX que usam chaves literais (ex.:
`\{\widehat{SR}_n\}`). Por isso, todo trecho `$...$`/`$$...$$` é protegido (substituído por um
token) antes de rodar o Markdown, e devolvido ao texto original depois — o MathJax recebe a
fórmula exatamente como escrita no `.md`.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import mistune

sys.path.insert(0, str(Path(__file__).resolve().parent))
from site_template import wrap_page  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

MATH_PATTERN = re.compile(r"(\$\$.+?\$\$|\$[^$\n]+?\$)", re.DOTALL)


def proteger_math(texto: str) -> tuple[str, dict[str, str]]:
    tokens = {}

    def substituir(m):
        token = f"@@MATH{len(tokens)}@@"
        tokens[token] = m.group(0)
        return token

    return MATH_PATTERN.sub(substituir, texto), tokens


def restaurar_math(html: str, tokens: dict[str, str]) -> str:
    for token, formula in tokens.items():
        html = html.replace(token, formula)
    return html


def renderizar(md_path: Path, titulo: str, subtitulo: str, out_path: Path) -> None:
    texto = md_path.read_text(encoding="utf-8")
    texto_protegido, tokens = proteger_math(texto)

    parser = mistune.create_markdown(escape=False, plugins=["table", "strikethrough"])
    corpo_html = parser(texto_protegido)
    corpo_html = restaurar_math(corpo_html, tokens)

    pagina = wrap_page(titulo, corpo_html, subtitulo)
    out_path.write_text(pagina, encoding="utf-8")
    print(f"gerado: {out_path}")


def main():
    renderizar(
        REPO_ROOT / "AUDITORIA.md",
        "Auditoria — Fases 1-4",
        "Segunda passada de verificação: fórmulas reconferidas, gráficos inspecionados visualmente, estatísticas re-derivadas de forma independente.",
        REPO_ROOT / "auditoria.html",
    )
    renderizar(
        REPO_ROOT / "LOG_DIVERGENCIAS.md",
        "Log de Divergências e Decisões",
        "Todo desvio do protocolo original, toda decisão de design não especificada pela agenda, e o raciocínio completo por trás de cada uma.",
        REPO_ROOT / "log_divergencias.html",
    )
    renderizar(
        REPO_ROOT / "GUIA_FINAL.md",
        "Guia Final — Retrospectiva e Próximos Passos",
        "O que pecou, o que deve melhorar, e o que olhar à frente — uma síntese crítica de todo o projeto.",
        REPO_ROOT / "guia_final.html",
    )


if __name__ == "__main__":
    main()
