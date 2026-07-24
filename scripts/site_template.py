"""Template visual compartilhado do site (index, auditoria, log, guia final) — usado por
`render_markdown_pages.py` e pelo gerador do `guia_final.html`, para manter uma única fonte
de CSS em vez de repetir o estilo em cada script."""

CSS = """
:root { color-scheme: light dark; }
body {
  font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif;
  max-width: 860px;
  margin: 3rem auto;
  padding: 0 1.5rem 4rem;
  line-height: 1.65;
  color: #1a1a1a;
}
h1 { font-size: 1.7rem; margin-bottom: 0.25rem; }
h2 { font-size: 1.3rem; margin-top: 2.2rem; border-bottom: 1px solid #e2e2e2; padding-bottom: 0.3rem; }
h3 { font-size: 1.08rem; margin-top: 1.6rem; }
p, li { font-size: 0.97rem; }
.subtitle { color: #666; margin-top: 0; margin-bottom: 2rem; }
a { color: #2563eb; }
code { background: #f2f2f2; padding: 0.1em 0.35em; border-radius: 4px; font-size: 0.88em; }
pre code { display: block; padding: 0.8em; overflow-x: auto; }
blockquote {
  margin: 1rem 0; padding: 0.4rem 1rem; border-left: 3px solid #94a3b8;
  background: rgba(148,163,184,0.08); color: #444;
}
table { border-collapse: collapse; width: 100%; margin: 1.2rem 0; font-size: 0.88rem; display: block; overflow-x: auto; }
th, td { border: 1px solid #ddd; padding: 0.45em 0.7em; text-align: left; }
th { background: #f4f4f4; }
hr { border: none; border-top: 1px solid #e2e2e2; margin: 2.2rem 0; }
.fase { display: block; border: 1px solid #ddd; border-radius: 10px; padding: 1rem 1.25rem; margin-bottom: 1rem; text-decoration: none; color: inherit; }
.fase:hover { border-color: #888; }
.fase.pendente { opacity: 0.5; pointer-events: none; }
.fase h2 { margin: 0 0 0.25rem 0; font-size: 1.1rem; border: none; padding: 0; }
.fase p { margin: 0; color: #666; }
.status { float: right; font-size: 0.78rem; padding: 0.15rem 0.55rem; border-radius: 4px; }
.status.pronto { background: #dff6dd; color: #1a5c1a; }
.status.pendente-badge { background: #eee; color: #888; }
.callout { border-radius: 8px; padding: 0.9rem 1.1rem; margin: 1.2rem 0; }
.callout.pecou { background: #fef2f2; border: 1px solid #fecaca; }
.callout.melhorar { background: #fffbeb; border: 1px solid #fde68a; }
.callout.futuro { background: #eff6ff; border: 1px solid #bfdbfe; }
@media (prefers-color-scheme: dark) {
  body { color: #e5e5e5; }
  h2 { border-color: #3a3a3a; }
  blockquote { background: rgba(148,163,184,0.12); color: #ccc; border-color: #64748b; }
  code { background: #2a2a2a; color: #eee; }
  .subtitle { color: #999; }
  th, td { border-color: #444; }
  th { background: #262626; }
  hr { border-color: #3a3a3a; }
  .fase { border-color: #444; }
  .fase p { color: #999; }
  .status.pronto { background: #143d14; color: #8fd98f; }
  .status.pendente-badge { background: #333; color: #999; }
  .callout.pecou { background: #3a1a1a; border-color: #7f2b2b; }
  .callout.melhorar { background: #3a3115; border-color: #8a6d1f; }
  .callout.futuro { background: #142033; border-color: #2b4a7f; }
}
"""

MATHJAX = """
<script>
MathJax = { tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']] } };
</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-mml-chtml.js"></script>
"""


def wrap_page(title: str, body_html: str, subtitle: str = "") -> str:
    subtitle_html = f'<p class="subtitle">{subtitle}</p>' if subtitle else ""
    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>{CSS}</style>
{MATHJAX}
</head>
<body>
<h1>{title}</h1>
{subtitle_html}
{body_html}
</body>
</html>
"""
