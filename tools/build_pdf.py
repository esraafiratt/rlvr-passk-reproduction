"""Build report.pdf from docs/index.html (works offline).

    python tools/build_pdf.py

Strips the interactive widgets and web fonts, turns the MathJax formulas into
plain HTML, adds static figures, and prints the page to PDF with headless Chrome.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/esraafiratt/rlvr-passk-reproduction"
PAGE = "https://esraafiratt.github.io/rlvr-passk-reproduction/"

FRAC = ('<span class="frac"><span class="num">{a}</span><span class="den">{b}</span></span>')
MATH = {
    r"$$\text{pass@}k = 1 - (1-p)^k .$$":
        '<div class="eq">pass@<i>k</i> = 1 − (1 − <i>p</i>)<sup><i>k</i></sup></div>',
    r"$$\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} .$$":
        '<div class="eq">estimated pass@<i>k</i> = 1 − ' + FRAC.format(a="C(<i>n</i> − <i>c</i>, <i>k</i>)", b="C(<i>n</i>, <i>k</i>)")
        + '<div class="eqnote">C(<i>a</i>, <i>b</i>) is the number of ways to choose <i>b</i> items out of <i>a</i>.</div></div>',
    r"$\prod_{i=n-c+1}^{n}(1 - k/i)$": "∏<sub><i>i</i>=<i>n</i>−<i>c</i>+1</sub><sup><i>n</i></sup> (1 − <i>k</i>/<i>i</i>)",
    "$f(x) = (\\arccos x)^2 + (\\arcsin x)^2$": "<i>f</i>(<i>x</i>) = (arccos <i>x</i>)<sup>2</sup> + (arcsin <i>x</i>)<sup>2</sup>",
    r"$n = 256$": "<i>n</i> = 256",
    r"$\binom{n}{k}$": "C(<i>n</i>, <i>k</i>)",
    r"$\binom{4}{2} = 6$": "C(4, 2) = 6",
    r"$\binom{3}{2} = 3$": "C(3, 2) = 3",
    r"$1-(1-c/n)^k$": "1 − (1 − <i>c</i>/<i>n</i>)<sup><i>k</i></sup>",
    r"$1 - 0.75^2 = 0.4375$": "1 − 0.75<sup>2</sup> = 0.4375",
    r"$= 1 - 3/6 = 0.5$": "= 1 − 3/6 = 0.5",
    r"$= 1$": "= 1",
    r"$k = n = 4$": "<i>k</i> = <i>n</i> = 4",
    r"$p = 0$": "<i>p</i> = 0",
    r"$n = 192$": "<i>n</i> = 192", r"$n = 64$": "<i>n</i> = 64", r"$n = 4$": "<i>n</i> = 4",
    r"$k = 2$": "<i>k</i> = 2", r"$c = 1$": "<i>c</i> = 1",
    r"$p$": "<i>p</i>", r"$n$": "<i>n</i>", r"$k$": "<i>k</i>", r"$c$": "<i>c</i>",
}

CSS = """
@page { size: A4; margin: 18mm 17mm 18mm 17mm; }
body { font-family: 'DejaVu Serif', Georgia, serif; font-size: 10.5pt; line-height: 1.5; color: #111; }
h1 { font-size: 20pt; margin: 0 0 4pt; } h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; } h2, h3 { font-family: 'DejaVu Sans', Arial, sans-serif; page-break-after: avoid; }
p, li { text-align: justify; } a { color: #1c4fa1; text-decoration: none; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 9pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #ccc; padding: 3pt 5pt; text-align: left; vertical-align: top; } th { background: #f1f3f5; }
figure { margin: 8pt 0 12pt; text-align: center; page-break-inside: avoid; } figure img { max-width: 82%; }
figcaption { font-size: 8.8pt; color: #444; text-align: left; margin: 3pt 9%; }
pre { background: #f6f8fa; padding: 6pt 8pt; font-size: 7.6pt; white-space: pre-wrap; page-break-inside: avoid; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; }
.eq { text-align: center; margin: 8pt 0; font-size: 11.5pt; }
.eqnote { font-size: 8.5pt; color: #555; margin-top: 3pt; }
.frac { display: inline-block; vertical-align: middle; text-align: center; }
.frac .num { display: block; border-bottom: 1px solid #111; padding: 0 3pt; } .frac .den { display: block; padding: 0 3pt; }
.titlebox { text-align: center; margin-bottom: 12pt; } .titlebox .sub { font-size: 11pt; color: #333; margin: 2pt 0 8pt; }
.repo { border: 1.5px solid #1c4fa1; padding: 6pt 8pt; margin: 8pt auto; display: inline-block; font-family: 'DejaVu Sans', sans-serif; font-size: 10pt; }
.tag-ok { color: #2b8a3e; font-weight: bold; } .tag-part { color: #c76a00; font-weight: bold; } .tag-no { color: #c92a2a; font-weight: bold; }
.is-size-7 { font-size: 8.5pt; color: #444; }
.todo { background: #fff4e5; border: 1px solid #f59f00; }
"""


def main():
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    body = html[html.index("<!-- ============================== 1. SUMMARY"):html.index("<footer")]
    body = re.sub(r"<script.*?</script>", "", body, flags=re.S)

    # interactive widgets -> static figures made by src/toy_figure.py
    body = re.sub(r'<div class="widget" id="toy">.*?</div>\s*</div>|<div class="widget" id="toy">.*?</p>\s*</div>',
                  '<figure><img src="static/toy_crossover.png"><figcaption>Toy model (made by <code>src/toy_figure.py</code>): the RL model is far ahead at small k, but can never pass 0.6; the base model keeps climbing and crosses it. An interactive version with a k slider is on the project page linked from the README.</figcaption></figure>',
                  body, count=1, flags=re.S)
    body = re.sub(r'<div class="widget">.*?</div>',
                  '<figure><img src="static/estimator_bias.png"><figcaption>Unbiased vs plug-in estimate for n = 16 samples with c = 2 correct (<code>src/toy_figure.py</code>). The plug-in formula is always lower, most of all at large k. An interactive calculator is on the project page.</figcaption></figure>',
                  body, count=1, flags=re.S)
    body = body.replace("Move the slider to see what each model achieves with k attempts.", "The figure shows what each model achieves with k attempts.")
    for k in sorted(MATH, key=len, reverse=True):
        body = body.replace(k, MATH[k])
    leftover = re.findall(r"\$[^$\n]{1,40}\$", re.sub(r"<pre>.*?</pre>", "", body, flags=re.S))
    if leftover:
        sys.exit(f"unconverted math: {leftover}")
    body = re.sub(r'<section class="section"[^>]*>|</section>|<div class="container[^"]*">', "", body)
    body = re.sub(r'class="title is-\d[^"]*"', "", body)

    head = f"""<div class="titlebox">
<h1>Does RL Really Teach LLMs New Reasoning?</h1>
<div class="sub">A small-scale reproduction of Yue et al., <i>Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?</i> (NeurIPS 2025)</div>
<div><b>Esra Nur Fırat</b> · CMP5103 Artificial Intelligence · Bahçeşehir University · Fall 2026</div>
<div class="repo">Code and results: <a href="{REPO}">{REPO}</a> (final commit tagged <code>final</code>)<br>Interactive figures: <a href="{PAGE}">{PAGE}</a></div>
</div>"""
    out_html = ROOT / "docs/report_print.html"
    out_html.write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{head}{body}</body></html>", encoding="utf-8")

    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path="/usr/bin/google-chrome")
        pg = b.new_page()
        pg.route("**/*", lambda r: r.abort() if r.request.url.startswith("http") else r.continue_())
        pg.goto(out_html.as_uri())
        pg.pdf(path=str(ROOT / "report.pdf"), format="A4", print_background=True,
               display_header_footer=True, header_template="<span></span>",
               footer_template="<div style='font-size:8px;width:100%;text-align:center;color:#666'><span class='pageNumber'></span> / <span class='totalPages'></span></div>",
               margin={"top": "16mm", "bottom": "16mm", "left": "16mm", "right": "16mm"})
        b.close()
    print("wrote report.pdf")


if __name__ == "__main__":
    main()
