from deltarag.loaders import html_to_paragraphs

LONG = "We depend on a small number of suppliers for semiconductor components used in our products."

HTML = f"""
<html><head><title>10-K</title><style>p {{ color: red }}</style></head>
<body>
<div style="display: none"><ix:header>hidden xbrl data that is long enough to pass the length filter easily</ix:header></div>
<h2>Item 1A. Risk Factors</h2>
<p>{LONG}</p>
<div><span>Our revenue&nbsp;depends on </span><b>automotive customers</b><span> in North America and Europe, and demand may fall.</span></div>
<table><tr><td>2024</td><td>$ 1,234,567</td></tr></table>
<p>12</p>
<script>var x = "a script that is long enough to pass the length filter but must be ignored";</script>
</body></html>
"""


def test_html_to_paragraphs():
    paras = html_to_paragraphs(HTML)
    assert paras == [
        LONG,
        "Our revenue depends on automotive customers in North America and Europe, and demand may fall.",
    ]


def test_min_chars():
    assert "Item 1A. Risk Factors" in html_to_paragraphs(HTML, min_chars=10)
