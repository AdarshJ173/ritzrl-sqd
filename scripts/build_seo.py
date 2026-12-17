"""Write the site's machine-readable files from the generated paper numbers.

  python scripts/build_seo.py
Writes docs/robots.txt, sitemap.xml, llms.txt, llms-full.txt, assets/og.png, and the JSON-LD /
citation / Open Graph block in docs/index.html (between SEO markers).
"""
import re, json, html, os, datetime
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SITE = "https://adarshj173.github.io/ritzrl-sqd/"
GH = "https://github.com/AdarshJ173/ritzrl-sqd"
HFD = "https://huggingface.co/datasets/AAJ007/ritzrl-sqd-benchmarks"
HFM = "https://huggingface.co/AAJ007/ritzrl-sqd-selector"
HFS = "https://huggingface.co/spaces/AAJ007/ritzrl-sqd"
today = datetime.date.today().isoformat()
nums = dict(re.findall(r"\\newcommand\{\\(Num\w+)\}\{(.*)\}", open("paper/numbers.tex").read() + open("paper/a3numbers.tex").read()))
def plain(s):
    for a, b in [("\\%", "%"), ("\\,", " "), ("$", ""), ("{", ""), ("}", "")]:
        s = s.replace(a, b)
    return s
result = (f"Three pre-registered tests of learned configuration selectors failed. A PT2-free proposer trained by GRPO beat equal-cost heat-bath CI "
          f"on {nums['NumTThreeBeat']} of 5 held-out N2 bonds (mean {nums['NumTThreeRl']} vs {nums['NumTThreeHb']} mHa). "
          f"Heat-bath CI screens {nums['NumHbShareMin']}-{nums['NumHbShareMax']}% as many determinants as PT2 and is {nums['NumHbPtGapMin']}-{nums['NumHbPtGapMax']} mHa less accurate.")
title = "Heat-Bath Screening Already Captures the Saving: A Pre-Registered Test of Learned Configuration Selection in Sample-Based Quantum Diagonalization"
desc = ("Open benchmark of sample-based quantum diagonalization (SQD) on N2/cc-pVDZ CAS(10e,12o) bond breaking, "
        "627,264 determinants, exact FCI at every geometry, readout noise 0-5%. " + result)

bots = ["*", "GPTBot", "OAI-SearchBot", "ChatGPT-User", "ClaudeBot", "Claude-User", "Claude-SearchBot", "PerplexityBot", "Google-Extended", "Applebot-Extended", "CCBot"]
open("docs/robots.txt", "w").write("".join(f"User-agent: {b}\nAllow: /\n\n" for b in bots) + f"Sitemap: {SITE}sitemap.xml\n")
open("docs/sitemap.xml", "w").write(
    '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    + "".join(f"  <url><loc>{SITE}{p}</loc><lastmod>{today}</lastmod></url>\n" for p in ["", "benchmarks/", "impact/", "paper/", "paper/ritzrl-sqd-ieee.pdf", "llms.txt", "llms-full.txt"])
    + "</urlset>\n")
llms = f"""# RitzRL-SQD

> {desc}

By AdarshJ173. A pre-registered empirical study: every number comes from scripts in the repository run on deposited raw results, and every failed test is reported.

## Main pages
- [Explorer]({SITE}): 3D N2 molecule with its correlation density, error vs exact FCI along the bond-breaking curve
- [Benchmarks]({SITE}benchmarks/): error against classical screening work (heat-bath CI, learned rl3, PT2), per-bond results, zero-shot molecules
- [Impact]({SITE}impact/): why configuration selection matters, with cited sources
- [Paper]({SITE}paper/): IEEE two-column paper, PDF and BibTeX
- [Full text for language models]({SITE}llms-full.txt)

## Code and data
- [Source code]({GH})
- [Benchmark dataset]({HFD})
- [Frozen selector and rl3 weights]({HFM})
- [Pre-registration]({GH}/blob/main/PREREGISTRATION.md)

## Prior work this builds on (not our contributions)
- SERL, GRPO on SQD subspace energy (arXiv:2612.18880)
- TGen-SQD, transferable configuration generator (arXiv:2611.16080)
- Review of ML for SQD (arXiv:2608.05314)
- Heat-bath configuration interaction (Holmes, Tubman, Umrigar 2016, arXiv:1606.07453)
"""
open("docs/llms.txt", "w").write(llms)
full = [llms, "\n## Results (generated)\n"]
if os.path.exists("paper/results.tex"):
    t = open("paper/results.tex").read()
    t = re.sub(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", "", t, flags=re.S)
    t = re.sub(r"\\(sub)?section\{(.*?)\}", lambda m: "\n### " + m[2] + "\n", t)
    t = re.sub(r"\\(begin|end)\{(table\*?|tabular)\}(\{[^}]*\})?|\\toprule|\\midrule|\\bottomrule|\\centering|\\setlength\{[^}]*\}\{[^}]*\}", "", t)
    t = re.sub(r"\\caption\{(.*?)\}\\label\{[^}]*\}", r"\n\1\n", t)
    t = re.sub(r"\\(ref|label)\{[^}]*\}", "", t)
    t = re.sub(r"\\(Num\w+)(\{\})?", lambda m: nums.get(m[1], ""), t)
    t = t.replace("\\\\", "\n").replace("&", "|").replace("\\textbf", "").replace("$^\\dagger$", " (held out)")
    full.append(plain(t.replace("~", " ").replace("\\AA", "Å")))
open("docs/llms-full.txt", "w").write("\n".join(full))

# og image from the generated figure data: reuse the PES figure if present
fig, ax = plt.subplots(figsize=(12, 6.3), dpi=100)
ax.axis("off")
ax.text(0.04, 0.80, "RitzRL-SQD", fontsize=44, weight="bold", transform=ax.transAxes)
ax.text(0.04, 0.62, "Which electron configurations should a noisy\nquantum computer keep?", fontsize=28, transform=ax.transAxes, va="top")
ax.text(0.04, 0.20, "Three pre-registered tests · heat-bath CI vs learned selection · exact FCI", fontsize=18,
        color="#4a505c", transform=ax.transAxes)
fig.savefig("docs/assets/og.png", facecolor="white"); plt.close(fig)

ld = [
    {"@context": "https://schema.org", "@type": "ScholarlyArticle", "headline": title, "url": SITE + "paper/",
     "author": {"@type": "Person", "name": "AdarshJ173", "url": "https://github.com/AdarshJ173"}, "datePublished": today, "abstract": desc},
    {"@context": "https://schema.org", "@type": "SoftwareSourceCode", "name": "ritzrl-sqd", "codeRepository": GH,
     "programmingLanguage": "Python"},
    {"@context": "https://schema.org", "@type": "Dataset", "name": "RitzRL-SQD benchmarks", "url": HFD,
     "description": "Errors vs exact FCI and classical screening cost for SQD subspace-selection methods (heat-bath CI, learned rl3, PT2, plain SQD) on N2 (12 and 16 orbitals), H2O, ethylene and formamide, by geometry, readout noise and seed.",
     "creator": {"@type": "Person", "name": "AdarshJ173"}},
    {"@context": "https://schema.org", "@type": "WebApplication", "name": "RitzRL-SQD results explorer", "url": SITE,
     "applicationCategory": "ScientificApplication", "operatingSystem": "Any (web browser)"},
    {"@context": "https://schema.org", "@type": "FAQPage", "mainEntity": [
        {"@type": "Question", "name": "What is sample-based quantum diagonalization?",
         "acceptedAnswer": {"@type": "Answer", "text": "SQD samples electron configurations from a quantum circuit and diagonalizes the Hamiltonian exactly in the space they span on a classical computer."}},
        {"@type": "Question", "name": "What did the benchmark find?", "acceptedAnswer": {"@type": "Answer", "text": result}},
        {"@type": "Question", "name": "Is this a quantum advantage claim?",
         "acceptedAnswer": {"@type": "Answer", "text": "No. The circuit is simulated exactly and noise is readout-only, so the study says nothing about quantum advantage."}}]}]
block = f"""<!-- SEO:BEGIN (generated by scripts/build_seo.py) -->
<meta name="citation_title" content="{html.escape(title)}">
<meta name="citation_author" content="AdarshJ173">
<meta name="citation_publication_date" content="{today.replace('-', '/')}">
<meta name="citation_pdf_url" content="{SITE}paper/ritzrl-sqd-ieee.pdf">
<meta property="og:type" content="website">
<meta property="og:title" content="RitzRL-SQD: choosing electron configurations for noisy quantum chemistry">
<meta property="og:description" content="{html.escape(desc[:200])}">
<meta property="og:url" content="{SITE}">
<meta property="og:image" content="{SITE}assets/og.png">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="RitzRL-SQD">
<meta name="twitter:description" content="{html.escape(desc[:200])}">
<meta name="twitter:image" content="{SITE}assets/og.png">
<link rel="alternate" type="text/plain" href="llms.txt" title="llms.txt">
<script type="application/ld+json">{json.dumps(ld)}</script>
<!-- SEO:END -->"""
p = "docs/index.html"; s = open(p).read()
s = re.sub(r"<!-- SEO:BEGIN.*?SEO:END -->\n?", "", s, flags=re.S)
s = s.replace("</head>", block + "\n</head>", 1)
open(p, "w").write(s)
print("wrote robots, sitemap, llms.txt, llms-full.txt, og.png, index.html SEO block")
