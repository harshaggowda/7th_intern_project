"""Harvest a Nutlin-3a / drug-response literature corpus from PubMed into data/corpus.json.

The corpus backs the app's literature assistant. Twelve hand-written entries stay
pinned as curated sources; everything else is fetched from the public NCBI
E-utilities API and stored locally so the demo runs without network access.

    python build_corpus.py                 # refresh the corpus
    python build_corpus.py --target 200    # ask for more papers per topic
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CURATED_PATH = DATA / "literature.json"
CORPUS_PATH = DATA / "corpus.json"

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
TOOL = "nutlin-response-explorer"
USER_AGENT = f"{TOOL}/1.0 (research demo; python-urllib)"

# Each topic maps to the kind of question the assistant is expected to answer.
TOPICS = {
    "drug mechanism": [
        "nutlin-3a",
        "MDM2 antagonist p53 activation",
        "MDM2 inhibitor apoptosis cancer cell lines",
        "idasanutlin OR RG7388 OR AMG-232 clinical",
    ],
    "resistance biology": [
        "nutlin resistance TP53 mutation acquired",
        "MDM2 inhibitor resistance biomarker wild-type p53",
        "MDMX MDM4 p53 inhibitor response",
        "p53 pathway apoptosis versus cell cycle arrest determinants",
    ],
    "expression-based prediction": [
        "drug response prediction gene expression machine learning cancer cell lines",
        "IC50 prediction transcriptomics deep learning cell line",
        "feature selection drug sensitivity prediction benchmark",
        "multi-omics drug sensitivity prediction comparison",
    ],
    "pharmacogenomic resources": [
        "Genomics of Drug Sensitivity in Cancer GDSC pharmacogenomics",
        "Cancer Cell Line Encyclopedia drug sensitivity",
        "PRISM drug repurposing cell line screen",
        "cancer cell line panel reproducibility drug screening",
    ],
}

ABSTRACT_MINIMUM = 350


def request_json(url, params):
    query = urllib.parse.urlencode({**params, "tool": TOOL})
    request = urllib.request.Request(f"{url}?{query}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def request_xml(url, params):
    data = urllib.parse.urlencode({**params, "tool": TOOL}).encode()
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return ElementTree.parse(response).getroot()


def search(term, count):
    payload = request_json(ESEARCH, {
        "db": "pubmed", "term": term, "retmax": count, "retmode": "json",
        "sort": "relevance", "field": "", "datetype": "pdat", "mindate": "1999", "maxdate": "2026",
    })
    return payload.get("esearchresult", {}).get("idlist", [])


def text_of(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def abstract_of(article):
    parts = []
    for block in article.iterfind(".//Abstract/AbstractText"):
        label = block.get("Label")
        body = text_of(block)
        if body:
            parts.append(f"{label.title()}: {body}" if label else body)
    return " ".join(parts)


def reference_of(article):
    authors = article.findall(".//AuthorList/Author")
    surnames = [text_of(author.find("LastName")) for author in authors]
    surnames = [name for name in surnames if name]
    if not surnames:
        name = "Anonymous"
    elif len(surnames) == 1:
        name = surnames[0]
    else:
        name = f"{surnames[0]} et al."
    journal = text_of(article.find(".//Journal/ISOAbbreviation")) or text_of(
        article.find(".//Journal/Title")
    )
    year = text_of(article.find(".//JournalIssue/PubDate/Year")) or text_of(
        article.find(".//JournalIssue/PubDate/MedlineDate")
    )[:4]
    return f"{name}, {journal}, {year}".replace(", ,", ",").strip(", "), journal, year


def keywords_of(article):
    terms = [text_of(node) for node in article.iterfind(".//MeshHeadingList//DescriptorName")]
    terms += [text_of(node) for node in article.iterfind(".//KeywordList/Keyword")]
    unique = list(dict.fromkeys(term for term in terms if term))
    return " ".join(unique[:24])


def fetch(pmids):
    records = []
    for start in range(0, len(pmids), 100):
        batch = pmids[start:start + 100]
        root = request_xml(EFETCH, {
            "db": "pubmed", "id": ",".join(batch), "retmode": "xml", "rettype": "abstract",
        })
        for article in root.iterfind(".//PubmedArticle"):
            pmid = text_of(article.find(".//MedlineCitation/PMID"))
            title = text_of(article.find(".//ArticleTitle")).rstrip(".")
            abstract = abstract_of(article)
            if not pmid or not title or len(abstract) < ABSTRACT_MINIMUM:
                continue
            reference, journal, year = reference_of(article)
            records.append({
                "id": f"PMID:{pmid}",
                "title": title,
                "reference": reference,
                "journal": journal,
                "year": year,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "keywords": keywords_of(article),
                "summary": abstract,
                "source": "pubmed",
            })
        print(f"  fetched {len(records)} usable records so far", flush=True)
        time.sleep(0.4)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=170, help="approximate corpus size")
    parser.add_argument("--out", type=Path, default=CORPUS_PATH)
    args = parser.parse_args()

    curated = json.loads(CURATED_PATH.read_text(encoding="utf-8"))
    for entry in curated:
        entry.setdefault("topic", "curated")
        entry["source"] = "curated"
        entry["pinned"] = True

    corpus = {entry["id"]: entry for entry in curated}
    per_query = max(6, round(args.target / sum(len(q) for q in TOPICS.values())) + 4)

    for topic, queries in TOPICS.items():
        for term in queries:
            print(f"[{topic}] {term}", flush=True)
            try:
                pmids = search(term, per_query)
            except OSError as error:
                print(f"  search failed: {error}", flush=True)
                continue
            fresh = [pmid for pmid in pmids if f"PMID:{pmid}" not in corpus]
            if not fresh:
                print("  no new records", flush=True)
                continue
            try:
                records = fetch(fresh)
            except OSError as error:
                print(f"  fetch failed: {error}", flush=True)
                continue
            for record in records:
                record["topic"] = topic
                record["pinned"] = False
                corpus.setdefault(record["id"], record)
            time.sleep(0.4)

    entries = sorted(corpus.values(), key=lambda item: (not item["pinned"], item["id"]))
    args.out.write_text(json.dumps(entries, indent=1, ensure_ascii=False), encoding="utf-8")
    pinned = sum(1 for entry in entries if entry["pinned"])
    print(f"\nWrote {len(entries)} papers to {args.out.name} ({pinned} curated, {len(entries)-pinned} from PubMed).")
    for topic in ["curated", *TOPICS]:
        count = sum(1 for entry in entries if entry.get("topic") == topic)
        print(f"  {topic}: {count}")


if __name__ == "__main__":
    main()
