"""Fetches plain-text introductions of random Wikipedia articles, one per line, for the
end-to-end comparison. Text is CC BY-SA and stays out of the repository (downloads/).

usage: python3 fetch_wikipedia.py <output directory> [requests per language]
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

# RediSearch language name -> Wikipedia code; the last five have no stemmer of their own.
LANGUAGES = {
    "arabic": "ar", "armenian": "hy", "basque": "eu", "catalan": "ca", "danish": "da",
    "dutch": "nl", "english": "en", "finnish": "fi", "french": "fr", "german": "de",
    "greek": "el", "hindi": "hi", "hungarian": "hu", "indonesian": "id", "irish": "ga",
    "italian": "it", "lithuanian": "lt", "nepali": "ne", "norwegian": "no",
    "portuguese": "pt", "romanian": "ro", "russian": "ru", "serbian": "sr",
    "spanish": "es", "swedish": "sv", "tamil": "ta", "turkish": "tr", "yiddish": "yi",
    "other-chinese": "zh", "other-japanese": "ja", "other-korean": "ko",
    "other-hebrew": "he", "other-thai": "th",
}


def fetch(code):
    query = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "random", "grnnamespace": 0,
        "grnlimit": 20, "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": 20,
    })
    request = urllib.request.Request(
        f"https://{code}.wikipedia.org/w/api.php?{query}",
        headers={"User-Agent": "analyser-parity-spike/0.1 (text sample for a tokenizer test)"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        pages = json.load(response).get("query", {}).get("pages", {})
    return [page.get("extract", "") for page in pages.values()]


def fetch_language(directory, rounds, name, code):
    path = f"{directory}/{name}.txt"
    if os.path.exists(path):
        return name, "kept"
    lines = []
    failures = 0
    for _ in range(rounds):
        try:
            for extract in fetch(code):
                # One paragraph per line; the tokenizer test reads lines as documents.
                lines.extend(part for part in extract.split("\n") if part.strip())
        except Exception:  # a failed request only shrinks the sample
            failures += 1
            time.sleep(20)  # most likely a rate limit: back off
        time.sleep(1.5)
    with open(path, "w", encoding="utf-8") as output:
        output.write("\n".join(lines) + "\n")
    return name, len(lines), f"({failures} failed requests)"


def main():
    directory = sys.argv[1]
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    # One request at a time: the API rate-limits parallel clients.
    for name, code in LANGUAGES.items():
        print(*fetch_language(directory, rounds, name, code), flush=True)


if __name__ == "__main__":
    main()
