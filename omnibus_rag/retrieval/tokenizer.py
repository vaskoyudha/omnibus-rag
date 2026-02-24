"""
Indonesian legal text tokenizer with stopword filtering and bigram generation.

Provides a specialized tokenizer for Bahasa Indonesia legal documents that handles
legal abbreviation expansion, Indonesian stopwords, and bigram generation for
common legal phrases.
"""

import re


def tokenize_indonesian(text: str) -> list[str]:
    """
    Enhanced tokenizer for Indonesian legal text.

    Handles:
    - Lowercase
    - Split on whitespace and punctuation
    - Expanded Indonesian stopwords (50+)
    - Legal abbreviation expansion (PT, CV, UU, etc.)
    - Bigram generation for common legal phrases

    For production, consider using Sastrawi or similar.
    """
    # Legal abbreviation expansion
    legal_abbrevs = {
        r'\bpt\b': 'perseroan terbatas',
        r'\bcv\b': 'commanditaire vennootschap',
        r'\buu\b': 'undang undang',
        r'\bpp\b': 'peraturan pemerintah',
        r'\bperpres\b': 'peraturan presiden',
        r'\bperda\b': 'peraturan daerah',
        r'\bphk\b': 'pemutusan hubungan kerja',
        r'\bnib\b': 'nomor induk berusaha',
        r'\bkuhp\b': 'kitab undang hukum pidana',
        r'\bkuhap\b': 'kitab undang hukum acara pidana',
        r'\bkuhper\b': 'kitab undang hukum perdata',
    }

    # Lowercase and expand abbreviations
    text = text.lower()
    for abbrev, expansion in legal_abbrevs.items():
        text = re.sub(abbrev, expansion, text)

    # Extract words
    tokens = re.findall(r'\b[a-zA-Z0-9]+\b', text)

    # Expanded Indonesian stopwords (50+ common function words)
    stopwords = {
        # Original 24
        "dan", "atau", "yang", "di", "ke", "dari", "untuk",
        "dengan", "pada", "ini", "itu", "adalah", "sebagai",
        "dalam", "oleh", "tidak", "akan", "dapat", "telah",
        "tersebut", "bahwa", "jika", "maka", "atas", "setiap",
        # Additional 26 common function words
        "ada", "bagi", "bisa", "hal", "hingga", "jadi", "juga",
        "karena", "kita", "lebih", "lain", "masih", "mereka",
        "oleh", "saat", "sangat", "saya", "se", "suatu", "sudah",
        "tanpa", "tapi", "telah", "tetapi", "untuk", "yaitu",
    }

    # Filter stopwords and short tokens
    filtered_tokens = [t for t in tokens if t not in stopwords and len(t) > 1]

    # Generate bigrams for legal phrases
    bigrams = []
    for i in range(len(filtered_tokens) - 1):
        bigram = f"{filtered_tokens[i]}_{filtered_tokens[i+1]}"
        bigrams.append(bigram)

    # Combine unigrams + bigrams
    return filtered_tokens + bigrams
