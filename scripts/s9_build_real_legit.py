"""Build a test set of real, non-scam text in five languages for false-alarm evaluation.

Usage: python build_real_legit.py [--per-language 500] [--seed 42] [--out legit_test.csv]
Needs: requests, beautifulsoup4
Never train on the output. News text is copyrighted: share this script and the URLs, not the text.
"""
import argparse
import collections
import csv
import hashlib
import random
import re
import sys
import time
import unicodedata

import requests
from bs4 import BeautifulSoup

UA = {'User-Agent': 'academic-research-bot/1.0'}
MIN_CHARS, MAX_CHARS, MIN_WORDS, PER_DOC = 40, 200, 6, 5
PER_BLOCK = 25  # sentences taken from each block of 100 neighbouring corpus rows
NEWS = {
    'Nagamese': ('https://nagamesekhobor.com', 'Nagamese Khobor'),
    'Khasi': ('https://mawphor.com', 'Mawphor'),
    'Nepali': ('https://www.onlinekhabar.com', 'Online Khabar'),
}
CORPORA = {
    'Mizo': ('MWirelabs/mizo-language-corpus-4M', 'CC BY 4.0'),
    'Romanised Meiteilon': ('MWirelabs/meitei-monolingual-corpus', 'CC BY-SA 4.0'),
}

# Bengali-script Meiteilon to informal Latin spelling. Approximate: needs a native-speaker check.
CONSONANTS = dict(zip(
    'কখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহৱৰ',
    ['k', 'kh', 'g', 'gh', 'ng', 'ch', 'ch', 'j', 'jh', 'n', 't', 'th', 'd', 'dh', 'n', 't', 'th', 'd', 'dh',
     'n', 'p', 'ph', 'b', 'bh', 'm', 'y', 'r', 'l', 'sh', 'sh', 's', 'h', 'w', 'r']))
CONSONANTS['ৎ'] = 't'  # khanda ta
# ya, dda and ddha with a nukta; NFC keeps these as two code points
NUKTA_LETTERS = {'য': 'y', 'ড': 'r', 'ঢ': 'rh'}
VOWELS = dict(zip('অআইঈউঊঋএঐওঔ', ['a', 'a', 'i', 'i', 'u', 'u', 'ri', 'e', 'ei', 'o', 'ou']))
SIGNS = dict(zip('ািীুূৃেৈোৌ', ['a', 'i', 'i', 'u', 'u', 'ri', 'e', 'ei', 'o', 'ou']))
MARKS = {'ং': 'ng', 'ঁ': 'n', 'ঃ': 'h', '।': '.'}
DIGITS = dict(zip('০১২৩৪৫৬৭৮৯', '0123456789'))
VIRAMA, NUKTA = '্', '়'


def romanise(text):
    units = re.findall('[যডঢ]়|.', unicodedata.normalize('NFC', text), flags=re.S)
    out = []
    for i, ch in enumerate(units):
        nxt = units[i + 1][0] if i + 1 < len(units) else ' '
        if len(ch) == 2:
            out.append(NUKTA_LETTERS[ch[0]])
        elif ch in CONSONANTS:
            out.append(CONSONANTS[ch])
        else:
            if ch in VOWELS or ch in SIGNS or ch in MARKS or ch in DIGITS:
                out.append({**VOWELS, **SIGNS, **MARKS, **DIGITS}[ch])
            elif ch not in (VIRAMA, NUKTA, '‌', '‍'):
                out.append(ch)
            continue
        # inherent vowel: only when another Bengali letter follows inside the same word
        if ch != 'ৎ' and nxt not in SIGNS and nxt not in DIGITS and nxt != VIRAMA and 'ঀ' <= nxt <= '৽':
            out.append('a')
    return ''.join(out)


NUMBER = r'\d[\d,]*(?:\.\d+)?'
UNIT = r'(?:\s?(?:lakhs?|crores?|thousand|million|billion|लाख|करोड|अर्ब|हजार))?'
CURRENCY = r'(?:₹|Rs\.?|INR|NPR|रु\.?|रू\.?|T\.|\$)'
MASKS = [
    (r'(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|in|org|net|co|np)\b(?:/\S*)?', '<URL>'),
    (r'\b[\w.+-]+@[\w-]+\.[\w.]+', '<EMAIL>'),
    (r'\b[\w.-]{2,}@[a-zA-Z]{2,}\b', '<UPI_ID>'),
    (r'(?<!\d)(?:\+?(?:91|977)[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)', '<PHONE>'),
    (r'(?<!\d)\d{9,18}(?!\d)', '<ACCT>'),
    (rf'(?<![A-Za-z]){CURRENCY}\s?{NUMBER}{UNIT}|{NUMBER}{UNIT}\s?(?:रुपैयाँ|rupees?|taka|tyngka)', '<AMOUNT>'),
]


def mask(text):
    for pattern, tag in MASKS:
        text = re.sub(pattern, tag, text, flags=re.I)
    return text


def sentences(text):
    # do not split after the currency abbreviations T. (tyngka), Rs. and रु.
    for s in re.split(r'(?<=[.?!।])(?<!\bT\.)(?<!\bRs\.)(?<!रु\.)\s+', ' '.join(text.split())):
        if MIN_CHARS <= len(s) <= MAX_CHARS and len(s.split()) >= MIN_WORDS:
            yield s


def script_ok(language, s):
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    block = {'Nepali': ('ऀ', 'ॿ'), 'Romanised Meiteilon': ('ঀ', '৿')}.get(language)
    if block:
        return sum(block[0] <= c <= block[1] for c in letters) / len(letters) > 0.8
    return sum(c < 'ɐ' for c in letters) / len(letters) > 0.95


def get(url, params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=90)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(10 * (attempt + 1))


def from_news(language, want):
    site, name = NEWS[language]
    for page in range(1, 80):
        posts = get(site + '/wp-json/wp/v2/posts', {'per_page': 50, 'page': page, '_fields': 'link,content'})
        for p in posts:
            soup = BeautifulSoup(p['content']['rendered'], 'html.parser')
            body = ' '.join(x.get_text(' ') for x in soup.find_all('p'))
            yield p['link'], name, 'publisher copyright', list(sentences(body))
        print(f'  {language}: page {page}', file=sys.stderr, flush=True)
        time.sleep(1)


def from_corpus(language, want, rng):
    dataset, licence = CORPORA[language]
    api = 'https://datasets-server.huggingface.co/rows'
    query = {'dataset': dataset, 'config': 'default', 'split': 'train'}
    total = get(api, {**query, 'offset': 0, 'length': 1})['num_rows_total']
    for n, offset in enumerate(rng.sample(range(total // 100), 300)):
        rows = get(api, {**query, 'offset': offset * 100, 'length': 100})['rows']
        for r in rows:
            found = list(sentences(r['row']['text']))
            if found:
                yield f'https://huggingface.co/datasets/{dataset}#row={r["row_idx"]}', dataset, licence, found[:1]
        print(f'  {language}: block {n + 1}', file=sys.stderr, flush=True)
        time.sleep(1)


def collect(language, want, seed):
    rng = random.Random(f'{seed}-{language}')
    is_news = language in NEWS
    docs = from_news(language, want) if is_news else from_corpus(language, want, rng)
    # corpus rows next to each other are related, so take only a few from each block of 100
    per_block = collections.Counter()
    rows, seen = [], set()
    for url, source, licence, found in docs:
        found = [s for s in found if script_ok(language, s)]
        rng.shuffle(found)
        block = None if is_news else int(url.rsplit('=', 1)[1]) // 100
        for s in found[:PER_DOC]:
            if block is not None and per_block[block] >= PER_BLOCK:
                break
            text = romanise(s) if language == 'Romanised Meiteilon' else s
            key = ' '.join(text.lower().split())
            if key in seen:
                continue
            seen.add(key)
            per_block[block] += 1
            rows.append({'language': language, 'label': 'legit', 'text': mask(text), 'raw_text': text,
                         'original_script_text': s if text != s else '', 'source': source,
                         'source_url': url, 'licence': licence})
            if len(rows) == want:
                return rows
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-language', type=int, default=500)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', default='legit_test.csv')
    ap.add_argument('--languages', nargs='+', default=['Nagamese', 'Khasi', 'Nepali', 'Mizo', 'Romanised Meiteilon'])
    ap.add_argument('--append', action='store_true', help='keep the rows already in --out')
    args = ap.parse_args()
    rows = []
    if args.append:
        with open(args.out, encoding='utf-8-sig', newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['language'] not in args.languages]
    for language in args.languages:
        try:
            found = collect(language, args.per_language, args.seed)
        except (requests.RequestException, ValueError) as e:
            print(f'{language}: failed: {e}', file=sys.stderr)
            continue
        print(f'{language}: {len(found)} sentences', flush=True)
        rows += found
        fields = ['id', 'language', 'label', 'text', 'raw_text', 'original_script_text', 'source', 'source_url', 'licence']
        with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            for row in rows:
                row['id'] = 'LEGIT_' + hashlib.sha1(row['raw_text'].encode()).hexdigest()[:10]
                w.writerow(row)
    print(f'{len(rows)} rows -> {args.out}')


if __name__ == '__main__':
    main()
