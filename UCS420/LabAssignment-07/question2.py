import re

from starter import TEST_LINES, df

# a word must not start inside an email/URL (after . @ /) and must not continue into one
START = r"(?<![\w.@/'-])"
END = r"(?![\w'-]|[.@/]\w)"
LONG_WORD = r"(?<![\w.@/])[A-Za-z]{6,}\b" + END       # 6+ letters in a row ("installing" in Re-installing counts)
NUMBER = r"(?<![\w.])\d+(?:[.,]\d+)*"                  # 95.5, 2.0.1, 1,250 stay whole
CAPITALIZED = START + r"[A-Z][A-Za-z]*(?:['-][A-Za-z]+)*" + END
VOWEL_WORD = START + r"[AEIOUaeiou][A-Za-z]*(?:['-][A-Za-z]+)*" + END   # whole word: isn't, of-the-art not split

EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
URL = r"(?:https?://|www\.)\S+?(?=[.,;:!?)]*(?:\s|$))"   # trailing punctuation is not part of the URL
PHONE = r"(?<![\w+])(?:\+\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)|(?<!\w)\d{3,4}-\d{3}-\d{4}(?!\d)"


def extract(text):
    return {
        "long words (>5)": re.findall(LONG_WORD, text),
        "numbers": re.findall(NUMBER, text),
        "capitalized": re.findall(CAPITALIZED, text),
        "vowel words": re.findall(VOWEL_WORD, text),
    }


def mask(text):
    # emails first, so the domain inside an email is never read as a URL
    text = re.sub(EMAIL, "<EMAIL>", text)
    text = re.sub(URL, "<URL>", text)
    text = re.sub(PHONE, "<PHONE>", text)
    return text


for name, lines in [("TEST_LINES", list(enumerate(TEST_LINES, 1))),
                    ("TICKETS", list(zip(df.Ticket_ID, df.Ticket_Text)))]:
    print(f"\n################ {name} ################")
    for tid, text in lines:
        print(f"\n[{tid}] {text}")
        for label, found in extract(text).items():
            print(f"  {label:16}: {found}")
        masked = mask(text)
        if masked != text:
            print(f"  {'re.sub':16}: {masked}")

# totals over all tickets
all_text = " ".join(df.Ticket_Text)
print("\n=== Totals over all tickets ===")
for label, found in extract(all_text).items():
    print(f"  {label:16}: {len(found):3d}  {sorted(set(found))}")

# Observe: capitalized only because they start a sentence
starts = []
for text in df.Ticket_Text:
    for sent in re.split(r"(?<=[.!?])\s+", text):
        m = re.match(CAPITALIZED, sent)
        if m:
            starts.append(m.group())
caps = re.findall(CAPITALIZED, all_text)
mid = [w for w in caps if w not in starts or caps.count(w) > starts.count(w)]
print("\n=== Observe ===")
print(f"  {len(caps)} capitalized words, {len(starts)} of them start a sentence: {starts}")
print(f"  Capitalized for another reason (names/acronyms): {sorted(set(mid))}")
