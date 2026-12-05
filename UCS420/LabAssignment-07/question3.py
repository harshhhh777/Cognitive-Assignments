from nltk.tokenize import RegexpTokenizer, word_tokenize

from starter import TEST_LINES, df

PATTERN = r"""(?x)
    (?:https?://|www\.)\S+?(?=[.,;:!?)]*(?:\s|$))       # URLs (trailing punctuation left out)
  | [\w.+-]+@[\w-]+(?:\.[\w-]+)+                        # email addresses
  | (?:\+\d{1,3}[\s-]?)?\d{5}[\s-]?\d{5}(?!\d)          # phones: +91 98765 43210, +91-98765-43210
  | \d{3,4}-\d{3}-\d{4}(?!\d)                           # phones: 0175-239-3201
  | \d+(?:[.,]\d+)*                                     # numbers, decimals, versions: 95.5, 2.0.1, 1,250
  | (?:[A-Za-z]\.){2,}                                  # abbreviations: p.m.
  | \w+(?:['-]\w+)*                                     # words, contractions (isn't), hyphens (Wi-Fi)
  | \.\.\.                                              # ellipsis
  | [^\w\s]                                             # any other single punctuation mark
"""
_tokenizer = RegexpTokenizer(PATTERN)


def my_tokenize(text):
    return _tokenizer.tokenize(text)


def compare(label, text):
    mine, nltk_toks = my_tokenize(text), word_tokenize(text)
    print(f"\n[{label}] {text}")
    print("  my_tokenize  :", mine)
    print("  word_tokenize:", nltk_toks)
    if mine != nltk_toks:
        print("  only mine    :", [t for t in mine if t not in nltk_toks])
        print("  only nltk    :", [t for t in nltk_toks if t not in mine])
    return mine != nltk_toks


if __name__ == "__main__":
    print("################ TEST_LINES ################")
    for i, line in enumerate(TEST_LINES, 1):
        compare(f"TEST {i}", line)

    print("\n################ TICKETS ################")
    differs = [tid for tid, text in zip(df.Ticket_ID, df.Ticket_Text) if compare(tid, text)]

    print("\n=== Observe ===")
    print(f"  {len(differs)} of {len(df)} tickets are tokenized differently: {differs}")

    print("""
    === Differences explained ===
    1. Contractions: word_tokenize splits "isn't" into 'is' + "n't" and "won't" into 'wo' + "n't",
       following the Penn Treebank convention. my_tokenize keeps "isn't" as one token because the
       word rule allows an apostrophe followed by more letters.
    2. URLs: word_tokenize breaks "https://lms.thapar.edu/help" into 'https', ':' and
       '//lms.thapar.edu/help'. my_tokenize has a URL rule that is tried first, so the whole URL
       is one token and the final '.' is left out as sentence punctuation.
    3. Emails: word_tokenize splits "it.helpdesk@thapar.edu" into 'it.helpdesk', '@', 'thapar.edu'.
       my_tokenize keeps the whole address because its email rule is tried before the word rule.
    4. Phone numbers with spaces: word_tokenize splits on whitespace first, so "+91 98765 43210"
       becomes three tokens. my_tokenize's phone rule allows the spaces, so it stays one token.
       (Hyphenated phones like 0175-239-3201 are kept whole by both.)
    Hyphenated words (state-of-the-art, log-in, Re-installing), decimals/versions (95.5, 2.0.1,
    3.12) and "p.m." are kept whole by both tokenizers.""")
