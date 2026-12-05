from collections import defaultdict

from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

from question3 import my_tokenize
from starter import PROCESSED, df, is_punct

porter = PorterStemmer()
lemmatizer = WordNetLemmatizer()

s1 = [w for p in PROCESSED.values() for w in p["tokens"]]
s2 = [w for w in s1 if not is_punct(w)]
s3 = [w for p in PROCESSED.values() for w in p["final"]]
s4 = [porter.stem(w) for w in s3]
ttr = {n: len(set(s)) / len(s) for n, s in [("S1", s1), ("S2", s2), ("S3", s3), ("S4", s4)]}

merged = defaultdict(set)
for w in set(s3):
    merged[porter.stem(w)].add(w)
merged = {k: sorted(v) for k, v in merged.items() if len(v) > 1}

print("\n\n################ Q6. Interpretation ################")

print(f"""
(a) Why does TTR change from S1 to S4?
    S1 {ttr['S1']:.3f} -> S2 {ttr['S2']:.3f} -> S3 {ttr['S3']:.3f} -> S4 {ttr['S4']:.3f}
    TTR = unique / total. S1 is full of repeated tokens: '.' alone appears {s1.count('.')} times and
    'the' {s1.count('the')} times, so the ratio is low. Removing punctuation (S2) and then stopwords (S3)
    throws away mostly these high-frequency repeats, so the total falls much faster than the
    number of unique words and TTR rises. Porter stemming (S4) keeps the same total but merges
    forms into one stem ({merged}), so the unique count drops and TTR falls slightly.
    In my small dataset only one pair merges, because most words appear in a single form.""")

text = df.loc[df.Ticket_ID == "T02", "Ticket_Text"].item()
print(f"""
(b) word_tokenize vs my_tokenize on T02: "{text}"
    word_tokenize: {word_tokenize(text)}
    my_tokenize  : {my_tokenize(text)}
    word_tokenize treats ':' as punctuation and splits the URL into 'https', ':' and a leftover
    '//lms.thapar.edu/help'. my_tokenize matches the whole URL with a dedicated rule before the
    word and punctuation rules, so the URL stays one meaningful token (it can later be replaced
    by <URL>). The same happens with contractions: "didn't" (T04) is 'did' + "n't" in
    word_tokenize but a single token in my_tokenize.""")

print(f"""
(c) Undesirable stemming result
    Porter: 'computer' -> '{porter.stem("computer")}', 'several' -> '{porter.stem("several")}', 'slowly' -> '{porter.stem("slowly")}'.
    'sever' is a different English word (to cut), so 'several' now looks like 'sever'/'severe',
    and 'slowli' is not a word at all. Lancaster is worse: 'unable' -> 'un', 'printer' -> 'print'
    (the device becomes the same token as the verb).""")

print(f"""
(d) POS-aware lemmatization preserving meaning
    'tried' (VBN): Porter -> '{porter.stem("tried")}', lemmatizer(pos='v') -> '{lemmatizer.lemmatize("tried", "v")}'
    'changed' (VBD): Porter -> '{porter.stem("changed")}', lemmatizer(pos='v') -> '{lemmatizer.lemmatize("changed", "v")}'
    The lemmatizer returns real dictionary verbs ('try', 'change') because it knows from the POS
    tag that these are verbs. Porter only chops suffixes, giving 'tri' and 'chang'. Without the POS
    tag the lemmatizer assumes a noun and would leave 'tried' unchanged: '{lemmatizer.lemmatize("tried")}'.""")
