import nltk
import pandas as pd
from nltk.corpus import wordnet
from nltk.stem import LancasterStemmer, PorterStemmer, RegexpStemmer, WordNetLemmatizer

from starter import PROCESSED

pd.set_option("display.width", 140)

# unique final tokens
unique_final = sorted({t for p in PROCESSED.values() for t in p["final"]})
print(f"Unique final tokens ({len(unique_final)}):\n{unique_final}\n")

# POS tags taken in context: tag each ticket's full token list, keep the tag of the first occurrence
pos_of = {}
for p in PROCESSED.values():
    for word, tag in nltk.pos_tag(p["tokens"]):
        pos_of.setdefault(word, tag)


def wordnet_pos(tag):
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


# Regexp Stemmer suffix choice:
# six of my words end in -ing: asking, disconnecting, restarting, running, working, re-installing.
# Stripping "ing" turns most of them into their base verb (ask, disconnect, restart, work), so
# 'ing$' is the most useful single rule for this dataset. min=5 stops short words like "ring" or "sing"
# (not in my data, but common in tickets) from being cut.
porter, lancaster = PorterStemmer(), LancasterStemmer()
regexp = RegexpStemmer("ing$", min=5)
lemmatizer = WordNetLemmatizer()

rows = []
for w in unique_final:
    tag = pos_of.get(w, "NN")
    rows.append({
        "Word": w,
        "POS": tag,
        "Porter": porter.stem(w),
        "Lancaster": lancaster.stem(w),
        "Regexp(ing$)": regexp.stem(w),
        "Lemma(POS)": lemmatizer.lemmatize(w, wordnet_pos(tag)),
    })
table = pd.DataFrame(rows)

out_cols = ["Porter", "Lancaster", "Regexp(ing$)", "Lemma(POS)"]
differ = table[table[out_cols].nunique(axis=1) > 1]
print(f"=== Words where the outputs differ ({len(differ)} of {len(table)}) ===")
print(differ.to_string(index=False))

print("""
=== Observe ===
Over-stemming : Lancaster turns 'printer' -> 'print' and 'projector' -> 'project', so the device
                and the verb collapse into one stem; 'unable' -> 'un' and 'several' -> 'sev' lose
                the word completely.
Under-stemming: Regexp(ing$) gives 'running' -> 'runn', which never meets 'run'; it also leaves
                'tried', 'changed' and 're-installing'/'reinstalled' as different forms
                ('re-install' vs 'reinstalled').
POS-aware lemmatization handles these: running/VBG -> 'run', tried/VBN -> 'try',
changed/VBD -> 'change', and nouns like 'printer' and 'projector' stay whole.
(One lemmatizer oddity: WordNet lists 'instal' as a variant spelling, so installed -> 'instal'.)""")
