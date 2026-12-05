"""UCS420 Assignment 10 - Diabetes Care Information Assistant (odd roll number: 1024170035)
Name: Harsh Sonkar

Pipeline:  user query -> NLP preprocessing -> TF-IDF -> intent classifier
           -> rule engine (emergency / low confidence / unsupported / glucose reading / medication safety)
           -> knowledge base + concept graph lookup -> response

Run:   python diabetes_assistant.py          # builds everything, evaluates, runs the 5 required tests
       python diabetes_assistant.py --chat   # interactive chat in the terminal
Colab: open diabetes_assistant_colab.ipynb (widget interface)
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4",
            "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)

ROLL_NO = 1024170035
SEED = 35

# =============================================================================
# 1. Labelled corpus: 72 queries, 6 intents (12 each)
# =============================================================================
CORPUS = {
    "symptoms": [
        "What are the early symptoms of diabetes?",
        "I feel thirsty all the time and urinate a lot, is it diabetes?",
        "Can blurred vision be a sign of high blood sugar?",
        "Why do diabetics feel tired and weak?",
        "What are the warning signs of type 1 diabetes in children?",
        "Is sudden weight loss a symptom of diabetes?",
        "My cuts and wounds heal very slowly, could that be diabetes?",
        "How do I know if I have prediabetes?",
        "Does frequent hunger mean my sugar is high?",
        "What does numbness and tingling in hands indicate for a diabetic?",
        "Why do I get frequent infections and itching with diabetes?",
        "What symptoms show that my sugar has gone low?",
    ],
    "diet": [
        "What foods should a diabetic avoid?",
        "Can I eat rice if I have diabetes?",
        "Which fruits are safe for diabetic patients?",
        "What is a good breakfast for type 2 diabetes?",
        "How many carbohydrates should I eat per meal?",
        "Is sugar free sweetener safe for diabetics?",
        "What is glycemic index and why does it matter for diet?",
        "Can a diabetic person eat sweets on festivals?",
        "Is jaggery or honey better than sugar for diabetics?",
        "Should I follow a low carb diet for diabetes?",
        "Which snacks can I eat between meals?",
        "Are potatoes and bread bad for blood sugar?",
    ],
    "medication": [
        "How does metformin work?",
        "What are the side effects of metformin?",
        "When should I take my insulin injection?",
        "What is the difference between short acting and long acting insulin?",
        "How should insulin be stored?",
        "What happens if I miss a dose of my diabetes tablet?",
        "Can I take my diabetes medicine on an empty stomach?",
        "Where on the body should I inject insulin?",
        "Which tablets are prescribed for type 2 diabetes?",
        "Does metformin cause vitamin B12 deficiency?",
        "Can I take painkillers along with my diabetes pills?",
        "How do insulin pens and syringes differ?",
    ],
    "monitoring": [
        "What is a normal blood sugar level?",
        "How often should I check my blood glucose?",
        "What is HbA1c and what should my target be?",
        "What is the best time to test fasting blood sugar?",
        "How do I use a glucometer correctly?",
        "What should my sugar level be two hours after eating?",
        "Is a continuous glucose monitor better than finger prick tests?",
        "How often should I get my HbA1c test done?",
        "Why is my morning sugar reading higher than at night?",
        "Should I record my glucose readings in a diary?",
        "What is the difference between fasting and random blood sugar test?",
        "How accurate are home glucometers compared to lab tests?",
    ],
    "exercise": [
        "What exercise is good for diabetes?",
        "How much should a diabetic walk every day?",
        "Can yoga help control blood sugar?",
        "Is it safe to go to the gym with type 1 diabetes?",
        "Should I eat something before exercising if I take insulin?",
        "How does losing weight help diabetes?",
        "Does lack of sleep and stress affect blood sugar?",
        "Can I reverse type 2 diabetes with lifestyle changes?",
        "Is running or cycling better for diabetics?",
        "Can strength training and weight lifting lower sugar?",
        "What physical activity is safe for elderly diabetic patients?",
        "Does sitting for long hours raise the risk of diabetes?",
    ],
    "complications": [
        "What are the long term complications of diabetes?",
        "How does diabetes damage the kidneys?",
        "Why should diabetics take care of their feet?",
        "Can diabetes cause eye problems or blindness?",
        "What is diabetic neuropathy?",
        "How can I prevent diabetes complications?",
        "Does diabetes increase the risk of heart disease?",
        "What is diabetic ketoacidosis and how is it prevented?",
        "Why do diabetic foot ulcers not heal?",
        "What eye test should a diabetic get every year?",
        "Can diabetes lead to kidney failure and dialysis?",
        "Does diabetes affect the nerves in my legs?",
    ],
}
corpus_df = pd.DataFrame([(q, intent) for intent, qs in CORPUS.items() for q in qs], columns=["query", "intent"])

# =============================================================================
# 2. Hierarchical taxonomy: 4 major categories, >= 2 subcategories each
# =============================================================================
TAXONOMY = {
    "Diabetes Care": {
        "Understanding Diabetes": {
            "Types": ["Type 1", "Type 2", "Gestational", "Prediabetes"],
            "Symptoms": ["Classic symptoms", "Early warning signs"],
        },
        "Management": {
            "Diet & Nutrition": ["Carbohydrate counting", "Glycemic index", "Meal planning"],
            "Medication": ["Oral medicines (Metformin)", "Insulin therapy"],
            "Physical Activity": ["Aerobic exercise", "Yoga & stress", "Weight management"],
        },
        "Monitoring": {
            "Blood Glucose Testing": ["Fasting", "Post-meal", "CGM"],
            "Long-term Markers": ["HbA1c", "Kidney & eye check-ups"],
        },
        "Complications": {
            "Acute": ["Hypoglycemia", "Diabetic ketoacidosis"],
            "Chronic": ["Neuropathy", "Retinopathy", "Nephropathy", "Heart disease", "Foot ulcers"],
        },
    }
}
INTENT_TO_TAXONOMY = {
    "symptoms": "Understanding Diabetes > Symptoms",
    "diet": "Management > Diet & Nutrition",
    "medication": "Management > Medication",
    "exercise": "Management > Physical Activity",
    "monitoring": "Monitoring > Blood Glucose Testing / Long-term Markers",
    "complications": "Complications > Acute / Chronic",
}

# =============================================================================
# 3. Domain concepts (12) and relationships (14)
# =============================================================================
CONCEPTS = {
    "Diabetes": ["diabetes", "diabetic", "prediabetes"],
    "Insulin": ["insulin"],
    "Blood Glucose": ["blood sugar", "glucose", "sugar level", "sugar"],
    "HbA1c": ["hba1c", "a1c"],
    "Hypoglycemia": ["hypoglycemia", "low sugar", "hypo"],
    "Hyperglycemia": ["hyperglycemia", "high sugar", "high blood sugar"],
    "Metformin": ["metformin"],
    "Carbohydrates": ["carbohydrate", "carbs", "rice", "sugar free", "sweets", "fruit"],
    "Exercise": ["exercise", "walk", "yoga", "gym", "workout"],
    "Neuropathy": ["neuropathy", "nerve", "numbness", "feet", "foot"],
    "Retinopathy": ["retinopathy", "eye", "vision", "blindness"],
    "Ketoacidosis": ["ketoacidosis", "dka", "ketones"],
}
RELATIONS = [
    ("Diabetes", "is_characterised_by", "Hyperglycemia"),
    ("Insulin", "lowers", "Blood Glucose"),
    ("Metformin", "lowers", "Blood Glucose"),
    ("Metformin", "treats", "Diabetes"),
    ("Insulin", "treats", "Diabetes"),
    ("Carbohydrates", "raise", "Blood Glucose"),
    ("Exercise", "improves_sensitivity_to", "Insulin"),
    ("Exercise", "lowers", "Blood Glucose"),
    ("HbA1c", "measures_average_of", "Blood Glucose"),
    ("Insulin", "overdose_can_cause", "Hypoglycemia"),
    ("Hyperglycemia", "over_years_causes", "Neuropathy"),
    ("Hyperglycemia", "over_years_causes", "Retinopathy"),
    ("Ketoacidosis", "is_acute_complication_of", "Diabetes"),
    ("Insulin", "deficiency_leads_to", "Ketoacidosis"),
]

# =============================================================================
# 4. Preprocessing: lowercase, tokenize, stopword removal, POS-aware lemmatization
# =============================================================================
STOP = set(stopwords.words("english")) - {"not", "no", "after", "before", "over", "under"}
LEMMATIZER = WordNetLemmatizer()


def _wn_pos(tag):
    return {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}.get(tag[0], wordnet.NOUN)


# domain synonym normalisation, so differently worded queries map onto the corpus vocabulary
SYNONYMS = {
    r"sugar patients?|diabetes patients?|people with diabetes": "diabetic",
    r"eatables|food items|foods|meals?": "food",
    r"mangoes|mango|apples?|bananas?|grapes": "fruit",
    r"pills?|tablets?|medicines?|drugs?|medication": "medicine",
    r"blood glucose|glucose level|sugar level|blood sugar": "blood sugar",
    r"workout|walking|jogging|physical activity": "exercise",
    r"stay away from|keep away from|should not eat|avoid eating": "avoid",
    r"check(ing)?|measur(e|ing)|test(ing)?": "test",
}


def normalise(text):
    text = text.lower()
    for pattern, repl in SYNONYMS.items():
        text = re.sub(rf"\b(?:{pattern})\b", repl, text)
    return text


def preprocess(text):
    tokens = word_tokenize(normalise(text))
    tokens = [t for t in tokens if re.fullmatch(r"[a-z0-9]+", t) and t not in STOP]
    return " ".join(LEMMATIZER.lemmatize(t, _wn_pos(tag)) for t, tag in nltk.pos_tag(tokens))


# =============================================================================
# 5 + 6. TF-IDF + Logistic Regression, evaluation
# =============================================================================
def make_model():
    # word uni/bi-grams + character n-grams (char n-grams help with spelling variants on a small corpus)
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
    ])
    return Pipeline([
        ("tfidf", features),
        ("clf", LogisticRegression(C=20, max_iter=3000, random_state=SEED)),
    ])


def evaluate(show=True):
    X = corpus_df["query"].map(preprocess)
    y = corpus_df["intent"]
    labels = list(CORPUS)

    # hold-out test split (25%, stratified -> 3 queries per intent)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
    model = make_model().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    acc = accuracy_score(y_te, pred)
    p, r, f, _ = precision_recall_fscore_support(y_te, pred, average="macro", zero_division=0)

    # 4-fold cross-validation on the whole corpus (more reliable than one small split)
    cv_pred = cross_val_predict(make_model(), X, y, cv=StratifiedKFold(4, shuffle=True, random_state=SEED))
    cv_acc = accuracy_score(y, cv_pred)

    if show:
        print(f"=== Hold-out test set ({len(y_te)} queries) ===")
        print(f"Accuracy {acc:.3f} | Precision {p:.3f} | Recall {r:.3f} | F1 {f:.3f} (macro)")
        print(classification_report(y_te, pred, labels=labels, zero_division=0))
        print("Confusion matrix (rows = true, cols = predicted):")
        print(pd.DataFrame(confusion_matrix(y_te, pred, labels=labels), index=labels, columns=labels))
        print(f"\n=== 4-fold cross-validation ({len(y)} queries) ===\nAccuracy {cv_acc:.3f}")
        print(classification_report(y, cv_pred, labels=labels, zero_division=0))
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(confusion_matrix(y, cv_pred, labels=labels), display_labels=labels).plot(
            ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
        ax.set_title("Intent classifier - 4-fold CV confusion matrix")
        fig.tight_layout()
        fig.savefig("confusion_matrix.png", dpi=120)
        print("Saved confusion_matrix.png")

    final_model = make_model().fit(X, y)  # deploy on all data
    return final_model, {"accuracy": acc, "precision": p, "recall": r, "f1": f, "cv_accuracy": cv_acc}


# =============================================================================
# 7. Knowledge base (general information only, not a substitute for a doctor)
# =============================================================================
KB = {
    "symptoms": [
        "Common symptoms of diabetes are frequent urination, excessive thirst, increased hunger, "
        "unexplained weight loss, tiredness, blurred vision and slow-healing cuts or infections.",
        "Type 1 symptoms often appear quickly (days to weeks); type 2 symptoms develop slowly and many "
        "people have none at first, so regular screening matters.",
        "Prediabetes usually has no symptoms. A fasting glucose of 100-125 mg/dL or HbA1c of 5.7-6.4% "
        "suggests prediabetes. A doctor confirms the diagnosis with blood tests.",
    ],
    "diet": [
        "Build meals with the plate method: half non-starchy vegetables, a quarter lean protein and a "
        "quarter whole-grain or high-fibre carbohydrates.",
        "Avoid or limit sugary drinks, sweets, white rice/bread and fried foods. Prefer low glycemic index foods "
        "(oats, millets, pulses, most whole fruits) that raise blood sugar slowly.",
        "Rice and sweets are not banned - keep portions small, pair them with protein/fibre and count "
        "them in your total carbohydrates. A dietitian can set a personal carb target.",
    ],
    "medication": [
        "Metformin lowers the liver's glucose production and improves insulin sensitivity. It is usually "
        "taken with meals; stomach upset is a common early side effect.",
        "Insulin types differ by speed: rapid/short-acting insulin covers meals, long-acting insulin "
        "provides a steady background level. Inject into the abdomen, thigh or upper arm and rotate sites.",
        "Store unopened insulin in the fridge (not the freezer); the pen in use can stay at room "
        "temperature for about a month. Never change or skip doses without asking your doctor.",
    ],
    "monitoring": [
        "General targets for many adults: fasting 80-130 mg/dL and below 180 mg/dL two hours after "
        "meals. Your doctor may set different targets for you.",
        "HbA1c shows your average blood sugar over about 3 months. A common target is below 7%; it is "
        "usually tested every 3-6 months.",
        "Wash and dry your hands before a finger-prick test, use the side of the fingertip and log "
        "readings with the time and meal. A CGM gives continuous readings and trend alerts.",
    ],
    "exercise": [
        "Aim for about 150 minutes of moderate activity a week (for example a 30-minute brisk walk on "
        "5 days) plus muscle-strengthening exercise twice a week.",
        "Exercise makes muscles use glucose and improves insulin sensitivity. Losing 5-7% of body weight "
        "can greatly improve type 2 diabetes control.",
        "If you take insulin or sulfonylureas, check your sugar before exercise and keep a quick sugar "
        "source with you to prevent hypoglycemia. Good sleep and stress control also help.",
    ],
    "complications": [
        "Long-term high blood sugar can damage nerves (neuropathy), eyes (retinopathy), kidneys "
        "(nephropathy), the heart and blood vessels.",
        "Check your feet daily for cuts, blisters or numbness, wear well-fitting footwear and get a yearly "
        "eye exam and kidney (urine albumin) test.",
        "Diabetic ketoacidosis is a dangerous build-up of ketones, mostly in type 1. Signs include "
        "vomiting, deep breathing and fruity breath - it needs urgent medical care.",
    ],
}
INTENT_KEYWORDS = {  # used to pick the most relevant KB entry for a query
    i: set(preprocess(" ".join(qs)).split()) for i, qs in CORPUS.items()
}
DISCLAIMER = "(General information only - please consult your doctor for personal medical advice.)"

# =============================================================================
# 8. Rule engine
# =============================================================================
EMERGENCY_PATTERNS = [
    r"unconscious", r"faint", r"passed out", r"seizure", r"fit\b", r"chest pain", r"can'?t breathe",
    r"difficulty breathing", r"breathless", r"confus", r"fruity breath", r"vomit", r"not waking",
    r"collapsed", r"slurred speech", r"stroke", r"heart attack",
]
OUT_OF_DOMAIN = [
    r"cancer", r"covid", r"corona", r"malaria", r"dengue", r"tuberculosis", r"\btb\b", r"asthma",
    r"pregnan(?!cy diabetes)", r"migraine", r"tooth", r"dental", r"skin rash", r"acne", r"fracture",
    r"depression", r"thyroid", r"hair (loss|fall)", r"cold and cough", r"fever",
]
DOSE_CHANGE = r"(double|increase|reduce|decrease|stop|skip|quit|change)\b.*\b(dose|insulin|metformin|medicine|tablet|medication)"
CONFIDENCE_THRESHOLD = 0.50


def find_glucose_value(text):
    m = re.search(r"(\d{2,3})\s*(mg\s*/?\s*dl)?", text.lower())
    if m and re.search(r"sugar|glucose|reading|level|mg", text.lower()):
        return int(m.group(1))
    return None


def find_concepts(text):
    t = text.lower()
    return [c for c, words in CONCEPTS.items() if any(re.search(rf"\b{re.escape(w)}\b", t) for w in words)]


def related_facts(concepts):
    return [f"{a} --{rel}--> {b}" for a, rel, b in RELATIONS if a in concepts or b in concepts]


# =============================================================================
# 9. Integrated assistant
# =============================================================================
class DiabetesCareAssistant:
    def __init__(self, model):
        self.model = model
        self.vocab = set(model.named_steps["tfidf"].transformer_list[0][1].vocabulary_)
        self.domain_words = {w for words in CONCEPTS.values() for w in words}

    def classify(self, query):
        probs = self.model.predict_proba([preprocess(query)])[0]
        order = np.argsort(probs)[::-1]
        classes = self.model.classes_
        return [(classes[i], float(probs[i])) for i in order]

    def retrieve(self, intent, query):
        q = set(preprocess(query).split())
        # pick the KB entry that shares the most lemmas with the query
        scored = [(len(q & set(preprocess(entry).split())), entry) for entry in KB[intent]]
        best = max(scored, key=lambda s: s[0])
        return best[1] if best[0] > 0 else KB[intent][0]

    def respond(self, query):
        q = query.strip()
        ql = q.lower()
        result = {"query": q, "rule": None, "intent": None, "confidence": None, "concepts": find_concepts(q)}

        # Rule 1 - emergency escalation (checked first, overrides everything)
        glucose = find_glucose_value(q)
        if any(re.search(p, ql) for p in EMERGENCY_PATTERNS) or (glucose is not None and (glucose < 54 or glucose > 400)):
            result["rule"] = "R1 emergency escalation"
            result["response"] = ("EMERGENCY: This may be a medical emergency. Call 108 / 112 or go to the nearest "
                                  "hospital now. If the person is conscious and sugar is low, give 15 g of fast sugar "
                                  "(glucose tablets, juice). Do not give food or drink to an unconscious person.")
            return result

        # Rule 2 - unsupported (out-of-domain) healthcare query
        tokens = set(preprocess(q).split())
        in_domain = bool(result["concepts"]) or bool(tokens & self.vocab - {"take", "eat", "safe", "help", "good"})
        if any(re.search(p, ql) for p in OUT_OF_DOMAIN) or not in_domain:
            result["rule"] = "R2 unsupported query"
            result["response"] = ("Sorry, I can only help with diabetes care (symptoms, diet, medication, "
                                  "monitoring, exercise and complications). Please consult a doctor for this question.")
            return result

        # Rule 3 - medication safety: never advise changing a dose
        if re.search(DOSE_CHANGE, ql):
            result["rule"] = "R3 medication safety"
            result["intent"] = "medication"
            result["response"] = ("Please don't change, skip or stop your diabetes medicine on your own. "
                                  "Talk to your doctor first - sudden changes can cause very high or very low sugar. "
                                  "If you missed a dose, check the leaflet or ask your pharmacist instead of doubling up.")
            return result

        ranked = self.classify(q)
        intent, conf = ranked[0]
        result["intent"], result["confidence"] = intent, round(conf, 3)

        # Rule 4 - interpret a blood sugar reading
        if glucose is not None:
            result["rule"] = "R4 glucose reading interpretation"
            if glucose < 70:
                msg = (f"{glucose} mg/dL is LOW (hypoglycemia). Take 15 g of fast-acting sugar, recheck in 15 "
                       "minutes and repeat if still below 70.")
            elif glucose <= 130:
                msg = f"{glucose} mg/dL is within the usual fasting target range (80-130 mg/dL)."
            elif glucose <= 180:
                msg = f"{glucose} mg/dL is fine after a meal (target below 180) but high if fasting."
            elif glucose <= 250:
                msg = f"{glucose} mg/dL is HIGH. Drink water, follow your plan and recheck; tell your doctor if it stays high."
            else:
                msg = (f"{glucose} mg/dL is VERY HIGH. Check for ketones if you have type 1 and contact your "
                       "doctor today.")
            result["response"] = f"{msg} {DISCLAIMER}"
            return result

        # Rule 5 - low-confidence handling: ask the user to clarify
        if conf < CONFIDENCE_THRESHOLD:
            result["rule"] = "R5 low-confidence clarification"
            options = " or ".join(i for i, _ in ranked[:2])
            result["response"] = (f"I'm not sure what you mean (best guess: {intent}, {conf:.0%}). "
                                  f"Is your question about {options}? Please rephrase with a bit more detail.")
            return result

        # Normal path: knowledge retrieval + concept graph reasoning
        result["rule"] = "R6 answer from knowledge base"
        answer = self.retrieve(intent, q)
        facts = related_facts(result["concepts"])
        result["response"] = answer + (f"\nRelated: {'; '.join(facts[:3])}" if facts else "") + f"\n{DISCLAIMER}"
        result["topic"] = INTENT_TO_TAXONOMY[intent]
        return result


def show(result):
    print(f"\nUser: {result['query']}")
    meta = f"rule={result['rule']}"
    if result["intent"]:
        meta += f" | intent={result['intent']}"
    if result["confidence"] is not None:
        meta += f" | confidence={result['confidence']:.2f}"
    if result["concepts"]:
        meta += f" | concepts={result['concepts']}"
    print(f"  [{meta}]")
    print("Assistant:", result["response"])


def print_knowledge_structures():
    print("=== 1. Corpus ===")
    print(corpus_df.intent.value_counts().to_string(), f"\nTotal queries: {len(corpus_df)}")

    print("\n=== 2. Taxonomy ===")

    def walk(node, depth=0):
        for k, v in node.items():
            print("  " * depth + "- " + k)
            if isinstance(v, dict):
                walk(v, depth + 1)
            else:
                for leaf in v:
                    print("  " * (depth + 1) + "- " + leaf)
    walk(TAXONOMY)

    print(f"\n=== 3. Concepts ({len(CONCEPTS)}) and relationships ({len(RELATIONS)}) ===")
    print("Concepts:", ", ".join(CONCEPTS))
    for a, rel, b in RELATIONS:
        print(f"  {a} --{rel}--> {b}")

    print("\n=== 4. Preprocessing example ===")
    sample = "What are the side effects of Metformin tablets when I'm walking daily?"
    print("  Input :", sample)
    print("  Output:", preprocess(sample))


TEST_QUERIES = [
    # 1. one query per intent
    ("intent: symptoms", "I am always thirsty and pass urine often. Could it be diabetes?"),
    ("intent: diet", "Is it okay for a diabetic to eat mangoes and other fruit?"),
    ("intent: medication", "What are common side effects of metformin tablets?"),
    ("intent: monitoring", "What should my HbA1c target be?"),
    ("intent: exercise", "How many minutes of walking per day help control sugar?"),
    ("intent: complications", "How does diabetes affect my eyes and kidneys?"),
    # 2. differently worded query
    ("reworded", "Which eatables must sugar patients stay away from?"),
    # 3. unsupported healthcare query
    ("unsupported", "What is the treatment for dengue fever?"),
    # 4. low-confidence query
    ("low confidence", "Tell me more about diabetes"),
    # 5. emergency
    ("emergency", "My father is diabetic, he is sweating, confused and just fainted"),
    # extra rule checks
    ("glucose reading", "My fasting sugar reading is 65 mg/dl"),
    ("medication safety", "Can I double my insulin dose tonight?"),
]


def build_assistant(show_eval=False):
    model, _ = evaluate(show=show_eval)
    return DiabetesCareAssistant(model)


if __name__ == "__main__":
    print_knowledge_structures()
    print("\n=== 5 + 6. Training and evaluation ===")
    bot = build_assistant(show_eval=True)

    if "--chat" in sys.argv:
        print("\nDiabetes Care Assistant - type 'quit' to exit")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"quit", "exit", "bye"}:
                break
            if q:
                show(bot.respond(q))
    else:
        print("\n=== 9 + 10. Assistant test queries ===")
        for label, q in TEST_QUERIES:
            print(f"\n----- Test: {label} -----", end="")
            show(bot.respond(q))
