# Step 1: Install
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "spacy>=3.8", "medspacy"])

# Step 2: Silence debug logs
import logging
logging.getLogger("PyRuSH").setLevel(logging.WARNING)

# Step 3: Load pipeline
import spacy
import medspacy
from medspacy.target_matcher import TargetRule

nlp = medspacy.load()

# Step 4: Define clinical rules
target_matcher = nlp.get_pipe("medspacy_target_matcher")
rules = [
    TargetRule("chest pain",    "PROBLEM"),
    TargetRule("fever",         "PROBLEM"),
    TargetRule("T2DM",          "PROBLEM"),
    TargetRule("diabetes",      "PROBLEM"),
    TargetRule("hypertension",  "PROBLEM"),
    TargetRule("malaria",       "PROBLEM"),
    TargetRule("tuberculosis",  "PROBLEM"),
    TargetRule("TB",            "PROBLEM"),
    TargetRule("HIV",           "PROBLEM"),
    TargetRule("pneumonia",     "PROBLEM"),
    TargetRule("Metformin",     "TREATMENT"),
    TargetRule("Amlodipine",    "TREATMENT"),
    TargetRule("Aspirin",       "TREATMENT"),
    TargetRule("ECG",           "TEST"),
    TargetRule("blood pressure","TEST"),
    TargetRule("chest X-ray",   "TEST"),
]
target_matcher.add(rules)

# Step 5: ICD-10 mapping
ICD10 = {
    "chest pain":    "R07.9",
    "fever":         "R50.9",
    "T2DM":          "E11.9",
    "diabetes":      "E11.9",
    "hypertension":  "I10",
    "malaria":       "B54",
    "tuberculosis":  "A15.9",
    "TB":            "A15.9",
    "HIV":           "B20",
    "pneumonia":     "J18.9",
    "Metformin":     "RxNorm:861007",
    "Amlodipine":    "RxNorm:197361",
    "Aspirin":       "RxNorm:1191",
    "ECG":           "TEST:ECG",
    "blood pressure":"TEST:BP",
    "chest X-ray":   "TEST:CXR",
}

# Step 6: Run on a clinical note
note = """Patient presents with chest pain and fever.
No TB. Hx of T2DM, hypertension and HIV.
BP 158/96 mmHg. Referred for ECG and chest X-ray.
Prescribed Metformin 500mg BD and Amlodipine 5mg OD."""

doc = nlp(note)

# Step 7: Print structured output
print("=" * 65)
print(f"{'STATUS':10} | {'TYPE':12} | {'ENTITY':15} | {'CODE'}")
print("=" * 65)
for ent in doc.ents:
    if ent._.is_negated:
        status = "ABSENT"
    elif ent._.is_historical:
        status = "HISTORICAL"
    elif ent._.is_uncertain:
        status = "UNCERTAIN"
    else:
        status = "PRESENT"
    code = ICD10.get(ent.text, "UNMAPPED")
    print(f"{status:10} | {ent.label_:12} | {ent.text:15} | {code}")
print("=" * 65)
