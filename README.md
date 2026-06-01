# Clinical NLP Pipeline

A rule-based clinical NLP pipeline built with Python, spaCy and medspaCy.
It reads free-text clinical notes and extracts structured, coded medical information.

## What it does

- Detects clinical entities: diagnoses, medications and tests
- Classifies each entity as PRESENT, ABSENT, HISTORICAL or UNCERTAIN
- Maps entities to ICD-10 and RxNorm codes
- Handles clinical negation ("No fever") and history ("Hx of hypertension")

## Example input

```
Patient presents with chest pain and fever.
No TB. Hx of T2DM, hypertension and HIV.
Prescribed Metformin 500mg BD and Amlodipine 5mg OD.
Referred for ECG and chest X-ray.
```

## Example output

```
STATUS     | TYPE         | ENTITY          | CODE
PRESENT    | PROBLEM      | chest pain      | R07.9
PRESENT    | PROBLEM      | fever           | R50.9
ABSENT     | PROBLEM      | TB              | A15.9
HISTORICAL | PROBLEM      | T2DM            | E11.9
HISTORICAL | PROBLEM      | hypertension    | I10
HISTORICAL | PROBLEM      | HIV             | B20
PRESENT    | TEST         | ECG             | TEST:ECG
PRESENT    | TEST         | chest X-ray     | TEST:CXR
PRESENT    | TREATMENT    | Metformin       | RxNorm:861007
PRESENT    | TREATMENT    | Amlodipine      | RxNorm:197361
```

## Installation

```bash
pip install "spacy>=3.8" medspacy
```

## Usage

```bash
python clinical_nlp_pipeline.py
```

## Built with

- [spaCy](https://spacy.io/) - NLP framework
- [medspaCy](https://github.com/medspacy/medspacy) - Clinical NLP extensions
- ICD-10 codes (WHO)
- RxNorm codes (NIH)

## Author

Built as part of a Healthcare AI & Informatics specialisation project.
Focus area: Clinical NLP for East African healthcare settings (Kenya).

## Next steps

- Connect to MIMIC-III dataset for real clinical notes
- Fine-tune with BioBERT for stronger entity recognition
- Add support for Swahili/mixed language clinical notes
