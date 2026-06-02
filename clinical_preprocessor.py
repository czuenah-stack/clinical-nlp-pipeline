"""
Clinical NLP Preprocessing Pipeline
Author: czuenah-stack
Repository: https://github.com/czuenah-stack/clinical-nlp-pipeline

A rule-based clinical NLP pipeline that reads free-text clinical notes
and extracts structured, coded medical information for East African healthcare settings.
"""

import re
import string
from typing import List, Dict, Tuple, Optional
from datetime import datetime

# Try to import NLTK
try:
    import nltk
    from nltk.tokenize import RegexpTokenizer
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
    
    NLTK_AVAILABLE = True
except ImportError:
    print("⚠️ NLTK not installed. Run: pip install nltk")
    NLTK_AVAILABLE = False


class ClinicalTextPreprocessor:
    """
    Clinical NLP Pipeline for East African healthcare settings (Kenya)
    Detects entities, classifies status, maps to ICD-10 and RxNorm codes
    """
    
    def __init__(self, 
                 preserve_negations: bool = True,
                 preserve_acronyms: bool = True,
                 expand_abbreviations: bool = True,
                 use_lemmatization: bool = True):
        
        self.preserve_negations = preserve_negations
        self.preserve_acronyms = preserve_acronyms
        self.expand_abbreviations_flag = expand_abbreviations
        self.use_lemmatization = use_lemmatization and NLTK_AVAILABLE
        
        if NLTK_AVAILABLE:
            self.tokenizer = RegexpTokenizer(r'\b(?:[A-Za-z0-9/]+(?:mg|mcg|g|ml|BD|OD|TDS|QID)?|[<>±↑↓])\b')
            self.lemmatizer = WordNetLemmatizer() if self.use_lemmatization else None
        else:
            self.tokenizer = None
            self.lemmatizer = None
        
        self._setup_stop_words()
        self._setup_cleaning_patterns()
        self._setup_abbreviations()
        self._setup_icd_codes()
        self._setup_rxnorm_codes()
    
    def _setup_stop_words(self):
        if NLTK_AVAILABLE:
            self.stop_words = set(stopwords.words('english'))
        else:
            self.stop_words = {'the', 'a', 'an', 'and', 'of', 'to', 'for', 'on', 'at', 
                              'by', 'with', 'from', 'in', 'into', 'during', 'within'}
        
        # Keep negation words for clinical context
        negation_words = {'no', 'not', 'nor', 'never', 'without'}
        self.stop_words -= negation_words
        
        # Add clinical noise words
        clinical_noise = {
            'please', 'kindly', 'thank', 'thanks', 'regards', 'dear', 'sir', 'madam',
            'patient', 'presented', 'referred', 'admitted', 'discharged', 'visit'
        }
        self.stop_words.update(clinical_noise)
        
        # Words that MUST be kept
        self.clinical_keywords = {
            'no', 'not', 'without', 'denies', 'negative', 'positive',
            'hx', 'history', 'previous', 'past', 'prior', 'remote',
            'possible', 'probable', 'suspected', 'r/o', 'rule out'
        }
    
    def _setup_cleaning_patterns(self):
        self.cleaning_patterns = [
            (r'Page \d+ of \d+', ''),
            (r'Page \d+', ''),
            (r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', '[DATE]'),
            (r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}', '[DATE]'),
            (r'\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?', '[TIME]'),
            (r'Dr\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?', '[DOCTOR]'),
            (r'Dr\.', 'Doctor'),
            (r'Nurse\s+[A-Z][a-z]+', '[NURSE]'),
            (r'MRN:\s*\d+', '[MRN]'),
            (r'Patient ID:\s*\d+', '[PATIENT_ID]'),
            (r'\S+@\S+\.\S+', '[EMAIL]'),
            (r'(?:\+254|0)[7-9]\d{8}', '[PHONE]'),
            (r'\n\s*\n', '\n'),
            (r'[ \t]+', ' '),
        ]
    
    def _setup_abbreviations(self):
        self.abbreviations = {
            'hx': 'history',
            'dx': 'diagnosis',
            'rx': 'prescription',
            'tx': 'treatment',
            'fx': 'fracture',
            't2dm': 'type 2 diabetes mellitus',
            'dm': 'diabetes mellitus',
            'htn': 'hypertension',
            'hiv': 'human immunodeficiency virus',
            'tb': 'tuberculosis',
            'uti': 'urinary tract infection',
            'rti': 'respiratory tract infection',
            'gi': 'gastrointestinal',
            'copd': 'chronic obstructive pulmonary disease',
            'chf': 'congestive heart failure',
            'pc': 'paracetamol',
            'nsaids': 'non-steroidal anti-inflammatory drugs',
            'abx': 'antibiotics',
            'b.d': 'twice daily',
            'b.i.d': 'twice daily',
            'o.d': 'once daily',
            't.d.s': 'three times daily',
            'q.i.d': 'four times daily',
            'bp': 'blood pressure',
            'hr': 'heart rate',
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'sats': 'oxygen saturation',
            'gcs': 'glasgow coma scale',
            'bmi': 'body mass index',
            'moh': 'ministry of health',
            'khis': 'kenya health information system',
            'chv': 'community health volunteer',
            'chew': 'community health extension worker',
        }
    
    def _setup_icd_codes(self):
        self.icd_codes = {
            # Communicable diseases (common in East Africa)
            'malaria': 'B54',
            'tuberculosis': 'A15.9',
            'pneumonia': 'J18.9',
            'hiv': 'B20',
            'typhoid': 'A01.0',
            'cholera': 'A00.9',
            'dengue': 'A90',
            'chikungunya': 'A92.0',
            
            # Non-communicable diseases
            'hypertension': 'I10',
            'diabetes': 'E11.9',
            'type 2 diabetes mellitus': 'E11.9',
            'heart failure': 'I50.9',
            'stroke': 'I64',
            'asthma': 'J45.9',
            
            # Common symptoms
            'fever': 'R50.9',
            'chest pain': 'R07.9',
            'headache': 'R51',
            'cough': 'R05',
            'diarrhoea': 'R19.1',
            'vomiting': 'R11',
            
            # Maternal health
            'anaemia in pregnancy': 'O99.0',
            'pre-eclampsia': 'O14.9',
            'postpartum haemorrhage': 'O72.9',
        }
    
    def _setup_rxnorm_codes(self):
        self.rxnorm_codes = {
            'metformin': '861007',
            'amlodipine': '197361',
            'paracetamol': '161',
            'ibuprofen': '5640',
            'artemether': '123456',
            'lumefantrine': '123457',
            'coartem': '123458',
        }
    
    def expand_abbreviations(self, text: str) -> str:
        if not self.expand_abbreviations_flag:
            return text
        for abbr, expansion in self.abbreviations.items():
            pattern = r'\b' + re.escape(abbr) + r'\b'
            text = re.sub(pattern, expansion, text, flags=re.IGNORECASE)
        return text
    
    def clean_text(self, text: str) -> str:
        if not isinstance(text, str):
            text = str(text)
        
        for pattern, replacement in self.cleaning_patterns:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        clinical_symbols = '<>±↑↓'
        keep_chars = clinical_symbols + string.whitespace
        text = ''.join(char for char in text if char.isprintable() and 
                      (char.isalnum() or char.isspace() or char in keep_chars or char in '.-/'))
        
        text = re.sub(r'[ \t]+', ' ', text)
        text = text.strip()
        return text
    
    def tokenize(self, text: str) -> List[str]:
        if NLTK_AVAILABLE and self.tokenizer:
            tokens = self.tokenizer.tokenize(text)
        else:
            tokens = re.findall(r'\b\w+(?:mg|mcg|g|ml)?\b', text.lower())
        
        processed_tokens = []
        for token in tokens:
            if token in ['>', '<', '±', '↑', '↓']:
                processed_tokens.append(token)
                continue
            if re.match(r'\d+(?:mg|mcg|g|ml|bd|od|tds|qid)', token, re.IGNORECASE):
                processed_tokens.append(token.lower())
                continue
            processed_tokens.append(token)
        return processed_tokens
    
    def remove_stop_words(self, tokens: List[str]) -> List[str]:
        filtered = []
        for token in tokens:
            token_lower = token.lower()
            if token_lower in self.clinical_keywords:
                filtered.append(token)
            elif token_lower not in self.stop_words:
                if len(token) > 1 or token.isdigit():
                    filtered.append(token)
        return filtered
    
    def lemmatize_or_stem(self, tokens: List[str]) -> List[str]:
        if not NLTK_AVAILABLE:
            processed = []
            for token in tokens:
                if token in ['>', '<', '±', '↑', '↓'] or token.isdigit():
                    processed.append(token)
                else:
                    token = re.sub(r'(ing|ed|s)$', '', token.lower())
                    processed.append(token)
            return processed
        
        if self.use_lemmatization and self.lemmatizer:
            lemmatized = []
            for token in tokens:
                if token in ['>', '<', '±', '↑', '↓'] or token.isdigit():
                    lemmatized.append(token)
                else:
                    lemma = self.lemmatizer.lemmatize(token.lower(), pos='n')
                    if lemma == token.lower():
                        lemma = self.lemmatizer.lemmatize(token.lower(), pos='v')
                    lemmatized.append(lemma)
            return lemmatized
        return tokens
    
    def preserve_acronym_case(self, tokens: List[str]) -> List[str]:
        if not self.preserve_acronyms:
            return tokens
        medical_acronyms = {'HIV', 'AIDS', 'TB', 'T2DM', 'DM', 'HTN', 'ECG', 
                           'MRI', 'CT', 'ICU', 'ER', 'OR', 'BP', 'HR', 'RR'}
        preserved = []
        for token in tokens:
            upper_token = token.upper()
            if upper_token in medical_acronyms:
                preserved.append(upper_token)
            else:
                preserved.append(token.lower())
        return preserved
    
    def detect_status(self, text: str) -> Dict[str, bool]:
        text_lower = text.lower()
        status = {'present': True, 'absent': False, 'historical': False, 'uncertain': False}
        
        absent_patterns = [r'\bno\s+\w+', r'\bwithout\s+\w+', r'\bdenies\s+\w+',
                          r'\bnegative\s+for', r'\brules\s+out', r'\bexcludes\b']
        for pattern in absent_patterns:
            if re.search(pattern, text_lower):
                status['absent'] = True
                status['present'] = False
                break
        
        historical_patterns = [r'\bhx\s+of', r'\bhistory\s+of', r'\bprevious\s+',
                               r'\bpast\s+medical', r'\bprior\s+', r'\bremote\s+history']
        for pattern in historical_patterns:
            if re.search(pattern, text_lower):
                status['historical'] = True
                break
        
        uncertain_patterns = [r'\bpossible\s+', r'\bprobable\s+', r'\bsuspected\s+',
                              r'\br/o\s+', r'\brule\s+out', r'\blikely\s+']
        for pattern in uncertain_patterns:
            if re.search(pattern, text_lower):
                status['uncertain'] = True
                status['present'] = False
                break
        
        return status
    
    def extract_entities(self, text: str) -> List[Dict]:
        entities = []
        sentences = re.split(r'[.!?]+', text)
        
        for sentence in sentences:
            if not sentence.strip():
                continue
            
            status = self.detect_status(sentence)
            if status['absent']:
                status_label = "ABSENT"
            elif status['historical']:
                status_label = "HISTORICAL"
            elif status['uncertain']:
                status_label = "UNCERTAIN"
            else:
                status_label = "PRESENT"
            
            sentence_lower = sentence.lower()
            
            # Extract problems (diagnoses)
            for condition, code in self.icd_codes.items():
                if condition in sentence_lower:
                    entities.append({
                        'status': status_label,
                        'type': 'PROBLEM',
                        'entity': condition.title(),
                        'code': code
                    })
            
            # Extract treatments (medications)
            for med, code in self.rxnorm_codes.items():
                if med in sentence_lower:
                    entities.append({
                        'status': status_label,
                        'type': 'TREATMENT',
                        'entity': med.title(),
                        'code': f"RxNorm:{code}"
                    })
            
            # Extract tests
            test_pattern = r'\b(?:ecg|chest x-ray|x-ray|blood test|urinalysis|mri|ct scan)\b'
            tests = re.findall(test_pattern, sentence_lower)
            for test in tests:
                entities.append({
                    'status': status_label,
                    'type': 'TEST',
                    'entity': test.upper(),
                    'code': f"TEST:{test.upper().replace(' ', '_')}"
                })
        
        # Remove duplicates
        seen = set()
        unique_entities = []
        for entity in entities:
            key = (entity['entity'], entity['type'])
            if key not in seen:
                seen.add(key)
                unique_entities.append(entity)
        
        return unique_entities
    
    def process(self, text: str, expand_abbr: bool = True) -> Dict:
        result = {
            'original': text,
            'cleaned': None,
            'tokens': None,
            'processed_tokens': None,
            'status': None,
            'entities': None
        }
        
        if expand_abbr:
            text = self.expand_abbreviations(text)
        
        cleaned = self.clean_text(text)
        result['cleaned'] = cleaned
        result['status'] = self.detect_status(cleaned)
        
        tokens = self.tokenize(cleaned)
        tokens = self.preserve_acronym_case(tokens)
        tokens = self.remove_stop_words(tokens)
        tokens = self.lemmatize_or_stem(tokens)
        
        result['tokens'] = tokens
        result['processed_tokens'] = tokens
        result['entities'] = self.extract_entities(cleaned)
        
        return result
    
    def format_output(self, result: Dict) -> str:
        output = []
        output.append("=" * 70)
        output.append("CLINICAL NLP PIPELINE - EXTRACTION RESULTS")
        output.append("=" * 70)
        
        if result['entities']:
            output.append(f"\n{'STATUS':<12} | {'TYPE':<12} | {'ENTITY':<25} | {'CODE':<12}")
            output.append("-" * 70)
            for e in result['entities']:
                output.append(f"{e['status']:<12} | {e['type']:<12} | {e['entity']:<25} | {e['code']:<12}")
        else:
            output.append("\nNo entities extracted.")
        
        output.append("\n" + "=" * 70)
        return '\n'.join(output)


def main():
    print("\n🏥 CLINICAL NLP PIPELINE - East African Healthcare Settings")
    print("=" * 70)
    
    preprocessor = ClinicalTextPreprocessor(
        preserve_negations=True,
        preserve_acronyms=True,
        expand_abbreviations=True,
        use_lemmatization=True
    )
    
    sample_note = """
    Patient presents with chest pain and fever.
    No TB. Hx of T2DM, hypertension and HIV.
    Prescribed Metformin 500mg BD and Amlodipine 5mg OD.
    Referred for ECG and chest X-ray.
    """
    
    print("\n📄 INPUT CLINICAL NOTE:")
    print(sample_note)
    
    result = preprocessor.process(sample_note)
    print(preprocessor.format_output(result))


if __name__ == "__main__":
    main()
