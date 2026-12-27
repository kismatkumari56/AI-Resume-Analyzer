"""Multilingual Resume Parsing and Language Normalization Pipeline (Issue #83).

Supports:
1. Automatic language detection across English, Hindi (Devanagari), Hinglish,
   Spanish, French, and German (with optional langdetect integration and
   deterministic built-in fallback).
2. Cross-lingual section header normalization mapping localized headings
   (e.g. 'Experiencia Laboral', 'अनुभव', 'Berufserfahrung') to canonical English taxonomy.
3. Multilingual skill recognition and optional translated skill previews using
   cross-lingual lexicons and optional multilingual sentence embeddings.
4. Graceful fallback when optional NLP/translation libraries are absent.
"""

import re
import unicodedata
from typing import Any, Dict, List, Optional, Set, Tuple

from analyzer.skills_extractor import SKILLS, extract_skills

SUPPORTED_LANGUAGES: Dict[str, Dict[str, str]] = {
    "en": {"name": "English", "native_name": "English"},
    "es": {"name": "Spanish", "native_name": "Español"},
    "fr": {"name": "French", "native_name": "Français"},
    "de": {"name": "German", "native_name": "Deutsch"},
    "hi": {"name": "Hindi", "native_name": "हिन्दी"},
    "hi-Latn": {"name": "Hinglish", "native_name": "Hinglish (Hindi-English)"},
}

# Canonical key -> display heading used in normalized text
CANONICAL_DISPLAY_HEADERS: Dict[str, str] = {
    "contact_info": "Contact Information",
    "summary": "Professional Summary",
    "objective": "Objective",
    "education": "Education",
    "experience": "Work Experience",
    "skills": "Skills",
    "projects": "Projects",
    "certifications": "Certifications",
    "achievements": "Achievements",
    "languages": "Languages",
    "interests": "Interests",
    "publications": "Publications",
    "internships": "Internships",
}

# Cross-lingual section header aliases mapped to canonical taxonomy keys.
# Latin entries are normalized with accents stripped so both accented and plain variants match.
MULTILINGUAL_SECTION_ALIASES: Dict[str, Set[str]] = {
    "contact_info": {
        # Spanish
        "informacion de contacto", "datos de contacto", "contacto", "datos personales",
        # French
        "coordonnees", "informations personnelles", "informations de contact",
        # German
        "kontakt", "kontaktdaten", "personliche daten", "persoenliche daten",
        # Hindi & Hinglish
        "संपर्क", "संपर्क विवरण", "व्यक्तिगत विवरण", "sampark", "sampark jankari",
    },
    "summary": {
        # Spanish
        "resumen", "resumen profesional", "perfil", "perfil profesional", "sobre mi",
        # French
        "resume professionnel", "profil", "profil professionnel", "a propos", "presentation",
        # German
        "zusammenfassung", "kurzprofil", "berufsprofil", "uber mich", "ueber mich",
        # Hindi & Hinglish
        "सारांश", "परिचय", "प्रोफ़ाइल", "प्रोफाइल", "मेरे बारे में", "parichay", "saransh",
    },
    "objective": {
        # Spanish
        "objetivo", "objetivo profesional", "objetivo laboral",
        # French
        "objectif", "objectif professionnel", "objectif de carriere",
        # German
        "zielsetzung", "karriereziel", "berufsziel",
        # Hindi & Hinglish
        "उद्देश्य", "करियर उद्देश्य", "uddeshya", "lakshya",
    },
    "education": {
        # Spanish
        "educacion", "formacion", "formacion academica", "estudios", "historial academico",
        # French
        "formation", "formation academique", "etudes", "parcours scolaire", "scolarite",
        # German
        "ausbildung", "bildung", "studium", "schulbildung", "akademischer werdegang",
        # Hindi & Hinglish
        "शिक्षा", "शैक्षणिक योग्यता", "शैक्षिक योग्यता", "पढ़ाई", "shiksha", "padhai",
    },
    "experience": {
        # Spanish
        "experiencia", "experiencia laboral", "experiencia profesional", "trayectoria laboral",
        "historial laboral", "empleo",
        # French
        "experience", "experience professionnelle", "experiences professionnelles",
        "parcours professionnel", "historique d emploi",
        # German
        "erfahrung", "berufserfahrung", "berufliche erfahrung", "berufspraxis", "werdegang",
        # Hindi & Hinglish
        "अनुभव", "कार्य अनुभव", "व्यावसायिक अनुभव", "नौकरी का अनुभव",
        "anubhav", "karya anubhav", "kaam ka anubhav",
    },
    "skills": {
        # Spanish
        "habilidades", "habilidades tecnicas", "competencias", "aptitudes",
        "conocimientos tecnicos", "herramientas", "tecnologias",
        # French
        "competences", "competences techniques", "competences cles", "savoir faire",
        "maitrise technique",
        # German
        "fahigkeiten", "faehigkeiten", "kenntnisse", "kompetenzen", "fachkenntnisse",
        "technische fahigkeiten", "technische faehigkeiten", "edv kenntnisse",
        # Hindi & Hinglish
        "कौशल", "तकनीकी कौशल", "योग्यता", "क्षमताएं", "हुनर",
        "kaushal", "takniki kaushal", "kshamta",
    },
    "projects": {
        # Spanish
        "proyectos", "proyectos personales", "proyectos academicos", "proyectos destacados",
        # French
        "projets", "projets personnels", "projets academiques", "projets realises",
        # German
        "projekte", "eigene projekte", "wichtige projekte", "praxisprojekte",
        # Hindi & Hinglish
        "परियोजनाएं", "परियोजनाएँ", "परियोजना", "प्रोजेक्ट्स", "प्रोजेक्ट",
        "pariyojana", "pariyojanaen", "karya pariyojana",
    },
    "certifications": {
        # Spanish
        "certificaciones", "certificados", "cursos", "licencias y certificaciones",
        # French
        "certifications", "certificats", "formations et certifications", "diplomes",
        # German
        "zertifikate", "zertifizierungen", "weiterbildung", "kurse",
        # Hindi & Hinglish
        "प्रमाणपत्र", "सर्टिफिकेट", "पाठ्यक्रम", "pramanpatra", "praman patra",
    },
    "achievements": {
        # Spanish
        "logros", "premios", "reconocimientos", "logros y premios",
        # French
        "realisations", "prix", "distinctions", "recompenses",
        # German
        "erfolge", "auszeichnungen", "errungenschaften",
        # Hindi & Hinglish
        "उपलब्धियां", "उपलब्धियाँ", "पुरस्कार", "सम्मान", "uplabdhi", "uplabdhiyan",
    },
    "languages": {
        # Spanish
        "idiomas",
        # French
        "langues", "langues parlees",
        # German
        "sprachen", "sprachkenntnisse",
        # Hindi & Hinglish
        "भाषाएं", "भाषाएँ", "भाषा", "bhasha", "bhashaen",
    },
    "interests": {
        # Spanish
        "intereses", "aficiones", "pasatiempos", "actividades extracurriculares",
        # French
        "interets", "centres d interet", "loisirs",
        # German
        "interessen", "hobbys", "hobbies",
        # Hindi & Hinglish
        "रुचियां", "रुचियाँ", "शौक", "ruchi", "ruchiyan",
    },
    "publications": {
        # Spanish
        "publicaciones", "articulos",
        # French
        "publications", "articles publies",
        # German
        "publikationen", "veroffentlichungen", "veroeffentlichungen",
        # Hindi & Hinglish
        "प्रकाशन", "शोध पत्र", "prakashan",
    },
    "internships": {
        # Spanish
        "practicas", "practicas profesionales", "pasantias", "pasantia",
        # French
        "stages", "stage", "experience de stage",
        # German
        "praktika", "praktikum",
        # Hindi & Hinglish
        "इंटर्नशिप", "प्रशिक्षण", "औद्योगिक प्रशिक्षण", "prashikshan",
    },
}

# Cross-lingual localized skill expressions -> canonical skill name
MULTILINGUAL_SKILL_MAP: Dict[str, Tuple[str, str]] = {
    # Spanish
    "aprendizaje automatico": ("Machine Learning", "es"),
    "aprendizaje profundo": ("Deep Learning", "es"),
    "inteligencia artificial": ("Artificial Intelligence", "es"),
    "procesamiento de lenguaje natural": ("NLP", "es"),
    "vision por computadora": ("Computer Vision", "es"),
    "vision por computador": ("Computer Vision", "es"),
    "analisis de datos": ("Data Analysis", "es"),
    "analitica de datos": ("Data Analysis", "es"),
    "estructuras de datos": ("Data Structures", "es"),
    "algoritmos": ("Algorithms", "es"),
    "bases de datos": ("SQL", "es"),
    "programacion orientada a objetos": ("OOP", "es"),
    "microservicios": ("Microservices", "es"),
    "diseno de sistemas": ("System Design", "es"),
    "comunicacion": ("Communication", "es"),
    "trabajo en equipo": ("Teamwork", "es"),
    "resolucion de problemas": ("Problem Solving", "es"),
    "liderazgo": ("Leadership", "es"),
    "agil": ("Agile", "es"),
    "api rest": ("REST API", "es"),
    "apis rest": ("REST API", "es"),
    # French
    "apprentissage automatique": ("Machine Learning", "fr"),
    "apprentissage profond": ("Deep Learning", "fr"),
    "intelligence artificielle": ("Artificial Intelligence", "fr"),
    "traitement du langage naturel": ("NLP", "fr"),
    "vision par ordinateur": ("Computer Vision", "fr"),
    "analyse de donnees": ("Data Analysis", "fr"),
    "structures de donnees": ("Data Structures", "fr"),
    "algorithmes": ("Algorithms", "fr"),
    "base de donnees": ("SQL", "fr"),
    "bases de donnees": ("SQL", "fr"),
    "programmation orientee objet": ("OOP", "fr"),
    "conception de systemes": ("System Design", "fr"),
    "travail d equipe": ("Teamwork", "fr"),
    "travail d'equipe": ("Teamwork", "fr"),
    "resolution de problemes": ("Problem Solving", "fr"),
    "agilite": ("Agile", "fr"),
    # German
    "maschinelles lernen": ("Machine Learning", "de"),
    "tiefes lernen": ("Deep Learning", "de"),
    "kunstliche intelligenz": ("Artificial Intelligence", "de"),
    "kuenstliche intelligenz": ("Artificial Intelligence", "de"),
    "verarbeitung naturlicher sprache": ("NLP", "de"),
    "datenanalyse": ("Data Analysis", "de"),
    "datenstrukturen": ("Data Structures", "de"),
    "algorithmen": ("Algorithms", "de"),
    "datenbanken": ("SQL", "de"),
    "datenbank": ("SQL", "de"),
    "objektorientierte programmierung": ("OOP", "de"),
    "systemdesign": ("System Design", "de"),
    "kommunikation": ("Communication", "de"),
    "teamarbeit": ("Teamwork", "de"),
    "problemlosung": ("Problem Solving", "de"),
    "problemloesung": ("Problem Solving", "de"),
    "fuhrung": ("Leadership", "de"),
    "fuehrung": ("Leadership", "de"),
    "fuhrungskompetenz": ("Leadership", "de"),
    # Hindi (Devanagari)
    "पायथन": ("Python", "hi"),
    "पाइथन": ("Python", "hi"),
    "जावा": ("Java", "hi"),
    "जावास्क्रिप्ट": ("JavaScript", "hi"),
    "एसक्यूएल": ("SQL", "hi"),
    "डेटाबेस": ("SQL", "hi"),
    "रिएक्ट": ("React", "hi"),
    "डॉकर": ("Docker", "hi"),
    "गिट": ("Git", "hi"),
    "गिटहब": ("GitHub", "hi"),
    "लिनक्स": ("Linux", "hi"),
    "मशीन लर्निंग": ("Machine Learning", "hi"),
    "डीप लर्निंग": ("Deep Learning", "hi"),
    "कृत्रिम बुद्धिमत्ता": ("Artificial Intelligence", "hi"),
    "प्राकृतिक भाषा प्रसंस्करण": ("NLP", "hi"),
    "डेटा विश्लेषण": ("Data Analysis", "hi"),
    "डेटा संरचना": ("Data Structures", "hi"),
    "एल्गोरिदम": ("Algorithms", "hi"),
    "संवाद कौशल": ("Communication", "hi"),
    "संचार": ("Communication", "hi"),
    "नेतृत्व": ("Leadership", "hi"),
    "समस्या समाधान": ("Problem Solving", "hi"),
    "टीमवर्क": ("Teamwork", "hi"),
    "टीम वर्क": ("Teamwork", "hi"),
    # Hinglish (Latin transliterations)
    "samasya samadhan": ("Problem Solving", "hi-Latn"),
    "netritva": ("Leadership", "hi-Latn"),
    "sanchar kaushal": ("Communication", "hi-Latn"),
}

# Lexicon words used for deterministic language classification
_LANGUAGE_LEXICONS: Dict[str, Set[str]] = {
    "es": {
        "experiencia", "laboral", "educacion", "formacion", "habilidades",
        "proyectos", "resumen", "idiomas", "logros", "certificaciones",
        "desarrollador", "ingeniero", "anos", "con", "para", "sobre",
        "gestion", "analisis", "aprendizaje", "bases", "datos",
        "programacion", "trabajo", "empresa", "universidad", "profesional",
        "tecnicas", "diseno", "sistema", "equipo", "soluciones",
    },
    "fr": {
        "experience", "professionnelle", "competences", "formation", "education",
        "projets", "resume", "langues", "realisations", "developpeur",
        "ingenieur", "avec", "pour", "dans", "gestion", "donnees",
        "apprentissage", "travail", "entreprise", "universite", "logiciel",
        "conception", "equipe", "techniques", "coordonnees", "etudes",
    },
    "de": {
        "berufserfahrung", "erfahrung", "ausbildung", "bildung", "fahigkeiten",
        "faehigkeiten", "kenntnisse", "projekte", "zusammenfassung", "sprachen",
        "zertifikate", "entwickler", "ingenieur", "und", "mit", "fur", "fuer",
        "bei", "uber", "ueber", "datenbanken", "maschinelles", "lernen",
        "studium", "universitat", "universitaet", "arbeit", "kompetenzen",
    },
    "hi-Latn": {
        "anubhav", "shiksha", "kaushal", "pariyojana", "parichay", "sampark",
        "prashikshan", "upalabdhi", "uplabdhi", "bhasha", "kaam", "karya",
        "banaya", "seekha", "karna", "kiya", "kiye", "mera", "meri",
        "humne", "maine", "mein", "aur", "ke", "liye", "sath", "saath",
        "hai", "hain", "padhai", "takniki", "jankari", "jaankari", "kshamta",
    },
    "en": {
        "experience", "education", "skills", "projects", "summary", "objective",
        "certifications", "developed", "implemented", "built", "designed",
        "managed", "with", "and", "for", "using", "software", "engineer",
        "university", "bachelor", "degree", "work", "the", "from",
    },
}

_CHAR_HINTS: Dict[str, Set[str]] = {
    "es": set("ñáéíóú¿¡"),
    "fr": set("àâçêèëîïôùûœ"),
    "de": set("äöüß"),
}


def strip_latin_accents_preserving_unicode(text: str) -> str:
    """Fold Latin diacritics to ASCII while keeping non-Latin scripts (e.g. Devanagari) intact."""
    if not text:
        return ""
    output: List[str] = []
    for ch in text:
        if "\u0900" <= ch <= "\u097f":
            output.append(ch)
        elif ord(ch) < 128:
            output.append(ch)
        else:
            decomposed = unicodedata.normalize("NFKD", ch)
            filtered = "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
            output.append(filtered if filtered else ch)
    return "".join(output)


def normalize_heading_text(raw_line: str) -> str:
    """Clean and normalize a candidate section heading without destroying Devanagari matras."""
    cleaned = re.sub(r"^[\s#*\-•▪●◦■~_:]+|[\s*#\-~_:]+$", "", (raw_line or "").strip()).strip()
    if not cleaned:
        return ""
    folded = strip_latin_accents_preserving_unicode(cleaned).lower()
    folded = folded.replace("&", " and ")
    # Remove standard punctuation/symbols while preserving letters, Devanagari combining marks, digits, '/', spaces
    folded = re.sub(r"[!\"#$%'()*+,\-.:;<=>?@\[\\\]^_`{|}~•▪●◦■]", " ", folded)
    folded = re.sub(r"\s+", " ", folded).strip()
    return folded


def detect_language(text: Optional[str]) -> Dict[str, Any]:
    """Automatically detect resume language with graceful fallback when optional libs are missing."""
    raw = (text or "").strip()
    if not raw:
        return {
            "code": "en",
            "name": "English",
            "native_name": "English",
            "is_english": True,
            "is_multilingual": False,
            "confidence": 0.0,
            "detection_method": "default",
        }

    # 1. Check Devanagari (Hindi) character ratio
    devanagari_chars = sum(1 for ch in raw if "\u0900" <= ch <= "\u097f")
    alpha_chars = sum(1 for ch in raw if ch.isalpha())
    if devanagari_chars >= 6 and (alpha_chars == 0 or devanagari_chars / max(1, alpha_chars) >= 0.12):
        confidence = round(min(0.99, 0.70 + (devanagari_chars / max(1, alpha_chars)) * 0.30), 2)
        return {
            "code": "hi",
            "name": SUPPORTED_LANGUAGES["hi"]["name"],
            "native_name": SUPPORTED_LANGUAGES["hi"]["native_name"],
            "is_english": False,
            "is_multilingual": True,
            "confidence": confidence,
            "detection_method": "script+lexicon",
        }

    # 2. Score Latin-script languages via lexicons and character cues
    folded_lower = strip_latin_accents_preserving_unicode(raw).lower()
    raw_lower = raw.lower()
    words = re.findall(r"[a-z]+", folded_lower)

    scores: Dict[str, float] = {lang: 0.0 for lang in _LANGUAGE_LEXICONS}
    for word in words:
        for lang, lexicon in _LANGUAGE_LEXICONS.items():
            if word in lexicon:
                # Weight Hinglish and non-English resume cues slightly higher because tech terms are English
                scores[lang] += 1.4 if lang != "en" else 1.0

    for lang, chars in _CHAR_HINTS.items():
        hint_hits = sum(1 for ch in raw_lower if ch in chars)
        scores[lang] += hint_hits * 0.7

    # 3. Optional langdetect boost when available
    method = "script+lexicon"
    try:
        from langdetect import DetectorFactory, detect_langs  # type: ignore

        DetectorFactory.seed = 0
        ld_candidates = detect_langs(raw)
        if ld_candidates:
            top = ld_candidates[0]
            if top.lang in scores and scores["hi-Latn"] < 2.5:
                scores[top.lang] += float(top.prob) * 3.0
                method = "langdetect+lexicon"
    except Exception:
        pass

    # If Hinglish has strong explicit transliteration hits (>= 2.8), favor Hinglish over English
    if scores["hi-Latn"] >= 2.8 and scores["hi-Latn"] >= scores["en"] * 0.45:
        best_lang = "hi-Latn"
    else:
        best_lang = max(scores, key=lambda k: scores[k])
        if scores[best_lang] == 0.0:
            best_lang = "en"

    total_score = sum(scores.values())
    confidence = round(min(0.99, scores[best_lang] / total_score), 2) if total_score > 0 else 0.50

    info = SUPPORTED_LANGUAGES.get(best_lang, SUPPORTED_LANGUAGES["en"])
    return {
        "code": best_lang,
        "name": info["name"],
        "native_name": info["native_name"],
        "is_english": best_lang == "en",
        "is_multilingual": best_lang != "en",
        "confidence": confidence,
        "detection_method": method,
    }


def _match_multilingual_heading(line: str) -> Optional[str]:
    """Return canonical section key if a line matches any multilingual section alias."""
    raw_line = (line or "").strip()
    if not raw_line or len(raw_line) > 50:
        return None
    normalized = normalize_heading_text(raw_line)
    if not normalized or len(normalized) > 45:
        return None

    for key, aliases in MULTILINGUAL_SECTION_ALIASES.items():
        if normalized in aliases:
            return key
    return None


def _optional_translate_preview(term: str, source_code: str) -> Optional[str]:
    """Optionally translate an unknown term using deep_translator if installed."""
    if not term or source_code in ("en", "hi-Latn"):
        return None
    try:
        from deep_translator import GoogleTranslator  # type: ignore

        return GoogleTranslator(source=source_code, target="en").translate(term)
    except Exception:
        return None


def extract_multilingual_skills(
    text: Optional[str],
    source_lang: str = "en",
    semantic_model=None,
    semantic_threshold: float = 0.62,
    *, base_skills: Optional[List[str]] = None,
) -> Tuple[List[str], List[Dict[str, Any]], bool]:
    """Extract canonical skills across English and localized/non-English terms.

    Returns (canonical_skills, translated_skill_previews, semantic_multilingual_active).
    """
    raw = text or ""
    if not raw.strip():
        return [], [], False

    # 1. Standard English regex skill extraction (handles Python, Docker, React, etc. in any script/resume)
    english_found = extract_skills(raw) if base_skills is None else base_skills
    detected_set: Set[str] = set(english_found)
    previews: List[Dict[str, Any]] = []
    seen_preview_keys: Set[Tuple[str, str]] = set()

    # 2. Cross-lingual localized skill lexicon matching
    folded_lower = strip_latin_accents_preserving_unicode(raw).lower()
    raw_lower = raw.lower()

    for localized_term, (canonical_skill, term_lang) in MULTILINGUAL_SKILL_MAP.items():
        if "\u0900" <= localized_term[0] <= "\u097f":
            matched = localized_term in raw_lower
        else:
            pattern = r"(?<![a-z0-9])" + re.escape(localized_term) + r"(?![a-z0-9])"
            matched = bool(re.search(pattern, folded_lower))

        if matched:
            detected_set.add(canonical_skill)
            key = (localized_term, canonical_skill)
            if key not in seen_preview_keys:
                seen_preview_keys.add(key)
                previews.append({
                    "original_term": localized_term,
                    "canonical_skill": canonical_skill,
                    "source_language": SUPPORTED_LANGUAGES.get(term_lang, {}).get("name", term_lang),
                    "match_type": "lexicon",
                    "similarity": 100,
                })

    # 3. Optional multilingual sentence embeddings for semantic skill matching
    semantic_active = False
    try:
        from analyzer.semantic_matcher import (
            compute_cosine_similarity,
            generate_embedding,
            get_multilingual_embedding_model,
        )

        active_model = semantic_model or get_multilingual_embedding_model()
        if active_model is not None:
            semantic_active = True
            # Split candidate phrases by commas, pipes, bullets, slashes, or newlines
            raw_phrases = [
                p.strip("•▪●◦■-* \t\n\r")
                for p in re.split(r"[,;\n|/•▪●◦■]+", raw)
                if 2 <= len(p.strip()) <= 60
            ]
            # Only compare phrases that don't already trivially equal an English skill
            candidate_phrases = [p for p in raw_phrases[:40] if p.lower() not in {s.lower() for s in detected_set}]

            remaining_skills = [s for s in SKILLS if s not in detected_set]
            if candidate_phrases and remaining_skills:
                skill_embs = []
                for sk in remaining_skills:
                    emb = generate_embedding(sk, model=active_model)
                    if emb is not None:
                        skill_embs.append((sk, emb))

                for phrase in candidate_phrases:
                    p_emb = generate_embedding(phrase, model=active_model)
                    if p_emb is None:
                        continue
                    best_skill = None
                    best_sim = -1.0
                    for sk, sk_emb in skill_embs:
                        sim = compute_cosine_similarity(p_emb, sk_emb)
                        if sim > best_sim:
                            best_sim = sim
                            best_skill = sk
                    if best_skill and best_sim >= semantic_threshold:
                        detected_set.add(best_skill)
                        key = (phrase.lower(), best_skill)
                        if key not in seen_preview_keys:
                            seen_preview_keys.add(key)
                            previews.append({
                                "original_term": phrase,
                                "canonical_skill": best_skill,
                                "source_language": SUPPORTED_LANGUAGES.get(source_lang, {}).get("name", source_lang),
                                "match_type": "semantic_embedding",
                                "similarity": round(best_sim * 100),
                            })
    except Exception:
        semantic_active = False

    # Order following canonical SKILLS list, then any remaining
    ordered_skills = [s for s in SKILLS if s in detected_set]
    for s in sorted(detected_set):
        if s not in ordered_skills:
            ordered_skills.append(s)

    return ordered_skills, previews, semantic_active


def normalize_multilingual_resume(
    resume_text: Optional[str],
    semantic_model=None,
    *, base_skills: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run language detection, cross-lingual header mapping, and multilingual skill extraction.

    Returns a normalized analysis bundle while preserving original resume_text intact.
    """
    raw = resume_text or ""
    language_info = detect_language(raw)

    if not raw.strip():
        return {
            "language": language_info,
            "normalized_text": raw,
            "header_mappings": [],
            "skills": [],
            "translated_skill_previews": [],
            "semantic_multilingual_active": False,
            "fallback_used": True,
        }

    # Map non-English headers to canonical English headings in a normalized analysis copy
    header_mappings: List[Dict[str, str]] = []
    normalized_lines: List[str] = []

    for line in raw.splitlines():
        matched_key = _match_multilingual_heading(line)
        if matched_key:
            canonical_title = CANONICAL_DISPLAY_HEADERS.get(matched_key, matched_key.title())
            header_mappings.append({
                "original_header": line.strip(),
                "canonical_key": matched_key,
                "canonical_title": canonical_title,
            })
            normalized_lines.append(canonical_title)
        else:
            normalized_lines.append(line)

    skills, translated_previews, semantic_active = extract_multilingual_skills(
        raw,
        source_lang=language_info["code"],
        base_skills=base_skills,
        semantic_model=semantic_model,
    )

    normalized_text = "\n".join(normalized_lines)
    # Append canonical English equivalents of translated skills inside normalized_text
    # so downstream English scorers/ATS checkers count localized technical skills accurately.
    extra_translated_terms = [
        p["canonical_skill"]
        for p in translated_previews
        if p["canonical_skill"].lower() not in raw.lower()
    ]
    if extra_translated_terms:
        normalized_text += "\n" + ", ".join(dict.fromkeys(extra_translated_terms))

    return {
        "language": language_info,
        "normalized_text": normalized_text,
        "header_mappings": header_mappings,
        "skills": skills,
        "translated_skill_previews": translated_previews,
        "semantic_multilingual_active": semantic_active,
        "fallback_used": not semantic_active,
    }
