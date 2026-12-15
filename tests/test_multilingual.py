from tests.extraction_helpers import mock_resume_document
import io
import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from analyzer.multilingual import (
    detect_language,
    extract_multilingual_skills,
    normalize_multilingual_resume,
)
from analyzer.section_detector import extract_sections, normalize_heading
from analyzer.semantic_matcher import (
    reset_multilingual_embedding_model,
    set_multilingual_embedding_model,
)
from app import app


SPANISH_RESUME = """
Carlos Mendoza
carlos@example.com | +34 612 345 678

Resumen Profesional
Ingeniero de software con experiencia en desarrollo web y aprendizaje automático.

Experiencia Laboral
Desarrollador Backend en TechSoluciones (2021 - Presente)
- Implementación de API REST con Python y Flask.
- Diseño de bases de datos y análisis de datos.

Habilidades Técnicas
Python, Flask, Docker, aprendizaje automático, análisis de datos, trabajo en equipo

Educación
Grado en Ingeniería Informática, Universidad Politécnica, 2017 - 2021
"""

HINDI_RESUME = """
राहुल शर्मा
rahul@example.com | +91 98765 43210

सारांश
पायथन और वेब विकास में अनुभवी सॉफ्टवेयर इंजीनियर।

अनुभव
सॉफ्टवेयर डेवलपर, टेक इंडिया (2022 - वर्तमान)
- पायथन और डॉकर का उपयोग करके एप्लिकेशन विकसित किए।

कौशल
पायथन, जावा, एसक्यूएल, मशीन लर्निंग, डेटा विश्लेषण, समस्या समाधान

शिक्षा
बी.टेक कंप्यूटर साइंस, दिल्ली विश्वविद्यालय, 2018 - 2022
"""

FRENCH_RESUME = """
Camille Laurent
camille@example.com

Profil Professionnel
Développeur logiciel spécialisé en intelligence artificielle et analyse de données.

Expérience Professionnelle
Ingénieur Python chez DataParis (2020 - 2024)
- Développement de systèmes backend et bases de données.

Compétences Techniques
Python, Docker, apprentissage automatique, traitement du langage naturel

Formation
Master Informatique, Université de Paris, 2018 - 2020
"""

GERMAN_RESUME = """
Lukas Weber
lukas@example.de

Zusammenfassung
Softwareentwickler mit Fokus auf maschinelles Lernen und Datenanalyse.

Berufserfahrung
Backend-Entwickler bei CloudGmbH (2021 - 2024)
- Entwicklung von Mikroservices mit Python und Datenbanken.

Fähigkeiten
Python, Docker, maschinelles Lernen, Datenbanken, Teamarbeit

Ausbildung
Informatik Studium, TU München, 2017 - 2021
"""

HINGLISH_RESUME = """
Aman Verma
aman@example.com

Parichay
Mera anubhav backend development aur data science mein hai.

Karya Anubhav
Maine Python aur Flask ke saath scalable API banaya aur cloud deployment kiya.

Takniki Kaushal
Python, Flask, SQL, Docker, samasya samadhan, netritva

Shiksha
B.Tech Computer Science, 2020 - 2024
"""


class TestMultilingualPipeline(unittest.TestCase):

    def tearDown(self):
        reset_multilingual_embedding_model()

    def test_language_detection_accuracy(self):
        self.assertEqual(detect_language(SPANISH_RESUME)["code"], "es")
        self.assertEqual(detect_language(SPANISH_RESUME)["name"], "Spanish")
        self.assertTrue(detect_language(SPANISH_RESUME)["is_multilingual"])

        self.assertEqual(detect_language(HINDI_RESUME)["code"], "hi")
        self.assertEqual(detect_language(HINDI_RESUME)["name"], "Hindi")

        self.assertEqual(detect_language(FRENCH_RESUME)["code"], "fr")
        self.assertEqual(detect_language(GERMAN_RESUME)["code"], "de")
        self.assertEqual(detect_language(HINGLISH_RESUME)["code"], "hi-Latn")
        self.assertEqual(detect_language(HINGLISH_RESUME)["name"], "Hinglish")

        en_info = detect_language(
            "Jane Doe\nExperience\nSoftware Engineer with Python and React at Acme Corp.\nEducation\nB.S. CS"
        )
        self.assertEqual(en_info["code"], "en")
        self.assertFalse(en_info["is_multilingual"])

        empty_info = detect_language("")
        self.assertEqual(empty_info["code"], "en")
        self.assertEqual(empty_info["confidence"], 0.0)

    def test_cross_lingual_section_header_normalization(self):
        self.assertEqual(normalize_heading("Experiencia Laboral"), "experience")
        self.assertEqual(normalize_heading("Educación"), "education")
        self.assertEqual(normalize_heading("Habilidades Técnicas"), "skills")
        self.assertEqual(normalize_heading("अनुभव"), "experience")
        self.assertEqual(normalize_heading("शिक्षा"), "education")
        self.assertEqual(normalize_heading("कौशल"), "skills")
        self.assertEqual(normalize_heading("Compétences Techniques"), "skills")
        self.assertEqual(normalize_heading("Berufserfahrung"), "experience")
        self.assertEqual(normalize_heading("Fähigkeiten"), "skills")
        self.assertEqual(normalize_heading("Karya Anubhav"), "experience")

        hi_sections = extract_sections(HINDI_RESUME)
        self.assertIn("टेक इंडिया", hi_sections["experience"])
        self.assertIn("मशीन लर्निंग", hi_sections["skills"])
        self.assertIn("दिल्ली विश्वविद्यालय", hi_sections["education"])

        es_sections = extract_sections(SPANISH_RESUME)
        self.assertIn("TechSoluciones", es_sections["experience"])
        self.assertIn("Universidad Politécnica", es_sections["education"])

    def test_multilingual_skill_extraction_and_previews(self):
        es_skills, es_previews, _ = extract_multilingual_skills(SPANISH_RESUME, source_lang="es")
        self.assertIn("Python", es_skills)
        self.assertIn("Flask", es_skills)
        self.assertIn("Machine Learning", es_skills)
        self.assertIn("Data Analysis", es_skills)
        self.assertIn("SQL", es_skills)
        self.assertIn("Teamwork", es_skills)
        self.assertTrue(any(p["canonical_skill"] == "Machine Learning" for p in es_previews))

        hi_skills, hi_previews, _ = extract_multilingual_skills(HINDI_RESUME, source_lang="hi")
        self.assertIn("Python", hi_skills)
        self.assertIn("Java", hi_skills)
        self.assertIn("SQL", hi_skills)
        self.assertIn("Machine Learning", hi_skills)
        self.assertIn("Problem Solving", hi_skills)
        self.assertTrue(any(p["original_term"] == "पायथन" and p["canonical_skill"] == "Python" for p in hi_previews))

        de_skills, _, _ = extract_multilingual_skills(GERMAN_RESUME, source_lang="de")
        self.assertIn("Machine Learning", de_skills)
        self.assertIn("SQL", de_skills)
        self.assertIn("Teamwork", de_skills)

    def test_multilingual_semantic_embeddings_matching_and_fallback(self):
        # Mock a multilingual embedding model that aligns a localized phrase with Kubernetes
        mock_model = MagicMock()

        def fake_encode(text, convert_to_numpy=True, show_progress_bar=False):
            t = text.lower()
            if "orquestacion de contenedores" in t or t == "kubernetes":
                return np.array([1.0, 0.0, 0.0])
            return np.array([0.0, 1.0, 0.0])

        mock_model.encode.side_effect = fake_encode
        set_multilingual_embedding_model(mock_model)

        skills, previews, active = extract_multilingual_skills(
            "Habilidades: Python, orquestacion de contenedores",
            source_lang="es",
        )
        self.assertTrue(active)
        self.assertIn("Python", skills)
        self.assertIn("Kubernetes", skills)
        self.assertTrue(
            any(p["canonical_skill"] == "Kubernetes" and p["match_type"] == "semantic_embedding" for p in previews)
        )

        # Graceful fallback when multilingual model is unavailable
        reset_multilingual_embedding_model()
        with patch("analyzer.semantic_matcher.get_multilingual_embedding_model", return_value=None):
            norm = normalize_multilingual_resume(SPANISH_RESUME)
            self.assertFalse(norm["semantic_multilingual_active"])
            self.assertTrue(norm["fallback_used"])
            self.assertIn("Machine Learning", norm["skills"])
            self.assertTrue(len(norm["header_mappings"]) >= 3)

    def test_flask_pipeline_processes_non_english_resumes_end_to_end(self):
        client = app.test_client()

        for sample_text, expected_lang_badge, expected_skill in [
            (SPANISH_RESUME, b"Language: Spanish", b"Machine Learning"),
            (HINDI_RESUME, b"Language: Hindi", b"Python"),
        ]:
            with mock_resume_document(sample_text):
                response = client.post(
                    "/analyze",
                    data={
                        "resume": (io.BytesIO(b"%PDF-1.4 dummy"), "cv_multilingual.pdf"),
                        "job_description": "Seeking engineer with Python, Machine Learning, and SQL.",
                    },
                    content_type="multipart/form-data",
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(expected_lang_badge, response.data)
                self.assertIn(expected_skill, response.data)
                self.assertIn(b"Multilingual Normalization", response.data)
                self.assertIn(b"Translated Skill Previews", response.data)


if __name__ == "__main__":
    unittest.main()
