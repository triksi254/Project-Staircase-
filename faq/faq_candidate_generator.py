"""Turn extracted page facts into draft FAQ entries for human review.

Pure and deterministic: given one institution's extracted facts (as produced
by ``processors.requirements_extractor`` / ``processors.faq_fact_extractors``
via the registry in the latter), emit one draft entry per non-empty field,
using a fixed per-field question template. Nothing here writes to
``data/faq_corpus.json`` -- see ``scripts/review_faq_candidates.py`` for the
human-in-the-loop merge step that actually appends to the corpus.

Field coverage is deliberately 1:1 with the extractor registry
(``processors.faq_fact_extractors.EXTRACTORS``): six fields from the existing
``requirements_extractor`` plus the four new category extractors.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

#: field_name -> {category, question template, keyword hints}. The category
#: names are exactly the 9 categories already used in data/faq_corpus.json.
FIELD_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "postgraduate_entry_requirement": {
        "category": "Entry Requirements",
        "question": "What postgraduate entry requirements does {institution} have?",
        "keywords": ["postgraduate", "masters", "entry", "requirements"],
    },
    "bachelor_degree_requirement": {
        "category": "Entry Requirements",
        "question": "What undergraduate entry requirements does {institution} have?",
        "keywords": ["undergraduate", "bachelor", "degree", "entry"],
    },
    "foundation_requirement": {
        "category": "Entry Requirements",
        "question": "Does {institution} offer a foundation year, and what are the requirements?",
        "keywords": ["foundation", "year", "requirements"],
    },
    "english_language_requirement": {
        "category": "English Language",
        "question": "What English language requirements does {institution} require?",
        "keywords": ["english", "ielts", "language", "requirements"],
    },
    "scholarship_info": {
        "category": "Scholarships",
        "question": "What scholarships does {institution} offer?",
        "keywords": ["scholarship", "funding", "bursary"],
    },
    "contact_info": {
        "category": "General Enquiries",
        "question": "How can I contact {institution} for more information?",
        "keywords": ["contact", "enquiries"],
    },
    "fees_info": {
        "category": "Fees & Funding",
        "question": "How much are the tuition fees at {institution}?",
        "keywords": ["fees", "tuition", "cost"],
    },
    "accommodation_info": {
        "category": "Accommodation",
        "question": "What accommodation options does {institution} offer?",
        "keywords": ["accommodation", "housing", "residence"],
    },
    "visa_info": {
        "category": "Visa & Immigration",
        "question": "What visa requirements apply for international students at {institution}?",
        "keywords": ["visa", "immigration", "international"],
    },
    "application_process_info": {
        "category": "Application Process",
        "question": "How do I apply to {institution}?",
        "keywords": ["apply", "application", "process"],
    },
}


def source_hash(text: str) -> str:
    """Stable content hash of an extracted answer, for dedup across re-scrapes."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def generate_candidates(
    *,
    institution: str,
    source_url: str,
    facts: Dict[str, Optional[str]],
    scraped_at: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """One draft FAQ candidate per non-empty, templated field in *facts*.

    A field that is ``None``/empty, or that has no entry in
    :data:`FIELD_TEMPLATES` (an extractor added later without a template
    yet), is silently skipped -- never an error, since *facts* may come from
    any combination of the registered extractors.
    """
    scraped_at = scraped_at or datetime.now(timezone.utc).isoformat()
    candidates: List[Dict[str, Any]] = []
    for field_name, value in facts.items():
        if not value or field_name not in FIELD_TEMPLATES:
            continue
        tpl = FIELD_TEMPLATES[field_name]
        answer = value.strip()
        candidates.append({
            "question": tpl["question"].format(institution=institution),
            "answer": answer,
            "keywords": list(tpl["keywords"]),
            "category": tpl["category"],
            "institution": institution,
            "source_url": source_url,
            "source_field": field_name,
            "source_hash": source_hash(answer),
            "scraped_at": scraped_at,
            "status": "pending_review",
        })
    return candidates
