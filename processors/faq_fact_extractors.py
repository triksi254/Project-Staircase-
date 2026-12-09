"""Regex extraction for the FAQ categories ``requirements_extractor`` doesn't
cover: Fees & Funding, Accommodation, Visa & Immigration, Application Process.

Same pattern as the canonical ``processors.requirements_extractor`` (flattened
body text, best-effort regex, ``None`` when nothing matches), kept as a
separate module so that file's contract (used by the existing one-off
Kenya-requirements scripts) is never touched by this work. Together with
``requirements_extractor.extract_requirements``, these feed
``faq.faq_candidate_generator`` -- the registry below (``EXTRACTORS``) is how
a scraped data source (``config/institutions.yaml``) names which extractors
to run over its page text.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, Optional

from processors.requirements_extractor import extract_requirements


def _flatten(text: str) -> str:
    lines = text.split("\n")
    return " ".join(line.strip() for line in lines if line.strip())


def extract_fees_info(text: str) -> Dict[str, Optional[str]]:
    """Tuition/fee figures -> Fees & Funding."""
    full_text = _flatten(text)
    pat = (r"(?i)(?:tuition|course)?\s*fees?.{0,150}"
           r"(?:£|gbp|usd|\$)\s?[\d][\d,\.]*.{0,150}")
    m = re.search(pat, full_text)
    return {"fees_info": m.group(0)[:600].strip() if m else None}


def extract_accommodation_info(text: str) -> Dict[str, Optional[str]]:
    """Housing/residence availability and cost -> Accommodation."""
    full_text = _flatten(text)
    pat = (r"(?i)(?:accommodation|halls? of residence|student housing|"
           r"on-campus housing).{0,300}")
    m = re.search(pat, full_text)
    return {"accommodation_info": m.group(0)[:600].strip() if m else None}


def extract_visa_info(text: str) -> Dict[str, Optional[str]]:
    """Student visa / immigration requirements -> Visa & Immigration."""
    full_text = _flatten(text)
    pat = (r"(?i)(?:student visa|tier\s*4|immigration|visa (?:sponsorship|"
           r"requirement|application)).{0,300}")
    m = re.search(pat, full_text)
    return {"visa_info": m.group(0)[:600].strip() if m else None}


def extract_application_process_info(text: str) -> Dict[str, Optional[str]]:
    """How/when to apply (deadlines, UCAS, portals) -> Application Process."""
    full_text = _flatten(text)
    pat = (r"(?i)applications?.{0,150}(?:deadline|submit|ucas|portal|"
           r"apply by|closing date).{0,150}")
    m = re.search(pat, full_text)
    return {"application_process_info": m.group(0)[:600].strip() if m else None}


#: name -> extractor callable. ``"requirements"`` reuses the existing,
#: unmodified ``requirements_extractor.extract_requirements`` (six fields:
#: postgraduate/bachelor/foundation entry requirements, English language,
#: scholarship_info, contact_info); the other four are new, declared above.
EXTRACTORS: Dict[str, Callable[[str], Dict[str, Optional[str]]]] = {
    "requirements": extract_requirements,
    "fees": extract_fees_info,
    "accommodation": extract_accommodation_info,
    "visa": extract_visa_info,
    "application_process": extract_application_process_info,
}


def resolve_extractor(name: str) -> Callable[[str], Dict[str, Optional[str]]]:
    """``EXTRACTORS[name]``, raising a clear ``KeyError`` for a typo'd name."""
    try:
        return EXTRACTORS[name]
    except KeyError:
        raise KeyError(
            "%r is not a known extractor; choose from %s"
            % (name, sorted(EXTRACTORS))) from None
