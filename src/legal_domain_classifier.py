"""
legal_domain_classifier.py — Classifies legal chunks into domains and identifies primary sources.

Used to enrich chunks with legal_domain and is_primary_source metadata.
"""
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# Primary source keywords for common legal document types
PRIMARY_SOURCE_KEYWORDS = {
    "definition": ["definition", "defined", "meaning", "interpretation", "explanation"],
    "penalty": ["punishment", "penalty", "fine", "imprisonment", "sentence", "liable"],
    "procedure": ["procedure", "process", "manner", "method"],
    "rights": ["right", "entitled", "shall have", "may have"],
    "liability": ["liable", "liability", "responsible", "culpable"],
}

# Legal domain classification based on keywords and act names
DOMAIN_KEYWORDS = {
    "criminal": ["ipc", "criminal", "penal", "offense", "crime", "murder", "theft", "rape", "abetment", "culpable"],
    "civil": ["civil", "contract", "tort", "compensation", "damages", "liability", "suit", "plaintiff"],
    "commercial": ["commercial", "trade", "business", "contract", "sale", "goods", "merchant", "transaction"],
    "procedural": ["procedure", "civil procedure", "criminal procedure", "code", "evidence", "trial", "court"],
    "family": ["family", "marriage", "divorce", "succession", "inheritance", "hindu", "muslim", "child"],
    "property": ["property", "land", "estate", "title", "ownership", "real estate", "trusts"],
    "labor": ["labor", "employment", "worker", "employer", "wage", "working"],
    "intellectual": ["copyright", "patent", "trademark", "intellectual property", "infringement"],
    "banking": ["banking", "bank", "financial", "loan", "credit", "negotiable instruments", "cheque"],
    "administrative": ["administrative", "regulation", "authority", "government", "statutory"],
}


def classify_legal_domain(act_title: str, section_heading: str, text: str) -> str:
    """
    Classifies a legal chunk into a domain based on keywords.
    
    Returns:
        Domain name (e.g., "criminal", "civil", "commercial", etc.)
    """
    combined = f"{act_title} {section_heading} {text}".lower()
    
    domain_scores = {domain: 0 for domain in DOMAIN_KEYWORDS}
    
    for domain, keywords in DOMAIN_KEYWORDS.items():
        for keyword in keywords:
            if keyword in combined:
                domain_scores[domain] += 1
    
    # Return domain with highest score, or "general" if no matches
    best_domain = max(domain_scores, key=domain_scores.get)
    return best_domain if domain_scores[best_domain] > 0 else "general"


def identify_primary_source(section_heading: str, text: str) -> bool:
    """
    Determines if a section is a primary source (definition, penalty, procedure, etc.).
    
    Returns:
        True if this is a primary source section, False otherwise
    """
    combined = f"{section_heading} {text}".lower()
    
    for source_type, keywords in PRIMARY_SOURCE_KEYWORDS.items():
        for keyword in keywords:
            if keyword in combined:
                return True
    
    return False


def build_search_text(
    act_title: str,
    chapter_name: str,
    section_number: str,
    section_heading: str,
    body_text: str
) -> str:
    """
    Builds an enriched search_text field for BM25 and semantic indexing.
    
    Format:
        {act_title}
        {chapter_name}
        {section_number}
        {section_heading}
        {body_text}
    
    This ensures all statutory metadata is included in retrieval.
    """
    parts = []
    
    if act_title:
        parts.append(act_title)
    if chapter_name:
        parts.append(chapter_name)
    if section_number:
        parts.append(f"Section {section_number}")
    if section_heading:
        parts.append(section_heading)
    if body_text:
        parts.append(body_text)
    
    return "\n\n".join(filter(None, parts))
