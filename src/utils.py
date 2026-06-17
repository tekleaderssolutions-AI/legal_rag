import re

def clean_whitespace(text: str) -> str:
    """
    Cleans up duplicate whitespaces, trailing/leading spaces, and internal newlines.
    Ensures that empty paragraphs are normalized to empty strings.
    """
    if not text:
        return ""
    # Replace all whitespace sequences (tabs, newlines, carriage returns, double spaces) with a single space
    cleaned = re.sub(r'\s+', ' ', text)
    return cleaned.strip()

def extract_section_number(section_key: str) -> str:
    """
    Extracts and cleans the section number from a JSON key.
    Examples:
      "Section 1." -> "1"
      "Section 1A." -> "1A"
      "Section 12(3)." -> "12(3)"
      "section 5" -> "5"
    """
    if not section_key:
        return ""
    # Strip prefix "Section" / "section" case-insensitively
    cleaned = re.sub(r'^section\s*', '', section_key, flags=re.I).strip()
    # Strip trailing periods
    if cleaned.endswith("."):
        cleaned = cleaned[:-1].strip()
    return cleaned

def clean_chunk_id(base_name: str) -> str:
    """
    Normalizes a base name to contain only alphanumeric characters and underscores.
    """
    if not base_name:
        return "chunk"
    # Replace non-alphanumeric with underscores
    cleaned = re.sub(r'[^a-zA-Z0-9]', '_', base_name)
    # Remove duplicate underscores
    cleaned = re.sub(r'_{2,}', '_', cleaned)
    return cleaned.strip('_').lower()
