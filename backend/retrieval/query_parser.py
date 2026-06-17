import re
import logging
from typing import Dict, Any
from fuzzywuzzy import fuzz

from backend.database import fetch_all, get_conn

log = logging.getLogger(__name__)

class LegalQueryParser:
    """
    Deterministic legal query parser using regex + dictionary matching.
    Extracts: act names, section numbers, intent (definition/punishment/procedure).
    """
    
    def __init__(self):
        self._acts = []
        self._is_ready = False
        
    def load_acts(self):
        """Loads all distinct act titles from the database."""
        try:
            sql = "SELECT DISTINCT act_title FROM legal_chunks WHERE act_title IS NOT NULL"
            rows = fetch_all(sql)
            # Sort by length descending to match longest act names first
            self._acts = sorted([row["act_title"] for row in rows], key=len, reverse=True)
            self._is_ready = True
            log.info(f"LegalQueryParser ready. Loaded {len(self._acts)} act titles.")
        except Exception as e:
            log.error(f"Failed to load act titles for QueryParser: {e}")
            
    def parse(self, query: str) -> Dict[str, Any]:
        """
        Extracts act names, section numbers, and intent from the query.
        
        Returns:
            {
                "act_name": str or None,
                "section_number": str or None,
                "intent": str or None,
                "keywords": list[str],
                "normalized_query": str
            }
        """
        query_lower = query.lower()
        normalized_query = " ".join(query_lower.split())
        
        result = {
            "act_name": None,
            "section_number": None,
            "intent": None,
            "keywords": [],
            "normalized_query": normalized_query
        }
        
        # 1. Extract Section Number using robust regex
        # Matches: "section 138", "sec 302A", "Section 3", etc.
        section_patterns = [
            r'\b(?:section|sec\.?|s\.?)\s+(\d+[a-z]?)\b',  # "Section 138", "sec 302A"
            r'(?:§|section)\s+(\d+[a-z]?)\b',              # "§ 138"
            r'\bsection\s+(\d+)\s*(?:\(|,|\.)',              # "Section 302("
        ]
        
        for pattern in section_patterns:
            section_match = re.search(pattern, query_lower)
            if section_match:
                result["section_number"] = section_match.group(1).upper()
                log.debug(f"Extracted section number: {result['section_number']}")
                break
        
        # 2. Extract Act Name (with fuzzy matching fallback)
        if self._is_ready:
            # Try exact match first (fastest)
            for act in self._acts:
                if act.lower() in query_lower:
                    result["act_name"] = act
                    log.debug(f"Extracted act name (exact): {act}")
                    break
            
            # Fallback to fuzzy matching if no exact match
            if not result["act_name"]:
                best_match = None
                best_score = 0
                for act in self._acts:
                    # Use token_sort_ratio for better matching with extra words
                    score = fuzz.token_sort_ratio(query_lower, act.lower())
                    if score > best_score and score > 75:  # 75% threshold
                        best_score = score
                        best_match = act
                
                if best_match:
                    result["act_name"] = best_match
                    log.debug(f"Extracted act name (fuzzy, score={best_score}): {best_match}")
        
        # 3. Extract Intent/Legal Domain
        intents = {
            "definition": [
                "definition", "meaning of", "define", "what is meant by", 
                "interpretation", "defined as", "means", "shall mean",
                "definition section", "interpretation clause"
            ],
            "punishment": [
                "punishment", "penalty", "sentence", "fine", "jail", 
                "imprisonment", "penalty for", "liable to", "punishable",
                "what is the punishment", "what happens if", "consequence"
            ],
            "procedure": [
                "procedure", "how to", "process", "steps", "method",
                "procedure for", "manner", "process of", "filing"
            ],
            "rights": [
                "right", "entitled", "entitled to", "right to", 
                "has the right", "shall have", "may have"
            ],
            "liability": [
                "liability", "liable", "responsible", "culpable",
                "liable for", "responsible for"
            ],
            "purpose": [
                "purpose", "objective", "aim", "aims", "why", "preamble",
                "background", "objectives", "purpose of", "why does"
            ]
        }
        
        # Definition-style queries should win over generic liability/punishment keywords
        if re.search(r"\b(what is|meaning of|define|defined as|interpretation|interpretation clause|what does .* mean)\b", query_lower):
            result["intent"] = "definition"
            log.debug("Extracted intent: definition (phrase match)")
        else:
            for intent, keywords in intents.items():
                for keyword in keywords:
                    if re.search(r"\b" + re.escape(keyword) + r"\b", query_lower):
                        result["intent"] = intent
                        log.debug(f"Extracted intent: {intent}")
                        break
                if result["intent"]:
                    break
        
        # 4. Extract keywords (non-stopwords for secondary matching)
        stopwords = {
            "the", "a", "an", "and", "or", "of", "in", "to", "for",
            "is", "it", "be", "as", "at", "by", "we", "on", "that", "this",
            "with", "are", "from", "has", "have", "shall", "may", "not",
            "such", "any", "all", "been", "but", "if", "no", "was", "is", "are"
        }
        
        words = query_lower.split()
        result["keywords"] = [
            w for w in words 
            if w not in stopwords and len(w) > 2
        ]
        
        return result

# Singleton instance
query_parser = LegalQueryParser()
