import os
import json
import logging
from src.utils import clean_whitespace, extract_section_number, clean_chunk_id
from src.legal_domain_classifier import classify_legal_domain, identify_primary_source, build_search_text

logger = logging.getLogger("legal_parser")

class LegalNode:
    """
    Represents a node in the hierarchical tree of a legal section.
    A section contains paragraphs, which contain subclauses, which contain nested lists, etc.
    """
    def __init__(self, key: str, text: str, node_type: str = "clause"):
        self.key = key
        self.text = text.strip() if text else ""
        self.node_type = node_type
        self.children: list['LegalNode'] = []

    def __repr__(self):
        return f"LegalNode(key={self.key}, type={self.node_type}, text_len={len(self.text)}, children_count={len(self.children)})"


def build_tree_from_dict(data, key: str = "", node_type: str = "clause") -> LegalNode:
    """
    Recursively builds a LegalNode tree from a nested dictionary or string representation.
    """
    if isinstance(data, str):
        return LegalNode(key=key, text=data, node_type=node_type)
    
    if not isinstance(data, dict):
        return LegalNode(key=key, text=str(data) if data is not None else "", node_type=node_type)
        
    text = data.get("text", "")
    if not isinstance(text, str):
        text = str(text) if text is not None else ""
        
    node = LegalNode(key=key, text=text, node_type=node_type)
    
    # Check for recursive sub-keys
    nested_data = None
    for nested_key in ["contains", "paragraphs", "clauses", "subclauses"]:
        if nested_key in data:
            nested_data = data[nested_key]
            break
            
    if nested_data:
        if isinstance(nested_data, dict):
            # Sort keys numerically (so '10' is after '2') and fall back to alphabetical
            sorted_keys = sorted(
                nested_data.keys(), 
                key=lambda k: (0, int(k)) if k.isdigit() else (1, k)
            )
            for k in sorted_keys:
                child_node = build_tree_from_dict(nested_data[k], key=k, node_type="clause")
                node.children.append(child_node)
        elif isinstance(nested_data, list):
            for i, child_item in enumerate(nested_data):
                child_node = build_tree_from_dict(child_item, key=str(i), node_type="clause")
                node.children.append(child_node)
                
    return node


def get_recursive_text(node: LegalNode) -> str:
    """
    Concatenates node's own text with all children's texts in logical reading order.
    """
    parts = []
    if node.text:
        parts.append(node.text)
    for child in node.children:
        child_text = get_recursive_text(child)
        if child_text:
            parts.append(child_text)
    return " ".join(parts)


def chunk_node_tree(
    node: LegalNode, 
    parent_contexts: list[str], 
    section_prefix: str, 
    max_chars: int
) -> list[str]:
    """
    Recursively splits a LegalNode tree into chunks.
    If the subtree recursive text fits in max_chars, it's emitted as a single chunk.
    Otherwise, we recurse into its children, adding the node's own text to the parent_contexts.
    """
    recursive_text = get_recursive_text(node)
    
    # If the entire subtree text fits within the max characters or it's a leaf node, keep it intact.
    if not node.children or len(recursive_text) <= max_chars:
        context_parts = []
        if section_prefix:
            context_parts.append(section_prefix)
        context_parts.extend(parent_contexts)
        
        context_str = " ".join(context_parts)
        full_text = f"{context_str} {recursive_text}" if context_str else recursive_text
        cleaned_text = clean_whitespace(full_text)
        if cleaned_text:
            return [cleaned_text]
        return []
        
    # Otherwise, split and recurse. The node's own text (if not empty) acts as parent context.
    new_parent_contexts = list(parent_contexts)
    if node.text:
        new_parent_contexts.append(node.text)
        
    chunks = []
    for child in node.children:
        child_chunks = chunk_node_tree(child, new_parent_contexts, section_prefix, max_chars)
        chunks.extend(child_chunks)
        
    return chunks


class RecursiveLegalParser:
    def __init__(self, max_chars: int = 1500):
        self.max_chars = max_chars

    def extract_sections(self, data: dict) -> list[tuple[dict, str, dict]]:
        """
        Scans top-level, Chapters, or Parts to collect all sections and their chapter metadata.
        Returns a list of (section_dict, section_key, chapter_info).
        """
        sections = []
        seen_keys = set()
        
        # 1. Top-level "Sections"
        if "Sections" in data and isinstance(data["Sections"], dict):
            for sec_key, sec_data in data["Sections"].items():
                if isinstance(sec_data, dict):
                    sections.append((sec_data, sec_key, {"chapter_id": "", "chapter_name": ""}))
                    seen_keys.add((sec_key, ""))
                    
        # 2. Chapters
        if "Chapters" in data and isinstance(data["Chapters"], dict):
            for ch_key, ch_val in data["Chapters"].items():
                if ch_key == "Sections" and isinstance(ch_val, dict):
                    for sec_key, sec_data in ch_val.items():
                        if isinstance(sec_data, dict) and (sec_key, "") not in seen_keys:
                            sections.append((sec_data, sec_key, {"chapter_id": "", "chapter_name": ""}))
                            seen_keys.add((sec_key, ""))
                elif isinstance(ch_val, dict):
                    ch_id = ch_val.get("ID", "")
                    ch_name = ch_val.get("Name", "")
                    if "Sections" in ch_val and isinstance(ch_val["Sections"], dict):
                        for sec_key, sec_data in ch_val["Sections"].items():
                            if isinstance(sec_data, dict) and (sec_key, ch_id) not in seen_keys:
                                sections.append((sec_data, sec_key, {"chapter_id": ch_id, "chapter_name": ch_name}))
                                seen_keys.add((sec_key, ch_id))
                                
        # 3. Parts
        if "Parts" in data and isinstance(data["Parts"], dict):
            for part_key, part_val in data["Parts"].items():
                if part_key == "Sections" and isinstance(part_val, dict):
                    for sec_key, sec_data in part_val.items():
                        if isinstance(sec_data, dict) and (sec_key, "") not in seen_keys:
                            sections.append((sec_data, sec_key, {"chapter_id": "", "chapter_name": ""}))
                            seen_keys.add((sec_key, ""))
                elif isinstance(part_val, dict):
                    part_id = part_val.get("ID", "")
                    part_name = part_val.get("Name", "")
                    if "Sections" in part_val and isinstance(part_val["Sections"], dict):
                        for sec_key, sec_data in part_val["Sections"].items():
                            if isinstance(sec_data, dict) and (sec_key, part_id) not in seen_keys:
                                # Map Part ID and Part Name to chapter_id and chapter_name
                                sections.append((sec_data, sec_key, {"chapter_id": part_id, "chapter_name": part_name}))
                                seen_keys.add((sec_key, part_id))
                                
        return sections

    def parse_act(self, filepath: str) -> list[dict]:
        """
        Loads a single Act JSON, parses its Preamble and all sections recursively,
        and returns a flat list of dictionaries representing chunk rows.
        """
        filename = os.path.basename(filepath)
        base_name = os.path.splitext(filename)[0]
        
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to load JSON file {filepath}: {e}")
            return []
            
        act_title = clean_whitespace(data.get("Act Title", ""))
        act_id = clean_whitespace(data.get("Act ID", ""))
        enactment_date = clean_whitespace(data.get("Enactment Date", ""))
        
        chunks = []
        
        # A. Process Preamble & Act Definition
        act_def = data.get("Act Definition")
        if act_def:
            act_def_wrapped = {"text": "", "paragraphs": act_def}
            preamble_node = build_tree_from_dict(act_def_wrapped, key="0", node_type="section")
            preamble_prefix = f"{act_title} Preamble."
            preamble_chunk_texts = chunk_node_tree(
                node=preamble_node,
                parent_contexts=[],
                section_prefix=preamble_prefix,
                max_chars=self.max_chars
            )
            for idx, text in enumerate(preamble_chunk_texts):
                is_primary = identify_primary_source("Preamble and Act Definition", text)
                legal_domain = classify_legal_domain(act_title, "Preamble and Act Definition", text)
                search_text = build_search_text(act_title, "", "PREAMBLE", "Preamble and Act Definition", text)
                
                chunks.append({
                    "chunk_id": f"{clean_chunk_id(base_name)}_preamble_chunk_{idx}",
                    "act_title": act_title,
                    "act_id": act_id,
                    "enactment_date": enactment_date,
                    "chapter_id": "",
                    "chapter_name": "",
                    "section_number": "PREAMBLE",
                    "section_heading": "Preamble and Act Definition",
                    "text": text,
                    "search_text": search_text,
                    "body_text": text,
                    "legal_domain": legal_domain,
                    "is_primary_source": is_primary,
                    "doc_type": "act"
                })

        # B. Process Sections
        sections = self.extract_sections(data)
        for sec_data, sec_key, ch_info in sections:
            sec_num = extract_section_number(sec_key)
            heading = clean_whitespace(sec_data.get("heading", ""))
            
            # Format clean section prefix (e.g., "Section 1. Short title and extent.")
            sec_prefix_parts = []
            if sec_num:
                sec_prefix_parts.append(f"Section {sec_num}.")
            if heading:
                sec_prefix_parts.append(heading)
            sec_prefix = " ".join(sec_prefix_parts)
            
            # Build LegalNode tree for the section paragraphs
            sec_node = build_tree_from_dict(sec_data, key=sec_key, node_type="section")
            
            # Recursively chunk the section tree
            sec_chunk_texts = chunk_node_tree(
                node=sec_node,
                parent_contexts=[],
                section_prefix=sec_prefix,
                max_chars=self.max_chars
            )
            
            # Normalize IDs for clean chunking
            clean_sec_num = clean_chunk_id(sec_num) if sec_num else "unknown"
            for idx, text in enumerate(sec_chunk_texts):
                is_primary = identify_primary_source(heading, text)
                legal_domain = classify_legal_domain(act_title, heading, text)
                chapter_name = clean_whitespace(ch_info["chapter_name"])
                search_text = build_search_text(act_title, chapter_name, sec_num, heading, text)
                
                chunks.append({
                    "chunk_id": f"{clean_chunk_id(base_name)}_sec_{clean_sec_num}_chunk_{idx}",
                    "act_title": act_title,
                    "act_id": act_id,
                    "enactment_date": enactment_date,
                    "chapter_id": clean_whitespace(ch_info["chapter_id"]),
                    "chapter_name": chapter_name,
                    "section_number": sec_num,
                    "section_heading": heading,
                    "text": text,
                    "search_text": search_text,
                    "body_text": text,
                    "legal_domain": legal_domain,
                    "is_primary_source": is_primary,
                    "doc_type": "act"
                })
                
        return chunks
