#!/usr/bin/env python3
"""
Query Expansion Module for Construction Domain
"""

import re
from typing import List

class ConstructionQueryExpander:
    """Expands construction queries with domain-specific synonyms"""
    
    def __init__(self):
        """Initialize with construction domain vocabulary"""
        self.synonyms = {
            # Walls and structures
            "wall": ["masonry wall", "load-bearing wall", "structural wall", "partition wall"],
            "walls": ["masonry walls", "load-bearing walls", "structural walls", "partition walls"],
            "thickness": ["width", "dimension", "size", "gauge"],
            
            # Foundations
            "foundation": ["footing", "base", "substructure", "foundation base"],
            "foundations": ["footings", "bases", "substructures", "foundation bases"],
            "dig": ["excavate", "trench", "bury", "set depth"],
            
            # Concrete and materials
            "concrete": ["cement mix", "concrete mix", "concrete composition", "structural concrete"],
            "brick": ["clay brick", "masonry unit", "structural brick", "ceramic brick"],
            "steel": ["rebar", "reinforcement", "structural steel", "metal bars"],
            
            # Problems and solutions
            "cracks": ["fissures", "fissuring", "cracking", "structural damage"],
            "cold": ["freezing", "thermal loss", "heat loss", "cold spots"],
            "water": ["moisture", "dampness", "leakage", "infiltration"],
            
            # Safety and compliance
            "safety": ["protection", "security", "risk prevention", "hazard prevention"],
            "rules": ["regulations", "standards", "codes", "guidelines"],
            
            # Construction processes
            "build": ["construct", "erect", "fabricate", "assemble"],
            "pour": ["cast", "place", "install", "set"],
            "insulate": ["weatherproof", "thermal protect", "seal", "isolate"]
        }
        
        # Category-specific keywords
        self.category_keywords = {
            "standards": ["code", "regulation", "requirement", "specification", "norm"],
            "materials": ["property", "characteristic", "composition", "mix", "grade"],
            "guides": ["method", "procedure", "step", "instruction", "tutorial"],
            "problems": ["issue", "defect", "failure", "damage", "remediation"],
            "safety": ["protection", "hazard", "precaution", "equipment", "measure"]
        }
    
    def expand_query(self, query: str, max_expansions: int = 3) -> List[str]:
        """
        Expand query with synonyms and semantic variations
        
        Args:
            query: Original user query
            max_expansions: Maximum number of expanded queries to generate
            
        Returns:
            List of query variations including original
        """
        query_lower = query.lower()
        expansions = [query]  # Always include original
        
        # Find matching terms and expand
        for term, synonyms in self.synonyms.items():
            if term in query_lower:
                for syn in synonyms[:max_expansions]:
                    expanded = self._replace_word_preserving_case(query, term, syn)
                    if expanded != query and expanded not in expansions:
                        expansions.append(expanded)
                        if len(expansions) >= max_expansions + 1:  # +1 for original
                            return expansions[:max_expansions + 1]
        
        # Add category-specific terms if no expansions found
        if len(expansions) == 1:
            for category, keywords in self.category_keywords.items():
                if category in query_lower:
                    for keyword in keywords[:2]:
                        expanded = f"{query} {keyword}"
                        if expanded not in expansions:
                            expansions.append(expanded)
                        if len(expansions) >= max_expansions + 1:
                            return expansions[:max_expansions + 1]
        
        return expansions[:max_expansions + 1]
    
    def _replace_word_preserving_case(self, text: str, old_word: str, new_word: str) -> str:
        """
        Replace a word in text while preserving original case pattern
        """
        # Function to determine case pattern
        def get_case_pattern(word):
            if word.isupper():
                return "upper"
            elif word.islower():
                return "lower"
            elif word.istitle():
                return "title"
            return "mixed"
        
        # Get case pattern of old word
        pattern = get_case_pattern(old_word)
        
        # Apply case pattern to new word
        if pattern == "upper":
            new_word = new_word.upper()
        elif pattern == "lower":
            new_word = new_word.lower()
        elif pattern == "title":
            new_word = new_word.title()
        
        # Use regex to replace whole word only
        pattern = r'\b' + re.escape(old_word) + r'\b'
        return re.sub(pattern, new_word, text, flags=re.IGNORECASE, count=1)

# Example usage
if __name__ == "__main__":
    expander = ConstructionQueryExpander()
    
    test_queries = [
        "How thick should walls be for a two-story house?",
        "My garden walls keep cracking after winter",
        "What concrete should I use for a strong foundation?",
        "Water keeps leaking into my basement",
        "How to make temporary power on site safe?"
    ]
    
    print("="*60)
    print("CONSTRUCTION QUERY EXPANSION EXAMPLES")
    print("="*60)
    
    for query in test_queries:
        print(f"\n📝 Original: {query}")
        expansions = expander.expand_query(query, max_expansions=2)
        for i, exp in enumerate(expansions, 1):
            marker = "✓" if i == 1 else "→"
            print(f"  {marker} {exp}")