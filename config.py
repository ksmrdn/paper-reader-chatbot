# Configuration for Paper Reader Chatbot

# Fixed Parameters
LANGUAGE_STYLE = "academic"
FOCUS_AREA = "all"  # Covers: methodology, findings, implications, limitations

# Interactive Parameters (User selects)
EXPLANATION_LEVELS = {
    "beginner": {
        "description": "Simple explanations with minimal jargon",
        "prompt_modifier": "Explain using simple words, avoid technical terms where possible"
    },
    "intermediate": {
        "description": "Balanced explanation with some technical terms",
        "prompt_modifier": "Explain with moderate technical depth, define key terms"
    },
    "expert": {
        "description": "In-depth analysis with technical details",
        "prompt_modifier": "Provide detailed technical analysis, assume knowledge of the field"
    }
}

DEPTH_LEVELS = {
    "quick_summary": {
        "description": "Brief overview in 2-3 sentences",
        "prompt_modifier": "Provide a concise answer in 2-3 sentences maximum"
    },
    "detailed_analysis": {
        "description": "Comprehensive analysis with examples",
        "prompt_modifier": "Provide a detailed, comprehensive analysis with examples and context"
    }
}

# Gemini API Configuration
GEMINI_MODEL = "gemini-pro"
MAX_TOKENS = 2048
TEMPERATURE = 0.7

# Paper Parser Configuration
PDF_SECTIONS = ["abstract", "introduction", "methodology", "findings", "conclusion", "references"]
