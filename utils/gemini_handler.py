"""
Google Gemini API handler for Paper Reader Chatbot
"""

import google.generativeai as genai
from typing import Optional
import os
from dotenv import load_dotenv

load_dotenv()


class GeminiHandler:
    """Handle interactions with Google Gemini API"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-pro')
        self.chat_history = []
    
    def build_prompt(
        self, 
        paper_content: str, 
        user_question: str,
        explanation_level: str,
        depth: str
    ) -> str:
        """Build a comprehensive prompt for Gemini"""
        
        level_hint = {
            "beginner": "Explain using simple words, avoid technical terms where possible.",
            "intermediate": "Explain with moderate technical depth, define key terms clearly.",
            "expert": "Provide detailed technical analysis, assume knowledge of the field."
        }
        
        depth_hint = {
            "quick_summary": "Keep your answer concise, maximum 2-3 sentences.",
            "detailed_analysis": "Provide comprehensive analysis with examples and detailed context."
        }
        
        prompt = f"""You are an expert academic paper analyst assistant.

PAPER CONTENT:
{paper_content[:3000]}  # Limit context to avoid token limits

USER QUESTION: {user_question}

GUIDELINES:
- Language style: Academic but accessible
- Explanation level: {explanation_level}. {level_hint.get(explanation_level, "")}
- Depth of analysis: {depth}. {depth_hint.get(depth, "")}
- Focus on: All aspects (methodology, findings, implications, limitations)
- Provide answer based ONLY on the paper content provided
- If information is not in the paper, say so clearly

Please provide your response:"""
        
        return prompt
    
    def ask_question(
        self,
        paper_content: str,
        question: str,
        explanation_level: str = "intermediate",
        depth: str = "detailed_analysis"
    ) -> str:
        """Ask a question about the paper and get response from Gemini"""
        
        try:
            prompt = self.build_prompt(paper_content, question, explanation_level, depth)
            response = self.model.generate_content(prompt)
            
            # Store in chat history for context
            self.chat_history.append({
                "question": question,
                "response": response.text,
                "level": explanation_level,
                "depth": depth
            })
            
            return response.text
        except Exception as e:
            raise Exception(f"Error communicating with Gemini API: {str(e)}")
    
    def summarize_paper(
        self,
        paper_content: str,
        explanation_level: str = "intermediate"
    ) -> str:
        """Generate a summary of the paper"""
        
        summary_prompt = f"""Analyze this academic paper and provide a comprehensive summary.

PAPER CONTENT:
{paper_content[:3000]}

Please provide:
1. Main Research Question/Problem
2. Methodology Used
3. Key Findings
4. Main Contributions
5. Limitations and Future Work

Explanation level: {explanation_level}
Keep it academic but clear."""
        
        try:
            response = self.model.generate_content(summary_prompt)
            return response.text
        except Exception as e:
            raise Exception(f"Error generating summary: {str(e)}")
    
    def get_chat_history(self) -> list:
        """Get chat history"""
        return self.chat_history
    
    def clear_chat_history(self):
        """Clear chat history"""
        self.chat_history = []
