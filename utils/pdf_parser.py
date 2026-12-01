"""
PDF Parser utility for extracting text and structure from academic papers
"""

import pdfplumber
from typing import Dict, List, Optional


class PaperParser:
    """Extract and parse academic paper content from PDF"""
    
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.raw_text = ""
        self.metadata = {}
        
    def extract_text(self) -> str:
        """Extract all text from PDF"""
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                text = ""
                for page in pdf.pages:
                    text += (page.extract_text() or "") + "\n"  # None on image-only pages
                self.raw_text = text
                return text
        except Exception as e:
            raise Exception(f"Error extracting text from PDF: {str(e)}")
    
    def get_metadata(self) -> Dict:
        """Extract PDF metadata"""
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                self.metadata = {
                    "total_pages": len(pdf.pages),
                    "metadata": pdf.metadata
                }
                return self.metadata
        except Exception as e:
            raise Exception(f"Error extracting metadata: {str(e)}")
    
    def extract_first_page(self) -> str:
        """Extract text from first page (usually contains title, abstract)"""
        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                if len(pdf.pages) > 0:
                    return pdf.pages[0].extract_text() or ""
                return ""
        except Exception as e:
            raise Exception(f"Error extracting first page: {str(e)}")
    
    def get_paper_info(self) -> Dict:
        # Make sure metadata is populated
        if not self.metadata:
            self.get_metadata()
        
        return {
            "file_name": self.pdf_path.split("/")[-1],
            "metadata": {
                "total_pages": self.metadata.get("total_pages", 0)
            },
            "preview": self.extract_first_page()[:500] + "..."
        }
