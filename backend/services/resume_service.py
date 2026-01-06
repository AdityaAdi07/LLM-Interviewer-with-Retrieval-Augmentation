import re
from pdfminer.high_level import extract_text
from typing import Dict, Any

class ResumeService:
    def __init__(self):
        self.SECTION_TITLES = [
            'PERSONAL INFO', 'CONTACT', 'EDUCATION', 'EXPERIENCE', 'PROJECTS', 
            'SKILLS', 'PROGRAMMING LANGUAGES', 'COURSEWORK', 'AWARDS', 
            'CERTIFICATIONS'
        ]

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extracts raw text from a PDF file using pdfminer.six."""
        try:
            text = extract_text(pdf_path)
            return text.strip()
        except Exception as e:
            print(f"Error extracting text from PDF: {e}")
            return ""

    def segment_resume_sections(self, text: str) -> Dict[str, str]:
        """
        Segments the raw resume text into sections based on predefined titles.
        """
        if not text:
            return {}

        # Normalize text
        text = re.sub(r'\s*\n\s*', '\n', text).strip()
        
        pattern = r'\n(' + '|'.join(self.SECTION_TITLES) + r')\n'
        segments = re.split(pattern, text, flags=re.IGNORECASE)
        
        if not segments:
            return {"Unparsed_Content": text}

        structured_data = {}
        current_section = "PERSONAL_INFO"
        
        initial_content = segments[0].strip()
        if initial_content:
            structured_data[current_section] = initial_content

        for i in range(1, len(segments), 2):
            if i + 1 < len(segments):
                header = segments[i].strip().upper().replace(' ', '_')
                content = segments[i+1].strip()
                
                if 'PROGRAMMING_LANGUAGES' in header or 'SKILLS' in header:
                    current_section = 'SKILLS_OR_LANGUAGES'
                elif 'EDUCATION' in header:
                    current_section = 'EDUCATION'
                elif 'PROJECTS' in header:
                    current_section = 'PROJECTS'
                elif 'COURSEWORK' in header:
                    current_section = 'COURSEWORK'
                else:
                    current_section = header
                
                if current_section in structured_data:
                    structured_data[current_section] += "\n\n" + content
                else:
                    structured_data[current_section] = content

        return structured_data

    def process_resume(self, pdf_path: str) -> Dict[str, str]:
        raw_text = self.extract_text_from_pdf(pdf_path)
        segmented_data = self.segment_resume_sections(raw_text)
        
        # Filter/Map to standard keys as per notebook logic
        inputs = {}
        inputs['personal_info'] = segmented_data.get('PERSONAL_INFO', segmented_data.get('CONTACT', ''))
        inputs['education'] = segmented_data.get('EDUCATION', '')
        inputs['coursework'] = segmented_data.get('EDUCATION', '') # Mapping coursework to education block if not distinct
        inputs['projects'] = segmented_data.get('PROJECTS', '')
        inputs['programming_languages'] = segmented_data.get('SKILLS_OR_LANGUAGES', '')
        
        # Clean up empty keys
        return {k: v for k, v in inputs.items() if v}

resume_service = ResumeService()
