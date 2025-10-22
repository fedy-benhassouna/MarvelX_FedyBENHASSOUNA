# process_claim.py

import os
import json
import re
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Tuple
from datetime import datetime

# Image processing imports
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    print("⚠ Warning: PIL not available. Install Pillow.")

# Gemini imports
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    print("⚠ Warning: Google GenAI library not installed. Run: pip install google-generativeai")

# OpenAI imports
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False
    print("⚠ Warning: OpenAI library not installed. Run: pip install openai")

# Load environment variables (robust)
try:
    from dotenv import load_dotenv as _load_dotenv
    load_dotenv = _load_dotenv
except Exception:
    load_dotenv = None

# Attempt to load .env from the script directory first
# NOTE: In a production environment, use a robust secrets manager.
script_dir = Path(__file__).parent
dotenv_path = script_dir / ".env"

if load_dotenv:
    try:
        if dotenv_path.exists():
            load_dotenv(dotenv_path=str(dotenv_path))
        else:
            load_dotenv()
    except Exception:
        load_dotenv = None

# Fallback environment variable loading (simplified for API)
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_API_KEY = "AIzaSyAqI2nexJDN8sZ_8e_YJI9KIN_2blm-sc4"


if not OPENAI_API_KEY:
    print("OPENAI_API_KEY not set. LLM will not work.")
if not GEMINI_API_KEY:
    print("⚠ GEMINI_API_KEY not set. OCR will not work.")

# ============= Configuration =============
OPENAI_MODEL = "gpt-4o"
GEMINI_MODEL = "gemini-2.5-flash-lite"

# Configure Gemini
if HAS_GEMINI and GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        print("✓ Gemini configured successfully (hbib1.py)")
    except Exception as e:
        print(f"⚠ Failed to configure Gemini: {e}")

# Document type keywords for identification
DOC_TYPE_KEYWORDS = {
    "medical_certificate": [
        "medical certificate", "doctor", "hospital", "diagnosis", "patient",
        "physician", "treatment", "prescription", "clinic", "emergency",
        "admission", "discharge", "surgery", "allergic", "medication"
    ],
    "police_report": [
        "police report", "incident report", "case number", "officer",
        "station", "theft", "stolen", "crime", "investigation"
    ],
    "booking_confirmation": [
        "booking", "reservation", "confirmation", "hotel", "flight",
        "airline", "check-in", "passenger", "ticket", "itinerary",
        "booking.com", "departure", "arrival", "pnr"
    ],
    "jury_summons": [
        "jury duty", "jury service", "summons", "court", "trial",
        "jury selection", "courthouse"
    ],
    "receipt": [
        "receipt", "payment", "invoice", "total", "paid", "amount"
    ]
}

# ============= Document Processor =============
class DocumentProcessor:
    """Handles OCR using Gemini API and document type identification"""
    
    def __init__(self):
        self.documents = []
        self.gemini_client = None
        
        # Initialize Gemini client
        if HAS_GEMINI and GEMINI_API_KEY:
            try:
                self.gemini_client = genai.GenerativeModel(GEMINI_MODEL)
            except Exception as e:
                print(f"⚠ Failed to initialize Gemini client: {e}")
                self.gemini_client = None
    
    def ocr_image_with_gemini(self, image_path: Path) -> str:
        """Extract text from image using Gemini API"""
        if not self.gemini_client:
            return f"[Gemini OCR not available for {image_path.name}]"
        
        try:
            # Load image
            image = Image.open(image_path)
            
            # Create prompt for OCR (truncated for brevity, see original for full text)
            prompt = """Extract all text from this image. The image may be rotated 90°, 180°, or 270° - please detect the correct orientation and extract the text accordingly.

Please provide the complete text exactly as it appears, preserving:
- All dates, times, and numbers (in their original format)
- Names and addresses
- Any headers or titles
- Document structure and layout where possible
- Line breaks and formatting

After extracting the text, analyze the document for:
- Official stamps or seals (hospital stamps, government seals, etc.)
- Signatures (handwritten or digital)
- Form selections (checkboxes, radio buttons marked with X, ✓, or ticks)

Format your response as follows:
[EXTRACTED TEXT]
(put all the extracted text here)

[DOCUMENT VALIDATION]
Stamp/Seal: [YES/NO]
Signature: [YES/NO]

[FORM SELECTIONS]
(If the document contains forms, checkboxes, or lists with selections, list the chosen/marked items here. If none, write "No form selections detected")

IMPORTANT: 
- If the image is rotated, mentally rotate it to the correct orientation before extracting text
- Be specific about stamps and signatures - note their location and type if visible
- If stamps or signatures are unclear or partially visible, mention this
- if we dont have stamps or signatures , just say NO SIGNATURE/NO STAMP
- For forms: Identify items marked with X, ✓, checks, ticks, circles, or any other selection indicators
- List the selected options clearly (e.g., "Reason for visit: Emergency", "Diagnosis: Fracture", etc.)"""
            
            # Generate content with image
            response = self.gemini_client.generate_content([prompt, image])
            if response and response.text:
                extracted_text = response.text.strip()
                return extracted_text
            else:
                return f"[Gemini OCR returned no text for {image_path.name}]"
                
        except Exception as e:
            print(f"  ⚠ Gemini OCR error for {image_path.name}: {e}")
            return f"[Error during Gemini OCR: {str(e)}]"
    
    def extract_text_from_file(self, file_path: Path) -> str:
        """Extract text from various file formats"""
        ext = file_path.suffix.lower()
        
        try:
            # Text files (read content first)
            if ext in ['.txt', '.md']:
                text = file_path.read_text(encoding='utf-8')
                return text
            
            # Images with Gemini OCR
            elif ext in ['.png', '.jpg', '.jpeg', '.webp', '.bmp', '.gif']:
                if HAS_PIL and self.gemini_client:
                    return self.ocr_image_with_gemini(file_path)
                else:
                    return f"[Image file: {file_path.name} - Gemini OCR not available]"
            
            else:
                return f"[Unsupported file type: {ext}]"
                
        except Exception as e:
            print(f"  ⚠ Error extracting text from {file_path.name}: {e}")
            return f"[Error reading {file_path.name}]"

    def identify_document_type(self, text: str, file_path: Path = None) -> str:
        """Identify document type based on keywords and file extension (Logic as in original app.py)"""
        text_lower = text.lower()
        ext = file_path.suffix.lower() if file_path else ""
        
        # Force booking_confirmation for .md/.txt if keywords present
        if ext in ['.md', '.txt'] and any(k in text_lower for k in ["booking", "reservation", "confirmation", "flight", "airline"]):
            return "booking_confirmation"
        
        # Score each document type
        scores = {}
        for doc_type, keywords in DOC_TYPE_KEYWORDS.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[doc_type] = score
        
        # Return highest scoring type (minimum 2 keywords)
        max_score = max(scores.values())
        if max_score >= 2:
            return max(scores, key=scores.get)
        
        # Fallback to generic
        return "supporting_document"
    
    def process_files(self, file_paths: List[Path]) -> List[Dict[str, Any]]:
        """Process all files and return structured document data"""
        documents = []
        
        for file_path in file_paths:
            # Extract text
            text = self.extract_text_from_file(file_path)
            
            # Identify document type
            doc_type = self.identify_document_type(text, file_path)
            
            documents.append({
                "filename": file_path.name,
                "type": doc_type,
                "text": text,
                "preview": text[:200].replace('\n', ' ') + "..." if len(text) > 200 else text
            })
        
        return documents

    def has_plaintext_medical_doc(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Detect supporting medical documents that are in plain text formats (Logic as in original app.py)"""
        offenders: List[str] = []
        for doc in documents:
            name = doc.get("filename", "").strip()
            if not name:
                continue
            name_lower = name.lower()
            # Exclusions (assuming description.txt is for the main claim description)
            if name_lower == "description.txt":
                continue 
            ext = Path(name).suffix.lower()
            if ext in (".md", ".txt"):
                text_lower = (doc.get("text") or "").lower()
                # Detect medical indication
                is_medical = doc.get("type") == "medical_certificate" or any(
                    kw in text_lower for kw in ("medical", "hospital", "doctor", "diagnosis", "admission", "surgery")
                )
                if is_medical:
                    offenders.append(name)
        return offenders

# ============= LLM Decision Engine =============
class LLMDecisionEngine:
    """Uses GPT-4 to make claim decisions (Logic as in original app.py)"""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or OPENAI_API_KEY
        self.client = None
        self.extracted_rules = {} # Rules logic is not fully copied but kept for structure

        if not HAS_OPENAI or not self.api_key:
            return
        
        try:
            self.client = OpenAI(api_key=self.api_key)
            # Simple check, skip the actual API call for efficiency in init
        except Exception as e:
            print(f"⚠ OpenAI client initialization failed: {e}")
            self.client = None

    def _format_extracted_rules(self) -> str:
        """Produce a concise, human-readable summary of extracted_rules.json"""
        if not self.extracted_rules:
            return ""
        parts = []
        
        # Approval rules
        apr = self.extracted_rules.get("approval_rules", [])
        if apr:
            parts.append("APPROVAL RULES:")
            for r in apr:
                parts.append(f"- {r.get('rule_id','')}: {r.get('rule','')}")
        
        # Denial rules
        den = self.extracted_rules.get("denial_rules", [])
        if den:
            parts.append("DENIAL RULES:")
            for r in den:
                parts.append(f"- {r.get('rule_id','')}: {r.get('category','')} - {r.get('rule','')}")
        
        # Uncertain
        unc = self.extracted_rules.get("uncertain_rules", [])
        if unc:
            parts.append("UNCERTAIN RULES:")
            for r in unc:
                parts.append(f"- {r.get('rule_id','')}: {r.get('rule','')}")
        
        # Document validation
        docv = self.extracted_rules.get("document_validation", [])
        if docv:
            parts.append("DOCUMENT VALIDATION:")
            for r in docv:
                parts.append(f"- {r.get('rule_id','')}: {r.get('document_type','')} -> {r.get('requirement','')}")
        
        # Fraud patterns
        frd = self.extracted_rules.get("fraud_patterns", [])
        if frd:
            parts.append("FRAUD PATTERNS:")
            for r in frd:
                parts.append(f"- {r.get('pattern_id','')}: {r.get('description','')}")
        
        return "\n".join(parts) 

    def build_prompt(self, description: str, documents: List[Dict[str, Any]]) -> str:
        """Build professional prompt for LLM"""
        
        # Format documents section
        docs_section = ""
        for i, doc in enumerate(documents, 1):
            docs_section += f"\n**Document {i}: {doc['filename']}**\n"
            docs_section += f"Type: {doc['type']}\n"
            docs_section += f"Content:\n{doc['text'][:1000]}\n"
            docs_section += "-" * 60 + "\n"
        
        # Inject extracted rules summary (if available)
        extracted_rules_text = self._format_extracted_rules()
        extracted_section = f"\n\n---\n**EXTRACTED RULES FROM TRAINED SET:**\n{extracted_rules_text}\n---\n" if extracted_rules_text else ""
        
        # CRITICAL NOTE
        critical_note = "(The date could be Long Form Date / Full Text Date /Formal Date Expression and in different Language between documents ( if we have Medical admission and travel date are the same , no problem)\n"
        
        # --- CHANGED: Add explicit name matching rule and stamp-date validation ---
        prompt = f"""{critical_note}
You are an expert insurance claims assessor for a "Cancellation For Specific Reason" (CFSR) insurance policy.

**IMPORTANT NOTE:** 
- Booking confirmations may come in PDF, image, or plain text (.md/.txt) format. Consider them valid if they contain the travel date, passenger name, and booking reference.
- Minor inconsistencies in date format or text formatting should NOT trigger a denial if the essential information is present.


**YOUR TASK:**
Analyze the claim and decide: APPROVE, DENY, or UNCERTAIN

**POLICY RULES:**

1. **Trip Cancellation Coverage:**
   - Covered reasons: Medical emergency, Jury duty, Theft, Criminal incident, Accident
   - Required: Valid supporting documentation + Proof of booking
   - Medical claims MUST have: Medical certificate + Booking proof
   - Theft claims MUST have: Police report + Booking proof
   - Jury claims MUST have: Jury summons + Booking proof

2. **Personal Effects:**
   - Covered: Lost or damaged belongings
   - Required: Police report or airline acknowledgement
   - Payout: €100 per person

3. **NOT COVERED:**
   - Voluntary changes
   - Prior knowledge before policy purchase
   - Incidents outside policy period
   - Late reporting (>30 days after policy expiry)
   - Incomplete documentation

--- 

**CLAIM DESCRIPTION:**
{description}

--- 

**SUPPORTING DOCUMENTS:**
{docs_section}{extracted_section}

--- 

**INSTRUCTIONS:**
1. Check if the claim reason is covered by the policy
2. Verify all required documents are present
3. VERIFY NAMES: Confirm the claimant name in the claim description matches the name(s) on required supporting documents (medical certificate, booking confirmation, police report, jury summons). If a required supporting document shows a different person name, DENY the claim.
4. VERIFY STAMP DATES: If a supporting document shows an official stamp or seal date, compare it to the claimed date of illness/incident. If the stamp date differs by 14 days or more from the illness/incident date, DENY the claim. If stamp date is missing, skip this check.
5. Make a decision: APPROVE, DENY, or UNCERTAIN
6. Provide a clear, one-line explanation

**OUTPUT FORMAT (strict JSON):**
{{
  "decision": "APPROVE|DENY|UNCERTAIN",
  "explanation": "Clear one-line reason (max 100 characters)"
}}

**IMPORTANT:**
- Be strict about documentation requirements
- DENY if stamp-date rule (>=14 days discrepancy) applies
- Use UNCERTAIN only for genuinely ambiguous cases
- Keep explanation simple and professional
- If there is a date mismatch between documents, consider UNCERTAIN unless stamp-date rule triggers DENY
"""

        return prompt
    
    def make_decision(self, description: str, documents: List[Dict[str, Any]]) -> Dict[str, str]:
        """Ask LLM to make final decision (Logic as in original app.py)"""
        
        if not self.client:
            return {
                "decision": "UNCERTAIN",
                "explanation": "LLM not available - check OpenAI API key"
            }
        
        prompt = self.build_prompt(description, documents)
        
        try:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are a precise insurance claim decision assistant. Always respond with valid JSON."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=150
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Simplified JSON parsing from original app.py
            try:
                result = json.loads(result_text)
                if "decision" in result and "explanation" in result:
                    result["decision"] = result["decision"].upper().replace("APPROVED", "APPROVE").replace("DENIED", "DENY")
                    return result
            except json.JSONDecodeError:
                # Fallback parsing attempts (as in original app.py)
                json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', result_text, re.DOTALL)
                if json_match:
                    try:
                        return json.loads(json_match.group(1))
                    except:
                        pass

                # Final fallback
                decision_match = re.search(r'(APPROVE|DENY|UNCERTAIN)', result_text, re.IGNORECASE)
                if decision_match:
                    decision = decision_match.group(1).upper()
                    explanation_match = re.search(r'explanation["\']?\s*:\s*["\']([^"\']+)["\']', result_text, re.IGNORECASE)
                    explanation = explanation_match.group(1) if explanation_match else result_text[:100]
                    return {"decision": decision, "explanation": explanation}

            return {
                "decision": "UNCERTAIN",
                "explanation": "LLM response parsing error or bad format"
            }
            
        except Exception as e:
            return {
                "decision": "UNCERTAIN",
                "explanation": f"LLM API error: {str(e)[:50]}"
            }

# ============= API Integration Function =============

def process_claim_files(
    description_content: bytes,
    image_content: bytes,
    image_filename: str,
    supporting_content: bytes,
    supporting_filename: str,
) -> Dict[str, Any]:
    """
    Core function to process claim files from the API request.
    Uses temporary files to handle the disk-based logic.
    """
    
    # 1. Create a temporary directory to simulate the claim folder structure
    with tempfile.TemporaryDirectory() as temp_dir_str:
        temp_path = Path(temp_dir_str)

        # 2. Save uploaded files to the temporary directory
        description_file = temp_path / "description.txt"
        description_file.write_bytes(description_content)

        image_file = temp_path / image_filename
        image_file.write_bytes(image_content)
        
        supporting_file = temp_path / supporting_filename
        supporting_file.write_bytes(supporting_content)

        # Gather all files for processing
        all_files = [description_file, image_file, supporting_file]
        
        # Extract the description text (already read above, but for consistency)
        description = description_file.read_text(encoding='utf-8')

        # Filter out the main description from supporting files for the DocumentProcessor
        supporting_files_for_processing = [
            f for f in all_files if f.name != "description.txt"
        ]

        # Step 1: OCR and identify documents
        doc_processor = DocumentProcessor()
        # Process the image and supporting text file
        documents = doc_processor.process_files(supporting_files_for_processing)
        
        # Check for plaintext medical documents (excluding description.txt)
        plaintext_offenders = doc_processor.has_plaintext_medical_doc(documents)
        if plaintext_offenders:
            deny_result = {
                "decision": "DENY",
                "explanation": f"Medical document provided in text format: {', '.join(plaintext_offenders)}",
                "documents": documents
            }
            return deny_result
        
        # Step 2: LLM decision
        llm_engine = LLMDecisionEngine()
        result = llm_engine.make_decision(description, documents)
        
        # Attach the processed documents and original description for the API response
        result["claim_description"] = description
        result["processed_documents"] = documents
        result["timestamp"] = datetime.now().isoformat()
        
        return result