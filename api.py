from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
from uuid import uuid4
import process_claim
import random
import string
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from pathlib import Path
import json

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Insurance Claim Processing API",
    description="""
This API provides **AI-enhanced insurance claim processing** using **Gemini OCR** and **OpenAI** reasoning models.

### 🧩 Features
- Upload and process insurance claim documents  
- Generate LLM-based claim decisions (Approve / Deny / Uncertain)  
- Retrieve and list claims from persistent JSON storage  
- Access structured decision explanations and document previews  

**Tech Stack:** FastAPI · Gemini OCR · OpenAI LLM · JSON Storage
""",
    version="1.0.0",
    contact={
        "name": "Fedy Ben Hassouna",
        "email": "fedybenhassouna@gmail.com",
    },
    license_info={
        "name": "MIT License",
        "url": "https://opensource.org/licenses/MIT",
    },
    docs_url="/docs",            # Swagger UI
    redoc_url="/redoc",          # ReDoc UI
    openapi_url="/openapi.json"  # Raw OpenAPI JSON schema
)

# --- Enable CORS ---
origins = [
    "http://localhost:8080",
    "http://localhost:8000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- JSON File Storage Configuration ---
CLAIMS_FILE = Path("./claims.json")

def _ensure_claims_file_exists():
    """Create claims.json if it doesn't exist"""
    if not CLAIMS_FILE.exists():
        with open(CLAIMS_FILE, 'w') as f:
            json.dump({}, f, indent=2)

def load_all_claims() -> Dict[str, Dict[str, Any]]:
    """Load all claims from JSON file"""
    _ensure_claims_file_exists()
    try:
        with open(CLAIMS_FILE, 'r') as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠ Error loading claims from file: {e}")
        return {}

def save_claim(claim_id: str, claim_data: Dict[str, Any]) -> None:
    """Save a single claim to JSON file"""
    claims = load_all_claims()
    claims[claim_id] = claim_data
    try:
        with open(CLAIMS_FILE, 'w') as f:
            json.dump(claims, f, indent=2, default=str)
    except Exception as e:
        print(f"⚠ Error saving claim to file: {e}")

def get_claim(claim_id: str) -> Dict[str, Any] | None:
    """Retrieve a specific claim by ID"""
    claims = load_all_claims()
    return claims.get(claim_id)

def delete_claim(claim_id: str) -> bool:
    """Delete a specific claim"""
    claims = load_all_claims()
    if claim_id in claims:
        del claims[claim_id]
        try:
            with open(CLAIMS_FILE, 'w') as f:
                json.dump(claims, f, indent=2, default=str)
            return True
        except Exception as e:
            print(f"⚠ Error deleting claim from file: {e}")
            return False
    return False

def get_stats() -> Dict[str, Any]:
    """Get statistics about stored claims"""
    claims = load_all_claims()
    total = len(claims)
    approved = sum(1 for c in claims.values() if c.get("decision") == "APPROVE")
    denied = sum(1 for c in claims.values() if c.get("decision") == "DENY")
    uncertain = sum(1 for c in claims.values() if c.get("decision") == "UNCERTAIN")
    
    return {
        "total_claims": total,
        "decisions": {
            "APPROVE": approved,
            "DENY": denied,
            "UNCERTAIN": uncertain
        }
    }

# --- Pydantic Models ---
class ProcessedDocument(BaseModel):
    filename: str
    type: str
    text: str
    preview: str

class ClaimDecisionResponse(BaseModel):
    claim_id: str
    decision: str
    explanation: str
    claim_description: str
    processed_documents: List[ProcessedDocument]
    timestamp: str
    error: str | None = None 

class ClaimListResponse(BaseModel):
    claims: List[Dict[str, str]]

class ClaimStatsResponse(BaseModel):
    total_claims: int
    decisions: Dict[str, int]

# --- Endpoints ---
@app.post(
    "/claims",
    response_model=ClaimDecisionResponse,
    status_code=201,
    tags=["Claims"],
    summary="Submit a new claim",
    description="Uploads claim files (description, image, supporting document) and returns AI-based decision."
)
async def submit_claim(
    description: UploadFile = File(..., description="The 'description.txt' file content."),
    image: UploadFile = File(..., description="The main image file (e.g., JPG, WEBP)."),
    supporting: UploadFile = File(..., description="A supporting document file (e.g., MD, another image)."),
):
    try:
        # Read file contents
        description_content = await description.read()
        image_content = await image.read()
        supporting_content = await supporting.read()
        full_description = f"Original Description:\n{description_content.decode('utf-8')}"
        
        # Process the claim using AI
        claim_result = process_claim.process_claim_files(
            description_content=full_description.encode('utf-8'),
            image_content=image_content,
            image_filename=image.filename,
            supporting_content=supporting_content,
            supporting_filename=supporting.filename,
        )

        # Generate unique ID and save
        claim_id = "claim " + random.choice(string.ascii_uppercase)
        claim_result["claim_id"] = claim_id
        save_claim(claim_id, claim_result)

        return claim_result

    except Exception as e:
        print(f"Error processing claim: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error during claim processing: {str(e)}")

@app.get(
    "/claims/{claim_id}",
    response_model=ClaimDecisionResponse,
    tags=["Claims"],
    summary="Retrieve claim decision",
    description="Fetch the AI-generated decision and related document data for a given claim ID."
)
async def retrieve_claim_decision(claim_id: str):
    claim_data = get_claim(claim_id)
    if not claim_data:
        raise HTTPException(status_code=404, detail=f"Claim with ID '{claim_id}' not found.")
    return claim_data

@app.get(
    "/claims",
    response_model=ClaimListResponse,
    tags=["Claims"],
    summary="List all processed claims",
    description="Returns all stored claims with their decisions and explanations."
)
async def list_all_processed_claims():
    claims = load_all_claims()
    claim_list = []
    for claim_id, data in claims.items():
        claim_list.append({
            "claim_id": claim_id,
            "decision": data.get("decision", "N/A"),
            "explanation": data.get("explanation", "")
        })
    return {"claims": claim_list}

@app.get(
    "/claims/stats",
    response_model=ClaimStatsResponse,
    tags=["Analytics"],
    summary="Get claim statistics",
    description="Retrieve aggregated statistics (total, approved, denied, uncertain)."
)
async def claim_statistics():
    return get_stats()

# --- Custom Swagger (OpenAPI) Configuration ---
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    # Optional logo for Swagger UI
    openapi_schema["info"]["x-logo"] = {
        "url": "https://cdn-icons-png.flaticon.com/512/891/891462.png"
    }
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi
