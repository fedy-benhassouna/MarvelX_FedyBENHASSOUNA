# Insurance Claim Processing System

An AI-powered insurance claim assessment API that uses LLM (GPT-4) and OCR (Gemini) to automatically evaluate travel insurance claims based on policy rules and supporting documentation.

## 🎯 Project Overview

This system automates the decision-making process for "Cancellation For Specific Reason" (CFSR) insurance claims by:
- Extracting text from documents using Gemini OCR
- Identifying document types (medical certificates, booking confirmations, police reports, etc.)
- Applying complex business rules to determine claim validity
- Providing structured decisions (APPROVE/DENY/UNCERTAIN) with clear explanations

## 🚀 Features

- **Multi-format Document Processing**: Handles images (JPG, PNG, WEBP), text files (TXT, MD), and PDFs
- **Intelligent OCR**: Automatically detects document orientation and extracts text with high accuracy
- **Rule-based Decision Engine**: Implements 30+ business rules including fraud detection, date validation, and name verification
- **RESTful API**: Clean FastAPI endpoints for claim submission and retrieval
- **Comprehensive Validation**: Checks for document completeness, authenticity markers (stamps, signatures), and policy compliance

## 📋 Prerequisites

- Python 3.8+
- OpenAI API Key (for GPT-4)
- Google Gemini API Key (for OCR)
- Virtual environment tool (recommended)

## 🔧 Installation

### 1. Clone the Repository

```bash
git clone "https://github.com/fedy-benhassouna/MarvelX_FedyBENHASSOUNA.git"
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Required packages:**
```
fastapi
uvicorn[standard]
pydantic
python-multipart
google-generativeai
openai
pillow
python-dotenv
```

### 4. Configure API Keys

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```


## 🏃 Running the Application

### Start the API Server

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: `http://localhost:8000`


## 📁 Project Structure

```
insurance-claim-processing/
│
├── api.py                      # FastAPI application and endpoints
├── process_claim.py            # Core claim processing logic
├── extracted_rules.json        # Business rules and policy definitions
├── processed_claims.json       # Training data and examples
├── .env                        # Environment variables (not in repo)
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🎓 Decision-Making Logic

See [DECISION_LOGIC.md](./DECISION_LOGIC.md) for detailed explanation of the AI-powered decision engine.

## 🔍 System Architecture

```
Client Request
    ↓
FastAPI Endpoint (api.py)
    ↓
Document Processor (process_claim.py)
    ├─→ Gemini OCR (text extraction)
    └─→ Document Type Classification
    ↓
LLM Decision Engine (process_claim.py)
    ├─→ Rule-based validation
    ├─→ GPT-4 analysis
    └─→ Decision generation
    ↓
Structured Response
```

## 📚 API Documentation

### Interactive Swagger UI

Once the server is running, visit the **interactive Swagger documentation** at:

```
http://localhost:8000/docs
```

Here you can:
- View all available endpoints
- See request/response schemas
- **Test endpoints directly** in your browser
- Try different file uploads and parameters in real-time

Just open the link and click "Try it out" on any endpoint to test it yourself! 🚀

### Alternative ReDoc Documentation

For a read-only, organized view of the API documentation , you can check the api documentation pdf

