# api_app.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any

# IMPORTANT: Ensure your scorer.py file is in the same folder!
from scorer import calculate_score 

# --- Pydantic Data Models (Input Structure) ---
class TranscriptInput(BaseModel):
    # The transcript text is the main input required by the API.
    transcript: str
    # Duration is required for WPM but given a default for easy testing.
    duration_seconds: float = 40.0 

# --- FastAPI Application Instance ---
app = FastAPI(
    title="Nirmaan AI Scoring Tool", 
    description="API to evaluate spoken introductions based on the provided rubric. Developed by Darshana, an AI Engineer.",
    version="1.0.0"
)

# --- API Endpoints ---

@app.get("/")
def read_root():
    """
    Basic route to confirm the API is running.
    """
    return {"message": "Nirmaan AI Scoring API is running. Visit /docs for the interactive interface."}

@app.post("/score_transcript", response_model=Dict[str, Any])
def score_endpoint(data: TranscriptInput):
    """
    Receives a transcript and duration, calls the scoring logic, and returns the structured results 
    in the requested JSON format (overall_score, transcript_length, per_criterion_scores).
    """
    try:
        # 1. Call your primary, fully-functional scoring function
        results = calculate_score(data.transcript, data.duration_seconds)
        
        # 2. Format the output to match the required JSON structure
        final_output = {
            "overall_score": results.pop("overall_score"),
            "transcript_length": results.pop("transcript_length"),
            "per_criterion_scores": results # The remaining keys are the detailed criterion breakdown
        }
        
        return final_output
        
    except Exception as e:
        # Professional error handling
        print(f"Error during scoring: {e}")
        return {"error": "Processing Error", "message": f"An unexpected error occurred during scoring: {str(e)}"}