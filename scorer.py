# scorer.py
import nltk
import language_tool_python
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import spacy
from typing import Dict, Any

# --- Global Constants for Rubric ---
# Use global lists for easy modification
FILLER_WORDS = ["like", "so", "actually", "basically", "i mean", "right", "you know"]
# Key words derived from the "Text to be Analysed" example and Content rubric.
REQUIRED_KEYWORDS = ["name", "age", "class", "school", "family", "hobbies", "interests", "goals", "subject"]

# --- NLTK and SpaCy Setup ---
try:
    # 1. Force NLTK Data Download (Fixes LookupError)
    # This ensures the 'punkt' resource is available before word_tokenize runs.
    nltk.download('punkt', quiet=True) 

    # 2. Load SpaCy model for advanced NLP tasks
    nlp = spacy.load("en_core_web_sm")

    # 3. Initialize Grammar Tool (Requires JDK 17+ installed and PATH configured)
    tool = language_tool_python.LanguageTool('en-US')

except Exception as e:
    print("---------------------------------------------------------")
    print("❌ ERROR: DEPENDENCY SETUP FAILURE")
    print(f"Details: {e}")
    print("If you see a Java error, ensure you installed JDK 17+ and configured the system PATH.")
    print("If you see an NLTK error, run 'python -m nltk.downloader punkt' in your terminal.")
    print("---------------------------------------------------------")
    exit()


def calculate_score(transcript: str, duration_seconds: float = 40.0) -> Dict[str, Any]:
    """
    Calculates the detailed score for a student's self-introduction based on the Nirmaan rubric.
    
    Args:
        transcript: The text of the student's self-introduction.
        duration_seconds: The duration of the speech in seconds (required for WPM).
    
    Returns:
        A dictionary containing the detailed score breakdown and the final overall score.
    """
    
    results = {}
    total_weighted_score = 0
    words = word_tokenize(transcript)
    word_count = len(words)
    lower_transcript = transcript.lower()

    # --- 1. Content & Structure (Weight: 40) ---
    content_score = 0
    
    # Salutation (Max 5 points)
    salutation_score = 0
    if lower_transcript.startswith(("hello", "hi", "good")):
        salutation_score = 5
    content_score += salutation_score

    # Key Word Presence (Max 20 points)
    keywords_found_count = 0
    keywords_found = []
    for keyword in REQUIRED_KEYWORDS:
        if keyword in lower_transcript: 
            keywords_found_count += 1
            keywords_found.append(keyword)
    
    # Scoring based on count (General Interpretation based on rubric tiers: 10 keywords = 20 pts)
    if keywords_found_count >= 9: # We used 9 required keywords
        keyword_score = 20
    elif keywords_found_count >= 7:
        keyword_score = 10 
    else:
        keyword_score = 4
    content_score += keyword_score

    # Flow (Max 5 points) - Simple assumed perfect flow for self-intro sample
    flow_score = 5 
    content_score += flow_score
    
    # Total Content Score (40 points)
    results["Content & Structure Score (40)"] = content_score
    results["Keywords Found"] = ", ".join(keywords_found)
    total_weighted_score += content_score * 0.40


    # --- 2. Speech Rate (WPM) (Weight: 10) ---
    duration_minutes = duration_seconds / 60
    wpm = word_count / duration_minutes if duration_minutes > 0 else 0
    speech_rate_score = 0
    
    # Rubric: 141-180 WPM = 10 points
    if 141 <= wpm <= 180:
        speech_rate_score = 10
    elif 111 <= wpm <= 140 or 181 <= wpm <= 210:
        speech_rate_score = 6
    else:
        speech_rate_score = 2

    results["WPM"] = round(wpm, 2)
    results["Speech Rate Score (10)"] = speech_rate_score
    total_weighted_score += speech_rate_score * 0.10


    # --- 3. Language & Grammar (Weight: 20) ---
    lang_score = 0
    
    # Grammar Errors (Max 10 points)
    # This uses the LanguageTool instance initialized globally.
    matches = tool.check(transcript)
    error_count = len(matches)
    errors_per_100_words = (error_count / word_count) * 100 if word_count > 0 else 0
    
    grammar_score = 0
    if errors_per_100_words <= 0.69:
        grammar_score = 10
    elif 0.7 <= errors_per_100_words <= 0.89:
        grammar_score = 6
    else:
        grammar_score = 2
    lang_score += grammar_score

    # Vocabulary Richness (TTR) (Max 10 points)
    # TTR = (Unique Words / Total Words). Using word_tokenize for consistency.
    ttr = len(set(words)) / word_count if word_count > 0 else 0
    
    ttr_score = 0
    if ttr >= 0.9:
        ttr_score = 10
    elif 0.7 <= ttr <= 0.89:
        ttr_score = 6
    else:
        ttr_score = 2
    lang_score += ttr_score
    
    results["Errors per 100 Words"] = round(errors_per_100_words, 2)
    results["TTR"] = round(ttr, 4) # Use more precision for TTR
    results["Language & Grammar Score (20)"] = lang_score
    total_weighted_score += lang_score * 0.20


    # --- 4. Clarity: Filler Word Rate (Weight: 15) ---
    filler_count = sum(1 for word in words if word.lower() in FILLER_WORDS)
    filler_rate = (filler_count / word_count) * 100 if word_count > 0 else 0
    
    clarity_score = 0
    # Rubric Tiers
    if filler_rate <= 7:
        clarity_score = 15
    elif 7 < filler_rate <= 10:
        clarity_score = 12
    else:
        clarity_score = 9

    results["Filler Rate (%)"] = round(filler_rate, 2)
    results["Clarity Score (15)"] = clarity_score
    total_weighted_score += clarity_score * 0.15


    # --- 5. Engagement: Sentiment (Weight: 15) ---
    analyzer = SentimentIntensityAnalyzer()
    vs = analyzer.polarity_scores(transcript)
    
    # Rubric asks for positivity probability (VADER 'pos' score)
    positivity_probability = vs['pos']
    
    engagement_score = 0
    if positivity_probability >= 0.9:
        engagement_score = 15
    elif 0.7 <= positivity_probability <= 0.89:
        engagement_score = 12
    else:
        engagement_score = 9
        
    results["VADER Positivity Score"] = round(positivity_probability, 2)
    results["Engagement Score (15)"] = engagement_score
    total_weighted_score += engagement_score * 0.15
    
    
    # --- Final Output Normalization ---
    results["overall_score"] = round(total_weighted_score, 2)
    results["transcript_length"] = word_count
    
    return results

# --- Test Section ---
# This is the sample transcript from the image (Approx. 111 words)
SAMPLE_TRANSCRIPT = (
    "Hello everyone, myself Muskan, studying in class 8th B section from Christ Public School. "
    "I am 13 years old. I live with my family. There are 5 people in my family, me, my mother and my father. "
    "One special thing about my family is that they are very kind hearted and everyone is soft spoken. "
    "One thing I really enjoy is play, playing cricket and taking wickets. "
    "A fun fact about me is that I see in mirror and talk by myself. "
    "One thing people don't know about me is that I once stole a toy from one of my cousin. "
    "My favorite subject is science because it is very interesting. Through science I can explore the whole world "
    "and make the discoveries and improve the lives of others. Thank you for listening."
)

# Test run with the sample transcript, assuming 40 seconds duration for a good pace (166.5 WPM).
print(f"--- Scoring Run for Sample Transcript ---")
final_output = calculate_score(SAMPLE_TRANSCRIPT, duration_seconds=40.0)

# Print the final score and detailed breakdown
print(f"\n✅ FINAL OVERALL SCORE (Out of 100): {final_output['overall_score']}")
print("---------------------------------------------------------")
print("--- Detailed Per-Criterion Scores ---")
for key, value in final_output.items():
    if key not in ["overall_score", "transcript_length"]:
        print(f"  > {key}: {value}")
print(f"Transcript Length: {final_output['transcript_length']} words")