#!/usr/bin/env python3
"""
Rally Search API - Gemini-only version for badminton match video analysis

API Flow:
BFF API → Search API → Gemini AI Agent → MongoDB → Parse Response → BFF API

Supported LLM Model:
- gemini: routes to reactgg_sc.py
"""

from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Union, Dict, Any, TYPE_CHECKING
import re
import time
import sys
import os

# Add AI directory to path for type checking and IDE support
_ai_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../AI'))
if _ai_path not in sys.path:
    sys.path.insert(0, _ai_path)

# Type checking import for IDE support
if TYPE_CHECKING:
    try:
        from reactgg_sc import agent_executor  # type: ignore
    except ImportError:
        pass  # Runtime import handled in function

# Initialize FastAPI app and router
app = FastAPI(
    title="Rally Search API",
    description="AI-powered rally analysis for badminton match videos using Gemini",
    version="1.0.0"
)

# Add CORS middleware for BFF communication
# CORS middleware removed: Only BFF API is called from frontend

router = APIRouter()

# Request/Response Models
class RallySearchRequest(BaseModel):
    """Input structure from BFF API"""
    query: str                              # "Which rally did player A have most hits?"
    video_name: str                         # "video1", "video2", etc.

class RallySearchResponse(BaseModel):
    """Output structure to BFF API"""
    rally_id: Optional[str]                 # "17" or null  
    response_text: Union[str, Dict[str, Any]]  # Full AI response (can be string or JSON object)
    query_processed: str                    # Original query
    video_name: str                         # Video processed
    processing_time: float                  # Time taken

class ExtendedSearchResponse(BaseModel):
    """Extended response with multiple rally IDs"""
    rally_ids: List[str] = []               # Multiple rally IDs found
    confidence_score: Optional[float] = None # AI confidence
    query_type: Optional[str] = None        # "longest", "shortest", "comparison", etc.

# .............................................................................................................................
# API 1: Health check
@router.get("/")
async def health_check():
    """Health check endpoint to verify API is running"""
    return JSONResponse(
        status_code=200,
        content={
            "status": "Rally Search API is running!",
            "version": "1.0.0",
            "model": "gemini",
            "endpoints": ["/search", "/search-extended", "/docs"],
            "connected_to": "MongoDB rally_inference collection",
            "ai_agent": "reactgg_sc.py (Google Gemini Flash)"
        }
    )

# .............................................................................................................................
# API 2: Main rally search endpoint
@router.post("/search", response_model=RallySearchResponse)
async def search_rallies(request: RallySearchRequest):
    """
    Main rally search endpoint using Gemini AI
    
    Routes query to Gemini AI model and returns parsed response
    """
    start_time = time.time()
    
    try:
        print(f"🔍 Processing query: '{request.query}' for {request.video_name}")
        
        # Route to Gemini AI agent and get response
        ai_response = await route_to_gemini_agent(
            query=request.query,
            video_name=request.video_name
        )
        
        if not ai_response:
            raise Exception("Gemini AI agent returned empty response")
        
        # Check if response contains JSON data (for rally intensity queries)
        parsed_response = parse_json_response(ai_response)

        # Parse response to extract rally_id
        rally_id = extract_rally_id(ai_response)

        # Try to extract formatted rally durations if present
        def extract_formatted_rally_durations(agent_response: str) -> str:
            import re
            match = re.search(r'FINAL ANSWER:\s*(.*?)(?:\n+JSON Data:|\n+AGENT INSTRUCTION:|--- END OF RESPONSE ---|$)', agent_response, re.DOTALL)
            if match:
                return match.group(1).strip()
            return agent_response

        end_time = time.time()
        duration = round(end_time - start_time, 2)

        print(f"✅ Query processed in {duration}s, Rally ID: {rally_id}")
        print(f"🔍 DEBUG: Final parsed_response type: {type(parsed_response)}")
        print(f"🔍 DEBUG: Final parsed_response value: {parsed_response}")

        # If the original agent response contains a formatted section, prefer it for user display
        if isinstance(parsed_response, dict):
            # If the original ai_response contains a formatted section, extract and use it
            formatted = extract_formatted_rally_durations(ai_response)
            return JSONResponse(
                status_code=200,
                content={
                    "rally_id": rally_id,
                    "response_text": formatted,
                    "query_processed": request.query,
                    "video_name": request.video_name,
                    "processing_time": duration
                }
            )
        else:
            return RallySearchResponse(
                rally_id=rally_id,
                response_text=parsed_response,
                query_processed=request.query,
                video_name=request.video_name,
                processing_time=duration
            )
        
    except Exception as e:
        end_time = time.time()
        duration = round(end_time - start_time, 2)
        
        print(f"❌ Query failed in {duration}s: {str(e)}")
        
        return JSONResponse(
            status_code=500,
            content={
                "rally_id": None,
                "response_text": f"Search failed: {str(e)}",
                "query_processed": request.query,
                "video_name": request.video_name,
                "processing_time": duration,
                "error": True
            }
        )

# .............................................................................................................................
# API 3: Extended search with multiple results
@router.post("/search-extended", response_model=ExtendedSearchResponse)
async def search_rallies_extended(request: RallySearchRequest):
    """
    Extended search that can return multiple rally IDs
    Useful for queries like "Compare rally 5 and rally 10"
    """
    start_time = time.time()
    
    try:
        # Route to Gemini AI agent
        ai_response = await route_to_gemini_agent(request.query, request.video_name)
        
        # Extract multiple rally IDs
        rally_ids = extract_multiple_rally_ids(ai_response)
        
        # Determine query type
        query_type = classify_query_type(request.query)
        
        end_time = time.time()
        duration = round(end_time - start_time, 2)
        
        return ExtendedSearchResponse(
            rally_ids=rally_ids,
            confidence_score=0.85,  # TODO: Implement actual confidence scoring
            query_type=query_type
        )
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

# .............................................................................................................................
# Helper Functions

async def route_to_gemini_agent(query: str, video_name: str) -> str:
    """
    Route query to Gemini AI agent
    
    Args:
        query: User's natural language query
        video_name: Video identifier (video1, video2, etc.)
        
    Returns:
        Gemini AI agent response text
    """
    try:
        print(f"🤖 Routing to Gemini agent for video {video_name}")
        
        # Enhanced query with better context
        enhanced_query = f"Video: {video_name} - Query: {query}"
        
        # Import and use the Gemini AI agent
        # Path is already added at module level for IDE support
        try:
            from reactgg_sc import agent_executor  # type: ignore
            print("✅ Successfully imported Gemini agent")
        except ImportError as e:
            print(f"❌ Failed to import reactgg: {e}")
            raise Exception("Failed to load Gemini AI agent")

        # Execute the query with enhanced context
        print(f"🔄 Executing query with Gemini agent...")
        response = agent_executor.invoke({"input": enhanced_query})
        
        output = response.get('output', '')
        if not output:
            raise Exception("Gemini agent returned empty output")
            
        print(f"✅ Gemini response length: {len(output)} characters")
        return output
        
    except Exception as e:
        error_msg = f"Failed to run Gemini AI agent: {str(e)}"
        print(f"❌ {error_msg}")
        raise Exception(error_msg)

def extract_rally_id(response_text: str) -> Optional[str]:
    """
    Extract the PRIMARY rally ID from AI response text
    For multiple rallies, use extract_multiple_rally_ids()
    """
    try:
        if not response_text:
            return None
            
        # Check for iteration limit or timeout messages
        if "iteration limit" in response_text.lower() or "time limit" in response_text.lower():
            return "error_limit"
            
        print(f"🔍 Extracting rally ID from: {response_text[:100]}...")
        
        # Enhanced patterns for rally ID extraction - ONLY look for actual rally references
        rally_patterns = [
            r'(?:In\s+)?[Rr]ally\s+(\d+)',          # "Rally 17", "In Rally 17"
            r'(?:In\s+)?[Rr]ally\s+ID\s+(\d+)',     # "rally ID 17"  
            r'(?:In\s+)?[Rr]ally\s+number\s+(\d+)', # "rally number 17"
            r'[Rr]ally\s+#(\d+)',                   # "Rally #17"
            r'(?:segment|episode)\s+(\d+)',         # "segment 17"
            r'(?:The\s+)?(\d+)(?:st|nd|rd|th)\s+rally', # "The 17th rally"
        ]
        
        for pattern in rally_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            if matches:
                # Return the first match found
                rally_id = matches[0]
                print(f"✅ Found rally ID: {rally_id}")
                return rally_id
        
        # REMOVE the problematic contextual patterns that extract wrong numbers
        # Only return None if no actual rally reference is found
        print("⚠️ No rally ID found in response")
        return None
        
    except Exception as e:
        print(f"❌ Error extracting rally ID: {e}")
        return None

def extract_multiple_rally_ids(response_text: str) -> List[str]:
    """Extract multiple rally IDs from response (enhanced for comparison queries)"""
    try:
        if not response_text:
            return []
            
        rally_patterns = [
            r'[Rr]ally\s+(\d+)',
            r'[Rr]ally\s+ID\s+(\d+)',
            r'[Rr]ally\s+number\s+(\d+)',
            r'[Rr]ally\s+#(\d+)'
        ]
        
        rally_ids = set()  # Use set to avoid duplicates
        
        for pattern in rally_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            for match in matches:
                if match.isdigit() and 1 <= int(match) <= 100:
                    rally_ids.add(match)
        
        # Sort rally IDs for consistent ordering
        sorted_ids = sorted(list(rally_ids), key=int)
        print(f"✅ Found multiple rally IDs: {sorted_ids}")
        return sorted_ids
        
    except Exception as e:
        print(f"❌ Error extracting multiple rally IDs: {e}")
        return []

def classify_query_type(query: str) -> str:
    """Classify the type of query for better processing"""
    query_lower = query.lower()
    
    if any(word in query_lower for word in ["longest", "maximum", "most", "highest"]):
        return "maximum"
    elif any(word in query_lower for word in ["shortest", "minimum", "least", "lowest"]):
        return "minimum"
    elif any(word in query_lower for word in ["compare", "vs", "versus", "difference"]):
        return "comparison"
    elif any(word in query_lower for word in ["average", "mean", "typical"]):
        return "average"
    elif any(word in query_lower for word in ["total", "sum", "count"]):
        return "aggregation"
    else:
        return "general"

def parse_json_response(response_text: str):
    """Parse JSON response from AI agent for rally intensity queries"""
    try:
        # Look for JSON content in the response - check multiple patterns
        json_start = -1
        json_content = ""
        
        # Try different patterns for "FINAL ANSWER" - with and without spaces
        patterns = ["FINAL ANSWER:", "Final Answer:", "final answer:", "FINAL ANSWER: ", "Final Answer: ", "final answer: "]
        for pattern in patterns:
            if pattern in response_text:
                json_start = response_text.find(pattern) + len(pattern)
                json_content = response_text[json_start:].strip()
                break
        
        if json_start != -1:
            # Try to parse as JSON
            import json
            parsed_json = json.loads(json_content)
            print(f"🔍 DEBUG: Successfully parsed JSON from FINAL ANSWER: {type(parsed_json)} - {parsed_json}")
            return parsed_json
        else:
            # If no "FINAL ANSWER" found, try to parse the entire response as JSON
            import json
            try:
                # Check if the response looks like JSON (starts with { and ends with })
                trimmed_response = response_text.strip()
                if trimmed_response.startswith('{') and trimmed_response.endswith('}'):
                    parsed_json = json.loads(trimmed_response)
                    print(f"🔍 DEBUG: Successfully parsed entire response as JSON: {type(parsed_json)} - {parsed_json}")
                    return parsed_json
            except (json.JSONDecodeError, ValueError):
                pass
            
            # If no "FINAL ANSWER" found and not JSON, return original response
            print(f"🔍 DEBUG: No FINAL ANSWER found and not JSON, returning original: {type(response_text)}")
            return response_text
    except (json.JSONDecodeError, ValueError) as e:
        # If JSON parsing fails, return original response
        print(f"🔍 DEBUG: JSON parsing failed: {e}, returning original: {type(response_text)}")
        return response_text

def validate_video_name(video_name: str) -> bool:
    """Validate video name format"""
    # Allow formats like: video1, video2, match_001, etc.
    pattern = r'^[a-zA-Z0-9_-]+$'
    return bool(re.match(pattern, video_name))

# .............................................................................................................................
# API 4: Query validation endpoint
@router.post("/validate-query")
async def validate_query(request: dict):
    """Validate query before processing"""
    query = request.get("query", "")
    video_name = request.get("video_name", "")
    
    validation_result = {
        "valid": True,
        "issues": [],
        "suggestions": []
    }
    
    # Validate query
    if not query or len(query.strip()) < 3:
        validation_result["valid"] = False
        validation_result["issues"].append("Query too short")
    
    # Validate video name
    if not video_name or not validate_video_name(video_name):
        validation_result["valid"] = False
        validation_result["issues"].append("Invalid video name format")
        validation_result["suggestions"].append("Use format like: video1, video2, match_001")
    
    # Suggest query improvements
    if "rally" not in query.lower():
        validation_result["suggestions"].append("Consider including 'rally' in your query")
    
    return JSONResponse(content=validation_result)

# Add router to app
app.include_router(router)

# Run the API (for development)
if __name__ == "__main__":
    import uvicorn
    # ai_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../AI'))
    # if ai_path not in sys.path:
    #         sys.path.insert(0, ai_path)
    # print(f"[DEBUG] Absolute path for AI import: {ai_path}")
    #route_to_gemini_agent("longest rally", "video1")
    print("🚀 Starting Gemini-only Search API...")
    print("🤖 AI Model: Gemini (reactgg_sc.py)")
    uvicorn.run(app, host="0.0.0.0", port=8003)
