#!/usr/bin/env python3
"""
BFF API - Backend for Frontend (Updated)
Routes requests to appropriate backend services and orchestrates responses

Architecture:
Frontend → BFF API → [Search API + Rally Data API] → Unified Response
"""

from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List, Dict, Any, Union
import httpx
import asyncio
import time
import json
import re

from fastapi.middleware.cors import CORSMiddleware


# Initialize FastAPI app
app = FastAPI(
    title="Rally Analysis BFF API",
    description="Backend for Frontend - Orchestrates rally search and data retrieval",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://13.232.136.242:8100"],  # Allow both ports
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
router = APIRouter()

# Backend service URLs - CORRECTED to use the internal private IP
BACKEND_IP = "http://10.10.30.21"
SEARCH_API_URL = f"{BACKEND_IP}:8003"      # Connects to Search_llm_api.py
RALLY_DATA_API_URL = f"{BACKEND_IP}:8004"  # Connects to new_rallydata_api.py

# Request Models
class BFFRallyRequest(BaseModel):
    """Unified input from frontend"""
    video_name: str                           # "video1", "video2", etc.
    query: Optional[str] = None               # "Longest rally who won"
    rally_ids: Optional[List[int]] = None     # [17, 23] - max 2 rallies
    llm_model: Optional[str] = "gemini"       # AI model choice
    include_raw_data: Optional[bool] = False   # Include raw data in response

# Response Models
class BFFRallyResponse(BaseModel):
    """Unified output to frontend"""
    success: bool
    execution_path: str                       # "query_based", "direct_rally", "hybrid"
    processing_time: float
    video_name: str
    search_results: Optional[Dict[str, Any]] = None
    rally_data: List[Dict[str, Any]] = []
    summary: str                              # Human-readable summary
    metadata: Dict[str, Any] = {}             # Processing details
    timestamp: str

# Helper function to extract multiple rally IDs
def extract_multiple_rally_ids(response_text: str) -> List[str]:
    """Extract multiple rally IDs from response text"""
    try:
        if not response_text:
            return []
            
        rally_patterns = [
            r'[Rr]ally\s+(\d+)',
            r'[Rr]ally\s+ID\s+(\d+)',
            r'[Rr]ally\s+number\s+(\d+)',
            r'[Rr]ally\s+#(\d+)'
        ]
        
        rally_ids = set()
        
        for pattern in rally_patterns:
            matches = re.findall(pattern, response_text, re.IGNORECASE)
            for match in matches:
                if match.isdigit() and 1 <= int(match) <= 100:
                    rally_ids.add(match)
        
        sorted_ids = sorted(list(rally_ids), key=int)
        print(f"✅ Found multiple rally IDs: {sorted_ids}")
        return sorted_ids
        
    except Exception as e:
        print(f"❌ Error extracting multiple rally IDs: {e}")
        return []

# .............................................................................................................................
# API 1: Health check
@router.get("/")
async def health_check():
    """Health check endpoint"""
    search_status = await check_service_health(SEARCH_API_URL)
    rally_data_status = await check_service_health(RALLY_DATA_API_URL)
    
    return JSONResponse(
        status_code=200,
        content={
            "status": "BFF API is running!",
            "version": "1.0.0",
            "backend_services": {
                "search_api": search_status,
                "rally_data_api": rally_data_status
            },
            "endpoints": ["/analyze", "/docs"]
        }
    )

# .............................................................................................................................
# API 2: Main unified rally analysis endpoint
@router.post("/analyze", response_model=BFFRallyResponse)
async def analyze_rallies(request: BFFRallyRequest):
    """Main BFF endpoint - Routes to appropriate backend services"""
    start_time = time.time()
    
    try:
        execution_path = determine_execution_path(request)
        print(f"🚀 Executing path: {execution_path}")
        
        if execution_path == "query_based":
            result = await execute_query_based_flow(request)
        elif execution_path == "direct_rally":
            result = await execute_direct_rally_flow(request)
        elif execution_path == "hybrid":
            result = await execute_hybrid_flow(request)
        else:
            raise HTTPException(status_code=400, detail="Invalid request: provide either query or rally_ids")
        
        end_time = time.time()
        processing_time = round(end_time - start_time, 2)
        
        return BFFRallyResponse(
            success=True,
            execution_path=execution_path,
            processing_time=processing_time,
            video_name=request.video_name,
            search_results=result.get("search_results"),
            rally_data=result.get("rally_data", []),
            summary=result.get("summary", "Analysis completed successfully"),
            metadata={
                "llm_model_used": request.llm_model,
                "rally_ids_processed": result.get("rally_ids_processed", []),
                "backend_calls": result.get("backend_calls", [])
            },
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S")
        )
        
    except Exception as e:
        end_time = time.time()
        processing_time = round(end_time - start_time, 2)
        
        print(f"❌ BFF Error: {str(e)}")
        
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "execution_path": "error",
                "processing_time": processing_time,
                "video_name": request.video_name,
                "search_results": None,
                "rally_data": [],
                "summary": "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!",
                "metadata": {"error_details": str(e)},
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
        )

# .............................................................................................................................
# EXECUTION PATH FUNCTIONS

def determine_execution_path(request: BFFRallyRequest) -> str:
    """Determine which execution path to take based on request"""
    has_query = request.query and request.query.strip()
    has_rally_ids = request.rally_ids and len(request.rally_ids) > 0
    
    if has_query and not has_rally_ids:
        return "query_based"
    elif has_rally_ids and not has_query:
        return "direct_rally"  
    elif has_query and has_rally_ids:
        return "hybrid"
    else:
        return "invalid"

async def execute_query_based_flow(request: BFFRallyRequest) -> Dict[str, Any]:
    """Flow 1: Query-Based Processing - Enhanced for multiple rally extraction"""
    result = {
        "search_results": None,
        "rally_data": [],
        "summary": "",
        "rally_ids_processed": [],
        "backend_calls": []
    }
    
    # Step 1: Call Search API
    search_response = await call_search_api(request.query, request.video_name, request.llm_model)
    result["search_results"] = search_response
    result["backend_calls"].append("search_api")
    
    if not search_response:
        result["summary"] = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
        return result
    
    # Check for iteration limit error
    rally_id = search_response.get("rally_id")
    response_text = search_response.get("response_text", "")
    
    # Handle iteration limit - check if response_text is a string first
    if isinstance(response_text, str) and ("iteration limit" in response_text.lower() or "time limit" in response_text.lower()):
        result["search_results"]["rally_id"] = None
        result["search_results"]["response_text"] = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
        result["summary"] = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
        return result
    
    # Step 2: Extract all rally IDs from search response (for comparison queries)
    # Only extract rally IDs if response_text is a string
    all_rally_ids = []
    if isinstance(response_text, str):
        all_rally_ids = extract_multiple_rally_ids(response_text)
    
    # If no multiple rallies found, use single rally_id
    if not all_rally_ids and rally_id and rally_id != "null":
        all_rally_ids = [rally_id]
    
    if all_rally_ids:
        rally_ids = [int(rid) for rid in all_rally_ids]
        result["rally_ids_processed"] = rally_ids
        
        # Step 3: Call Rally Data API for all found rallies
        rally_data_responses = await call_rally_data_api_multiple(rally_ids, request.video_name)
        result["rally_data"] = rally_data_responses
        result["backend_calls"].append("rally_data_api")
        
        # Step 4: Create comprehensive summary
        search_text = response_text
        rally_details = format_rally_data_summary(rally_data_responses)
        result["summary"] = f"{search_text}\n\nDetailed Rally Information:\n{rally_details}"
    else:
        # Handle JSON responses properly
        response_text = search_response.get("response_text", "")
        if isinstance(response_text, dict):
            # If it's a JSON object, convert to string for summary
            import json
            result["summary"] = json.dumps(response_text, indent=2)
        else:
            result["summary"] = response_text or "No specific rally found for this query"
    
    return result

async def execute_direct_rally_flow(request: BFFRallyRequest) -> Dict[str, Any]:
    """Flow 2: Direct Rally Data Retrieval"""
    result = {
        "search_results": None,
        "rally_data": [],
        "summary": "",
        "rally_ids_processed": request.rally_ids,
        "backend_calls": ["rally_data_api"]
    }
    
    # Validate max 5 rally IDs
    if len(request.rally_ids) > 5:
        request.rally_ids = request.rally_ids[:5]  # Take first 5 only
    
    # Call Rally Data API
    rally_data_responses = await call_rally_data_api_multiple(request.rally_ids, request.video_name)
    result["rally_data"] = rally_data_responses
    
    # Create summary
    result["summary"] = format_rally_data_summary(rally_data_responses)
    
    return result

async def execute_hybrid_flow(request: BFFRallyRequest) -> Dict[str, Any]:
    """Flow 3: Hybrid Processing"""
    result = {
        "search_results": None,
        "rally_data": [],
        "summary": "",
        "rally_ids_processed": [],
        "backend_calls": []
    }
    
    # Step 1: Call Search API
    search_response = await call_search_api(request.query, request.video_name, request.llm_model)
    result["search_results"] = search_response
    result["backend_calls"].append("search_api")
    
    # Step 2: Collect all rally IDs (from search + provided)
    rally_ids_set = set(request.rally_ids)  # Start with provided IDs
    
    if search_response and search_response.get("rally_id"):
        search_rally_id = search_response.get("rally_id")
        if search_rally_id != "null":
            rally_ids_set.add(int(search_rally_id))
    
    # Also extract multiple rally IDs from search response
    response_text = search_response.get("response_text", "") if search_response else ""
    multiple_rally_ids = extract_multiple_rally_ids(response_text)
    for rid in multiple_rally_ids:
        rally_ids_set.add(int(rid))
    
    rally_ids = list(rally_ids_set)[:5]  # Max 5 rallies
    result["rally_ids_processed"] = rally_ids
    
    # Step 3: Call Rally Data API for all rallies
    if rally_ids:
        rally_data_responses = await call_rally_data_api_multiple(rally_ids, request.video_name)
        result["rally_data"] = rally_data_responses
        result["backend_calls"].append("rally_data_api")
    
    # Step 4: Create comprehensive summary
    search_text = search_response.get("response_text", "") if search_response else ""
    rally_details = format_rally_data_summary(result["rally_data"])
    result["summary"] = f"Query Analysis: {search_text}\n\nRally Details:\n{rally_details}"
    
    return result

# .............................................................................................................................
# BACKEND API CALL FUNCTIONS

async def call_search_api(query: str, video_name: str, llm_model: str) -> Optional[Dict[str, Any]]:
    """Call Search API and return response"""
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{SEARCH_API_URL}/search",
                json={
                    "query": query,
                    "video_name": video_name
                }
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ Search API error: {response.status_code}")
                return None
                
    except Exception as e:
        print(f"❌ Search API call failed: {str(e)}")
        return None

async def call_rally_data_api_single(rally_id: int, video_name: str) -> Optional[Dict[str, Any]]:
    """Call Rally Data API for a single rally"""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{RALLY_DATA_API_URL}/rally",
                json={
                    "video_id": video_name,
                    "rally_id": str(rally_id)
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                # Extract just the raw_data from the response
                if data.get("success") and data.get("data") and data["data"].get("raw_data"):
                    return data["data"]["raw_data"]
                elif data.get("success") and data.get("data"):
                    # If no raw_data, return the data directly
                    return data["data"]
                else:
                    return None
            else:
                print(f"❌ Rally Data API error for rally {rally_id}: {response.status_code}")
                return None
                
    except Exception as e:
        print(f"❌ Rally Data API call failed for rally {rally_id}: {str(e)}")
        return None

async def call_rally_data_api_multiple(rally_ids: List[int], video_name: str) -> List[Dict[str, Any]]:
    """Call Rally Data API for multiple rallies in parallel"""
    tasks = []
    for rally_id in rally_ids:
        task = call_rally_data_api_single(rally_id, video_name)
        tasks.append(task)
    
    responses = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Filter successful responses
    successful_responses = []
    for i, response in enumerate(responses):
        if isinstance(response, dict) and response is not None:
            successful_responses.append(response)
        else:
            print(f"❌ Failed to get data for rally {rally_ids[i]}")
    
    return successful_responses

# .............................................................................................................................
# HELPER FUNCTIONS

async def check_service_health(service_url: str) -> str:
    """Check if backend service is running"""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{service_url}/")
            return "online" if response.status_code == 200 else "offline"
    except:
        return "offline"

def format_rally_data_summary(rally_data_list: List[Dict[str, Any]]) -> str:
    """Format rally data into human-readable summary"""
    if not rally_data_list:
        return "No rally data available"
    
    summaries = []
    for rally_response in rally_data_list:
        if rally_response.get("success") and rally_response.get("data"):
            data = rally_response["data"]
            rally_id = data.get("rally_id", "Unknown")
            duration = data.get("duration", "N/A")
            winner = data.get("winner", "N/A")
            player_a_hits = data.get("player_a_hits", "N/A")
            player_b_hits = data.get("player_b_hits", "N/A")
            
            summary = f"Rally {rally_id}: Duration={duration}s, Winner={winner}, Hits A/B={player_a_hits}/{player_b_hits}"
            summaries.append(summary)
    
    return "\n".join(summaries) if summaries else "No valid rally data found"

# Add router to app
app.include_router(router)

# Run the API (for development)
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Enhanced BFF API...")
    print(f"🔍 Search API: {SEARCH_API_URL}")
    print(f"📊 Rally Data API: {RALLY_DATA_API_URL}")
    print("✨ New features:")
    print("   - Multi-rally extraction from search results")
    print("   - Friendly error messages for iteration limits")
    print("   - Clean JSON output without null fields")
    uvicorn.run(app, host="0.0.0.0", port=8005)
