#!/usr/bin/env python3
"""
Enhanced BFF API with Logging Service - Backend for Frontend (Updated)
Routes requests to appropriate backend services and logs user interactions

Architecture:
Frontend → BFF API → [Search API + Rally Data API] → Unified Response
                 ↓
            Logging Service → MongoDB (user_activity_logs collection)

Features:
- Single document per query-response pair
- Storage abstraction for easy MongoDB → S3 migration
- Minimal database writes (one write per complete interaction)
- Clean separation of concerns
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
from datetime import datetime
from pymongo import MongoClient
import uuid
import os
from abc import ABC, abstractmethod

from fastapi.middleware.cors import CORSMiddleware
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../')))
from app.settings import settings

import certifi
from langchain_google_genai import ChatGoogleGenerativeAI

# MongoDB Configuration
MONGO_URL = settings.MONGO_URL
DATABASE_NAME = settings.MONGO_DB_NAME
COLLECTION_NAME = "query_history_log"

# Initialize FastAPI app
app = FastAPI(
    title="Rally Analysis BFF API with Logging",
    description="Backend for Frontend - Orchestrates rally search, data retrieval, and user activity logging",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    # Enable public origins for server deployment; comment out localhost for production
        allow_origins=[
            "http://localhost:3000",
            "http://localhost:3001",
            "http://localhost:3002",
            "http://13.232.136.242:8100",
            "https://13.232.136.242:8100"

    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()



# Backend service URLs
# Use server public IP for deployment; comment out localhost
#BACKEND_IP = "http://127.0.0.1"  # local testing
BACKEND_IP = "http://10.10.30.21"  # server public IP
SEARCH_API_URL = f"{BACKEND_IP}:8003"      # Connects to Search_llm_api.py
RALLY_DATA_API_URL = f"{BACKEND_IP}:8004"  # Connects to new_rallydata_api.py


# ===== STORAGE ABSTRACTION LAYER =====

class StorageInterface(ABC):
    """Abstract interface for storage operations"""
    
    @abstractmethod
    async def store_log_entry(self, log_data: Dict[str, Any]) -> bool:
        """Store a complete log entry"""
        pass
    
    @abstractmethod
    async def get_user_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get user query history"""
        pass

class MongoDBStorage(StorageInterface):
    """MongoDB implementation of storage interface"""
    
    def __init__(self):
        try:
            self.client = MongoClient(MONGO_URL, tlsCAFile=certifi.where())
            self.db = self.client[DATABASE_NAME]
            self.collection = self.db[COLLECTION_NAME]
            # Create indexes for better performance
            self.collection.create_index("user_id")
            self.collection.create_index("timestamp")
            self.collection.create_index([("user_id", 1), ("timestamp", -1)])
            print("✅ MongoDB connection established")
        except Exception as e:
            print(f"❌ MongoDB connection failed: {e}")
            self.client = None
    
    async def store_log_entry(self, log_data: Dict[str, Any]) -> bool:
        """Store complete log entry in MongoDB"""
        try:
            if not self.client:
                return False
            
            # Remove None values to keep documents clean
            clean_data = {k: v for k, v in log_data.items() if v is not None}
            
            result = self.collection.insert_one(clean_data)
            return bool(result.inserted_id)
        except Exception as e:
            print(f"❌ MongoDB store error: {e}")
            return False
    
    async def get_user_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get user query history from MongoDB"""
        try:
            if not self.client:
                return []
            
            cursor = self.collection.find(
                {"user_id": user_id}, 
                {"_id": 0}  # Exclude MongoDB _id field
            ).sort("timestamp", -1).limit(limit)
            
            return list(cursor)
        except Exception as e:
            print(f"❌ MongoDB retrieve error: {e}")
            return []

class S3Storage(StorageInterface):
    """S3 implementation of storage interface (Future)"""
    
    def __init__(self):
        # TODO: Initialize S3 client when migration happens
        self.s3_client = None
        print("⚠️ S3Storage not implemented yet")
    
    async def store_log_entry(self, log_data: Dict[str, Any]) -> bool:
        """Store log entry in S3 (Future implementation)"""
        # TODO: Implement S3 storage logic
        # Example: Store as JSON files partitioned by date/user
        # s3_key = f"user_logs/{user_id}/{date}/{query_id}.json"
        return False
    
    async def get_user_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get user history from S3 (Future implementation)"""
        # TODO: Implement S3 retrieval logic
        return []

# ===== LOGGING SERVICE =====

class LoggingService:
    """Centralized logging service with storage abstraction"""
    
    def __init__(self, storage_type: str = "mongodb"):
        if storage_type == "mongodb":
            self.storage = MongoDBStorage()
        elif storage_type == "s3":
            self.storage = S3Storage()
        else:
            raise ValueError(f"Unsupported storage type: {storage_type}")
    
    def generate_query_id(self) -> str:
        """Generate unique query ID"""
        return f"query_{int(time.time())}_{str(uuid.uuid4())[:8]}"
    
    async def log_complete_interaction(
        self,
        user_id: str,
        video_id: str,
        query: str,
        response: Dict[str, Any],
        processing_time: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Log minimal query-response interaction document (compact storage)."""
        query_id = self.generate_query_id()
        timestamp = datetime.utcnow().isoformat()

        # Extract minimal fields from response/metadata
        try:
            search_results = response.get("search_results") if isinstance(response, dict) else None
            rally_id = None
            if isinstance(search_results, dict):
                rally_id = search_results.get("rally_id")

            # rally_ids_processed may be under metadata or directly in response
            rally_ids_processed_list = []
            if isinstance(response, dict):
                if isinstance(response.get("metadata"), dict):
                    rally_ids_processed_list = response["metadata"].get("rally_ids_processed", []) or []
                rally_ids_processed_list = response.get("rally_ids_processed", rally_ids_processed_list) or rally_ids_processed_list

            if not isinstance(rally_ids_processed_list, list):
                rally_ids_processed_list = []
            rally_ids_processed_str = "[" + ", ".join(str(r) for r in rally_ids_processed_list) + "]"

            # Add summary_markdown only if provided by upstream (no hardcoded formatting)
            summary_markdown = None
            if isinstance(response, dict) and response.get("summary_markdown"):
                summary_markdown = response["summary_markdown"]

            llm_model = None
            if isinstance(response, dict) and isinstance(response.get("metadata"), dict):
                llm_model = response["metadata"].get("llm_model_used") or response["metadata"].get("llm_model")
            if isinstance(metadata, dict) and not llm_model:
                llm_model = metadata.get("llm_model")

            minimal_entry = {
                "query_id": query_id,
                "user_id": user_id,
                "video_id": video_id,
                "query": query,
                "rally_id": rally_id,
                "rally_ids_processed": rally_ids_processed_str,
                "summary_markdown": summary_markdown,
                "processing_time": processing_time,
                "llm_model": llm_model,
                "timestamp": timestamp,
                "status": "completed"
            }
        except Exception as e:
            print(f"❌ Failed to build minimal log entry, storing fallback: {e}")
            minimal_entry = {
                "query_id": query_id,
                "user_id": user_id,
                "video_id": video_id,
                "query": query,
                "summary_markdown": None,
                "processing_time": processing_time,
                "timestamp": timestamp,
                "status": "completed"
            }

        # Store minimal entry only
        success = await self.storage.store_log_entry(minimal_entry)

        if success:
            print(f"✅ Logged interaction (minimal): {query_id}")
        else:
            print(f"❌ Failed to log interaction: {query_id}")

        return success
    
    async def get_user_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get user query history"""
        return await self.storage.get_user_history(user_id, limit)

# Initialize logging service (easy to switch storage types)
logging_service = LoggingService(storage_type="mongodb")

# Request Models
class BFFRallyRequest(BaseModel):
    """Unified input from frontend"""
    user_id: str                              # Required: User identifier
    video_name: str                           # "video1", "video2", etc.
    query: Optional[str] = None               # "Longest rally who won"
    rally_ids: Optional[List[int]] = None     # [17, 23] - max 2 rallies
    llm_model: Optional[str] = "gemini"       # AI model choice
    include_raw_data: Optional[bool] = False  # Include raw data in response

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
    query_id: Optional[str] = None            # Added for tracking

# Helper function to extract multiple rally IDs
# Removed hardcoded markdown formatter in favor of LLM-only formatting

async def generate_summary_markdown_llm(summary_text: str,
                                        rally_data: Optional[List[Dict[str, Any]]] = None,
                                        search_results: Optional[Dict[str, Any]] = None,
                                        video_name: Optional[str] = None,
                                        query: Optional[str] = None,
                                        execution_path: Optional[str] = None,
                                        processing_time: Optional[float] = None,
                                        timestamp: Optional[str] = None,
                                        query_id: Optional[str] = None,
                                        llm_model: Optional[str] = "gemini") -> str:
    """
    Use the configured LLM to produce a well-structured markdown summary.

    Falls back to the local formatter if LLM is unavailable or errors.
    """
    try:
        if not settings.GOOGLE_API_KEY:
            raise RuntimeError("Missing GOOGLE_API_KEY")

        model_name = settings.GEMINI_MODEL
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.GOOGLE_API_KEY,
            temperature=0.2,
            max_tokens=1200,
            timeout=90
        )
        print(f"✅ Gemini API (LLM) connection successful: model={model_name}")

        # Build a concise but rich instruction for markdown-only output
        rally_rows = []
        if rally_data:
            for r in rally_data[:20]:  # limit rows to keep prompt compact
                rally_rows.append({
                    "rally_id": r.get("rally_id"),
                    "duration": r.get("duration"),
                    "player_a_hits": r.get("player_a_hits"),
                    "player_b_hits": r.get("player_b_hits"),
                    "winner": r.get("winner"),
                    "rally_score": r.get("rally_score")
                })

        llm_response_hint = None
        if search_results and isinstance(search_results.get("response_text"), str):
            llm_response_hint = search_results.get("response_text")

        system_instructions = (
            "You are a Markdown formatter. Your ONLY job is to convert the provided summary text into clean, user-friendly Markdown. "
            "Do NOT invent, explain, elaborate, interpret, or add any information beyond what is in the summary. "
            "If the summary itself contains structured data, you MAY use a Markdown table, but NEVER create extra or empty columns. "
            "Use headings, bullet points, bold/italics, or emojis to make the output visually attractive and easy to read. "
            "Ensure the Markdown is minimal, readable, and faithful to the summary."
        )


        user_payload = {
            "video_name": video_name,
            "user_query": query,
            "summary": summary_text,
            "llm_response_hint": llm_response_hint,
            "rallies_table_rows": rally_rows
        }

        prompt = (
        f"{system_instructions}\n\n"
            "Format the following summary as Markdown. "
            "Do NOT add, explain, interpret, or elaborate—only reformat what is given. "
            "Use headings for sections (e.g., Rally 1, Rally 2), bullet points for details, and bold for key stats. "
            "Use tables ONLY if the summary contains naturally tabular data. "
            "Return only the Markdown; do not add extra text.\n\n"
            f"SUMMARY:\n{summary_text}\n\n"
            "Return only the final Markdown output."
        )



        result_msg = llm.invoke(prompt)
        content = getattr(result_msg, "content", None) or str(result_msg)
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Empty LLM response")
        return content
    except Exception:
        # Fallback to plain text without structure
        return summary_text or ""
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

# ===== API ENDPOINTS =====

@router.get("/")
async def health_check():
    """Health check endpoint"""
    search_status = await check_service_health(SEARCH_API_URL)
    rally_data_status = await check_service_health(RALLY_DATA_API_URL)
    
    return JSONResponse(
        status_code=200,
        content={
            "status": "Enhanced BFF API with Logging is running!",
            "version": "2.0.0",
            "backend_services": {
                "search_api": search_status,
                "rally_data_api": rally_data_status
            },
            "logging": {
                "enabled": True,
                "storage": "mongodb",
                "database": DATABASE_NAME,
                "collection": COLLECTION_NAME
            },
            "endpoints": ["/analyze", "/user-history", "/docs"]
        }
    )



@router.post("/analyze")
@router.post("/smartjournal/analyze") # update this 
async def analyze_rallies(request: BFFRallyRequest):
    """Main BFF endpoint returning only markdown summary for frontend"""
    start_time = time.time()
    query_id = logging_service.generate_query_id()
    try:
        # Validate required fields
        if not request.user_id:
            raise HTTPException(status_code=400, detail="user_id is required")

        execution_path = determine_execution_path(request)
        print(f"🚀 Executing path: {execution_path} for user: {request.user_id}")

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

        # Prepare both summary and summary_markdown for frontend (LLM-powered; no hardcoded formatting)
        summary_value = result.get("summary", "Analysis completed successfully")
        timestamp = datetime.utcnow().isoformat()
        summary_markdown = await generate_summary_markdown_llm(
            summary_text=summary_value,
            rally_data=result.get("rally_data"),
            search_results=result.get("search_results"),
            video_name=request.video_name,
            query=request.query,
            execution_path=execution_path,
            processing_time=processing_time,
            timestamp=timestamp,
            query_id=query_id,
            llm_model=request.llm_model
        )

        # Log the complete interaction (single write to MongoDB)
        asyncio.create_task(logging_service.log_complete_interaction(
            user_id=request.user_id,
            video_id=request.video_name,
            query=request.query or f"Direct rally query: {request.rally_ids}",
            response={**result, "summary_markdown": summary_markdown},
            processing_time=processing_time,
            metadata={"llm_model": request.llm_model}
        ))

        return JSONResponse(content={"summary": summary_value, "summary_markdown": summary_markdown})
    except Exception as e:
        end_time = time.time()
        processing_time = round(end_time - start_time, 2)
        print(f"❌ BFF Error: {str(e)}")
    summary_markdown = "_Error: Unable to process your request._"
    return JSONResponse(status_code=500, content={"summary": summary_value, "summary_markdown": summary_markdown})

# Removed markdown-only endpoint

@router.get("/user-history/{user_id}")
async def get_user_history(user_id: str, limit: int = 10):
    """Get user's query history"""
    try:
        history = await logging_service.get_user_history(user_id, limit)
        return JSONResponse(
            status_code=200,
            content={
                "success": True,
                "user_id": user_id,
                "history": history,
                "count": len(history)
            }
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )

# ===== EXECUTION PATH FUNCTIONS (Same as before) =====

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
    """Flow 1: Query-Based Processing"""
    result = {
        "search_results": None,
        "rally_data": [],
        "summary": "",
        "rally_ids_processed": [],
        "backend_calls": []
    }
    
    # Call Search API
    search_response = await call_search_api(request.query, request.video_name, request.llm_model)
    result["search_results"] = search_response
    result["backend_calls"].append("search_api")
    
    if not search_response:
        result["summary"] = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
        return result
    
    # Extract rally IDs and get rally data
    rally_id = search_response.get("rally_id")
    response_text = search_response.get("response_text", "")
    
    if isinstance(response_text, str) and ("iteration limit" in response_text.lower() or "time limit" in response_text.lower()):
        result["search_results"]["rally_id"] = None
        result["search_results"]["response_text"] = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
        result["summary"] = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
        return result
    
    all_rally_ids = []
    if isinstance(response_text, str):
        all_rally_ids = extract_multiple_rally_ids(response_text)
    
    if not all_rally_ids and rally_id and rally_id != "null":
        all_rally_ids = [rally_id]
    
    if all_rally_ids:
        rally_ids = [int(rid) for rid in all_rally_ids]
        result["rally_ids_processed"] = rally_ids
        
        rally_data_responses = await call_rally_data_api_multiple(rally_ids, request.video_name)
        result["rally_data"] = rally_data_responses
        result["backend_calls"].append("rally_data_api")
        
        search_text = response_text
        rally_details = format_rally_data_summary(rally_data_responses)
        if rally_details:
            result["summary"] = f"{search_text}\n\nDetailed Rally Information:\n{rally_details}"
        else:
            result["summary"] = f"{search_text}"
    else:
        response_text = search_response.get("response_text", "")
        if isinstance(response_text, dict):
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
    
    if len(request.rally_ids) > 5:
        request.rally_ids = request.rally_ids[:5]
    
    rally_data_responses = await call_rally_data_api_multiple(request.rally_ids, request.video_name)
    result["rally_data"] = rally_data_responses
    rally_details = format_rally_data_summary(rally_data_responses)
    if rally_details:
        result["summary"] = rally_details
    else:
        result["summary"] = ""
    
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
    
    search_response = await call_search_api(request.query, request.video_name, request.llm_model)
    result["search_results"] = search_response
    result["backend_calls"].append("search_api")
    
    rally_ids_set = set(request.rally_ids)
    
    if search_response and search_response.get("rally_id"):
        search_rally_id = search_response.get("rally_id")
        if search_rally_id != "null":
            rally_ids_set.add(int(search_rally_id))
    
    response_text = search_response.get("response_text", "") if search_response else ""
    multiple_rally_ids = extract_multiple_rally_ids(response_text)
    for rid in multiple_rally_ids:
        rally_ids_set.add(int(rid))
    
    rally_ids = list(rally_ids_set)[:5]
    result["rally_ids_processed"] = rally_ids
    
    if rally_ids:
        rally_data_responses = await call_rally_data_api_multiple(rally_ids, request.video_name)
        result["rally_data"] = rally_data_responses
        result["backend_calls"].append("rally_data_api")
    
    search_text = search_response.get("response_text", "") if search_response else ""
    rally_details = format_rally_data_summary(result["rally_data"]) if rally_ids else ""
    if rally_details:
        result["summary"] = f"Query Analysis: {search_text}\n\nRally Details:\n{rally_details}"
    else:
        result["summary"] = f"Query Analysis: {search_text}"
    
    return result

# ===== BACKEND API CALL FUNCTIONS (Same as before) =====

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
                print(f"✅ Search API connection successful for summary_markdown (status: {response.status_code})")
                return response.json()
            else:
                print(f"❌ Search API error for summary_markdown: {response.status_code} - {response.text}")
                return None
    except Exception as e:
        print(f"❌ Search API call failed for summary_markdown: {str(e)}")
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
                if data.get("success") and data.get("data") and data["data"].get("raw_data"):
                    return data["data"]["raw_data"]
                elif data.get("success") and data.get("data"):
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
    
    successful_responses = []
    for i, response in enumerate(responses):
        if isinstance(response, dict) and response is not None:
            successful_responses.append(response)
        else:
            print(f"❌ Failed to get data for rally {rally_ids[i]}")
    
    return successful_responses

# ===== HELPER FUNCTIONS =====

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
        return ""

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

    return "\n".join(summaries)

"""Markdown helpers removed to keep response minimal and plain text only."""

# Add router to app
app.include_router(router)

# Run the API (for development)
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Enhanced BFF API with Logging...")
    print(f"🔍 Search API: {SEARCH_API_URL}")
    print(f"📊 Rally Data API: {RALLY_DATA_API_URL}")
    print(f"🗄️ MongoDB Database: {DATABASE_NAME}")
    print(f"📝 Collection: {COLLECTION_NAME}")
    print("✨ Features:")
    print("   - Single document per query-response pair")
    print("   - Storage abstraction (MongoDB → S3 migration ready)")
    print("   - Minimal database writes")
    print("   - User history tracking")
    uvicorn.run(app, host="0.0.0.0", port=8005)
