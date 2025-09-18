#!/usr/bin/env python3
"""
Rally Data API - Fetch specific rally information from AWS S3 (Enhanced for BFF)
Clean JSON output without null fields
"""

from fastapi import FastAPI, APIRouter, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import boto3
import json
import re
import os
import time
import asyncio
from botocore.exceptions import ClientError, NoCredentialsError

# Import settings

# Import settings
from settings import settings

# Storage mode config (future-proof)
RALLY_DATA_STORAGE_MODE = "s3"  # Options: "s3", "mongodb", "auto"
print(f"[DEBUG] Rally Data Storage Mode: {RALLY_DATA_STORAGE_MODE}")

# Initialize FastAPI app and router
app = FastAPI(
    title="Rally Data API",
    description="Fetch rally-specific data from AWS S3 for badminton analysis",
    version="1.0.0"
)

# Add CORS middleware for BFF communication
app.add_middleware(
    CORSMiddleware,
    # Enable localhost for local testing; comment out public origins
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        # "http://13.232.136.242:8100",
        # "https://13.232.136.242:8100",
        # "*",  # permissive setting
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()

# AWS Configuration
AWS_ACCESS_KEY_ID = settings.AWS_ACCESS_KEY_ID
AWS_SECRET_ACCESS_KEY = settings.AWS_SECRET_ACCESS_KEY
AWS_REGION = settings.AWS_REGION
BUCKET_NAME = settings.BUCKET_NAME


# Storage abstraction classes
class S3RallyDataStorage:
    def __init__(self):
        print("[DEBUG] Initializing S3RallyDataStorage...")
        try:
            self.s3_client = boto3.client(
                's3',
                aws_access_key_id=AWS_ACCESS_KEY_ID,
                aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
                region_name=AWS_REGION
            )
            print("✅ AWS S3 client initialized successfully")
        except NoCredentialsError:
            print("❌ AWS credentials not found!")
            self.s3_client = None
        except Exception as e:
            print(f"❌ S3 client initialization error: {e}")
            self.s3_client = None
    def get_client(self):
        print("[DEBUG] S3RallyDataStorage.get_client called")
        return self.s3_client

class MongoRallyDataStorage:
    def __init__(self):
        print("[DEBUG] Initializing MongoRallyDataStorage...")
        try:
            from pymongo import MongoClient
            self.mongo_client = MongoClient(settings.MONGO_URL)
            self.db = self.mongo_client[settings.MONGO_DB_NAME]
            self.collection = self.db["rally_inference"]
            print("✅ MongoDB RallyDataStorage initialized successfully")
        except Exception as e:
            print(f"❌ MongoDB RallyDataStorage init failed: {e}")
            self.mongo_client = None
            self.db = None
            self.collection = None
    def get_client(self):
        print("[DEBUG] MongoRallyDataStorage.get_client called")
        return self.mongo_client
    def get_collection(self):
        print("[DEBUG] MongoRallyDataStorage.get_collection called")
        return self.collection

class AutoRallyDataStorage:
    def __init__(self):
        print("[DEBUG] Initializing AutoRallyDataStorage...")
        self.mongo = MongoRallyDataStorage()
        self.s3 = S3RallyDataStorage()
    def get_client(self):
        print("[DEBUG] AutoRallyDataStorage.get_client called")
        # Try MongoDB first, fallback to S3
        if self.mongo.get_client():
            print("[DEBUG] Using MongoDB client from AutoRallyDataStorage")
            return self.mongo.get_client()
        print("[DEBUG] Using S3 client from AutoRallyDataStorage")
        return self.s3.get_client()

# Select storage based on config
print(f"[DEBUG] Selecting rally data storage for mode: {RALLY_DATA_STORAGE_MODE}")
if RALLY_DATA_STORAGE_MODE == "s3":
    rally_storage = S3RallyDataStorage()
elif RALLY_DATA_STORAGE_MODE == "mongodb":
    rally_storage = MongoRallyDataStorage()
elif RALLY_DATA_STORAGE_MODE == "auto":
    rally_storage = AutoRallyDataStorage()
else:
    print(f"[DEBUG] Unknown storage mode '{RALLY_DATA_STORAGE_MODE}', defaulting to S3")
    rally_storage = S3RallyDataStorage()

s3_client = rally_storage.get_client()
print(f"[DEBUG] s3_client is {'set' if s3_client else 'None'}")

# Request/Response Models
class RallyDataRequest(BaseModel):
    """Input structure from BFF API"""
    video_id: str          # "video1", "match_001", etc.
    rally_id: str          # "17", "rally_5", etc.
    video_name: Optional[str] = None  # Alternative to video_id

class RallyDataResponse(BaseModel):
    """Output structure to BFF API - Clean without nulls"""
    success: bool
    rally_id: str
    video_id: str
    data: Optional[Dict[str, Any]] = None
    message: str
    timestamp: str
    processing_time: Optional[float] = None

# .............................................................................................................................
# API 1: Health check
@router.get("/")
async def health_check():
    """Health check endpoint to verify API is running"""
    print("[DEBUG] Health check endpoint called")
    s3_status = "connected" if s3_client else "not connected"
    # Test S3 connection
    bucket_accessible = False
    if s3_client:
        try:
            s3_client.head_bucket(Bucket=BUCKET_NAME)
            bucket_accessible = True
            print(f"[DEBUG] S3 bucket {BUCKET_NAME} is accessible")
        except Exception as e:
            print(f"[DEBUG] S3 bucket access error: {e}")
    return JSONResponse(
        status_code=200,
        content={
            "status": "Rally Data API is running!",
            "version": "1.0.0",
            "aws_s3_status": s3_status,
            "bucket_name": BUCKET_NAME,
            "bucket_accessible": bucket_accessible,
            "endpoints": ["/rally", "/bulk-rally", "/search", "/list-videos", "/docs"]
        }
    )

# .............................................................................................................................
# API 2: Get single rally data (Enhanced)
@router.post("/rally", response_model=RallyDataResponse)
async def get_rally_data(request: RallyDataRequest):
    print(f"[DEBUG] /rally endpoint called with request: {request}")
    start_time = time.time()
    try:
        if not s3_client:
            print("[DEBUG] S3 client not initialized!")
            raise HTTPException(status_code=500, detail="AWS S3 client not initialized")
        # Use video_name as fallback for video_id
        video_identifier = request.video_id or request.video_name
        if not video_identifier:
            print("[DEBUG] No video identifier provided!")
            raise HTTPException(status_code=400, detail="Either video_id or video_name is required")
        print(f"[DEBUG] Fetching rally {request.rally_id} from video {video_identifier}")
        # Search for video summary file
        summary_file_path = await search_video_in_s3(video_identifier)
        print(f"[DEBUG] Summary file path result: {summary_file_path}")
        rally_data = None
        if summary_file_path:
            try:
                print(f"[DEBUG] Searching in: {summary_file_path}")
                rally_data = await fetch_from_s3(summary_file_path, request.rally_id)
                if rally_data:
                    print(f"[DEBUG] Found rally {request.rally_id}")
            except Exception as e:
                print(f"[DEBUG] Failed to fetch from {summary_file_path}: {str(e)}")
        else:
            print(f"[DEBUG] No summary file found for video: {video_identifier}")
        end_time = time.time()
        duration = round(end_time - start_time, 2)
        if not rally_data:
            print(f"[DEBUG] Rally {request.rally_id} not found in video {video_identifier}")
            return RallyDataResponse(
                success=False,
                rally_id=request.rally_id,
                video_id=video_identifier,
                data=None,
                message=f"Rally {request.rally_id} not found in video {video_identifier}",
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                processing_time=duration
            )
        # Parse and validate rally data - CLEAN OUTPUT
        parsed_data = parse_rally_data_clean(rally_data, request.rally_id)
        print(f"[DEBUG] Rally data fetched and parsed successfully in {duration}s")
        return RallyDataResponse(
            success=True,
            rally_id=request.rally_id,
            video_id=video_identifier,
            data=parsed_data,
            message=f"Rally data successfully retrieved in {duration}s",
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            processing_time=duration
        )
    except HTTPException:
        print("[DEBUG] HTTPException raised in /rally endpoint")
        raise
    except Exception as e:
        end_time = time.time()
        duration = round(end_time - start_time, 2)
        print(f"[DEBUG] Request failed in {duration}s: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "rally_id": request.rally_id,
                "video_id": request.video_id or request.video_name or "unknown",
                "data": None,
                "message": f"Failed to fetch rally data: {str(e)}",
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "processing_time": duration
            }
        )

# .............................................................................................................................
# Helper Functions (Enhanced)

async def search_video_in_s3(video_name: str) -> Optional[str]:
    """Search for video summary files in S3"""
    try:
        # Clean video name
        clean_video_name = video_name.strip().replace(" ", "_").replace("(", "_").replace(")", "_").replace(".", "-")
        search_patterns = [
            f"{clean_video_name}_summary.json",
            f"{video_name}_summary.json",
            f"{clean_video_name}.json",
            f"summary_{clean_video_name}.json"
        ]
        
        print(f"🔍 Searching for patterns: {search_patterns}")
        
        # Search in datasets/rally_detect/ with date pattern
        paginator = s3_client.get_paginator("list_objects_v2")
        results = []
        
        for page in paginator.paginate(Bucket=BUCKET_NAME, Prefix="datasets/rally_detect/"):
            if "Contents" in page:
                for obj in page["Contents"]:
                    key = obj["Key"]
                    for pattern in search_patterns:
                        if pattern in key:
                            results.append({
                                "key": key,
                                "last_modified": obj["LastModified"],
                                "size": obj["Size"]
                            })
                            break
        
        if not results:
            print(f"❌ No matching files found for {video_name}")
            return None
        
        # Sort by last modified (most recent first)
        sorted_results = sorted(results, key=lambda x: x["last_modified"], reverse=True)
        latest_file = sorted_results[0]["key"]
        
        print(f"✅ Found video summary: {latest_file}")
        return latest_file
        
    except Exception as e:
        print(f"❌ Search error: {str(e)}")
        return None

async def fetch_from_s3(s3_path: str, rally_id: str) -> Optional[Dict[str, Any]]:
    """Fetch rally data from S3 path and extract specific rally"""
    try:
        response = s3_client.get_object(Bucket=BUCKET_NAME, Key=s3_path)
        content = response['Body'].read().decode('utf-8')
        data = json.loads(content)
        
        print(f"📄 Loaded JSON from {s3_path}")
        
        # Enhanced rally search logic
        rally_data = search_rally_in_data(data, rally_id)
        
        if rally_data:
            print(f"🎯 Found rally {rally_id}")
            return rally_data
        else:
            print(f"❌ Rally {rally_id} not found in data structure")
            return None
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'NoSuchKey':
            print(f"❌ File not found: {s3_path}")
            return None
        raise e
    except json.JSONDecodeError as e:
        raise Exception(f"Invalid JSON format in {s3_path}: {str(e)}")
    except Exception as e:
        print(f"❌ Error reading {s3_path}: {str(e)}")
        raise e

def search_rally_in_data(data: Any, rally_id: str) -> Optional[Dict[str, Any]]:
    """Enhanced rally search in nested data structures"""
    
    # Convert rally_id to different formats for matching
    rally_id_variants = [
        str(rally_id),
        int(rally_id) if rally_id.isdigit() else rally_id,
        f"rally_{rally_id}",
        f"segment_{rally_id}"
    ]
    
    def recursive_search(obj, path="root"):
        if isinstance(obj, dict):
            # Direct key matching
            for variant in rally_id_variants:
                if variant in obj:
                    candidate = obj[variant]
                    if isinstance(candidate, dict):
                        return candidate
            
            # Check if this dict represents a rally
            rally_indicators = ['rally_id', 'id', 'segment_id', 'rally_number']
            for indicator in rally_indicators:
                if indicator in obj:
                    if str(obj[indicator]) == str(rally_id):
                        return obj
            
            # Recursively search in nested structures
            for key, value in obj.items():
                if key.lower() in ['rallies', 'rally_data', 'segments', 'data']:
                    result = recursive_search(value, f"{path}.{key}")
                    if result:
                        return result
        
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                result = recursive_search(item, f"{path}[{i}]")
                if result:
                    return result
        
        return None
    
    return recursive_search(data)

def parse_rally_data_clean(raw_data: Dict[str, Any], rally_id: str) -> Dict[str, Any]:
    """
    Parse and standardize rally data - CLEAN OUTPUT (no null fields)
    """
    try:
        # Enhanced field mapping
        field_mappings = {
            "duration": ['duration', 'duration_s', 'rally_duration', 'time', 'length'],
            "player_a_distance": ['player_a_distance', 'playerA_distance', 'dist_A_m', 'distance_a'],
            "player_b_distance": ['player_b_distance', 'playerB_distance', 'dist_B_m', 'distance_b'],
            "player_a_hits": ['player_a_hits', 'playerA_hits', 'hits_count.A', 'hits_a'],
            "player_b_hits": ['player_b_hits', 'playerB_hits', 'hits_count.B', 'hits_b'],
            "total_hits": ['total_hits', 'total_shots', 'shot_count', 'total_strokes'],
            "winner": ['winner', 'rally_winner', 'point_winner', 'victor'],
            "rally_start_time": ['start_time', 'rally_start', 'begin_time', 'start_frame'],
            "rally_end_time": ['end_time', 'rally_end', 'finish_time', 'end_frame']
        }
        
        parsed_data = {"rally_id": rally_id}
        
        # Extract standard fields - ONLY ADD IF NOT NULL
        for field, possible_keys in field_mappings.items():
            value = extract_nested_value(raw_data, possible_keys)
            if value is not None:  # Only add if not null
                parsed_data[field] = value
        
        # Handle nested hits_count structure
        if 'hits_count' in raw_data and isinstance(raw_data['hits_count'], dict):
            if raw_data['hits_count'].get('A') is not None:
                parsed_data['player_a_hits'] = raw_data['hits_count'].get('A')
            if raw_data['hits_count'].get('B') is not None:
                parsed_data['player_b_hits'] = raw_data['hits_count'].get('B')
        
        # Calculate total hits if not provided
        if "total_hits" not in parsed_data:
            a_hits = parsed_data.get("player_a_hits", 0)
            b_hits = parsed_data.get("player_b_hits", 0)
            if a_hits or b_hits:
                parsed_data["total_hits"] = a_hits + b_hits
        
        # Add enhanced fields only if they exist
        rally_score = extract_nested_value(raw_data, ['score', 'rally_score', 'current_score'])
        if rally_score is not None:
            parsed_data["rally_score"] = rally_score
            
        shot_sequence = extract_nested_value(raw_data, ['shots', 'shot_sequence', 'strokes'])
        if shot_sequence is not None:
            parsed_data["shot_sequence"] = shot_sequence
            
        court_coverage = extract_nested_value(raw_data, ['court_coverage', 'coverage_stats'])
        if court_coverage is not None:
            parsed_data["court_coverage"] = court_coverage
        
        # Only include raw_data if it's small enough
        if len(str(raw_data)) < 1000:
            parsed_data["raw_data"] = raw_data
        
        return parsed_data
        
    except Exception as e:
        return {
            "rally_id": rally_id,
            "parsing_error": str(e),
            "raw_data": raw_data
        }

def extract_nested_value(data: Dict[str, Any], keys: List[str], value_type=None):
    """Extract value from nested dictionary using dot notation"""
    for key in keys:
        if '.' in key:
            # Handle nested keys like 'hits_count.A'
            try:
                current = data
                for part in key.split('.'):
                    current = current[part]
                if current is not None and value_type:
                    return value_type(current)
                return current
            except (KeyError, TypeError):
                continue
        else:
            # Handle simple keys
            if key in data and data[key] is not None:
                try:
                    if value_type:
                        return value_type(data[key])
                    return data[key]
                except (ValueError, TypeError):
                    continue
    return None

# Add router to app
app.include_router(router)

# Run the API (for development)
# Run the API (for development)
if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Clean Rally Data API...")
    print(f"📦 S3 Bucket: {BUCKET_NAME}")
    print(f"🌍 AWS Region: {AWS_REGION}")
    print("✨ Enhanced features:")
    print("   - Clean JSON output (no null fields)")
    print("   - Improved rally search")
    print("   - Enhanced error handling")
    uvicorn.run(app, host="0.0.0.0", port=8004)
