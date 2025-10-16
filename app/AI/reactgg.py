# Tool: Describe a range of rallies in a video
from langchain_core.tools import tool
@tool
def describe_rallies_range(action_input: str) -> str:
    """
    Describe a range of rallies for a given video. Input format: 'video1|1-8' or 'video1,1-8' or 'video1 rallies 1 to 8' or 'video1 rally 1 to rally 8'.
    Returns a summary for each rally in the range.
    """
    import re
    # Parse input for video name and rally range
    match = re.match(r"([\w-]+)[,| ]*rallies?[ ]*(\d+)[ ]*(?:to|-)[ ]*(\d+)", action_input, re.IGNORECASE)
    if not match:
        # Try fallback: 'video1|1-8'
        match2 = re.match(r"([\w-]+)[|, ]+(\d+)[-](\d+)", action_input)
        if not match2:
            return "Error: Please provide input as 'video1 rallies 1 to 8' or 'video1|1-8'"
        video_name = match2.group(1)
        start_id = int(match2.group(2))
        end_id = int(match2.group(3))
    else:
        video_name = match.group(1)
        start_id = int(match.group(2))
        end_id = int(match.group(3))

    if start_id > end_id:
        return "Error: Start rally ID must be less than or equal to end rally ID."

    rally_collection = db.rally_inference
    doc = rally_collection.find_one({'match_id': video_name})
    if not doc or 'rallies' not in doc:
        return f"No rally data found for video {video_name}."

    rallies = doc['rallies']
    # Filter rallies in the range
    selected = [r for r in rallies if isinstance(r.get('rally_id'), int) and start_id <= r['rally_id'] <= end_id]
    if not selected:
        return f"No rallies found in range {start_id} to {end_id} for video {video_name}."

    # Build summary for each rally
    summaries = []
    for rally in sorted(selected, key=lambda x: x['rally_id']):
        summary = f"Rally {rally['rally_id']}: "
        summary += f"Duration: {rally.get('duration_s', '?')}s, "
        summary += f"Winner: {rally.get('winner', '?')}, "
        summary += f"Player A distance: {rally.get('dist_A_m', '?')}m, "
        summary += f"Player B distance: {rally.get('dist_B_m', '?')}m, "
        hits = rally.get('hits_count', {})
        summary += f"Hits (A/B): {hits.get('A', '?')}/{hits.get('B', '?')}"
        summaries.append(summary)
    return '\n'.join(summaries)
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
from pymongo import MongoClient
import json
# Removed MongoDB toolkit imports - using only custom rally-focused tools
# log_llm_usage import removed for API compatibility
import time
from typing import List
import re

# Import settings
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))
from app.settings import settings


# Set environment variables from settings
os.environ["LANGSMITH_TRACING"] = settings.LANGSMITH_TRACING
os.environ["LANGSMITH_ENDPOINT"] = settings.LANGSMITH_ENDPOINT
os.environ["LANGSMITH_API_KEY"] = settings.LANGSMITH_API_KEY
os.environ["LANGSMITH_PROJECT"] = settings.LANGSMITH_PROJECT
os.environ["GOOGLE_API_KEY"] = settings.GOOGLE_API_KEY



# Setup Gemini model (free tier)
llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_MODEL,  # Use model from config/env
    google_api_key=settings.GOOGLE_API_KEY,
    temperature=0.0,  # was 0.1
    max_tokens=500,
    timeout=90  # was 60
)
print("*** Google Gemini Flash endpoint loaded ***\n")

# MongoDB connection
MONGO_CONNECTION_STRING = settings.MONGO_URL
MONGO_DB_NAME = settings.MONGO_DB_NAME

# Initialize MongoDB client
client = MongoClient(MONGO_CONNECTION_STRING)
db = client[MONGO_DB_NAME]

print("Successfully connected to MongoDB!")

# Helper: robust video name extraction from free-form queries
def extract_video_name_from_query(query: str, default: str = None) -> str:
    """Extract a normalized video name like 'video3' from a user query.

    Handles forms like: 'video3', 'video 3', 'video-3', 'video_3', 'Video:3', etc.
    Returns the default when nothing is found.
    """
    try:
        if not query:
            return default
        q = query.lower()
        # Common pattern: video optionally separated by space/-,_,.,: then digits
        m = re.search(r'video\s*[-_.:]?\s*(\d+)', q)
        if m:
            return f"video{m.group(1)}"
        # Fallback: any contiguous videoN pattern
        m2 = re.search(r'video(\d+)', q)
        if m2:
            return f"video{m2.group(1)}"
        return default
    except Exception:
        return default

# Custom rally-focused MongoDB tools using direct PyMongo
@tool
def list_rally_collections() -> str:
    """List rally-related collections in the database."""
    try:
        all_collections = db.list_collection_names()
        rally_collections = [col for col in all_collections if 'rally' in col.lower() or 'inference' in col.lower()]
        return f"Rally-related collections: {', '.join(rally_collections)}"
    except Exception as e:
        return f"Error listing rally collections: {e}"

@tool
def get_rally_collection_schema() -> str:
    """Get the schema of rally_inference collection with sample data."""
    try:
        collection = db.rally_inference
        sample_doc = collection.find_one()
        if sample_doc:
            # Convert ObjectId to string for JSON serialization
            if '_id' in sample_doc:
                sample_doc['_id'] = str(sample_doc['_id'])
            return f"Rally collection schema:\n{json.dumps(sample_doc, indent=2, default=str)}"
        else:
            return "No documents found in rally_inference collection"
    except Exception as e:
        return f"Error getting rally collection schema: {e}"

@tool
def query_rally_data(query_description: str) -> str:
    """Query rally data. Describe what you want to find (e.g., 'longest rally', 'shortest rally', 'rallies won by player A')."""
    try:
        # Extract video name from query (e.g., "For video2: longest rally")
        query_lower = query_description.lower()
        video_name = None  # No default - will search all videos if not specified
        if "for video" in query_lower:
            # Extract video name from query
            import re
            video_match = re.search(r'for (video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        else:
            # Also check for "in video" pattern (case insensitive)
            import re
            video_match = re.search(r'in (video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        rally_collection = db.rally_inference
        
        if "longest" in query_description.lower():
            # Find the longest rally
            longest_rally = None
            max_duration = 0
            match_info = {}
            
            for doc in rally_collection.find():
                # Filter by video if specified
                if video_name and doc.get('match_id') != video_name:
                    continue
                    
                for rally in doc.get('rallies', []):
                    duration = rally.get('duration_s', 0)
                    if duration > max_duration:
                        max_duration = duration
                        longest_rally = rally
                        match_info = {
                            'match_id': doc.get('match_id'),
                            'players': doc.get('players', {})
                        }
            
            if longest_rally:
                return f"""LONGEST RALLY:
Match ID: {match_info['match_id']}
Rally ID: {longest_rally['rally_id']}
Duration: {longest_rally['duration_s']} seconds
Winner: {longest_rally['winner']}
Distance A: {longest_rally['dist_A_m']} meters
Distance B: {longest_rally['dist_B_m']} meters
Hits A: {longest_rally['hits_count']['A']}
Hits B: {longest_rally['hits_count']['B']}
Players: {match_info['players']}"""
        
        elif "shortest" in query_description.lower():
            # Find the shortest rally
            shortest_rally = None
            min_duration = float('inf')
            match_info = {}
            
            for doc in rally_collection.find():
                # Filter by video if specified
                if video_name and doc.get('match_id') != video_name:
                    continue
                    
                for rally in doc.get('rallies', []):
                    duration = rally.get('duration_s', 0)
                    if duration < min_duration and duration > 0:
                        min_duration = duration
                        shortest_rally = rally
                        match_info = {
                            'match_id': doc.get('match_id'),
                            'players': doc.get('players', {})
                        }
            
            if shortest_rally:
                return f"""SHORTEST RALLY:
Match ID: {match_info['match_id']}
Rally ID: {shortest_rally['rally_id']}
Duration: {shortest_rally['duration_s']} seconds
Winner: {shortest_rally['winner']}
Distance A: {shortest_rally['dist_A_m']} meters
Distance B: {shortest_rally['dist_B_m']} meters
Hits A: {shortest_rally['hits_count']['A']}
Hits B: {shortest_rally['hits_count']['B']}
Players: {match_info['players']}"""
        
        elif "count" in query_description.lower() or "total" in query_description.lower():
            # Count total rallies
            total_rallies = 0
            for doc in rally_collection.find():
                # Filter by video if specified
                if video_name and doc.get('match_id') != video_name:
                    continue
                total_rallies += len(doc.get('rallies', []))
            
            if video_name:
                return f"Total number of rallies in {video_name}: {total_rallies}"
            else:
                return f"Total number of rallies: {total_rallies}"
        
        elif "average" in query_description.lower():
            # Calculate average rally duration
            total_duration = 0
            rally_count = 0
            for doc in rally_collection.find():
                # Filter by video if specified
                if video_name and doc.get('match_id') != video_name:
                    continue
                    
                for rally in doc.get('rallies', []):
                    duration = rally.get('duration_s', 0)
                    if duration > 0:
                        total_duration += duration
                        rally_count += 1
            
            if rally_count > 0:
                avg_duration = total_duration / rally_count
                if video_name:
                    return f"Average rally duration in {video_name}: {avg_duration:.2f} seconds (based on {rally_count} rallies)"
                else:
                    return f"Average rally duration: {avg_duration:.2f} seconds (based on {rally_count} rallies)"
            else:
                if video_name:
                    return f"No rally data found for {video_name}"
                else:
                    return "No rally data found"
        
        elif "distance" in query_description.lower():
            # Calculate total distance for specific player, robust to None/missing/non-numeric
            def safe_float(val):
                try:
                    if val is None:
                        return 0.0
                    return float(val)
                except (ValueError, TypeError):
                    return 0.0

            if "player b" in query_description.lower() or "player_2" in query_description.lower():
                total_distance = 0.0
                for doc in rally_collection.find():
                    # Filter by video if specified
                    if video_name and doc.get('match_id') != video_name:
                        continue
                    for rally in doc.get('rallies', []):
                        total_distance += safe_float(rally.get('dist_B_m', 0))
                if video_name:
                    return f"Total distance covered by Player B in {video_name}: {total_distance:.2f} meters"
                else:
                    return f"Total distance covered by Player B: {total_distance:.2f} meters"
            
            elif "player a" in query_description.lower() or "player_1" in query_description.lower():
                total_distance = 0.0
                for doc in rally_collection.find():
                    # Filter by video if specified
                    if video_name and doc.get('match_id') != video_name:
                        continue
                    for rally in doc.get('rallies', []):
                        total_distance += safe_float(rally.get('dist_A_m', 0))
                if video_name:
                    return f"Total distance covered by Player A in {video_name}: {total_distance:.2f} meters"
                else:
                    return f"Total distance covered by Player A: {total_distance:.2f} meters"
            
            else:
                # Both players
                total_distance_a = 0.0
                total_distance_b = 0.0
                for doc in rally_collection.find():
                    # Filter by video if specified
                    if video_name and doc.get('match_id') != video_name:
                        continue
                    for rally in doc.get('rallies', []):
                        total_distance_a += safe_float(rally.get('dist_A_m', 0))
                        total_distance_b += safe_float(rally.get('dist_B_m', 0))
                if video_name:
                    return f"Total distances in {video_name} - Player A: {total_distance_a:.2f}m, Player B: {total_distance_b:.2f}m"
                else:
                    return f"Total distances - Player A: {total_distance_a:.2f}m, Player B: {total_distance_b:.2f}m"
        
        else:
            return f"Query type not recognized. Try: 'longest rally', 'shortest rally', 'count rallies', 'average duration', 'distance player A/B'"
    
    except Exception as e:
        return f"Error querying rally data: {e}"

@tool
def query_shot_data(query_description: str) -> str:
    """Query shot-level data from rally_details collection. Can count shots by type, analyze zones, and provide detailed shot statistics. 
    
    SHOT COUNTING EXAMPLES:
    - "how many net shots were played in video28?" 
    - "how many smash shots by player A in video1?"
    - "count of clear shots in video3"
    - "types of shots by player A in video1"
    - "what shots were made by player B in video28"
    
    ZONE ANALYSIS EXAMPLES:
    - "most favorable corner for player A in video28"
    - "zones where player B wins most points in video1"
    - "back court analysis in video3"
    - "error zones in video5"
    
    SHOT TYPES AVAILABLE: Short serve, Long serve, Clear, Drive, Smash, Net shot, Drop shot, Lift, Push shot
    
    CRITICAL: You MUST specify the video name in your query (e.g., "types of shots by player A in video1"). 
    If no video is specified, the tool will return an error message asking you to consult with your coach."""
    try:
        shot_collection = db.rally_details
        
        # Ball type mapping - handle integers, strings, and floats
        ball_types = {
            1: "Short serve", 2: "Long serve", 3: "Clear", 4: "Drive",
            5: "Smash", 6: "Net shot", 7: "Drop shot", 8: "Lift", 9: "Push shot",
            "1": "Short serve", "2": "Long serve", "3": "Clear", "4": "Drive",
            "5": "Smash", "6": "Net shot", "7": "Drop shot", "8": "Lift", "9": "Push shot",
            1.0: "Short serve", 2.0: "Long serve", 3.0: "Clear", 4.0: "Drive",
            5.0: "Smash", 6.0: "Net shot", 7.0: "Drop shot", 8.0: "Lift", 9.0: "Push shot",
            "1.0": "Short serve", "2.0": "Long serve", "3.0": "Clear", "4.0": "Drive",
            "5.0": "Smash", "6.0": "Net shot", "7.0": "Drop shot", "8.0": "Lift", "9.0": "Push shot"
        }
        
        query_lower = query_description.lower()
        
        # Debug: Check what BallType values actually exist in the database
        if "debug" in query_lower:
            sample_shots = list(shot_collection.find().limit(10))
            ball_types_found = set()
            for shot in sample_shots:
                ball_type = shot.get('BallType')
                if ball_type is not None:
                    ball_types_found.add(f"{ball_type} (type: {type(ball_type).__name__})")
            return f"DEBUG: Found BallType values: {sorted(ball_types_found)}"
        
        # Extract video name from query
        video_name = None
        if "for video" in query_lower:
            import re
            video_match = re.search(r'for (video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        else:
            # Also check for "in video" pattern (case insensitive)
            import re
            video_match = re.search(r'in (video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        # 0. Back court analysis (how many times players were pushed to back court)
        # Flexible shot count queries (regex-based)
        import re
        # Example: "how many shots were played in video1 by each player"
        flexible_shot_count_pattern = re.compile(r"how many shots were played in (?P<video>video\d+)( by each player)?", re.IGNORECASE)
        match = flexible_shot_count_pattern.search(query_lower)
        if match:
            video_name = match.group("video")
            # Count shots for each player in the specified video
            result = f"Shot count for each player in {video_name}:\n"
            for hitter in ["A", "B"]:
                count = shot_collection.count_documents({"video_id": video_name, "Hitter": hitter})
                result += f"- Player {hitter}: {count} shots\n"
            result += f"\nFINAL ANSWER: Player A played {shot_collection.count_documents({'video_id': video_name, 'Hitter': 'A'})} shots, Player B played {shot_collection.count_documents({'video_id': video_name, 'Hitter': 'B'})} shots in {video_name}."
            result += "\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
            result += "\n\n--- END OF RESPONSE ---"
            return result
        if ("pushed to the back court" in query_lower or "pushed to back court" in query_lower or 
            "pushed to the back-court" in query_lower or "pushed to back-court" in query_lower or
            "back court" in query_lower and "pushed" in query_lower or
            "back-court" in query_lower and "pushed" in query_lower):
            
            # Define back court zones
            back_court_zones = ["Back-Left", "Back-Right"]
            
            # Check for both players
            if (("player a" in query_lower and "player b" in query_lower) or 
                ("a and b" in query_lower) or 
                ("b and a" in query_lower) or
                ("both players" in query_lower) or
                ("a" in query_lower and "b" in query_lower and "pushed" in query_lower and ("a and b" in query_lower or "both" in query_lower)) or
                ("a" in query_lower and "b" in query_lower and "pushed" in query_lower)):
                
                # Count back court shots for both players
                query_filter_a = {"Hitter": "A", "zone_name": {"$in": back_court_zones}}
                query_filter_b = {"Hitter": "B", "zone_name": {"$in": back_court_zones}}
                
                # Add video filter if specified
                if video_name:
                    query_filter_a["video_id"] = video_name
                    query_filter_b["video_id"] = video_name
                
                back_court_shots_a = list(shot_collection.find(query_filter_a))
                back_court_shots_b = list(shot_collection.find(query_filter_b))
                
                result = f"Back Court Analysis (Players pushed to back court zones: {', '.join(back_court_zones)})"
                if video_name:
                    result += f" for {video_name}"
                result += ":\n"
                result += f"\nPlayer A was pushed to the back court: {len(back_court_shots_a)} times\n"
                result += f"Player B was pushed to the back court: {len(back_court_shots_b)} times\n"
                
                # Add zone breakdown
                zone_counts_a = {}
                zone_counts_b = {}
                
                for shot in back_court_shots_a:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_counts_a[zone] = zone_counts_a.get(zone, 0) + 1
                
                for shot in back_court_shots_b:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_counts_b[zone] = zone_counts_b.get(zone, 0) + 1
                
                if zone_counts_a:
                    result += f"\nPlayer A back court breakdown:\n"
                    for zone, count in zone_counts_a.items():
                        result += f"- {zone}: {count} times\n"
                
                if zone_counts_b:
                    result += f"\nPlayer B back court breakdown:\n"
                    for zone, count in zone_counts_b.items():
                        result += f"- {zone}: {count} times\n"
                
                result += f"\nFINAL ANSWER: Player A was pushed to the back court {len(back_court_shots_a)} times and Player B was pushed to the back court {len(back_court_shots_b)} times"
                if video_name:
                    result += f" in {video_name}"
                result += "."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer for both players. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            
            # Single player analysis
            elif ("player a" in query_lower or "hitter a" in query_lower or 
                  ("a" in query_lower and "pushed" in query_lower and "player b" not in query_lower and "a and b" not in query_lower and "both" not in query_lower) or
                  ("were player a" in query_lower and "pushed" in query_lower)):
                
                query_filter = {"Hitter": "A", "zone_name": {"$in": back_court_zones}}
                if video_name:
                    query_filter["video_id"] = video_name
                back_court_shots = list(shot_collection.find(query_filter))
                zone_counts = {}
                
                for shot in back_court_shots:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_counts[zone] = zone_counts.get(zone, 0) + 1
                
                result = f"Player A was pushed to back court {len(back_court_shots)} times"
                if video_name:
                    result += f" in {video_name}"
                result += "\nBreakdown:\n"
                back_left = len([s for s in back_court_shots if s.get('zone_name') == 'Back-Left'])
                back_right = len([s for s in back_court_shots if s.get('zone_name') == 'Back-Right'])
                result += f"- Back-Left: {back_left} times\n"
                result += f"- Back-Right: {back_right} times\n"
                
                result += f"\nFINAL ANSWER: Player A was pushed to the back court {len(back_court_shots)} times"
                if video_name:
                    result += f" in {video_name}"
                result += "."
                result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
                
            elif ("player b" in query_lower or "hitter b" in query_lower or 
                  ("b" in query_lower and "pushed" in query_lower and "player a" not in query_lower and "a and b" not in query_lower and "both" not in query_lower) or
                  ("were player b" in query_lower and "pushed" in query_lower)):
                
                query_filter = {"Hitter": "B", "zone_name": {"$in": back_court_zones}}
                if video_name:
                    query_filter["video_id"] = video_name
                back_court_shots = list(shot_collection.find(query_filter))
                zone_counts = {}
                
                for shot in back_court_shots:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_counts[zone] = zone_counts.get(zone, 0) + 1
                
                result = f"Player B was pushed to back court {len(back_court_shots)} times"
                if video_name:
                    result += f" in {video_name}"
                result += "\nBreakdown:\n"
                back_left = len([s for s in back_court_shots if s.get('zone_name') == 'Back-Left'])
                back_right = len([s for s in back_court_shots if s.get('zone_name') == 'Back-Right'])
                result += f"- Back-Left: {back_left} times\n"
                result += f"- Back-Right: {back_right} times\n"
                
                result += f"\nFINAL ANSWER: Player B was pushed to the back court {len(back_court_shots)} times"
                if video_name:
                    result += f" in {video_name}"
                result += "."
                result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
        
        # 1. Most unfavorable corner/zone analysis (zones where player loses most points)
        if ("lose" in query_lower and "most" in query_lower and "points" in query_lower) or ("lost" in query_lower and "most" in query_lower and "points" in query_lower):
            
            # Check for both players first
            if (("player a" in query_lower and "player b" in query_lower) or 
                ("a and b" in query_lower) or 
                ("both players" in query_lower) or
                ("a" in query_lower and "b" in query_lower and "lose" in query_lower and ("a and b" in query_lower or "both" in query_lower)) or
                ("a" in query_lower and "b" in query_lower and "lost" in query_lower and ("a and b" in query_lower or "both" in query_lower)) or
                ("where did a and b lose" in query_lower) or ("where did a and b lost" in query_lower)):
                
                # Analyze both players - zones where they lose most points
                # Losing shots = shots where player is Hitter but Winner is different
                query_filter_a = {"Hitter": "A", "Winner": {"$ne": "A"}}
                query_filter_b = {"Hitter": "B", "Winner": {"$ne": "B"}}
                if video_name:
                    query_filter_a["video_id"] = video_name
                    query_filter_b["video_id"] = video_name
                losing_shots_a = list(shot_collection.find(query_filter_a))
                losing_shots_b = list(shot_collection.find(query_filter_b))
                
                zone_losses_a = {}
                zone_losses_b = {}
                
                for shot in losing_shots_a:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_losses_a[zone] = zone_losses_a.get(zone, 0) + 1
                
                for shot in losing_shots_b:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_losses_b[zone] = zone_losses_b.get(zone, 0) + 1
                
                result = "Most Unfavorable Zones Analysis (Zones where players lose most points):\n"
                
                # Player A analysis
                if zone_losses_a:
                    top_loss_zone_a = max(zone_losses_a.items(), key=lambda x: x[1])
                    result += f"\nPlayer A's most unfavorable zones (losses):\n"
                    for zone, losses in sorted(zone_losses_a.items(), key=lambda x: x[1], reverse=True)[:3]:
                        result += f"- {zone}: {losses} losses\n"
                    
                    # Get shot types for Player A's top loss zone
                    zone_shot_types_a = {}
                    for shot in losing_shots_a:
                        if shot.get('zone_name') == top_loss_zone_a[0]:
                            ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                            zone_shot_types_a[ball_name] = zone_shot_types_a.get(ball_name, 0) + 1
                    
                    if zone_shot_types_a:
                        top_shot_a = max(zone_shot_types_a.items(), key=lambda x: x[1])
                        result += f"Most common losing shot in {top_loss_zone_a[0]}: {top_shot_a[0]} ({top_shot_a[1]} times)\n"
                
                # Player B analysis
                if zone_losses_b:
                    top_loss_zone_b = max(zone_losses_b.items(), key=lambda x: x[1])
                    result += f"\nPlayer B's most unfavorable zones (losses):\n"
                    for zone, losses in sorted(zone_losses_b.items(), key=lambda x: x[1], reverse=True)[:3]:
                        result += f"- {zone}: {losses} losses\n"
                    
                    # Get shot types for Player B's top loss zone
                    zone_shot_types_b = {}
                    for shot in losing_shots_b:
                        if shot.get('zone_name') == top_loss_zone_b[0]:
                            ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                            zone_shot_types_b[ball_name] = zone_shot_types_b.get(ball_name, 0) + 1
                    
                    if zone_shot_types_b:
                        top_shot_b = max(zone_shot_types_b.items(), key=lambda x: x[1])
                        result += f"Most common losing shot in {top_loss_zone_b[0]}: {top_shot_b[0]} ({top_shot_b[1]} times)\n"
                
                # Add comprehensive conclusion
                result += f"\nCONCLUSION:\n"
                if zone_losses_a:
                    result += f"Player A lost most points from {top_loss_zone_a[0]} zone with {top_loss_zone_a[1]} losses. "
                    if zone_shot_types_a:
                        result += f"Most common losing shot: {top_shot_a[0]} ({top_shot_a[1]} times).\n"
                if zone_losses_b:
                    result += f"Player B lost most points from {top_loss_zone_b[0]} zone with {top_loss_zone_b[1]} losses. "
                    if zone_shot_types_b:
                        result += f"Most common losing shot: {top_shot_b[0]} ({top_shot_b[1]} times).\n"
                
                result += f"\nFINAL ANSWER: Player A lost most points from {top_loss_zone_a[0]} zone with {top_loss_zone_a[1]} losses (most common shot: {top_shot_a[0]}). Player B lost most points from {top_loss_zone_b[0]} zone with {top_loss_zone_b[1]} losses (most common shot: {top_shot_b[0]})."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer for both players. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            
            # Single player analysis - zones where they lose most points
            elif ("player a" in query_lower or "hitter a" in query_lower or 
                  ("a" in query_lower and "lose" in query_lower and "player b" not in query_lower and "a and b" not in query_lower and "both" not in query_lower) or
                  ("where did a lose" in query_lower) or ("where did a lost" in query_lower)):
                
                # Get shots where Player A loses (Hitter: A, Winner: not A)
                query_filter = {"Hitter": "A", "Winner": {"$ne": "A"}}
                if video_name:
                    query_filter["video_id"] = video_name
                losing_shots = list(shot_collection.find(query_filter))
                player = "A"
            elif ("player b" in query_lower or "hitter b" in query_lower or 
                  ("b" in query_lower and "lose" in query_lower and "player a" not in query_lower and "a and b" not in query_lower and "both" not in query_lower) or
                  ("where did b lose" in query_lower) or ("where did b lost" in query_lower)):
                
                # Get shots where Player B loses (Hitter: B, Winner: not B)
                query_filter = {"Hitter": "B", "Winner": {"$ne": "B"}}
                if video_name:
                    query_filter["video_id"] = video_name
                losing_shots = list(shot_collection.find(query_filter))
                player = "B"
            else:
                # Default to both players if no specific player mentioned
                query_filter_a = {"Hitter": "A", "Winner": {"$ne": "A"}}
                query_filter_b = {"Hitter": "B", "Winner": {"$ne": "B"}}
                if video_name:
                    query_filter_a["video_id"] = video_name
                    query_filter_b["video_id"] = video_name
                losing_shots_a = list(shot_collection.find(query_filter_a))
                losing_shots_b = list(shot_collection.find(query_filter_b))
                
                zone_losses_a = {}
                zone_losses_b = {}
                
                for shot in losing_shots_a:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_losses_a[zone] = zone_losses_a.get(zone, 0) + 1
                
                for shot in losing_shots_b:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_losses_b[zone] = zone_losses_b.get(zone, 0) + 1
                
                result = "Most Unfavorable Zones Analysis (Zones where players lose most points):\n"
                
                # Player A analysis
                if zone_losses_a:
                    top_loss_zone_a = max(zone_losses_a.items(), key=lambda x: x[1])
                    result += f"\nPlayer A's most unfavorable zones (losses):\n"
                    for zone, losses in sorted(zone_losses_a.items(), key=lambda x: x[1], reverse=True)[:3]:
                        result += f"- {zone}: {losses} losses\n"
                    
                    # Get shot types for Player A's top loss zone
                    zone_shot_types_a = {}
                    for shot in losing_shots_a:
                        if shot.get('zone_name') == top_loss_zone_a[0]:
                            ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                            zone_shot_types_a[ball_name] = zone_shot_types_a.get(ball_name, 0) + 1
                    
                    if zone_shot_types_a:
                        top_shot_a = max(zone_shot_types_a.items(), key=lambda x: x[1])
                        result += f"Most common losing shot in {top_loss_zone_a[0]}: {top_shot_a[0]} ({top_shot_a[1]} times)\n"
                
                # Player B analysis
                if zone_losses_b:
                    top_loss_zone_b = max(zone_losses_b.items(), key=lambda x: x[1])
                    result += f"\nPlayer B's most unfavorable zones (losses):\n"
                    for zone, losses in sorted(zone_losses_b.items(), key=lambda x: x[1], reverse=True)[:3]:
                        result += f"- {zone}: {losses} losses\n"
                    
                    # Get shot types for Player B's top loss zone
                    zone_shot_types_b = {}
                    for shot in losing_shots_b:
                        if shot.get('zone_name') == top_loss_zone_b[0]:
                            ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                            zone_shot_types_b[ball_name] = zone_shot_types_b.get(ball_name, 0) + 1
                    
                    if zone_shot_types_b:
                        top_shot_b = max(zone_shot_types_b.items(), key=lambda x: x[1])
                        result += f"Most common losing shot in {top_loss_zone_b[0]}: {top_shot_b[0]} ({top_shot_b[1]} times)\n"
                
                # Add comprehensive conclusion
                result += f"\nCONCLUSION:\n"
                if zone_losses_a:
                    result += f"Player A lost most points from {top_loss_zone_a[0]} zone with {top_loss_zone_a[1]} losses. "
                    if zone_shot_types_a:
                        result += f"Most common losing shot: {top_shot_a[0]} ({top_shot_a[1]} times).\n"
                if zone_losses_b:
                    result += f"Player B lost most points from {top_loss_zone_b[0]} zone with {top_loss_zone_b[1]} losses. "
                    if zone_shot_types_b:
                        result += f"Most common losing shot: {top_shot_b[0]} ({top_shot_b[1]} times).\n"
                
                result += f"\nFINAL ANSWER: Player A lost most points from {top_loss_zone_a[0]} zone with {top_loss_zone_a[1]} losses (most common shot: {top_shot_a[0]}). Player B lost most points from {top_loss_zone_b[0]} zone with {top_loss_zone_b[1]} losses (most common shot: {top_shot_b[0]})."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer for both players. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            
            # Single player analysis - zones where they lose most points
            zone_losses = {}
            zone_shot_types = {}
            
            for shot in losing_shots:
                zone = shot.get('zone_name', 'Unknown')
                ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                
                # Count losses by zone
                zone_losses[zone] = zone_losses.get(zone, 0) + 1
                
                # Track shot types by zone
                if zone not in zone_shot_types:
                    zone_shot_types[zone] = {}
                if ball_name not in zone_shot_types[zone]:
                    zone_shot_types[zone][ball_name] = 0
                zone_shot_types[zone][ball_name] += 1
            
            result = f"Player {player}'s Most Unfavorable Zones (Zones where they lose most points):\n"
            for zone, losses in sorted(zone_losses.items(), key=lambda x: x[1], reverse=True)[:5]:
                result += f"- {zone}: {losses} losses\n"
                
                # Add shot types for this zone
                if zone in zone_shot_types:
                    result += f"  Shot types in {zone}:\n"
                    for shot_type, count in sorted(zone_shot_types[zone].items(), key=lambda x: x[1], reverse=True):
                        result += f"    - {shot_type}: {count} losses\n"
            
            # Add a clear conclusion
            if zone_losses:
                top_loss_zone = max(zone_losses.items(), key=lambda x: x[1])
                result += f"\nCONCLUSION: Player {player}'s most unfavorable zone is {top_loss_zone[0]} with {top_loss_zone[1]} losses.\n"
                
                # Show most common shot type in that zone
                if top_loss_zone[0] in zone_shot_types:
                    top_shot = max(zone_shot_types[top_loss_zone[0]].items(), key=lambda x: x[1])
                    result += f"Most common losing shot in {top_loss_zone[0]}: {top_shot[0]} ({top_shot[1]} times).\n"
                
                result += f"\nFINAL ANSWER: Player {player}'s most unfavorable zone is {top_loss_zone[0]} with {top_loss_zone[1]} losses. Most common losing shot in {top_loss_zone[0]}: {top_shot[0]} ({top_shot[1]} times)."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
            else:
                result += f"\nCONCLUSION: Player {player} has no recorded losses from any zone."
                result += f"\n\nFINAL ANSWER: Player {player} has no unfavorable zones based on losses."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
            
            return result
        
        # 2. Most favorable corner/zone analysis (zones from which player wins most points)
        if ("favorable" in query_lower or "favourite" in query_lower or "favorite" in query_lower or 
            "winning zones" in query_lower or "zones where" in query_lower or "winning shots" in query_lower or
            "won points" in query_lower or "won the most" in query_lower or
            ("zones that" in query_lower and "won" in query_lower and "points" in query_lower) or
            ("zones" in query_lower and "won" in query_lower and "most" in query_lower) or
            ("won" in query_lower and "zone" in query_lower) or
            ("won" in query_lower and "zones" in query_lower)):
            if "player a" in query_lower or "hitter a" in query_lower:
                # Get shots where Player A wins
                query_filter = {"Winner": "A"}
                if video_name:
                    query_filter["video_id"] = video_name
                winning_shots = list(shot_collection.find(query_filter))
                player = "A"
            elif "player b" in query_lower or "hitter b" in query_lower:
                # Get shots where Player B wins
                query_filter = {"Winner": "B"}
                if video_name:
                    query_filter["video_id"] = video_name
                winning_shots = list(shot_collection.find(query_filter))
                player = "B"
            else:
                # Analyze both players - zones from which they win most points
                query_filter_a = {"Winner": "A"}
                query_filter_b = {"Winner": "B"}
                if video_name:
                    query_filter_a["video_id"] = video_name
                    query_filter_b["video_id"] = video_name
                winning_shots_a = list(shot_collection.find(query_filter_a))
                winning_shots_b = list(shot_collection.find(query_filter_b))
                
                zone_wins_a = {}
                zone_wins_b = {}
                
                for shot in winning_shots_a:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_wins_a[zone] = zone_wins_a.get(zone, 0) + 1
                
                for shot in winning_shots_b:
                    zone = shot.get('zone_name', 'Unknown')
                    zone_wins_b[zone] = zone_wins_b.get(zone, 0) + 1
                
                result = "Most Favorable Zones Analysis (Zones from which players win most points):\n"
                result += f"\nPlayer A's most favorable zones (wins):\n"
                for zone, wins in sorted(zone_wins_a.items(), key=lambda x: x[1], reverse=True)[:3]:
                    result += f"- {zone}: {wins} wins\n"
                
                result += f"\nPlayer B's most favorable zones (wins):\n"
                for zone, wins in sorted(zone_wins_b.items(), key=lambda x: x[1], reverse=True)[:3]:
                    result += f"- {zone}: {wins} wins\n"
                
                # Add conclusions
                if zone_wins_a:
                    top_zone_a = max(zone_wins_a.items(), key=lambda x: x[1])
                    result += f"\nCONCLUSION: Player A's most favorable zone is {top_zone_a[0]} with {top_zone_a[1]} wins."
                if zone_wins_b:
                    top_zone_b = max(zone_wins_b.items(), key=lambda x: x[1])
                    result += f"\nCONCLUSION: Player B's most favorable zone is {top_zone_b[0]} with {top_zone_b[1]} wins."
                
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            
            # Single player analysis - zones from which they win most points
            zone_wins = {}
            zone_shot_types = {}
            
            for shot in winning_shots:
                zone = shot.get('zone_name', 'Unknown')
                # Convert BallType to proper shot name, handling all data types
                ball_type = shot.get('BallType')
                if ball_type is not None:
                    # Try multiple approaches to get the shot name
                    ball_name = None
                    
                    # First try direct lookup
                    if ball_type in ball_types:
                        ball_name = ball_types[ball_type]
                    else:
                        # Try converting to different types
                        try:
                            # Try as float first (most likely case)
                            ball_type_float = float(ball_type)
                            if ball_type_float in ball_types:
                                ball_name = ball_types[ball_type_float]
                            else:
                                # Try as int
                                ball_type_int = int(ball_type_float)
                                if ball_type_int in ball_types:
                                    ball_name = ball_types[ball_type_int]
                                else:
                                    # Try as string
                                    ball_type_str = str(ball_type_int)
                                    if ball_type_str in ball_types:
                                        ball_name = ball_types[ball_type_str]
                        except (ValueError, TypeError):
                            pass
                        
                        # If still not found, try string conversion
                        if ball_name is None:
                            ball_type_str = str(ball_type)
                            if ball_type_str in ball_types:
                                ball_name = ball_types[ball_type_str]
                    
                    # Final fallback
                    if ball_name is None:
                        ball_name = f"Type {ball_type}"
                else:
                    ball_name = "Unknown shot type"
                
                # Count wins by zone
                zone_wins[zone] = zone_wins.get(zone, 0) + 1
                
                # Track shot types by zone
                if zone not in zone_shot_types:
                    zone_shot_types[zone] = {}
                if ball_name not in zone_shot_types[zone]:
                    zone_shot_types[zone][ball_name] = 0
                zone_shot_types[zone][ball_name] += 1
            
            result = f"🎯 **Player {player}'s Most Favorable Zones Analysis**\n"
            if video_name:
                result += f"📹 **Video:** {video_name}\n"
            result += f"🏆 **Zones from which Player {player} wins most points:**\n\n"
            
            for zone, wins in sorted(zone_wins.items(), key=lambda x: x[1], reverse=True)[:5]:
                result += f"📍 **{zone}:** {wins} wins\n"
                
                # Add shot types for this zone
                if zone in zone_shot_types:
                    result += f"   🏸 **Winning shot types in {zone}:**\n"
                    for shot_type, count in sorted(zone_shot_types[zone].items(), key=lambda x: x[1], reverse=True):
                        result += f"      • {shot_type}: {count} wins\n"
                result += "\n"
            
            # Add a clear conclusion
            if zone_wins:
                top_zone = max(zone_wins.items(), key=lambda x: x[1])
                result += f"\n🎯 **KEY FINDINGS:**\n"
                result += f"🏆 **Most Favorable Zone:** {top_zone[0]} with {top_zone[1]} wins\n"
                
                # Show most common shot type in that zone
                if top_zone[0] in zone_shot_types:
                    top_shot = max(zone_shot_types[top_zone[0]].items(), key=lambda x: x[1])
                    result += f"🏸 **Most Effective Shot:** {top_shot[0]} ({top_shot[1]} wins)\n"
                
                result += f"\n📊 **FINAL ANSWER:** Player {player}'s most favorable zone is **{top_zone[0]}** with **{top_zone[1]} wins**. "
                if top_zone[0] in zone_shot_types:
                    result += f"Their most effective shot from this zone is **{top_shot[0]}** with **{top_shot[1]} wins**."
                if video_name:
                    result += f" (Analysis based on {video_name})"
                
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer. Conclude with 'Thought: I now know the final answer' followed by 'Final Answer: Player {player} won the most points from {top_zone[0]} zone with {top_zone[1]} wins. Most common winning shot in {top_zone[0]}: {top_shot[0]} ({top_shot[1]} times).'"
                result += f"\n\n--- END OF RESPONSE ---"
            else:
                result += f"\nCONCLUSION: Player {player} has no recorded wins from any zone."
                result += f"\n\nFINAL ANSWER: Player {player} has no favorable zones based on wins."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer. Conclude with 'Thought: I now know the final answer' followed by 'Final Answer: Player {player} has no favorable zones based on wins.'"
                result += f"\n\n--- END OF RESPONSE ---"
            
            return result
        
        # 2. Back court analysis (how many times pushed to back court)
        if ("back court" in query_lower or "backcourt" in query_lower or "pushed to back" in query_lower or 
            "pushed to the back court" in query_lower):
            
            # Check for both players first
            if (("player a" in query_lower and "player b" in query_lower) or 
                ("a and b" in query_lower) or 
                ("b and a" in query_lower) or
                ("both players" in query_lower) or
                ("a" in query_lower and "b" in query_lower and "pushed" in query_lower) or
                ("player a" in query_lower and "and" in query_lower and "player b" in query_lower)):
                
                back_court_shots_a = list(shot_collection.find({"Hitter": "A", "zone_name": {"$in": ["Back-Left", "Back-Right"]}}))
                back_court_shots_b = list(shot_collection.find({"Hitter": "B", "zone_name": {"$in": ["Back-Left", "Back-Right"]}}))
                
                result = "Back Court Analysis:\n"
                result += f"Player A was pushed to back court {len(back_court_shots_a)} times\n"
                result += f"Player B was pushed to back court {len(back_court_shots_b)} times\n"
                
                # Add zone breakdown
                back_left_a = len([s for s in back_court_shots_a if s.get('zone_name') == 'Back-Left'])
                back_right_a = len([s for s in back_court_shots_a if s.get('zone_name') == 'Back-Right'])
                back_left_b = len([s for s in back_court_shots_b if s.get('zone_name') == 'Back-Left'])
                back_right_b = len([s for s in back_court_shots_b if s.get('zone_name') == 'Back-Right'])
                
                result += f"\nPlayer A breakdown:\n"
                result += f"- Back-Left: {back_left_a} times\n"
                result += f"- Back-Right: {back_right_a} times\n"
                
                result += f"\nPlayer B breakdown:\n"
                result += f"- Back-Left: {back_left_b} times\n"
                result += f"- Back-Right: {back_right_b} times\n"
                
                result += f"\nFINAL ANSWER: Player A was pushed to the back court {len(back_court_shots_a)} times and Player B was pushed to the back court {len(back_court_shots_b)} times."
                result += f"\n\nAGENT INSTRUCTION: You have received the complete answer for both players. Conclude with the final answer."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            
            elif "player a" in query_lower or "hitter a" in query_lower:
                back_court_shots = list(shot_collection.find({"Hitter": "A", "zone_name": {"$in": ["Back-Left", "Back-Right"]}}))
                player = "A"
            elif "player b" in query_lower or "hitter b" in query_lower:
                back_court_shots = list(shot_collection.find({"Hitter": "B", "zone_name": {"$in": ["Back-Left", "Back-Right"]}}))
                player = "B"
            else:
                # Default case - both players, but need to filter by video if specified
                query_filter_a = {"Hitter": "A", "zone_name": {"$in": ["Back-Left", "Back-Right"]}}
                query_filter_b = {"Hitter": "B", "zone_name": {"$in": ["Back-Left", "Back-Right"]}}
                
                # Add video filter if specified
                if video_name:
                    query_filter_a["video_id"] = video_name
                    query_filter_b["video_id"] = video_name
                
                back_court_shots_a = list(shot_collection.find(query_filter_a))
                back_court_shots_b = list(shot_collection.find(query_filter_b))
                
                result = "Back Court Analysis:\n"
                result += f"Player A was pushed to back court {len(back_court_shots_a)} times\n"
                result += f"Player B was pushed to back court {len(back_court_shots_b)} times\n"
                return result
            
            result = f"Player {player} was pushed to back court {len(back_court_shots)} times\n"
            result += f"Breakdown:\n"
            back_left = len([s for s in back_court_shots if s.get('zone_name') == 'Back-Left'])
            back_right = len([s for s in back_court_shots if s.get('zone_name') == 'Back-Right'])
            result += f"- Back-Left: {back_left} times\n"
            result += f"- Back-Right: {back_right} times\n"
            return result
        
        # 3. Error zone analysis (Out of Playable Area)
        if "error" in query_lower or "out of playable" in query_lower:
            if "player a" in query_lower or "hitter a" in query_lower:
                errors = list(shot_collection.find({"Hitter": "A", "zone_name": "Out of Playable Area"}))
                player = "A"
            elif "player b" in query_lower or "hitter b" in query_lower:
                errors = list(shot_collection.find({"Hitter": "B", "zone_name": "Out of Playable Area"}))
                player = "B"
            else:
                errors_a = list(shot_collection.find({"Hitter": "A", "zone_name": "Out of Playable Area"}))
                errors_b = list(shot_collection.find({"Hitter": "B", "zone_name": "Out of Playable Area"}))
                
                result = "Error Zone Analysis:\n"
                result += f"Player A made {len(errors_a)} errors (out of playable area)\n"
                result += f"Player B made {len(errors_b)} errors (out of playable area)\n"
                return result
            
            result = f"Player {player} made {len(errors)} errors (out of playable area)\n"
            return result
        
        # 4. Most favorite shot analysis
        if "favourite shot" in query_lower or "favorite shot" in query_lower or "most used shot" in query_lower:
            if "player a" in query_lower or "hitter a" in query_lower:
                query_filter = {"Hitter": "A"}
                if video_name:
                    query_filter["video_id"] = video_name
                shots = list(shot_collection.find(query_filter))
                player = "A"
            elif "player b" in query_lower or "hitter b" in query_lower:
                query_filter = {"Hitter": "B"}
                if video_name:
                    query_filter["video_id"] = video_name
                shots = list(shot_collection.find(query_filter))
                player = "B"
            else:
                query_filter_a = {"Hitter": "A"}
                query_filter_b = {"Hitter": "B"}
                if video_name:
                    query_filter_a["video_id"] = video_name
                    query_filter_b["video_id"] = video_name
                
                shots_a = list(shot_collection.find(query_filter_a))
                shots_b = list(shot_collection.find(query_filter_b))
                
                ball_type_counts_a = {}
                ball_type_counts_b = {}
                
                for shot in shots_a:
                    ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                    ball_type_counts_a[ball_name] = ball_type_counts_a.get(ball_name, 0) + 1
                
                for shot in shots_b:
                    ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                    ball_type_counts_b[ball_name] = ball_type_counts_b.get(ball_name, 0) + 1
                
                result = "Most Favorite Shots Analysis"
                if video_name:
                    result += f" for {video_name}"
                result += ":\n"
                result += f"\nPlayer A's most used shots:\n"
                for ball_name, count in sorted(ball_type_counts_a.items(), key=lambda x: x[1], reverse=True)[:3]:
                    result += f"- {ball_name}: {count} times\n"
                
                result += f"\nPlayer B's most used shots:\n"
                for ball_name, count in sorted(ball_type_counts_b.items(), key=lambda x: x[1], reverse=True)[:3]:
                    result += f"- {ball_name}: {count} times\n"
                
                result += f"\nFINAL ANSWER: Player A's most used shots: {', '.join([f'{name} ({count} times)' for name, count in sorted(ball_type_counts_a.items(), key=lambda x: x[1], reverse=True)[:3]])}. Player B's most used shots: {', '.join([f'{name} ({count} times)' for name, count in sorted(ball_type_counts_b.items(), key=lambda x: x[1], reverse=True)[:3]])}"
                if video_name:
                    result += f" in {video_name}"
                result += "."
                result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            
            # Single player analysis
            ball_type_counts = {}
            for shot in shots:
                ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                ball_type_counts[ball_name] = ball_type_counts.get(ball_name, 0) + 1
            
            result = f"Player {player}'s Most Favorite Shots"
            if video_name:
                result += f" in {video_name}"
            result += ":\n"
            for ball_name, count in sorted(ball_type_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
                result += f"- {ball_name}: {count} times\n"
            
            result += f"\nFINAL ANSWER: Player {player}'s most used shots: {', '.join([f'{name} ({count} times)' for name, count in sorted(ball_type_counts.items(), key=lambda x: x[1], reverse=True)[:3]])}"
            if video_name:
                result += f" in {video_name}"
            result += "."
            result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
            result += f"\n\n--- END OF RESPONSE ---"
            
            return result
        
        # 5. Types of shots analysis (NEW - handles "types of shots by player X in videoY")
        if "types of shots" in query_lower or "what shots" in query_lower or "shots made by" in query_lower:
            # REQUIRE video specification - if no video mentioned, return error message
            if not video_name:
                result = "I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!"
                result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                result += f"\n\n--- END OF RESPONSE ---"
                return result
            
            # Determine which player
            if "player a" in query_lower or "hitter a" in query_lower or ("a" in query_lower and "player b" not in query_lower):
                player = "A"
                query_filter = {"Hitter": "A", "video_id": video_name}
            elif "player b" in query_lower or "hitter b" in query_lower:
                player = "B"
                query_filter = {"Hitter": "B", "video_id": video_name}
            else:
                # Default to both players if no specific player mentioned
                player = "both"
                query_filter = {"video_id": video_name}
            
            # Get shots for the specified player(s)
            if player == "both":
                shots_a = list(shot_collection.find({"Hitter": "A", "video_id": video_name}))
                shots_b = list(shot_collection.find({"Hitter": "B", "video_id": video_name}))
                
                # Count ball types for both players
                ball_type_counts_a = {}
                ball_type_counts_b = {}
                
                for shot in shots_a:
                    ball_type = shot.get('BallType')
                    ball_name = ball_types.get(ball_type, f"Type {ball_type}")
                    ball_type_counts_a[ball_name] = ball_type_counts_a.get(ball_name, 0) + 1
                
                for shot in shots_b:
                    ball_type = shot.get('BallType')
                    ball_name = ball_types.get(ball_type, f"Type {ball_type}")
                    ball_type_counts_b[ball_name] = ball_type_counts_b.get(ball_name, 0) + 1
                
                result = f"Types of shots by both players in {video_name}:\n\n"
                
                result += f"Player A shots ({len(shots_a)} total):\n"
                for ball_name, count in sorted(ball_type_counts_a.items(), key=lambda x: x[1], reverse=True):
                    result += f"- {ball_name}: {count} shots\n"
                
                result += f"\nPlayer B shots ({len(shots_b)} total):\n"
                for ball_name, count in sorted(ball_type_counts_b.items(), key=lambda x: x[1], reverse=True):
                    result += f"- {ball_name}: {count} shots\n"
                
                result += f"\nFINAL ANSWER: Player A made {len(shots_a)} shots: {', '.join([f'{name} ({count})' for name, count in sorted(ball_type_counts_a.items(), key=lambda x: x[1], reverse=True)])}. Player B made {len(shots_b)} shots: {', '.join([f'{name} ({count})' for name, count in sorted(ball_type_counts_b.items(), key=lambda x: x[1], reverse=True)])} in {video_name}."
                result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
            else:
                # Single player analysis
                shots = list(shot_collection.find(query_filter))
                
                # Count ball types
                ball_type_counts = {}
                for shot in shots:
                    ball_type = shot.get('BallType')
                    ball_name = ball_types.get(ball_type, f"Type {ball_type}")
                    ball_type_counts[ball_name] = ball_type_counts.get(ball_name, 0) + 1
                
                result = f"Found {len(shots)} shots by Player {player} in {video_name}:\n"
                
                for ball_name, count in sorted(ball_type_counts.items(), key=lambda x: x[1], reverse=True):
                    result += f"- {ball_name}: {count} shots\n"
                
                result += f"\nFINAL ANSWER: Player {player} made {len(shots)} shots: {', '.join([f'{name} ({count})' for name, count in sorted(ball_type_counts.items(), key=lambda x: x[1], reverse=True)])} in {video_name}."
                result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                result += f"\n\n--- END OF RESPONSE ---"
                
                return result
        
        # Query by ball type
        for ball_code, ball_name in ball_types.items():
            if ball_name.lower() in query_lower:
                # Build query filter - try multiple formats for BallType
                # The data has BallType as strings like "6.0", so we need to handle this
                if isinstance(ball_code, (int, float)):
                    # Try both the original code and string version
                    ball_code_str = str(ball_code)
                    if ball_code_str.endswith('.0'):
                        ball_code_str = ball_code_str
                    else:
                        ball_code_str = f"{ball_code}.0"
                    
                    # Try multiple BallType formats
                    query_filters = [
                        {"BallType": ball_code},           # Original format
                        {"BallType": ball_code_str},       # String format "6.0"
                        {"BallType": str(ball_code)}       # String format "6"
                    ]
                else:
                    # If ball_code is already a string
                    query_filters = [{"BallType": ball_code}]
                
                # Add video filter if specified
                if video_name:
                    for qf in query_filters:
                        qf["video_id"] = video_name
                
                # Try each query filter until we find results
                shots = []
                for query_filter in query_filters:
                    # More precise player detection to avoid false matches
                    if ("player a" in query_lower or "hitter a" in query_lower) and "player b" not in query_lower:
                        query_filter["Hitter"] = "A"
                        shots = list(shot_collection.find(query_filter))
                        if shots:
                            break
                    elif ("player b" in query_lower or "hitter b" in query_lower) and "player a" not in query_lower:
                        query_filter["Hitter"] = "B"
                        shots = list(shot_collection.find(query_filter))
                        if shots:
                            break
                    else:
                        # No specific player mentioned - get all shots
                        shots = list(shot_collection.find(query_filter))
                        if shots:
                            break
                
                # Build result
                if ("player a" in query_lower or "hitter a" in query_lower) and "player b" not in query_lower:
                    result = f"Found {len(shots)} {ball_name} shots by Player A"
                    if video_name:
                        result += f" in {video_name}"
                    result += ":\n"
                elif ("player b" in query_lower or "hitter b" in query_lower) and "player a" not in query_lower:
                    result = f"Found {len(shots)} {ball_name} shots by Player B"
                    if video_name:
                        result += f" in {video_name}"
                    result += ":\n"
                else:
                    result = f"Found {len(shots)} {ball_name} shots"
                    if video_name:
                        result += f" in {video_name}"
                    result += ":\n"
                
                if shots:
                    for shot in shots[:10]:  # Show first 10
                        result += f"- Rally {shot['RallyID']}, Hitter: {shot['Hitter']}, Winner: {shot['Winner']}\n"
                    if len(shots) > 10:
                        result += f"... and {len(shots) - 10} more shots"
                    
                    result += f"\nFINAL ANSWER: {len(shots)} {ball_name} shots were played"
                    if video_name:
                        result += f" in {video_name}"
                    result += "."
                    result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                    result += f"\n\n--- END OF RESPONSE ---"
                    
                    return result
                else:
                    result = f"No {ball_name} shots found"
                    if video_name:
                        result += f" in {video_name}"
                    result += f"\n\nFINAL ANSWER: No {ball_name} shots were played"
                    if video_name:
                        result += f" in {video_name}"
                    result += "."
                    result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
                    result += f"\n\n--- END OF RESPONSE ---"
                    
                    return result
        
        # Query by rally ID
        if "rally" in query_lower:
            import re
            rally_match = re.search(r'rally\s+(\d+)', query_lower)
            if rally_match:
                rally_id = int(rally_match.group(1))
                shots = list(shot_collection.find({"RallyID": rally_id}))
                if shots:
                    result = f"Shots in Rally {rally_id}:\n"
                    for shot in shots:
                        ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                        zone = shot.get('zone_name', 'Unknown')
                        result += f"- {ball_name} by {shot['Hitter']} in {zone}, Winner: {shot['Winner']}\n"
                    return result
                else:
                    return f"No shots found for Rally {rally_id}"
        
        # Query by winner
        if "won by" in query_lower or "winner" in query_lower:
            if "player a" in query_lower:
                shots = list(shot_collection.find({"Winner": "A"}))
            elif "player b" in query_lower:
                shots = list(shot_collection.find({"Winner": "B"}))
            else:
                return "Please specify 'player A' or 'player B' for winner queries"
            
            if shots:
                result = f"Found {len(shots)} shots won by the specified player:\n"
                # Group by ball type
                ball_type_counts = {}
                for shot in shots:
                    ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                    ball_type_counts[ball_name] = ball_type_counts.get(ball_name, 0) + 1
                
                for ball_name, count in ball_type_counts.items():
                    result += f"- {ball_name}: {count} shots\n"
                return result
            else:
                return "No shots found for the specified winner"
        
        # Query by hitter
        if "hitter" in query_lower or "shots by" in query_lower:
            if "player a" in query_lower or "hitter a" in query_lower:
                shots = list(shot_collection.find({"Hitter": "A"}))
                player = "A"
            elif "player b" in query_lower or "hitter b" in query_lower:
                shots = list(shot_collection.find({"Hitter": "B"}))
                player = "B"
            else:
                return "Please specify 'player A' or 'player B' for hitter queries"
            
            if shots:
                result = f"Found {len(shots)} shots by Player {player}:\n"
                # Group by ball type
                ball_type_counts = {}
                for shot in shots:
                    ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                    ball_type_counts[ball_name] = ball_type_counts.get(ball_name, 0) + 1
                
                for ball_name, count in ball_type_counts.items():
                    result += f"- {ball_name}: {count} shots\n"
                return result
            else:
                return f"No shots found for Player {player}"
        
        # General shot statistics
        if "statistics" in query_lower or "stats" in query_lower or "summary" in query_lower:
            total_shots = shot_collection.count_documents({})
            shots_a = shot_collection.count_documents({"Hitter": "A"})
            shots_b = shot_collection.count_documents({"Hitter": "B"})
            wins_a = shot_collection.count_documents({"Winner": "A"})
            wins_b = shot_collection.count_documents({"Winner": "B"})
            
            result = f"Shot Statistics:\n"
            result += f"- Total shots: {total_shots}\n"
            result += f"- Shots by Player A: {shots_a}\n"
            result += f"- Shots by Player B: {shots_b}\n"
            result += f"- Rallies won by A: {wins_a}\n"
            result += f"- Rallies won by B: {wins_b}\n"
            
            # Ball type breakdown
            result += f"\nBall Type Breakdown:\n"
            for ball_code, ball_name in ball_types.items():
                count = shot_collection.count_documents({"BallType": ball_code})
                if count > 0:
                    result += f"- {ball_name}: {count} shots\n"
            
            return result
        
        # Fallback for zone-related winning queries that weren't caught above
        if ("zones" in query_lower and "won" in query_lower) or ("zone" in query_lower and "won" in query_lower) or ("won" in query_lower and "by zone" in query_lower):
            # This is a zone winning analysis query that wasn't caught by specific patterns
            if "player a" in query_lower or "hitter a" in query_lower:
                winning_shots = list(shot_collection.find({"Winner": "A"}))
                player = "A"
            elif "player b" in query_lower or "hitter b" in query_lower:
                winning_shots = list(shot_collection.find({"Winner": "B"}))
                player = "B"
            else:
                return "Please specify 'player A' or 'player B' for zone winning analysis"
            
            zone_wins = {}
            zone_shot_types = {}
            
            for shot in winning_shots:
                zone = shot.get('zone_name', 'Unknown')
                ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                
                zone_wins[zone] = zone_wins.get(zone, 0) + 1
                
                if zone not in zone_shot_types:
                    zone_shot_types[zone] = {}
                if ball_name not in zone_shot_types[zone]:
                    zone_shot_types[zone][ball_name] = 0
                zone_shot_types[zone][ball_name] += 1
            
            result = f"Player {player}'s Winning Zones Analysis:\n"
            for zone, wins in sorted(zone_wins.items(), key=lambda x: x[1], reverse=True)[:5]:
                result += f"- {zone}: {wins} wins\n"
                
                if zone in zone_shot_types:
                    result += f"  Shot types in {zone}:\n"
                    for shot_type, count in sorted(zone_shot_types[zone].items(), key=lambda x: x[1], reverse=True):
                        result += f"    - {shot_type}: {count} wins\n"
            
            if zone_wins:
                top_zone = max(zone_wins.items(), key=lambda x: x[1])
                result += f"\nCONCLUSION: Player {player} won most points from {top_zone[0]} zone with {top_zone[1]} wins.\n"
                
                if top_zone[0] in zone_shot_types:
                    top_shot = max(zone_shot_types[top_zone[0]].items(), key=lambda x: x[1])
                    result += f"Most common winning shot in {top_zone[0]}: {top_shot[0]} ({top_shot[1]} times).\n"
                
                result += f"\nFINAL ANSWER: Player {player} won the most points from {top_zone[0]} zone with {top_zone[1]} wins. Most common winning shot in {top_zone[0]}: {top_shot[0]} ({top_shot[1]} times).\n"
                result += f"\nAGENT INSTRUCTION: You have received the complete answer. Conclude with 'Thought: I now know the final answer' followed by 'Final Answer: Player {player} won the most points from {top_zone[0]} zone with {top_zone[1]} wins. Most common winning shot in {top_zone[0]}: {top_shot[0]} ({top_shot[1]} times).'"
                result += f"\n\n--- END OF RESPONSE ---"
            
            return result
        
        return f"Query type not recognized. Try: 'most favorable corner', 'winning zones', 'types of shots by player A', 'back court shots', 'error zones', 'favourite shot', 'smash shots by player A', 'all shots in rally 5', 'drop shots won by player B', 'shot statistics'"
    
    except Exception as e:
        return f"Error querying shot data: {e}"

@tool
def get_match_info(match_id: str) -> str:
    """Get match information for a specific video. IMPORTANT: Just pass the video name like 'video1' or 'video2', not 'match_id=video1'."""
    try:
        # Clean the input in case AI passes parameter name
        clean_match_id = match_id.strip()
        if "match_id=" in clean_match_id:
            # Extract just the video name if AI passed "match_id='video1'"
            clean_match_id = clean_match_id.split("=")[1].strip().strip("'\"")
        
        rally_collection = db.rally_inference
        match_doc = rally_collection.find_one({"match_id": clean_match_id})
        
        if match_doc:
            final_score = match_doc.get('final_score', {})
            player_1_score = final_score.get('player_1', 0)
            player_2_score = final_score.get('player_2', 0)
            
            # Determine winner
            if player_1_score > player_2_score:
                winner = "Player A"
            elif player_2_score > player_1_score:
                winner = "Player B"
            else:
                winner = "Tie"
            
            return f"""MATCH INFORMATION FOR {clean_match_id}:
Location: {match_doc.get('location', 'Not specified')}
Date: {match_doc.get('date', 'Not specified')}
Event: {match_doc.get('event', 'Not specified')}
Match Type: {match_doc.get('match_type', 'Not specified')}
Players: {match_doc.get('players', {})}
Final Score: {final_score}
Winner: {winner} ({player_1_score}-{player_2_score})
Total Rallies: {len(match_doc.get('rallies', []))}
Video File: {match_doc.get('video_file', 'Not specified')}"""
        else:
            # List available match IDs
            available_matches = []
            for doc in rally_collection.find({}, {"match_id": 1}):
                available_matches.append(doc.get('match_id'))
            
            return f"Match '{clean_match_id}' not found. Available matches: {', '.join(available_matches)}"
    
    except Exception as e:
        return f"Error getting match info: {e}"

@tool
def get_player_stats(query_description: str = "") -> str:
    """Get player statistics. Describe what you want to find (e.g., 'player A stats', 'all players', 'player B in video26')."""
    try:
        rally_collection = db.rally_inference
        stats = {}
        
        # Parse query for video name and player name
        query_lower = query_description.lower()
        video_name = None
        player_name = None
        
        # Extract video name
        if "video" in query_lower:
            import re
            video_match = re.search(r'(?:in|for)\s+(video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        # Extract player name
        if "player a" in query_lower or "a" in query_lower:
            player_name = "A"
        elif "player b" in query_lower or "b" in query_lower:
            player_name = "B"
        
        # Filter by video if specified
        query_filter = {}
        if video_name:
            query_filter["match_id"] = video_name
        
        for doc in rally_collection.find(query_filter):
            players = doc.get('players', {})
            for rally in doc.get('rallies', []):
                # Always count rallies played for both players
                for player_key in ['A', 'B']:
                    if player_key == 'A':
                        player_name_key = players.get('player_1', {}).get('name', 'Player A')
                        dist = rally.get('dist_A_m', 0)
                        hits = rally.get('hits_count', {}).get('A', 0)
                    else:
                        player_name_key = players.get('player_2', {}).get('name', 'Player B')
                        dist = rally.get('dist_B_m', 0)
                        hits = rally.get('hits_count', {}).get('B', 0)
                    if player_name_key not in stats:
                        stats[player_name_key] = {
                            'rallies_won': 0,
                            'total_distance': 0,
                            'total_hits': 0,
                            'rallies_played': 0
                        }
                    stats[player_name_key]['rallies_played'] += 1
                    # Always sum distance and hits for all rallies played
                    try:
                        stats[player_name_key]['total_distance'] += float(dist) if dist is not None else 0.0
                    except (ValueError, TypeError):
                        pass
                    try:
                        stats[player_name_key]['total_hits'] += int(hits) if hits is not None else 0
                    except (ValueError, TypeError):
                        pass
                # Count rallies won
                winner = rally.get('winner')
                if winner and winner != 'NaN':
                    if winner == 'A':
                        winner_name = players.get('player_1', {}).get('name', 'Player A')
                    elif winner == 'B':
                        winner_name = players.get('player_2', {}).get('name', 'Player B')
                    else:
                        winner_name = winner
                    if winner_name not in stats:
                        stats[winner_name] = {
                            'rallies_won': 0,
                            'total_distance': 0,
                            'total_hits': 0,
                            'rallies_played': 0
                        }
                    stats[winner_name]['rallies_won'] += 1
        
        result = "PLAYER STATISTICS:\n"
        if video_name:
            result += f"(Filtered for {video_name})\n"
        for player, data in stats.items():
            win_rate = (data['rallies_won'] / data['rallies_played'] * 100) if data['rallies_played'] > 0 else 0
            result += f"""
{player}:
  - Rallies won: {data['rallies_won']}
  - Rallies played: {data['rallies_played']}
  - Win rate: {win_rate:.1f}%
  - Total distance: {data['total_distance']:.2f} meters
  - Total hits: {data['total_hits']}
"""
        
        return result
        
    except Exception as e:
        return f"Error getting player stats: {e}"

@tool
def get_match_phases_analysis(query_description: str) -> str:
    """Analyze match phases and win percentages. Use this tool for queries like 'win percentage in each phase', 'phase analysis', 'match phases', 'phases of the match', 'phase breakdown', 'win rates by phase', 'phase performance', 'match phase analysis', 'What is the win percentage in each phase?', 'phase win rates', 'match phase win percentages', 'What is the win percentage in each phase'."""
    try:
        # Extract video name from query (e.g., "For video2: phase analysis")
        video_name = extract_video_name_from_query(query_description, default=None)
        if not video_name:
            return "Please specify the video name in your query (e.g., 'video3')."
        print(f"DEBUG: Extracted video_name for phase analysis: {video_name}")
        
        # Get all rallies from rally_inference collection for specific video
        rally_collection = db.rally_inference
        
        # Get the match document for the specific video
        match_doc = rally_collection.find_one({"match_id": video_name})
        if not match_doc:
            # List available match IDs
            available_matches = []
            for doc in rally_collection.find({}, {"match_id": 1}):
                available_matches.append(doc.get('match_id'))
            return f"Match '{video_name}' not found for phase analysis. Available matches: {', '.join(available_matches)}"
        
        # Extract the rallies array from the match document
        if 'rallies' not in match_doc:
            return f"No rallies data found in match document for {video_name}."
        
        all_rallies = match_doc['rallies']
        
        if not all_rallies:
            return "No rally data found for phase analysis."
        
        # Debug: Check the structure of the first rally
        if all_rallies:
            first_rally = all_rallies[0]
            print(f"DEBUG: First rally structure: {first_rally}")
        
        # Filter rallies to only include those with rally_id and winner
        valid_rallies = []
        for rally in all_rallies:
            if 'rally_id' in rally and 'winner' in rally and rally['winner'] is not None:
                valid_rallies.append(rally)
        
        if not valid_rallies:
            return "No valid rally data found (missing rally_id or winner fields)."
        
        # Sort by rally_id
        valid_rallies.sort(key=lambda x: x['rally_id'])
        all_rallies = valid_rallies
        
        total_rallies = len(all_rallies)
        
        # Calculate phase boundaries using 25-50-25 distribution
        # Phase 1: 0%-25% of the match
        # Phase 2: 25%-75% of the match  
        # Phase 3: 75%-100% of the match
        
        phase1_end = max(1, int(total_rallies * 0.25))  # First 25%
        phase2_end = int(total_rallies * 0.75)          # Up to 75%
        
        # Split rallies into phases
        phase1_rallies = all_rallies[:phase1_end]
        phase2_rallies = all_rallies[phase1_end:phase2_end]
        phase3_rallies = all_rallies[phase2_end:]
        
        # Debug phase distribution
        print(f"DEBUG: Total rallies: {total_rallies}, Phase 1 (0-25%): {len(phase1_rallies)}, Phase 2 (25-75%): {len(phase2_rallies)}, Phase 3 (75-100%): {len(phase3_rallies)}")
        
        # Debug: Show which rallies are in each phase
        print(f"DEBUG: Phase 1 rallies: {[r.get('rally_id') for r in phase1_rallies]}")
        print(f"DEBUG: Phase 2 rallies: {[r.get('rally_id') for r in phase2_rallies]}")
        print(f"DEBUG: Phase 3 rallies: {[r.get('rally_id') for r in phase3_rallies]}")
        
        # Calculate win percentages for each phase
        def calculate_phase_stats(phase_rallies, phase_name):
            if not phase_rallies:
                return f"{phase_name}: No rallies in this phase"
            
            # Debug: Show which rallies are wins for each player
            a_wins = [r.get('rally_id') for r in phase_rallies if r.get('winner') == 'A']
            b_wins = [r.get('rally_id') for r in phase_rallies if r.get('winner') == 'B']
            print(f"DEBUG: {phase_name} - Player A wins: {a_wins}")
            print(f"DEBUG: {phase_name} - Player B wins: {b_wins}")
            
            # Debug: Check Rally 11 specifically if it's in this phase
            rally_11 = next((r for r in phase_rallies if r.get('rally_id') == 11), None)
            if rally_11:
                print(f"DEBUG: Rally 11 winner value: '{rally_11.get('winner')}' (type: {type(rally_11.get('winner'))})")
            
            wins_a = sum(1 for rally in phase_rallies if rally.get('winner') == 'A')
            wins_b = sum(1 for rally in phase_rallies if rally.get('winner') == 'B')
            total_phase_rallies = len(phase_rallies)
            
            win_percentage_a = (wins_a / total_phase_rallies) * 100 if total_phase_rallies > 0 else 0
            win_percentage_b = (wins_b / total_phase_rallies) * 100 if total_phase_rallies > 0 else 0
            
            # Safely get rally range
            try:
                first_rally_id = phase_rallies[0].get('rally_id', 'Unknown')
                last_rally_id = phase_rallies[-1].get('rally_id', 'Unknown')
                rally_range = f"Rallies {first_rally_id}-{last_rally_id}"
            except (KeyError, IndexError):
                rally_range = f"Phase {phase_name}"
            
            return {
                'name': phase_name,
                'total_rallies': total_phase_rallies,
                'wins_a': wins_a,
                'wins_b': wins_b,
                'win_percentage_a': round(win_percentage_a, 1),
                'win_percentage_b': round(win_percentage_b, 1),
                'rally_range': rally_range
            }
        
        phase1_stats = calculate_phase_stats(phase1_rallies, "Phase 1 (0-25%)")
        phase2_stats = calculate_phase_stats(phase2_rallies, "Phase 2 (25-75%)")
        phase3_stats = calculate_phase_stats(phase3_rallies, "Phase 3 (75-100%)")
        
        # Build result
        result = f"Match Phase Analysis (Total Rallies: {total_rallies}):\n\n"
        
        for phase_stats in [phase1_stats, phase2_stats, phase3_stats]:
            if isinstance(phase_stats, str):
                result += f"{phase_stats}\n\n"
            else:
                result += f"{phase_stats['name']} ({phase_stats['rally_range']}):\n"
                result += f"  Total Rallies: {phase_stats['total_rallies']}\n"
                result += f"  Player A Wins: {phase_stats['wins_a']} ({phase_stats['win_percentage_a']}%)\n"
                result += f"  Player B Wins: {phase_stats['wins_b']} ({phase_stats['win_percentage_b']}%)\n\n"
        
        # Add overall conclusion
        result += "CONCLUSION:\n"
        for phase_stats in [phase1_stats, phase2_stats, phase3_stats]:
            if isinstance(phase_stats, dict):
                dominant_player = "A" if phase_stats['win_percentage_a'] > phase_stats['win_percentage_b'] else "B"
                result += f"{phase_stats['name']}: Player {dominant_player} dominated with {max(phase_stats['win_percentage_a'], phase_stats['win_percentage_b'])}% win rate.\n"
        
        result += f"\nFINAL ANSWER: Phase 1 win rates - A: {phase1_stats['win_percentage_a']}%, B: {phase1_stats['win_percentage_b']}%. Phase 2 win rates - A: {phase2_stats['win_percentage_a']}%, B: {phase2_stats['win_percentage_b']}%. Phase 3 win rates - A: {phase3_stats['win_percentage_a']}%, B: {phase3_stats['win_percentage_b']}%."
        result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or paraphrase the percentages."
        result += f"\n\nCRITICAL: The FINAL ANSWER above contains the exact correct percentages. You MUST use these exact numbers in your response. Do not calculate or estimate percentages yourself."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error analyzing match phases: {str(e)}"

@tool
def get_rally_summary(rally_id: str) -> str:
    """Get comprehensive summary for a specific rally in a specific video. 
    
    Input format: 'rally X in video Y' (where X is rally number, Y is video name)
    Examples: 'rally 1 in video1', 'rally 14 in video1', 'rally 5 in video26'
    
    The function handles spaces in the format: 'rally 1 in video 1' also works."""
    try:
        # Parse input in the format "rally X in video Y" with flexible spacing
        import re
        
        # Primary pattern: "rally X in video Y" (handles spaces)
        rally_pattern = r'rally\s+(\d+)\s+in\s+(video\s*[a-zA-Z0-9]*)'
        match = re.search(rally_pattern, rally_id, re.IGNORECASE)
        
        if match:
            rally_id = int(match.group(1).strip())
            video_name = match.group(2).strip()
            # Normalize video name by removing spaces (video 1 -> video1)
            video_name = video_name.replace(' ', '')
        else:
            # Fallback patterns for backward compatibility
            # Handle the problematic agent format: "video_name|rally_id=video1|14"
            if 'video_name|rally_id=' in rally_id:
                match = re.search(r'video_name\|rally_id=([^|]+)\|(\d+)', rally_id)
                if match:
                    video_name = match.group(1).strip()
                    rally_id = int(match.group(2).strip())
                else:
                    return "Error: Invalid input format. Use 'rally 1 in video1' format."
            # Handle pipe format: "video1|14"
            elif '|' in rally_id:
                video_name, rally_id = rally_id.split('|', 1)
                video_name = video_name.strip()
                rally_id = int(rally_id.strip())
            # Handle old RALLY format: "video1 RALLY 14"
            else:
                match = re.match(r"([\w-]+)[\s,]*RALLY[\s,]*(\d+)", rally_id, re.IGNORECASE)
                if not match:
                    return "Error: Please use format 'rally X in video Y' (e.g., 'rally 1 in video1')"
                video_name = match.group(1)
                rally_id = int(match.group(2))
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        shot_collection = db.rally_details
        
        # Ball type mapping - handle integers, strings, and floats
        ball_types = {
            1: "Short serve", 2: "Long serve", 3: "Clear", 4: "Drive",
            5: "Smash", 6: "Net shot", 7: "Drop shot", 8: "Lift", 9: "Push shot",
            "1": "Short serve", "2": "Long serve", "3": "Clear", "4": "Drive",
            "5": "Smash", "6": "Net shot", "7": "Drop shot", "8": "Lift", "9": "Push shot",
            1.0: "Short serve", 2.0: "Long serve", 3.0: "Clear", 4.0: "Drive",
            5.0: "Smash", 6.0: "Net shot", 7.0: "Drop shot", 8.0: "Lift", 9.0: "Push shot",
            "1.0": "Short serve", "2.0": "Long serve", "3.0": "Clear", "4.0": "Drive",
            "5.0": "Smash", "6.0": "Net shot", "7.0": "Drop shot", "8.0": "Lift", "9.0": "Push shot"
        }
        
        # Find rally in rally_inference collection for the specified video only
        rally_data = None
        match_info = {}
        found_match_id = None
        
        doc = rally_collection.find_one({'match_id': video_name})
        if doc:
            for rally in doc.get('rallies', []):
                if rally.get('rally_id') == rally_id:
                    rally_data = rally
                    found_match_id = doc.get('match_id')
                    match_info = {
                        'match_id': found_match_id,
                        'players': doc.get('players', {}),
                        'location': doc.get('location', 'Not specified'),
                        'date': doc.get('date', 'Not specified')
                    }
                    break
        
        if not rally_data:
            return f"Rally {rally_id} not found in video {video_name}."
        
        # Get shot data for this rally
        shots = list(shot_collection.find({"RallyID": rally_id, "video_id": video_name}))
        
        # Build comprehensive summary
        summary = f"RALLY {rally_id} SUMMARY\n"
        summary += "=" * 50 + "\n\n"
        
        # Basic rally info
        summary += f"Match: {match_info['match_id']}\n"
        summary += f"Location: {match_info['location']}\n"
        summary += f"Date: {match_info['date']}\n"
        summary += f"Players: {match_info['players']}\n\n"
        
        # Rally statistics
        summary += "RALLY STATISTICS:\n"
        summary += f"- Duration: {rally_data.get('duration_s', 0):.2f} seconds\n"
        summary += f"- Winner: Player {rally_data.get('winner', 'Unknown')}\n"
        summary += f"- Distance covered by Player A: {rally_data.get('dist_A_m', 0):.2f} meters\n"
        summary += f"- Distance covered by Player B: {rally_data.get('dist_B_m', 0):.2f} meters\n"
        
        # Hit counts
        hits_count = rally_data.get('hits_count', {})
        summary += f"- Hits by Player A: {hits_count.get('A', 0)}\n"
        summary += f"- Hits by Player B: {hits_count.get('B', 0)}\n"
        summary += f"- Total hits: {hits_count.get('A', 0) + hits_count.get('B', 0)}\n\n"
        
        # Shot-by-shot breakdown
        if shots:
            summary += "SHOT-BY-SHOT BREAKDOWN:\n"
            for i, shot in enumerate(shots, 1):
                ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                zone = shot.get('zone_name', 'Unknown')
                summary += f"{i:2d}. {ball_name} by Player {shot['Hitter']} in {zone}"
                if shot['Winner']:
                    summary += f" → Winner: Player {shot['Winner']}"
                summary += "\n"
            summary += "\n"
            
            # Ball type analysis
            summary += "BALL TYPE ANALYSIS:\n"
            ball_type_counts = {}
            for shot in shots:
                ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                ball_type_counts[ball_name] = ball_type_counts.get(ball_name, 0) + 1
            
            for ball_name, count in ball_type_counts.items():
                summary += f"- {ball_name}: {count} shots\n"
            summary += "\n"
            
            # Player shot distribution
            summary += "PLAYER SHOT DISTRIBUTION:\n"
            player_a_shots = [s for s in shots if s['Hitter'] == 'A']
            player_b_shots = [s for s in shots if s['Hitter'] == 'B']
            
            summary += f"Player A: {len(player_a_shots)} shots\n"
            if player_a_shots:
                a_ball_types = {}
                for shot in player_a_shots:
                    ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                    a_ball_types[ball_name] = a_ball_types.get(ball_name, 0) + 1
                for ball_name, count in a_ball_types.items():
                    summary += f"  - {ball_name}: {count}\n"
            
            summary += f"Player B: {len(player_b_shots)} shots\n"
            if player_b_shots:
                b_ball_types = {}
                for shot in player_b_shots:
                    ball_name = ball_types.get(shot['BallType'], f"Type {shot['BallType']}")
                    b_ball_types[ball_name] = b_ball_types.get(ball_name, 0) + 1
                for ball_name, count in b_ball_types.items():
                    summary += f"  - {ball_name}: {count}\n"
        else:
            summary += "No shot-level data available for this rally.\n"
        
        # Rally outcome analysis
        summary += "\nRALLY OUTCOME ANALYSIS:\n"
        if rally_data.get('winner'):
            winner = rally_data['winner']
            summary += f"- Player {winner} won this rally\n"
            
            # Calculate efficiency metrics
            total_distance = rally_data.get('dist_A_m', 0) + rally_data.get('dist_B_m', 0)
            total_hits = hits_count.get('A', 0) + hits_count.get('B', 0)
            
            if total_hits > 0:
                avg_distance_per_hit = total_distance / total_hits
                summary += f"- Average distance per hit: {avg_distance_per_hit:.2f} meters\n"
            
            if rally_data.get('duration_s', 0) > 0:
                hits_per_second = total_hits / rally_data['duration_s']
                summary += f"- Rally pace: {hits_per_second:.2f} hits per second\n"
        
        return summary
        
    except ValueError:
        return "Please provide a valid rally ID (number)"
    except Exception as e:
        return f"Error getting rally summary: {e}"

@tool
def get_best_rallies(query_description: str) -> str:
    """Find the best rallies for a specific player or both players. Best rallies are defined as rallies won by the player in the shortest time (showing dominance)."""
    try:
        # Parse query to determine which player(s) to analyze
        query_lower = query_description.lower()
        
        # Determine player focus
        if "player a" in query_lower or "a's" in query_lower or "a " in query_lower:
            if "player b" in query_lower or "b's" in query_lower or "b " in query_lower or "both" in query_lower:
                player_focus = "both"
            else:
                player_focus = "A"
        elif "player b" in query_lower or "b's" in query_lower or "b " in query_lower:
            player_focus = "B"
        else:
            # Default to both players if unclear
            player_focus = "both"
        
        # Extract video name from query (e.g., "For video2: Which were player A's best rallies?")
        video_name = extract_video_name_from_query(query_description, default=None)
        if not video_name:
            return "Please specify the video name in your query (e.g., 'video3')."
        
        # Get rally data from MongoDB
        rally_collection = db.rally_inference
        # Debug: log raw query and extracted video_name
        try:
            print(f"[DEBUG] get_best_and_worst_rallies - raw_query: {query_description}")
            print(f"[DEBUG] get_best_and_worst_rallies - extracted video_name: {video_name}")
        except Exception:
            pass
        match_doc = rally_collection.find_one({"match_id": video_name})
        # Debug: log whether match_doc found and some sample data
        try:
            if match_doc:
                loaded_id = match_doc.get('match_id')
                rallies_sample = [r.get('rally_id') for r in match_doc.get('rallies', [])[:5]]
                print(f"[DEBUG] get_best_and_worst_rallies - found match_doc.match_id={loaded_id}, rally_count={len(match_doc.get('rallies', []))}, sample_ids={rallies_sample}")
            else:
                # show available matches
                available = [d.get('match_id') for d in rally_collection.find({}, {"match_id":1})]
                print(f"[DEBUG] get_best_and_worst_rallies - no match_doc found for {video_name}. available matches={available}")
        except Exception:
            pass

        # Debug: log which video_name was detected
        try:
            print(f"[DEBUG] get_best_and_worst_rallies: detected video_name={video_name}")
        except Exception:
            pass
        
        if not match_doc:
            available_matches = []
            for doc in rally_collection.find({}, {"match_id": 1}):
                available_matches.append(doc.get('match_id'))
            # Numeric fallback: map numeric suffix to any available match containing that number
            try:
                num_m = re.search(r'(\d+)', str(query_description))
                if num_m:
                    num = num_m.group(1)
                    candidate = next((m for m in available_matches if m and num in str(m)), None)
                    if candidate:
                        print(f"[DEBUG] get_best_rallies - numeric fallback matched candidate={candidate} for num={num}")
                        match_doc = rally_collection.find_one({"match_id": candidate})
            except Exception:
                pass

            if not match_doc:
                # Debug: show available matches to help diagnose mismatch
                try:
                    print(f"[DEBUG] get_best_rallies: available matches={available_matches}")
                except Exception:
                    pass
            return f"Match '{video_name}' not found. Available matches: {', '.join(available_matches)}"
        
        all_rallies = match_doc.get('rallies', [])
        # Debug: log loaded match_id and sample rally ids
        try:
            loaded_match_id = match_doc.get('match_id')
            sample_ids = [r.get('rally_id') for r in all_rallies[:5]]
            print(f"[DEBUG] get_best_and_worst_rallies: loaded match_id={loaded_match_id}, rally_count={len(all_rallies)}, sample_rally_ids={sample_ids}")
        except Exception:
            pass
        
        # Filter out rallies without proper data
        valid_rallies = []
        for rally in all_rallies:
            if (rally.get('rally_id') is not None and 
                rally.get('winner') is not None and 
                rally.get('duration_s') is not None):
                valid_rallies.append(rally)
        
        all_rallies = valid_rallies
        
        if not all_rallies:
            return "No rally data found."
        
        # Filter rallies based on player focus and find best (shortest duration wins)
        best_rallies = []
        
        if player_focus == "A":
            # Find rallies won by Player A, sorted by duration (shortest first)
            player_a_wins = [r for r in all_rallies if r.get('winner') == 'A']
            if player_a_wins:
                player_a_wins.sort(key=lambda x: x.get('duration_s', float('inf')))
                best_rallies = player_a_wins[:3]  # Top 3 quickest wins
            else:
                return "Player A did not win any rallies."
                
        elif player_focus == "B":
            # Find rallies won by Player B, sorted by duration (shortest first)
            player_b_wins = [r for r in all_rallies if r.get('winner') == 'B']
            if player_b_wins:
                player_b_wins.sort(key=lambda x: x.get('duration_s', float('inf')))
                best_rallies = player_b_wins[:3]  # Top 3 quickest wins
            else:
                return "Player B did not win any rallies."
                
        else:  # both players
            # Find best rallies for each player
            player_a_wins = [r for r in all_rallies if r.get('winner') == 'A']
            player_b_wins = [r for r in all_rallies if r.get('winner') == 'B']
            
            if player_a_wins:
                player_a_wins.sort(key=lambda x: x.get('duration_s', float('inf')))
            if player_b_wins:
                player_b_wins.sort(key=lambda x: x.get('duration_s', float('inf')))
            
            best_rallies = []
            if player_a_wins:
                best_rallies.extend(player_a_wins[:2])  # Top 2 for A
            if player_b_wins:
                best_rallies.extend(player_b_wins[:2])  # Top 2 for B
        
        if not best_rallies:
            return "No winning rallies found for the specified player(s)."
        
        # Build response with simple, clean formatting (no newlines)
        if player_focus == "A":
            result = "Player A's best rallies (quickest wins showing dominance):"
        elif player_focus == "B":
            result = "Player B's best rallies (quickest wins showing dominance):"
        else:
            result = "Best rallies for both players (quickest wins showing dominance):"
        
        # Sort by duration for consistent ordering
        best_rallies.sort(key=lambda x: x.get('duration_s', float('inf')))
        
        for i, rally in enumerate(best_rallies, 1):
            rally_id = rally.get('rally_id')
            duration = rally.get('duration_s', 0)
            winner = rally.get('winner')
            hits_count = rally.get('hits_count', {})
            hits_a = hits_count.get('A', 0)
            hits_b = hits_count.get('B', 0)
            dist_a = rally.get('dist_A_m', 0)
            dist_b = rally.get('dist_B_m', 0)
            
            result += f" {i}. Rally {rally_id} - Won by Player {winner} in {duration:.2f} seconds. "
            result += f"Hits: A ({hits_a}) vs B ({hits_b}). Distance: A ({dist_a:.2f}m) vs B ({dist_b:.2f}m)."
        
        # Add summary insights
        if player_focus in ["A", "B"]:
            fastest_duration = best_rallies[0].get('duration_s', 0)
            result += f" Player {player_focus}'s most dominant performance was in Rally {best_rallies[0].get('rally_id')} "
            result += f"where they won in just {fastest_duration:.2f} seconds, demonstrating exceptional efficiency."
        else:
            fastest_a = min([r for r in best_rallies if r.get('winner') == 'A'], key=lambda x: x.get('duration_s', float('inf'))) if any(r.get('winner') == 'A' for r in best_rallies) else None
            fastest_b = min([r for r in best_rallies if r.get('winner') == 'B'], key=lambda x: x.get('duration_s', float('inf'))) if any(r.get('winner') == 'B' for r in best_rallies) else None
            
            if fastest_a and fastest_b:
                result += f" Player A's fastest win was Rally {fastest_a.get('rally_id')} ({fastest_a.get('duration_s', 0):.2f}s) "
                result += f"while Player B's fastest win was Rally {fastest_b.get('rally_id')} ({fastest_b.get('duration_s', 0):.2f}s)."
            elif fastest_a:
                result += f" Player A's fastest win was Rally {fastest_a.get('rally_id')} ({fastest_a.get('duration_s', 0):.2f}s)."
            elif fastest_b:
                result += f" Player B's fastest win was Rally {fastest_b.get('rally_id')} ({fastest_b.get('duration_s', 0):.2f}s)."
        
        result += f"\n\nFINAL ANSWER: {result}"
        result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
        
        return result
        
    except Exception as e:
        return f"Error finding best rallies: {str(e)}"

@tool
def compare_rallies(query_description: str) -> str:
    """Compare two or more rallies. REQUIRES explicit 'rally' prefix for all rally IDs. 
    Examples: 'rally 1 and rally 5 in video 5', 'rally 5 and 10', 'rallies 3,7,12 in video26', 'rally 1, rally 5, rally 10 in video1'."""
    try:
        # Parse query for rally IDs and video name
        query_lower = query_description.lower()
        
        # Extract video name
        video_name = None
        if "video" in query_lower:
            import re
            # Handle both "video5" and "video 5" formats
            video_match = re.search(r'(?:in|for)\s+(video\s*\d+)', query_lower)
            if video_match:
                # Clean up the video name to standardize format (remove spaces)
                video_name = re.sub(r'video\s*', 'video', video_match.group(1))
        
        # Extract rally IDs - require explicit "rally" prefix
        import re
        
        # Only look for rally IDs with explicit "rally" prefix
        # Use word boundary to ensure we match complete "rally" words
        rally_matches = re.findall(r'\brally\s+(\d+)', query_lower)
        
        # Additional patterns for different formats
        if len(rally_matches) < 2:
            # Try "rallies" plural form with comma-separated numbers
            rallies_matches = re.findall(r'\brallies\s+(\d+(?:,\s*\d+)*)', query_lower)
            for match in rallies_matches:
                if ',' in match:
                    rally_matches.extend([x.strip() for x in match.split(',')])
                else:
                    rally_matches.append(match)
        
        if len(rally_matches) < 2:
            # Try comma-separated rally numbers
            comma_matches = re.findall(r'\brally\s+(\d+(?:,\s*\d+)*)', query_lower)
            # Split comma-separated values
            for match in comma_matches:
                if ',' in match:
                    rally_matches.extend([x.strip() for x in match.split(',')])
                else:
                    rally_matches.append(match)
        
        # Since we're requiring explicit "rally" prefix, we don't need to filter out video numbers
        # The explicit prefix ensures we only get rally IDs, not video numbers
        
        # Remove duplicates while preserving order
        seen = set()
        unique_rally_matches = []
        for match in rally_matches:
            if match not in seen:
                seen.add(match)
                unique_rally_matches.append(match)
        rally_matches = unique_rally_matches
        
        if not rally_matches:
            return "Please specify rally IDs to compare with explicit 'rally' prefix (e.g., 'rally 5 and 10', 'rallies 3,7,12 in video26')."
        
        # Validate that all rally IDs are valid numbers
        try:
            rally_id_list = [int(x) for x in rally_matches]
        except ValueError as e:
            return f"Invalid rally ID format detected. Please ensure all rally IDs are valid numbers with 'rally' prefix (e.g., 'rally 5 and 10'). Error: {str(e)}"
        
        if len(rally_id_list) < 2:
            return "Please provide at least 2 rally IDs to compare with explicit 'rally' prefix (e.g., 'rally 5 and 10')."
        
        # Validate rally ID ranges (assuming reasonable range)
        invalid_ids = [rid for rid in rally_id_list if rid <= 0 or rid > 1000]
        if invalid_ids:
            return f"Invalid rally ID(s) detected: {invalid_ids}. Rally IDs should be positive numbers between 1 and 1000."
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        shot_collection = db.rally_details
        
        # Ball type mapping - handle integers, strings, and floats
        ball_types = {
            1: "Short serve", 2: "Long serve", 3: "Clear", 4: "Drive",
            5: "Smash", 6: "Net shot", 7: "Drop shot", 8: "Lift", 9: "Push shot",
            "1": "Short serve", "2": "Long serve", "3": "Clear", "4": "Drive",
            "5": "Smash", "6": "Net shot", "7": "Drop shot", "8": "Lift", "9": "Push shot",
            1.0: "Short serve", 2.0: "Long serve", 3.0: "Clear", 4.0: "Drive",
            5.0: "Smash", 6.0: "Net shot", 7.0: "Drop shot", 8.0: "Lift", 9.0: "Push shot",
            "1.0": "Short serve", "2.0": "Long serve", "3.0": "Clear", "4.0": "Drive",
            "5.0": "Smash", "6.0": "Net shot", "7.0": "Drop shot", "8.0": "Lift", "9.0": "Push shot"
        }
        
        # Debug: show parsed inputs
        try:
            print(f"[DEBUG] compare_rallies: query='{query_description}' video_name={video_name} rally_ids={rally_id_list}")
        except Exception:
            pass
        
        comparison_results = []
        # Store found rally data and its match context to avoid re-scanning and leaking variables
        rally_infos = {}

        query_filter = {}
        if video_name:
            query_filter["match_id"] = video_name
        
        for rally_id in rally_id_list:
            rally_data = None
            found_match_id = None
            match_meta = {}

            for doc in rally_collection.find(query_filter):
                for rally in doc.get('rallies', []):
                    if rally.get('rally_id') == rally_id:
                        rally_data = rally
                        found_match_id = doc.get('match_id')
                        match_meta = {
                            'match_id': found_match_id,
                            'players': doc.get('players', {}),
                            'location': doc.get('location', 'Not specified'),
                            'date': doc.get('date', 'Not specified')
                        }
                        break
                if rally_data:
                    break
            
            if not rally_data:
                comparison_results.append(f"Rally {rally_id}: NOT FOUND")
                continue
            
            # Save rally info for later reuse
            rally_infos[rally_id] = {
                'rally_data': rally_data,
                'match_meta': match_meta,
                'found_match_id': found_match_id
            }

            # Prepare shot summary now
            shots_query = {"RallyID": rally_id}
            if found_match_id:
                shots_query = {"$and": [ {"RallyID": rally_id}, {"$or": [{"video_id": found_match_id}, {"match_id": found_match_id}, {"MatchID": found_match_id}]} ]}
            shots = list(shot_collection.find(shots_query))

            summary = f"RALLY {rally_id}:\n"
            summary += f"- Duration: {rally_data.get('duration_s', 0):.2f} seconds\n"
            summary += f"- Winner: Player {rally_data.get('winner', 'Unknown')}\n"
            summary += f"- Distance A: {rally_data.get('dist_A_m', 0):.2f}m, B: {rally_data.get('dist_B_m', 0):.2f}m\n"
            hits_count = rally_data.get('hits_count', {})
            summary += f"- Hits A: {hits_count.get('A', 0)}, B: {hits_count.get('B', 0)}\n"
            
            try:
                print(f"[DEBUG] compare_rallies: rally={rally_id} found_match_id={found_match_id} shots_found={len(shots)} shots_query={shots_query}")
            except Exception:
                pass

            if shots:
                shot_types = {}
                for shot in shots:
                    ball_type = shot.get('BallType')
                    if ball_type in ball_types:
                        shot_name = ball_types[ball_type]
                        shot_types[shot_name] = shot_types.get(shot_name, 0) + 1
                summary += f"- Shot types: {dict(shot_types)}\n"
            else:
                summary += "- Shot types: No data available\n"
            
            comparison_results.append(summary)
        
        # Build paragraph comparison
        result = ""
        
        # Find longest and shortest rallies for insights using collected rally_infos
        durations = []
        for rally_id in rally_id_list:
            info = rally_infos.get(rally_id)
            if info:
                durations.append((rally_id, info['rally_data'].get('duration_s', 0)))
        
        # Build paragraph for each rally (use collected info to avoid re-querying the DB)
        for rally_id in rally_id_list:
            info = rally_infos.get(rally_id)
            if not info:
                result += f"Rally {rally_id} was not found in the data. "
                continue
            
            rally_data = info['rally_data']
            found_match_id = info.get('found_match_id')

            # Get shot data scoped to the correct match
            shots_query = {"RallyID": rally_id}
            if found_match_id:
                shots_query = {"$and": [ {"RallyID": rally_id}, {"$or": [{"video_id": found_match_id}, {"match_id": found_match_id}, {"MatchID": found_match_id}]} ]}
            shots = list(shot_collection.find(shots_query))

            duration = rally_data.get('duration_s', 0)
            winner = rally_data.get('winner', 'Unknown')
            dist_a = rally_data.get('dist_A_m', 0)
            dist_b = rally_data.get('dist_B_m', 0)
            hits_count = rally_data.get('hits_count', {})
            hits_a = hits_count.get('A', 0)
            hits_b = hits_count.get('B', 0)
            
            result += f"Rally {rally_id} lasted {duration:.2f} seconds and was won by Player {winner}. "
            result += f"Player A covered {dist_a:.2f} meters with {hits_a} hits, while Player B covered {dist_b:.2f} meters with {hits_b} hits. "
            
            if shots:
                shot_types = {}
                for shot in shots:
                    ball_type = shot.get('BallType')
                    if ball_type in ball_types:
                        shot_name = ball_types[ball_type]
                        shot_types[shot_name] = shot_types.get(shot_name, 0) + 1
                if shot_types:
                    shot_list = [f"{count} {shot}" for shot, count in shot_types.items()]
                    result += f"The rally featured {', '.join(shot_list)}. "
            
            result += " "
        
        # Add comparison insights
        if durations:
            longest = max(durations, key=lambda x: x[1])
            shortest = min(durations, key=lambda x: x[1])
            result += f"Among these rallies, Rally {longest[0]} was the longest at {longest[1]:.2f} seconds, while Rally {shortest[0]} was the shortest at {shortest[1]:.2f} seconds."
        
        result += f"\n\nFINAL ANSWER: {result}"
        result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
        
        return result
        
    except Exception as e:
        return f"Error comparing rallies: {str(e)}"

@tool
def get_worst_rallies(query_description: str) -> str:
    """Find the worst rallies for a specific player or both players. Worst rallies are defined as rallies lost by the player in the longest time (showing struggle)."""
    try:
        # Parse query to determine which player(s) to analyze
        query_lower = query_description.lower()
        
        # Determine player focus
        if "player a" in query_lower or "a's" in query_lower or "a " in query_lower:
            if "player b" in query_lower or "b's" in query_lower or "b " in query_lower or "both" in query_lower:
                player_focus = "both"
            else:
                player_focus = "A"
        elif "player b" in query_lower or "b's" in query_lower or "b " in query_lower:
            player_focus = "B"
        else:
            # Default to both players if unclear
            player_focus = "both"
        
        # Extract video name from query (robust detection)
        video_name = extract_video_name_from_query(query_description, default=None)
        if not video_name:
            return "Please specify the video name in your query (e.g., 'video3')."
        
        # Get rally data from MongoDB
        rally_collection = db.rally_inference
        match_doc = rally_collection.find_one({"match_id": video_name})
        
        if not match_doc:
            available_matches = []
            for doc in rally_collection.find({}, {"match_id": 1}):
                available_matches.append(doc.get('match_id'))
            # Numeric fallback: if query mentions a number (e.g., 'video3') try to find any available match containing that number
            try:
                num_m = re.search(r'(\d+)', str(query_description))
                if num_m:
                    num = num_m.group(1)
                    candidate = next((m for m in available_matches if m and num in str(m)), None)
                    if candidate:
                        try:
                            print(f"[DEBUG] get_best_and_worst_rallies - numeric fallback matched candidate={candidate} for num={num}")
                        except Exception:
                            pass
                        match_doc = rally_collection.find_one({"match_id": candidate})
            except Exception:
                pass

            if not match_doc:
                return f"Match '{video_name}' not found. Available matches: {', '.join(available_matches)}"
        
        all_rallies = match_doc.get('rallies', [])
        
        # Filter out rallies without proper data
        valid_rallies = []
        for rally in all_rallies:
            if (rally.get('rally_id') is not None and 
                rally.get('winner') is not None and 
                rally.get('duration_s') is not None):
                valid_rallies.append(rally)
        
        all_rallies = valid_rallies
        
        if not all_rallies:
            return "No rally data found."
        
        # Filter rallies based on player focus and find worst (longest duration losses)
        worst_rallies = []
        
        if player_focus == "A":
            # Find rallies lost by Player A, sorted by duration (longest first)
            player_a_losses = [r for r in all_rallies if r.get('winner') == 'B']
            if player_a_losses:
                player_a_losses.sort(key=lambda x: x.get('duration_s', 0), reverse=True)
                worst_rallies = player_a_losses[:3]  # Top 3 longest losses
            else:
                return "Player A did not lose any rallies."
                
        elif player_focus == "B":
            # Find rallies lost by Player B, sorted by duration (longest first)
            player_b_losses = [r for r in all_rallies if r.get('winner') == 'A']
            if player_b_losses:
                player_b_losses.sort(key=lambda x: x.get('duration_s', 0), reverse=True)
                worst_rallies = player_b_losses[:3]  # Top 3 longest losses
            else:
                return "Player B did not lose any rallies."
                
        else:  # both players
            # Find worst rallies for each player
            player_a_losses = [r for r in all_rallies if r.get('winner') == 'B']
            player_b_losses = [r for r in all_rallies if r.get('winner') == 'A']
            
            if player_a_losses:
                player_a_losses.sort(key=lambda x: x.get('duration_s', 0), reverse=True)
            if player_b_losses:
                player_b_losses.sort(key=lambda x: x.get('duration_s', 0), reverse=True)
            
            worst_rallies = []
            if player_a_losses:
                worst_rallies.extend(player_a_losses[:2])  # Top 2 longest losses for A
            if player_b_losses:
                worst_rallies.extend(player_b_losses[:2])  # Top 2 longest losses for B
        
        if not worst_rallies:
            return "No worst rallies found."
        
        # Format the response
        result = "Worst rallies (longest losses showing struggle):\n"
        for i, rally in enumerate(worst_rallies, 1):
            winner = rally.get('winner', 'Unknown')
            duration = rally.get('duration_s', 0)
            rally_id = rally.get('rally_id', 'Unknown')
            hits = rally.get('hits_count', {})
            dist_a = rally.get('dist_A_m', 0)
            dist_b = rally.get('dist_B_m', 0)
            
            result += f"{i}. Rally {rally_id} - Lost by Player {'A' if winner == 'B' else 'B'} in {duration:.2f} seconds. "
            result += f"Hits: A ({hits.get('A', 0)}) vs B ({hits.get('B', 0)}). "
            result += f"Distance: A ({dist_a:.2f}m) vs B ({dist_b:.2f}m).\n"
        
        result += f"\nFINAL ANSWER: {result}"
        result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error finding worst rallies: {e}"

@tool
def get_best_and_worst_rallies(query_description: str) -> str:
    """Find the singular best and worst rally for each player. Best rally is the quickest win, worst rally is the longest loss."""
    try:
        # Parse query to determine which player(s) to analyze
        query_lower = query_description.lower()
        
        # Determine player focus
        if "player a" in query_lower or "a's" in query_lower or "a " in query_lower:
            if "player b" in query_lower or "b's" in query_lower or "b " in query_lower or "both" in query_lower:
                player_focus = "both"
            else:
                player_focus = "A"
        elif "player b" in query_lower or "b's" in query_lower or "b " in query_lower:
            player_focus = "B"
        else:
            # Default to both players if unclear
            player_focus = "both"
        
        # Extract video name from query
        video_name = extract_video_name_from_query(query_description, default=None)
        if not video_name:
            return "Please specify the video name in your query (e.g., 'video3')."
        
        # Get rally data from MongoDB
        rally_collection = db.rally_inference
        match_doc = rally_collection.find_one({"match_id": video_name})
        
        if not match_doc:
            available_matches = []
            for doc in rally_collection.find({}, {"match_id": 1}):
                available_matches.append(doc.get('match_id'))
            return f"Match '{video_name}' not found. Available matches: {', '.join(available_matches)}"
        
        all_rallies = match_doc.get('rallies', [])
        
        # Filter out rallies without proper data
        valid_rallies = []
        for rally in all_rallies:
            if (rally.get('rally_id') is not None and 
                rally.get('winner') is not None and 
                rally.get('duration_s') is not None):
                valid_rallies.append(rally)
        
        all_rallies = valid_rallies
        
        if not all_rallies:
            return "No rally data found."
        
        # Find singular best and worst rallies for each player
        result = ""
        
        if player_focus == "A":
            # Player A's best (quickest win)
            player_a_wins = [r for r in all_rallies if r.get('winner') == 'A']
            if player_a_wins:
                best_a = min(player_a_wins, key=lambda x: x.get('duration_s', float('inf')))
                result += f"Player A's best rally: Rally {best_a.get('rally_id')} - Won in {best_a.get('duration_s'):.2f} seconds.\n"
            
            # Player A's worst (longest loss)
            player_a_losses = [r for r in all_rallies if r.get('winner') == 'B']
            if player_a_losses:
                worst_a = max(player_a_losses, key=lambda x: x.get('duration_s', 0))
                result += f"Player A's worst rally: Rally {worst_a.get('rally_id')} - Lost in {worst_a.get('duration_s'):.2f} seconds.\n"
                
        elif player_focus == "B":
            # Player B's best (quickest win)
            player_b_wins = [r for r in all_rallies if r.get('winner') == 'B']
            if player_b_wins:
                best_b = min(player_b_wins, key=lambda x: x.get('duration_s', float('inf')))
                result += f"Player B's best rally: Rally {best_b.get('rally_id')} - Won in {best_b.get('duration_s'):.2f} seconds.\n"
            
            # Player B's worst (longest loss)
            player_b_losses = [r for r in all_rallies if r.get('winner') == 'A']
            if player_b_losses:
                worst_b = max(player_b_losses, key=lambda x: x.get('duration_s', 0))
                result += f"Player B's worst rally: Rally {worst_b.get('rally_id')} - Lost in {worst_b.get('duration_s'):.2f} seconds.\n"
                
        else:  # both players
            # Player A's best (quickest win)
            player_a_wins = [r for r in all_rallies if r.get('winner') == 'A']
            if player_a_wins:
                best_a = min(player_a_wins, key=lambda x: x.get('duration_s', float('inf')))
                result += f"Player A's best rally: Rally {best_a.get('rally_id')} - Won in {best_a.get('duration_s'):.2f} seconds.\n"
            
            # Player A's worst (longest loss)
            player_a_losses = [r for r in all_rallies if r.get('winner') == 'B']
            if player_a_losses:
                worst_a = max(player_a_losses, key=lambda x: x.get('duration_s', 0))
                result += f"Player A's worst rally: Rally {worst_a.get('rally_id')} - Lost in {worst_a.get('duration_s'):.2f} seconds.\n"
            
            # Player B's best (quickest win)
            player_b_wins = [r for r in all_rallies if r.get('winner') == 'B']
            if player_b_wins:
                best_b = min(player_b_wins, key=lambda x: x.get('duration_s', float('inf')))
                result += f"Player B's best rally: Rally {best_b.get('rally_id')} - Won in {best_b.get('duration_s'):.2f} seconds.\n"
            
            # Player B's worst (longest loss)
            player_b_losses = [r for r in all_rallies if r.get('winner') == 'A']
            if player_b_losses:
                worst_b = max(player_b_losses, key=lambda x: x.get('duration_s', 0))
                result += f"Player B's worst rally: Rally {worst_b.get('rally_id')} - Lost in {worst_b.get('duration_s'):.2f} seconds.\n"
        
        if not result:
            return "No rally data found for analysis."
        
        result += f"\nFINAL ANSWER: {result}"
        result += f"\n\nAGENT INSTRUCTION: Use the exact FINAL ANSWER above. Do not modify or fabricate data."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error analyzing best and worst rallies: {e}"

@tool
def analyze_match_loss_factors(query_description: str) -> str:
    """Analyze why a player lost a match by examining multiple factors like distance covered, zone performance, shot selection, and overall match statistics.
    
    EXAMPLES:
    - "Why did player A lose the match in video1?"
    - "Why did player B lose this match (video3)?"
    - "What caused player A to lose in video5?"
    - "Why did player B lose the game in video11?"
    
    This tool provides a comprehensive analysis of the factors that contributed to a player's loss."""
    try:
        query_lower = query_description.lower()
        
        # Extract video name
        video_name = None
        if "video" in query_lower:
            import re
            video_match = re.search(r'(?:in|this|the)\s+(video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        if not video_name:
            return "Please specify a video name (e.g., 'Why did player A lose the match in video1?')"
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        shot_collection = db.rally_details
        
        # Get match data first
        match_doc = rally_collection.find_one({"match_id": video_name})
        if not match_doc:
            return f"Match data not found for {video_name}"
        
        # Determine which player
        player = None
        if "player a" in query_lower or "a" in query_lower:
            player = "A"
        elif "player b" in query_lower or "b" in query_lower:
            player = "B"
        else:
            return "Please specify which player (A or B) you want to analyze."
        
        # Determine actual winner and loser from final score
        final_score = match_doc.get('final_score', {})
        player_1_score = final_score.get('player_1', 0)
        player_2_score = final_score.get('player_2', 0)
        
        if player_1_score > player_2_score:
            actual_winner = "A"
            actual_loser = "B"
        elif player_2_score > player_1_score:
            actual_winner = "B"
            actual_loser = "A"
        else:
            return f"Final Answer: This match ended in a tie ({player_1_score}-{player_2_score}). Neither player lost."
        
        # Check if user is asking about the correct player
        if player != actual_loser:
            result = f"**CORRECTION:** Player {player} did NOT lose this match. "
            result += f"Player {actual_loser} lost the match with a final score of {player_1_score}-{player_2_score}. "
            result += f"Player {actual_winner} won.\n\n"
            result += f"Let me analyze why Player {actual_loser} lost instead:\n\n"
            player = actual_loser  # Switch to the correct player
        else:
            result = f"**MATCH RESULT:** Player {actual_loser} lost with a final score of {player_1_score}-{player_2_score}.\n\n"
        
        # Get rally data
        rallies = match_doc.get('rallies', [])
        if not rallies:
            return f"No rally data found for {video_name}"
        
        # Calculate accurate match statistics
        total_rallies = len(rallies)
        player_wins = sum(1 for rally in rallies if rally.get('winner') == player)
        player_losses = total_rallies - player_wins
        actual_win_rate = (player_wins / total_rallies * 100) if total_rallies > 0 else 0
        
        # Calculate distance statistics
        total_distance = 0
        total_hits = 0
        for rally in rallies:
            if player == "A":
                total_distance += rally.get('dist_A_m', 0)
                total_hits += rally.get('hits_count', {}).get('A', 0)
            else:
                total_distance += rally.get('dist_B_m', 0)
                total_hits += rally.get('hits_count', {}).get('B', 0)
        
        avg_distance_per_rally = total_distance / total_rallies if total_rallies > 0 else 0
        avg_hits_per_rally = total_hits / total_rallies if total_rallies > 0 else 0
        
        # Get shot performance data
        query_filter = {"Hitter": player, "video_id": video_name}
        player_shots = list(shot_collection.find(query_filter))
        
        # Analyze zone performance accurately
        zone_performance = {}
        for shot in player_shots:
            zone = shot.get('zone_name', 'Unknown')
            if zone not in zone_performance:
                zone_performance[zone] = 0
            zone_performance[zone] += 1
        
        # Find zones where player spent most time (most problematic)
        zone_usage = sorted(zone_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze shot type performance
        shot_performance = {}
        for shot in player_shots:
            ball_type = shot.get('BallType')
            
            # Convert ball type to name
            try:
                ball_type_float = float(ball_type)
                if ball_type_float == 1.0: shot_name = 'Short serve'
                elif ball_type_float == 2.0: shot_name = 'Long serve'
                elif ball_type_float == 3.0: shot_name = 'Clear'
                elif ball_type_float == 4.0: shot_name = 'Drive'
                elif ball_type_float == 5.0: shot_name = 'Smash'
                elif ball_type_float == 6.0: shot_name = 'Net shot'
                elif ball_type_float == 7.0: shot_name = 'Drop shot'
                elif ball_type_float == 8.0: shot_name = 'Lift'
                elif ball_type_float == 9.0: shot_name = 'Push shot'
                else: shot_name = f'Type {ball_type}'
            except:
                shot_name = f'Type {ball_type}'
            
            if shot_name not in shot_performance:
                shot_performance[shot_name] = 0
            shot_performance[shot_name] += 1
        
        # Find most used shots (most problematic)
        shot_usage = sorted(shot_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Build comprehensive analysis
        result += f"**MATCH LOSS ANALYSIS FOR PLAYER {player} IN {video_name.upper()}**\n\n"
        
        # Overall match performance
        result += f"**OVERALL PERFORMANCE:**\n"
        result += f"• Win Rate: {actual_win_rate:.1f}% ({player_wins}/{total_rallies} rallies won)\n"
        result += f"• Total Distance Covered: {total_distance:.1f} meters\n"
        result += f"• Average Distance per Rally: {avg_distance_per_rally:.1f} meters\n"
        result += f"• Total Hits: {total_hits}\n"
        result += f"• Average Hits per Rally: {avg_hits_per_rally:.1f}\n\n"
        
        # Key factors contributing to loss
        result += f"**KEY FACTORS CONTRIBUTING TO LOSS:**\n\n"
        
        # Factor 1: Poor win rate
        if actual_win_rate < 50:
            result += f"1. **Low Win Rate ({actual_win_rate:.1f}%)**: Player {player} won less than half of the rallies, indicating overall poor performance.\n\n"
        
        # Factor 2: Poor zone performance
        if zone_usage:
            most_used_zone = zone_usage[0]
            result += f"2. **Poor Zone Selection**: Player {player} spent most time in {most_used_zone[0]} zone ({most_used_zone[1]} shots), indicating they were frequently pushed there by their opponent.\n\n"
        
        # Factor 3: Poor shot selection
        if shot_usage:
            most_used_shot = shot_usage[0]
            result += f"3. **Ineffective Shot Selection**: Player {player} overused {most_used_shot[0]} shots ({most_used_shot[1]} times), suggesting a predictable and defensive play pattern.\n\n"
        
        # Factor 4: High distance (potential fatigue)
        if avg_distance_per_rally > 15:  # High average distance
            result += f"4. **High Movement Requirements**: Player {player} covered an average of {avg_distance_per_rally:.1f} meters per rally, indicating they were frequently pushed around the court.\n\n"
        
        # Factor 5: High hit count (defensive play)
        if avg_hits_per_rally > 8:  # High average hits
            result += f"5. **Defensive Play Pattern**: Player {player} averaged {avg_hits_per_rally:.1f} hits per rally, suggesting they were often in defensive positions.\n\n"
        
        # Conclusion
        result += f"**CONCLUSION:**\n"
        if actual_win_rate < 40:
            result += f"Player {player} lost this match primarily due to a very low win rate ({actual_win_rate:.1f}%), indicating fundamental issues with shot execution and tactical decision-making."
        elif actual_win_rate < 50:
            result += f"Player {player} lost this match due to a combination of poor zone selection, ineffective shot choices, and inability to convert opportunities into points."
        else:
            result += f"Despite a reasonable win rate ({actual_win_rate:.1f}%), Player {player} lost due to critical errors in key moments and poor performance in specific zones."
        

        
        result += f"\n\nAGENT INSTRUCTION: Return the COMPLETE detailed analysis above including OVERALL PERFORMANCE, KEY FACTORS, and CONCLUSION sections. Do NOT just return the one-line FINAL ANSWER. The user expects the full comprehensive analysis."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error analyzing match loss factors: {str(e)}"

@tool
def get_rally_intensity_over_time(query_description: str) -> str:
    """Analyze rally intensity over time by showing duration of each rally in chronological order. Returns JSON format with rally durations.
    
    EXAMPLES:
    - "Show me rally intensity over time in video1"
    - "rally intensity over time for video26"
    - "rally intensity video5"
    
    IMPORTANT: Always specify the video name in your query for accurate results."""
    try:
        # Extract video name from query
        query_lower = query_description.lower()
        video_name = None
        
        # Try multiple patterns to extract video name
        import re
        patterns = [
            r'in (video\d+)',
            r'for (video\d+)',
            r'(video\d+)',
            r'rally intensity (video\d+)'
        ]
        
        for pattern in patterns:
            video_match = re.search(pattern, query_lower)
            if video_match:
                video_name = video_match.group(1)
                break
        
        if not video_name:
            # Default to video1 if no video specified
            video_name = "video1"
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        match_doc = rally_collection.find_one({"match_id": video_name})
        
        if not match_doc:
            # List available matches
            available_matches = []
            for doc in rally_collection.find({}, {"match_id": 1}):
                available_matches.append(doc.get('match_id'))
            return f"Match '{video_name}' not found. Available matches: {', '.join(available_matches)}"
        
        rallies = match_doc.get('rallies', [])
        
        if not rallies:
            return f"No rally data found for {video_name}"
        
        # Sort rallies by rally_id to ensure chronological order
        rallies.sort(key=lambda x: x.get('rally_id', 0))
        
        # Create JSON response with rally durations
        rally_intensity = {}
        
        for rally in rallies:
            rally_id = rally.get('rally_id')
            duration = rally.get('duration_s', 0)
            
            if rally_id is not None:
                rally_intensity[f"rally_{rally_id}"] = round(duration, 2)
        
        # Create human-readable formatted output
        lines = [f"Rally Durations for {video_name}:"]
        for rally, duration in sorted(rally_intensity.items(), key=lambda x: int(x[0].replace('rally_', ''))):
            lines.append(f"- {rally.replace('rally_', 'Rally ')}: {duration:.2f} seconds")
        formatted = "\n".join(lines)

        # Return both formatted and JSON for LLM and API flexibility
        import json
        json_response = json.dumps(rally_intensity, indent=2)
        result = f"""FINAL ANSWER: {formatted}\n\nJSON Data:\n{json_response}\n\nAGENT INSTRUCTION: Use the formatted list above for user display. The JSON is for programmatic use only.\n--- END OF RESPONSE ---"""
        return result
        
    except Exception as e:
        return f"Error analyzing rally intensity: {str(e)}"

@tool
def analyze_match_win_factors(query_description: str) -> str:
    """Analyze why a player won a match by examining their strengths and opponent's weaknesses like distance efficiency, zone dominance, shot effectiveness, and overall match statistics.
    
    EXAMPLES:
    - "Why did player A win the match in video1?"
    - "Why did player B win this match (video3)?"
    - "What caused player A to win in video5?"
    - "Why did player B win the game in video11?"
    
    This tool provides a comprehensive analysis of the factors that contributed to a player's victory."""
    try:
        query_lower = query_description.lower()
        
        # Extract video name
        video_name = None
        if "video" in query_lower:
            import re
            video_match = re.search(r'(?:in|this|the)\s+(video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        if not video_name:
            return "Please specify a video name (e.g., 'Why did player A win the match in video1?')"
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        shot_collection = db.rally_details
        
        # Get match data first
        match_doc = rally_collection.find_one({"match_id": video_name})
        if not match_doc:
            return f"Match data not found for {video_name}"
        
        # Determine which player
        player = None
        if "player a" in query_lower or "a" in query_lower:
            player = "A"
        elif "player b" in query_lower or "b" in query_lower:
            player = "B"
        else:
            return "Please specify which player (A or B) you want to analyze."
        
        # Determine actual winner and loser from final score
        final_score = match_doc.get('final_score', {})
        player_1_score = final_score.get('player_1', 0)
        player_2_score = final_score.get('player_2', 0)
        
        if player_1_score > player_2_score:
            actual_winner = "A"
            actual_loser = "B"
        elif player_2_score > player_1_score:
            actual_winner = "B"
            actual_loser = "A"
        else:
            return f"Final Answer: This match ended in a tie ({player_1_score}-{player_2_score}). Neither player won."
        
        # Check if user is asking about the correct player
        if player != actual_winner:
            result = f"**CORRECTION:** Player {player} did NOT win this match. "
            result += f"Player {actual_winner} won the match with a final score of {player_1_score}-{player_2_score}. "
            result += f"Player {actual_loser} lost.\n\n"
            result += f"Let me analyze why Player {actual_winner} won instead:\n\n"
            player = actual_winner  # Switch to the correct player
        else:
            result = f"**MATCH RESULT:** Player {actual_winner} won with a final score of {player_1_score}-{player_2_score}.\n\n"
        
        # Get rally data
        rallies = match_doc.get('rallies', [])
        if not rallies:
            return f"No rally data found for {video_name}"
        
        # Calculate accurate match statistics for winner
        total_rallies = len(rallies)
        player_wins = sum(1 for rally in rallies if rally.get('winner') == player)
        player_losses = total_rallies - player_wins
        actual_win_rate = (player_wins / total_rallies * 100) if total_rallies > 0 else 0
        
        # Calculate distance statistics for winner
        total_distance = 0
        total_hits = 0
        for rally in rallies:
            if player == "A":
                total_distance += rally.get('dist_A_m', 0)
                total_hits += rally.get('hits_count', {}).get('A', 0)
            else:
                total_distance += rally.get('dist_B_m', 0)
                total_hits += rally.get('hits_count', {}).get('B', 0)
        
        avg_distance_per_rally = total_distance / total_rallies if total_rallies > 0 else 0
        avg_hits_per_rally = total_hits / total_rallies if total_rallies > 0 else 0
        
        # Get shot performance data for winner
        query_filter = {"Hitter": player, "video_id": video_name}
        player_shots = list(shot_collection.find(query_filter))
        
        # Analyze zone dominance (zones where winner played most effectively)
        zone_performance = {}
        for shot in player_shots:
            zone = shot.get('zone_name', 'Unknown')
            if zone not in zone_performance:
                zone_performance[zone] = 0
            zone_performance[zone] += 1
        
        # Find zones where winner was most dominant
        zone_dominance = sorted(zone_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze shot effectiveness (shots winner used most effectively)
        shot_performance = {}
        for shot in player_shots:
            ball_type = shot.get('BallType')
            
            # Convert ball type to name
            try:
                ball_type_float = float(ball_type)
                if ball_type_float == 1.0: shot_name = 'Short serve'
                elif ball_type_float == 2.0: shot_name = 'Long serve'
                elif ball_type_float == 3.0: shot_name = 'Clear'
                elif ball_type_float == 4.0: shot_name = 'Drive'
                elif ball_type_float == 5.0: shot_name = 'Smash'
                elif ball_type_float == 6.0: shot_name = 'Net shot'
                elif ball_type_float == 7.0: shot_name = 'Drop shot'
                elif ball_type_float == 8.0: shot_name = 'Lift'
                elif ball_type_float == 9.0: shot_name = 'Push shot'
                else: shot_name = f'Type {ball_type}'
            except:
                shot_name = f'Type {ball_type}'
            
            if shot_name not in shot_performance:
                shot_performance[shot_name] = 0
            shot_performance[shot_name] += 1
        
        # Find most effective shots
        shot_effectiveness = sorted(shot_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze opponent's weaknesses
        opponent = "B" if player == "A" else "A"
        opponent_wins = sum(1 for rally in rallies if rally.get('winner') == opponent)
        opponent_win_rate = (opponent_wins / total_rallies * 100) if total_rallies > 0 else 0
        
        # Calculate opponent's distance statistics
        opponent_distance = 0
        opponent_hits = 0
        for rally in rallies:
            if opponent == "A":
                opponent_distance += rally.get('dist_A_m', 0)
                opponent_hits += rally.get('hits_count', {}).get('A', 0)
            else:
                opponent_distance += rally.get('dist_B_m', 0)
                opponent_hits += rally.get('hits_count', {}).get('B', 0)
        
        opponent_avg_distance = opponent_distance / total_rallies if total_rallies > 0 else 0
        opponent_avg_hits = opponent_hits / total_rallies if total_rallies > 0 else 0
        
        # Build comprehensive analysis
        result += f"**MATCH WIN ANALYSIS FOR PLAYER {player} IN {video_name.upper()}**\n\n"
        
        # Overall match performance
        result += f"**OVERALL PERFORMANCE:**\n"
        result += f"• Win Rate: {actual_win_rate:.1f}% ({player_wins}/{total_rallies} rallies won)\n"
        result += f"• Total Distance Covered: {total_distance:.1f} meters\n"
        result += f"• Average Distance per Rally: {avg_distance_per_rally:.1f} meters\n"
        result += f"• Total Hits: {total_hits}\n"
        result += f"• Average Hits per Rally: {avg_hits_per_rally:.1f}\n\n"
        
        # Key factors contributing to victory
        result += f"**KEY FACTORS CONTRIBUTING TO VICTORY:**\n\n"
        
        # Factor 1: Superior win rate
        if actual_win_rate > 50:
            result += f"1. **Superior Win Rate ({actual_win_rate:.1f}%)**: Player {player} won more than half of the rallies, demonstrating overall superior performance.\n\n"
        
        # Factor 2: Zone dominance
        if zone_dominance:
            dominant_zone = zone_dominance[0]
            result += f"2. **Zone Dominance**: Player {player} controlled the {dominant_zone[0]} zone effectively ({dominant_zone[1]} shots), dictating the pace of the game.\n\n"
        
        # Factor 3: Effective shot selection
        if shot_effectiveness:
            effective_shot = shot_effectiveness[0]
            result += f"3. **Effective Shot Selection**: Player {player} used {effective_shot[0]} shots effectively ({effective_shot[1]} times), maintaining offensive pressure.\n\n"
        
        # Factor 4: Distance efficiency
        if avg_distance_per_rally < opponent_avg_distance:
            result += f"4. **Movement Efficiency**: Player {player} covered less distance per rally ({avg_distance_per_rally:.1f}m vs {opponent_avg_distance:.1f}m), indicating better court positioning and forcing opponent to move more.\n\n"
        
        # Factor 5: Opponent's weaknesses
        result += f"5. **Exploited Opponent's Weaknesses**: Player {opponent} had a low win rate ({opponent_win_rate:.1f}%) and covered more distance ({opponent_avg_distance:.1f}m per rally), indicating they were consistently outplayed.\n\n"
        
        # Conclusion
        result += f"**CONCLUSION:**\n"
        if actual_win_rate > 60:
            result += f"Player {player} won this match decisively with a {actual_win_rate:.1f}% win rate, demonstrating superior tactical execution and court control."
        elif actual_win_rate > 50:
            result += f"Player {player} won this match through consistent performance and effective strategy, maintaining a {actual_win_rate:.1f}% win rate."
        else:
            result += f"Player {player} won this close match despite a {actual_win_rate:.1f}% win rate, likely through crucial points and better execution in key moments."
        
        result += f"\n\nAGENT INSTRUCTION: Return the COMPLETE detailed analysis above including OVERALL PERFORMANCE, KEY FACTORS, and CONCLUSION sections. The user expects the full comprehensive victory analysis."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error analyzing match win factors: {str(e)}"

@tool
def analyze_match_loss_factors(query_description: str) -> str:
    """Analyze why a player lost a match by examining multiple factors like distance covered, zone performance, shot selection, and overall match statistics.
    
    EXAMPLES:
    - "Why did player A lose the match in video1?"
    - "Why did player B lose this match (video3)?"
    - "What caused player A to lose in video5?"
    - "Why did player B lose the game in video11?"
    
    This tool provides a comprehensive analysis of the factors that contributed to a player's loss."""
    try:
        query_lower = query_description.lower()
        
        # Extract video name
        video_name = None
        if "video" in query_lower:
            import re
            video_match = re.search(r'(?:in|this|the)\s+(video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        if not video_name:
            return "Please specify a video name (e.g., 'Why did player A lose the match in video1?')"
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        shot_collection = db.rally_details
        
        # Get match data first
        match_doc = rally_collection.find_one({"match_id": video_name})
        if not match_doc:
            return f"Match data not found for {video_name}"
        
        # Determine which player
        player = None
        if "player a" in query_lower or "a" in query_lower:
            player = "A"
        elif "player b" in query_lower or "b" in query_lower:
            player = "B"
        else:
            return "Please specify which player (A or B) you want to analyze."
        
        # Determine actual winner and loser from final score
        final_score = match_doc.get('final_score', {})
        player_1_score = final_score.get('player_1', 0)
        player_2_score = final_score.get('player_2', 0)
        
        if player_1_score > player_2_score:
            actual_winner = "A"
            actual_loser = "B"
        elif player_2_score > player_1_score:
            actual_winner = "B"
            actual_loser = "A"
        else:
            return f"Final Answer: This match ended in a tie ({player_1_score}-{player_2_score}). Neither player lost."
        
        # Check if user is asking about the correct player
        if player != actual_loser:
            result = f"**CORRECTION:** Player {player} did NOT lose this match. "
            result += f"Player {actual_loser} lost the match with a final score of {player_1_score}-{player_2_score}. "
            result += f"Player {actual_winner} won.\n\n"
            result += f"Let me analyze why Player {actual_loser} lost instead:\n\n"
            player = actual_loser  # Switch to the correct player
        else:
            result = f"**MATCH RESULT:** Player {actual_loser} lost with a final score of {player_1_score}-{player_2_score}.\n\n"
        
        # Get rally data
        rallies = match_doc.get('rallies', [])
        if not rallies:
            return f"No rally data found for {video_name}"
        
        # Calculate accurate match statistics
        total_rallies = len(rallies)
        player_wins = sum(1 for rally in rallies if rally.get('winner') == player)
        player_losses = total_rallies - player_wins
        actual_win_rate = (player_wins / total_rallies * 100) if total_rallies > 0 else 0
        
        # Calculate distance statistics
        total_distance = 0
        total_hits = 0
        for rally in rallies:
            if player == "A":
                total_distance += rally.get('dist_A_m', 0)
                total_hits += rally.get('hits_count', {}).get('A', 0)
            else:
                total_distance += rally.get('dist_B_m', 0)
                total_hits += rally.get('hits_count', {}).get('B', 0)
        
        avg_distance_per_rally = total_distance / total_rallies if total_rallies > 0 else 0
        avg_hits_per_rally = total_hits / total_rallies if total_rallies > 0 else 0
        
        # Get shot performance data
        query_filter = {"Hitter": player, "video_id": video_name}
        player_shots = list(shot_collection.find(query_filter))
        
        # Analyze zone performance accurately
        zone_performance = {}
        for shot in player_shots:
            zone = shot.get('zone_name', 'Unknown')
            if zone not in zone_performance:
                zone_performance[zone] = 0
            zone_performance[zone] += 1
        
        # Find zones where player spent most time (most problematic)
        zone_usage = sorted(zone_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze shot type performance
        shot_performance = {}
        for shot in player_shots:
            ball_type = shot.get('BallType')
            
            # Convert ball type to name
            try:
                ball_type_float = float(ball_type)
                if ball_type_float == 1.0: shot_name = 'Short serve'
                elif ball_type_float == 2.0: shot_name = 'Long serve'
                elif ball_type_float == 3.0: shot_name = 'Clear'
                elif ball_type_float == 4.0: shot_name = 'Drive'
                elif ball_type_float == 5.0: shot_name = 'Smash'
                elif ball_type_float == 6.0: shot_name = 'Net shot'
                elif ball_type_float == 7.0: shot_name = 'Drop shot'
                elif ball_type_float == 8.0: shot_name = 'Lift'
                elif ball_type_float == 9.0: shot_name = 'Push shot'
                else: shot_name = f'Type {ball_type}'
            except:
                shot_name = f'Type {ball_type}'
            
            if shot_name not in shot_performance:
                shot_performance[shot_name] = 0
            shot_performance[shot_name] += 1
        
        # Find most used shots (most problematic)
        shot_usage = sorted(shot_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Build comprehensive analysis
        result += f"**MATCH LOSS ANALYSIS FOR PLAYER {player} IN {video_name.upper()}**\n\n"
        
        # Overall match performance
        result += f"**OVERALL PERFORMANCE:**\n"
        result += f"• Win Rate: {actual_win_rate:.1f}% ({player_wins}/{total_rallies} rallies won)\n"
        result += f"• Total Distance Covered: {total_distance:.1f} meters\n"
        result += f"• Average Distance per Rally: {avg_distance_per_rally:.1f} meters\n"
        result += f"• Total Hits: {total_hits}\n"
        result += f"• Average Hits per Rally: {avg_hits_per_rally:.1f}\n\n"
        
        # Key factors contributing to loss
        result += f"**KEY FACTORS CONTRIBUTING TO LOSS:**\n\n"
        
        # Factor 1: Poor win rate
        if actual_win_rate < 50:
            result += f"1. **Low Win Rate ({actual_win_rate:.1f}%)**: Player {player} won less than half of the rallies, indicating overall poor performance.\n\n"
        
        # Factor 2: Poor zone performance
        if zone_usage:
            most_used_zone = zone_usage[0]
            result += f"2. **Poor Zone Selection**: Player {player} spent most time in {most_used_zone[0]} zone ({most_used_zone[1]} shots), indicating they were frequently pushed there by their opponent.\n\n"
        
        # Factor 3: Poor shot selection
        if shot_usage:
            most_used_shot = shot_usage[0]
            result += f"3. **Ineffective Shot Selection**: Player {player} overused {most_used_shot[0]} shots ({most_used_shot[1]} times), suggesting a predictable and defensive play pattern.\n\n"
        
        # Factor 4: High distance (potential fatigue)
        if avg_distance_per_rally > 15:  # High average distance
            result += f"4. **High Movement Requirements**: Player {player} covered an average of {avg_distance_per_rally:.1f} meters per rally, indicating they were frequently pushed around the court.\n\n"
        
        # Factor 5: High hit count (defensive play)
        if avg_hits_per_rally > 8:  # High average hits
            result += f"5. **Defensive Play Pattern**: Player {player} averaged {avg_hits_per_rally:.1f} hits per rally, suggesting they were often in defensive positions.\n\n"
        
        # Conclusion
        result += f"**CONCLUSION:**\n"
        if actual_win_rate < 40:
            result += f"Player {player} lost this match primarily due to a very low win rate ({actual_win_rate:.1f}%), indicating fundamental issues with shot execution and tactical decision-making."
        elif actual_win_rate < 50:
            result += f"Player {player} lost this match due to a combination of poor zone selection, ineffective shot choices, and inability to convert opportunities into points."
        else:
            result += f"Despite a reasonable win rate ({actual_win_rate:.1f}%), Player {player} lost due to critical errors in key moments and poor performance in specific zones."
        
        result += f"\n\nAGENT INSTRUCTION: Return the COMPLETE detailed analysis above including OVERALL PERFORMANCE, KEY FACTORS, and CONCLUSION sections. Do NOT just return the one-line FINAL ANSWER. The user expects the full comprehensive analysis."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error analyzing match loss factors: {str(e)}"

@tool
def analyze_match_win_factors(query_description: str) -> str:
    """Analyze why a player won a match by examining their strengths and opponent's weaknesses like distance efficiency, zone dominance, shot effectiveness, and overall match statistics.
    
    EXAMPLES:
    - "Why did player A win the match in video1?"
    - "Why did player B win this match (video3)?"
    - "What caused player A to win in video5?"
    - "Why did player B win the game in video11?"
    
    This tool provides a comprehensive analysis of the factors that contributed to a player's victory."""
    try:
        query_lower = query_description.lower()
        
        # Extract video name
        video_name = None
        if "video" in query_lower:
            import re
            video_match = re.search(r'(?:in|this|the)\s+(video\d+)', query_lower)
            if video_match:
                video_name = video_match.group(1)
        
        if not video_name:
            return "Please specify a video name (e.g., 'Why did player A win the match in video1?')"
        
        # Get rally data from rally_inference collection
        rally_collection = db.rally_inference
        shot_collection = db.rally_details
        
        # Get match data first
        match_doc = rally_collection.find_one({"match_id": video_name})
        if not match_doc:
            return f"Match data not found for {video_name}"
        
        # Determine which player
        player = None
        if "player a" in query_lower or "a" in query_lower:
            player = "A"
        elif "player b" in query_lower or "b" in query_lower:
            player = "B"
        else:
            return "Please specify which player (A or B) you want to analyze."
        
        # Determine actual winner and loser from final score
        final_score = match_doc.get('final_score', {})
        player_1_score = final_score.get('player_1', 0)
        player_2_score = final_score.get('player_2', 0)
        
        if player_1_score > player_2_score:
            actual_winner = "A"
            actual_loser = "B"
        elif player_2_score > player_1_score:
            actual_winner = "B"
            actual_loser = "A"
        else:
            return f"Final Answer: This match ended in a tie ({player_1_score}-{player_2_score}). Neither player won."
        
        # Check if user is asking about the correct player
        if player != actual_winner:
            result = f"**CORRECTION:** Player {player} did NOT win this match. "
            result += f"Player {actual_winner} won the match with a final score of {player_1_score}-{player_2_score}. "
            result += f"Player {actual_loser} lost.\n\n"
            result += f"Let me analyze why Player {actual_winner} won instead:\n\n"
            player = actual_winner  # Switch to the correct player
        else:
            result = f"**MATCH RESULT:** Player {actual_winner} won with a final score of {player_1_score}-{player_2_score}.\n\n"
        
        # Get rally data
        rallies = match_doc.get('rallies', [])
        if not rallies:
            return f"No rally data found for {video_name}"
        
        # Calculate accurate match statistics for winner
        total_rallies = len(rallies)
        player_wins = sum(1 for rally in rallies if rally.get('winner') == player)
        player_losses = total_rallies - player_wins
        actual_win_rate = (player_wins / total_rallies * 100) if total_rallies > 0 else 0
        
        # Calculate distance statistics for winner
        total_distance = 0
        total_hits = 0
        for rally in rallies:
            if player == "A":
                total_distance += rally.get('dist_A_m', 0)
                total_hits += rally.get('hits_count', {}).get('A', 0)
            else:
                total_distance += rally.get('dist_B_m', 0)
                total_hits += rally.get('hits_count', {}).get('B', 0)
        
        avg_distance_per_rally = total_distance / total_rallies if total_rallies > 0 else 0
        avg_hits_per_rally = total_hits / total_rallies if total_rallies > 0 else 0
        
        # Get shot performance data for winner
        query_filter = {"Hitter": player, "video_id": video_name}
        player_shots = list(shot_collection.find(query_filter))
        
        # Analyze zone dominance (zones where winner played most effectively)
        zone_performance = {}
        for shot in player_shots:
            zone = shot.get('zone_name', 'Unknown')
            if zone not in zone_performance:
                zone_performance[zone] = 0
            zone_performance[zone] += 1
        
        # Find zones where winner was most dominant
        zone_dominance = sorted(zone_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze shot effectiveness (shots winner used most effectively)
        shot_performance = {}
        for shot in player_shots:
            ball_type = shot.get('BallType')
            
            # Convert ball type to name
            try:
                ball_type_float = float(ball_type)
                if ball_type_float == 1.0: shot_name = 'Short serve'
                elif ball_type_float == 2.0: shot_name = 'Long serve'
                elif ball_type_float == 3.0: shot_name = 'Clear'
                elif ball_type_float == 4.0: shot_name = 'Drive'
                elif ball_type_float == 5.0: shot_name = 'Smash'
                elif ball_type_float == 6.0: shot_name = 'Net shot'
                elif ball_type_float == 7.0: shot_name = 'Drop shot'
                elif ball_type_float == 8.0: shot_name = 'Lift'
                elif ball_type_float == 9.0: shot_name = 'Push shot'
                else: shot_name = f'Type {ball_type}'
            except:
                shot_name = f'Type {ball_type}'
            
            if shot_name not in shot_performance:
                shot_performance[shot_name] = 0
            shot_performance[shot_name] += 1
        
        # Find most effective shots
        shot_effectiveness = sorted(shot_performance.items(), key=lambda x: x[1], reverse=True)
        
        # Analyze opponent's weaknesses
        opponent = "B" if player == "A" else "A"
        opponent_wins = sum(1 for rally in rallies if rally.get('winner') == opponent)
        opponent_win_rate = (opponent_wins / total_rallies * 100) if total_rallies > 0 else 0
        
        # Calculate opponent's distance statistics
        opponent_distance = 0
        opponent_hits = 0
        for rally in rallies:
            if opponent == "A":
                opponent_distance += rally.get('dist_A_m', 0)
                opponent_hits += rally.get('hits_count', {}).get('A', 0)
            else:
                opponent_distance += rally.get('dist_B_m', 0)
                opponent_hits += rally.get('hits_count', {}).get('B', 0)
        
        opponent_avg_distance = opponent_distance / total_rallies if total_rallies > 0 else 0
        opponent_avg_hits = opponent_hits / total_rallies if total_rallies > 0 else 0
        
        # Build comprehensive analysis
        result += f"**MATCH WIN ANALYSIS FOR PLAYER {player} IN {video_name.upper()}**\n\n"
        
        # Overall match performance
        result += f"**OVERALL PERFORMANCE:**\n"
        result += f"• Win Rate: {actual_win_rate:.1f}% ({player_wins}/{total_rallies} rallies won)\n"
        result += f"• Total Distance Covered: {total_distance:.1f} meters\n"
        result += f"• Average Distance per Rally: {avg_distance_per_rally:.1f} meters\n"
        result += f"• Total Hits: {total_hits}\n"
        result += f"• Average Hits per Rally: {avg_hits_per_rally:.1f}\n\n"
        
        # Key factors contributing to victory
        result += f"**KEY FACTORS CONTRIBUTING TO VICTORY:**\n\n"
        
        # Factor 1: Superior win rate
        if actual_win_rate > 50:
            result += f"1. **Superior Win Rate ({actual_win_rate:.1f}%)**: Player {player} won more than half of the rallies, demonstrating overall superior performance.\n\n"
        
        # Factor 2: Zone dominance
        if zone_dominance:
            dominant_zone = zone_dominance[0]
            result += f"2. **Zone Dominance**: Player {player} controlled the {dominant_zone[0]} zone effectively ({dominant_zone[1]} shots), dictating the pace of the game.\n\n"
        
        # Factor 3: Effective shot selection
        if shot_effectiveness:
            effective_shot = shot_effectiveness[0]
            result += f"3. **Effective Shot Selection**: Player {player} used {effective_shot[0]} shots effectively ({effective_shot[1]} times), maintaining offensive pressure.\n\n"
        
        # Factor 4: Distance efficiency
        if avg_distance_per_rally < opponent_avg_distance:
            result += f"4. **Movement Efficiency**: Player {player} covered less distance per rally ({avg_distance_per_rally:.1f}m vs {opponent_avg_distance:.1f}m), indicating better court positioning and forcing opponent to move more.\n\n"
        
        # Factor 5: Opponent's weaknesses
        result += f"5. **Exploited Opponent's Weaknesses**: Player {opponent} had a low win rate ({opponent_win_rate:.1f}%) and covered more distance ({opponent_avg_distance:.1f}m per rally), indicating they were consistently outplayed.\n\n"
        
        # Conclusion
        result += f"**CONCLUSION:**\n"
        if actual_win_rate > 60:
            result += f"Player {player} won this match decisively with a {actual_win_rate:.1f}% win rate, demonstrating superior tactical execution and court control."
        elif actual_win_rate > 50:
            result += f"Player {player} won this match through consistent performance and effective strategy, maintaining a {actual_win_rate:.1f}% win rate."
        else:
            result += f"Player {player} won this close match despite a {actual_win_rate:.1f}% win rate, likely through crucial points and better execution in key moments."
        
        result += f"\n\nAGENT INSTRUCTION: Return the COMPLETE detailed analysis above including OVERALL PERFORMANCE, KEY FACTORS, and CONCLUSION sections. The user expects the full comprehensive victory analysis."
        result += f"\n\n--- END OF RESPONSE ---"
        
        return result
        
    except Exception as e:
        return f"Error analyzing match win factors: {str(e)}"

# Create tools list - only rally-focused tools for rally_inference collection
tools = [list_rally_collections, get_rally_collection_schema, query_rally_data, get_match_info, get_player_stats, query_shot_data, get_match_phases_analysis, get_rally_summary, get_best_rallies, compare_rallies, get_worst_rallies, get_best_and_worst_rallies, get_rally_intensity_over_time, analyze_match_loss_factors, analyze_match_win_factors, describe_rallies_range]

# Create the ReAct agent
from langchain import hub
from langchain.agents import AgentExecutor, create_react_agent
from langchain.prompts import PromptTemplate

# Custom ReAct prompt with rally-specific formatting instructions
CUSTOM_REACT_PROMPT = """You are a badminton match analysis assistant with access to rally data from video analysis.

DATA STRUCTURE:
The rally data is stored in MongoDB with the following JSON structure:
- match_id: Video identifier (e.g., "video1", "video2")
- players: {{"player_1": {{"name": "A"}}, "player_2": {{"name": "B"}}}}
- final_score: {{"player_1": 10, "player_2": 12}}
- rallies: Array of rally objects with:
  - rally_id: Integer (1, 2, 3, ...)
  - duration_s: Rally duration in seconds
  - dist_A_m, dist_B_m: Distance covered by each player
  - hits_count: {{"A": 8, "B": 8}}
  - winner: "A" or "B"
  - score: Running score after rally

OUTPUT FORMAT REQUIREMENTS:
When your answer involves specific rally information, ALWAYS use these formats:

For single rally queries:
"In Rally <number>, [detailed information]"
Example: "In Rally 18, the duration was 19.4 seconds making it the longest rally."

For multiple rally queries:
"In Rallies <number> and <number>, [detailed information]"
Example: "In Rallies 5 and 12, both players had equal hits with 6 each."

For general match information (no specific rally):
Answer normally without "In Rally" prefix.
Example: "Player B won the match with a final score of 12-10."

IMPORTANT: If you are not sure of the answer after using all available tools, try using the get_match_info tool for general match information, or conclude with:
Thought: I am not able to provide an accurate answer with the available tools
Final Answer: I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!

TOOLS AVAILABLE:
You have access to these tools to query the rally data:
{tools}

TOOL SELECTION GUIDE:
- query_rally_data: Use for "longest rally", "shortest rally", "rally count", "average duration", etc.
- get_match_info: Use for "who won", "final score", "match outcome", "where was the match played", "location", "date", "event", "match information", etc.
- get_player_stats: Use for "player performance", "player statistics", "how did player X play", etc.
- query_shot_data: Use for "how many shots", "shot types", "shot counts", "net shots", "smash shots", "back court", "zones", "errors", "shot statistics", etc.
- get_match_phases_analysis: Use for "win percentage in each phase", "phase analysis", "phases of the match", "phase breakdown", "win rates by phase", "phase performance", "match phase analysis", etc.
- get_best_and_worst_rallies: Use for "best and worst rallies", "best rallies", "worst rallies", "fastest wins", "longest losses", "quickest victories", "struggles", etc.
- get_best_rallies: Use for "best rallies", "fastest wins", "quickest victories", etc.
- get_worst_rallies: Use for "worst rallies", "longest losses", "struggles", etc.
- get_rally_intensity_over_time: Use for "rally intensity over time", "rally intensity", "rally durations", "intensity analysis", etc.
- analyze_match_loss_factors: Use for "why did player X lose", "what caused player X to lose", "why did player X lose the match", "loss analysis", "match loss factors", etc.
- analyze_match_win_factors: Use for "why did player X win", "what caused player X to win", "why did player X win the match", "win analysis", "match win factors", etc.

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question (MUST follow format requirements above)

IMPORTANT: When you receive data that directly answers the question, conclude immediately with "Thought: I now know the final answer" followed by your Final Answer. Do not repeat the same query multiple times. If you see "FINAL ANSWER:" in the response, use that as your final answer. If you see "AGENT INSTRUCTION:" in a tool response, follow that instruction exactly. If you see "--- END OF RESPONSE ---" in a tool response, that means the tool has provided a complete answer and you should conclude immediately. NEVER ask follow-up questions or continue the conversation after receiving a complete answer. The tool response contains the complete answer - use it directly.

CRITICAL: When using the query_shot_data tool, use the EXACT query format provided by the user. Do not paraphrase or rephrase the query. For example, if the user asks "Where did A lose most of their points?", use exactly that phrase in the Action Input, not "shots lost by player A" or similar paraphrases. If the user asks "How many smashes were played in video1?", use exactly that phrase, do NOT add "by player A" or "by player B" unless the user specifically asks for a particular player.

CRITICAL: When a query mentions "A and B" or "both players", you MUST provide analysis for BOTH players, not just one. The tool will give you complete data for both players - use ALL of it in your final answer. If you see "AGENT INSTRUCTION:" that mentions "both players", you MUST follow that instruction exactly and include both Player A and Player B data.

CRITICAL: When the user asks about a specific video (e.g., "video26", "video1"), focus ONLY on that video's data. Ignore any previous context about other videos. If the query mentions a video name, use the tools to get data specifically for that video.

CRITICAL: When using get_player_stats tool for a specific video, include the video name in the query. For example: Action Input: "player A in video26"

CRITICAL: When you get match information that includes a "Winner" field, you have enough information to answer "who won" questions. Conclude immediately with the winner information.

CRITICAL: For rally-specific queries (longest rally, shortest rally, rally count, etc.), use the query_rally_data tool. For match outcome queries (who won, final score), use the get_match_info tool. For player statistics, use the get_player_stats tool. For location queries (where was the match played, location, venue), use the get_match_info tool. For rally intensity over time queries, use the get_rally_intensity_over_time tool.

CRITICAL: For ANY query about "win percentage in each phase", "phase analysis", "phases of the match", or similar phase-related questions, you MUST use the get_match_phases_analysis tool. Do not try to calculate phase percentages yourself.

CRITICAL: When using the get_match_phases_analysis tool, ALWAYS pass the COMPLETE original query including video name. For example, if the user asks "What was the win percentage in each phase in video5?", use exactly that full query as the Action Input, not just "What is the win percentage in each phase?".

CRITICAL: For ANY query about "why did player X lose" or "why did player X win", you MUST use the analyze_match_loss_factors or analyze_match_win_factors tools respectively. These tools provide comprehensive analysis including overall performance, key factors, and conclusions.

CRITICAL: When using analyze_match_loss_factors or analyze_match_win_factors tools, ALWAYS pass the COMPLETE original query including video name. For example, if the user asks "Why did player A lose the match in video3?", use exactly that full query as the Action Input.

IMPORTANT: You MUST call at least one tool before producing a Final Answer. Do not guess or infer facts not present in tool outputs. If, after using the tools, you cannot find a definitive answer, respond exactly with:
Thought: I am not able to provide an accurate answer with the available tools
Final Answer: I am not able to provide you with an accurate answer at the moment. I advise consulting this with your coach!
Question: {input}
Thought:{agent_scratchpad}"""

prompt = PromptTemplate(
    input_variables=["input", "agent_scratchpad", "tools", "tool_names"],
    template=CUSTOM_REACT_PROMPT
)

# Create the ReAct agent
agent = create_react_agent(llm, tools, prompt)

# Create the Agent Executor with optimized settings for Gemini
def create_gemini_executor():
    """Create a fresh agent executor for each call to prevent state persistence issues."""
    return AgentExecutor(
        agent=agent, 
        tools=tools, 
        verbose=True, 
        handle_parsing_errors=True,
        max_iterations=5,  # Allow more attempts to find the right tool
        return_intermediate_steps=True,  # was False; needed to verify tool usage
        early_stopping_method="force"  # Force stop after max iterations
    )

# Create the default executor for backward compatibility
agent_executor = create_gemini_executor()

print("LangChain ReAct Agent with Gemini AI and Custom MongoDB Tools created.")   

print("** Running the React Agent with Gemini AI ***\n")

# Validate rally id(s) mentioned actually exist for the video
def _extract_rally_ids_all(text: str) -> List[int]:
    import re
    return [int(x) for x in re.findall(r'[Rr]ally\s+(\d+)', text)]

def _rally_ids_exist(video: str, rally_ids: List[int]) -> bool:
    from reactgg import db  # reuse client
    doc = db.rally_inference.find_one({"match_id": video})
    if not doc:
        return False
    existing = {r.get('rally_id') for r in doc.get('rallies', [])}
    return all(rid in existing for rid in rally_ids)


# Interactive loop - only run when executed directly
if __name__ == "__main__":
    # Initialize chat history
    history = []
    
    while True:
        user_query = input("\nEnter your query (or 'quit' to exit): ")
        if user_query.lower() in ['quit', 'exit']:
            break
        
        print(f"\n--- User Query: {user_query} ---")
        
        # Add the user query to the history
        history.append(("user", user_query))
        
        try:
            start_time = time.time()
            
            # Create a fresh executor for each call to prevent state persistence issues
            fresh_executor = create_gemini_executor()
            
            # Build context from history for the current query
            context_query = user_query
            if history:
                # Add previous context to help with follow-up questions
                context_parts = []
                for role, content in history[-4:]:  # Last 4 exchanges for context
                    if role == "user":
                        context_parts.append(f"Previous question: {content}")
                    else:
                        context_parts.append(f"Previous answer: {content}")
                
                # Check if current query mentions a specific video that's different from previous context
                import re
                current_video_match = re.search(r'(?:for|in)\s+(video\d+)', user_query.lower())
                if current_video_match:
                    current_video = current_video_match.group(1)
                    # Clear context if switching to a different video
                    context_query = f"Current question: {user_query}"
                else:
                    context_query = f"Context: {' '.join(context_parts)}\n\nCurrent question: {user_query}"
            
            # Invoke the agent with context
            response = fresh_executor.invoke({"input": context_query})
            response_text = response.get('output', '')
            
            # Add the assistant's response to the history
            history.append(("assistant", response_text))
            
            # Print the response
            print(f"Agent Response: {response_text}")
            
        except Exception as e:
            print(f"An error occurred: {e}")

    # Close MongoDB connection
    client.close()
    print("\nMongoDB connection closed.") 
