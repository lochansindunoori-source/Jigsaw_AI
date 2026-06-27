import json
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
# Import ChatOllama from the package we are downloading right now
from langchain_ollama import ChatOllama

# Initialize the FastAPI app layer
app = FastAPI(
    title="Jigsaw AI Talent Matcher (Local Engine)",
    description="Locally running API using Llama 3 to screen and score internal technical talent."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows any local webpage file to read data
    allow_credentials=True,
    allow_methods=["*"],  # Allows POST requests
    allow_headers=["*"],
)

# 1. Initialize your Local Llama 3 Model via LangChain
# Setting temperature=0 ensures the model answers deterministically (less creative, more accurate).
# Setting format="json" forces Ollama to output strict JSON.
local_model = ChatOllama(
    model="llama3",
    temperature=0.0,
    format="json"
)

# 2. Phase 1 Mock Database
DEVELOPER_DB = [
    {
        "id": "DEV_001",
        "name": "Alice Vance",
        "role": "Frontend Engineer",
        "years_of_experience": 9,
        "skills": ["React", "Next.js", "TypeScript", "Tailwind", "GraphQL"],
        "bio": "Specializes in building scalable, performance-optimized React architectures and design systems.",
        "gchat_space_id": "space/alice_v"
    },
    {
        "id": "DEV_002",
        "name": "Bob Chen",
        "role": "Software Engineer II",
        "years_of_experience": 4,
        "skills": ["Vue.js", "JavaScript", "CSS3", "HTML5", "Sass"],
        "bio": "Passionate about crisp UI/UX development and responsive web design using modern JavaScript frameworks.",
        "gchat_space_id": "space/bob_c"
    },
    {
        "id": "DEV_003",
        "name": "Charlie Kumar",
        "role": "Backend Engineer",
        "years_of_experience": 7,
        "skills": ["Python", "Django", "PostgreSQL", "AWS", "Docker"],
        "bio": "Backend heavy hitter focused on building secure REST APIs and microservices hosted on AWS cloud environments.",
        "gchat_space_id": "space/charlie_k"
    },
    {
        "id": "DEV_004",
        "name": "Diana Prince",
        "role": "Staff Fullstack Engineer",
        "years_of_experience": 11,
        "skills": ["Node.js", "React", "TypeScript", "AWS", "Serverless"],
        "bio": "Veteran engineer leading cross-functional teams. Expert in distributed systems and modern cloud-native frontend stacks.",
        "gchat_space_id": "space/diana_p"
    }
]

# 3. Pydantic validation structures
class SearchCriteria(BaseModel):
    min_experience: Optional[int] = None
    primary_focus: Optional[str] = None
    required_keywords: List[str] = []

# 4. Core Scoring Engine (Pure Python matching logic)
def calculate_match_percentage(dev: dict, criteria: SearchCriteria) -> float:
    score = 100.0
    
    # Check experience filter (Deduct 40 points if candidate doesn't match requested experience)
    if criteria.min_experience and dev["years_of_experience"] < criteria.min_experience:
        score -= 40.0 
        
    # Check core tech focus (Deduct 30 points if focus keyword isn't found in their bio/title)
    if criteria.primary_focus:
        focus = criteria.primary_focus.lower()
        if focus not in dev["role"].lower() and focus not in dev["bio"].lower():
            score -= 30.0

    # Match specific tech keywords (Deduct points proportionally for missing skills)
    if criteria.required_keywords:
        matched_skills = [skill for skill in criteria.required_keywords if skill.lower() in [s.lower() for s in dev["skills"]]]
        match_ratio = len(matched_skills) / len(criteria.required_keywords) if criteria.required_keywords else 1
        score -= (1.0 - match_ratio) * 30.0

    return max(0.0, round(score, 1))


# 5. The Main Search Endpoint
@app.post("/search-candidates")
async def search_candidates(user_query: str):
    
    # We build a highly explicit prompt telling Llama 3 how to break down the user request
    prompt = f"""
    You are an AI assistant parsing recruitment search queries.
    Analyze this candidate search query: "{user_query}"
    
    Extract the rules into the following JSON schema:
    {{
        "min_experience": integer or null,
        "primary_focus": "frontend" or "backend" or "fullstack" or null,
        "required_keywords": ["string", "string"]
    }}

    Example: "8 years in frontend with React" -> {{"min_experience": 8, "primary_focus": "frontend", "required_keywords": ["React"]}}
    """
    
    try:
        # Ask your local Llama 3 model to process the text
        response = local_model.invoke(prompt)
        json_data = json.loads(response.content)
        criteria = SearchCriteria(**json_data)
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Local Llama model output parsing failure: {str(e)}"
        )
    
    ranked_results = []
    for dev in DEVELOPER_DB:
        
        # 👇 NEW: HARD FILTER SKILL CHECK
        # If the AI extracted required keywords, ensure the developer has at least one of them
        if criteria.required_keywords:
            has_matching_skill = any(
                keyword.lower() in [s.lower() for s in dev["skills"]] 
                for keyword in criteria.required_keywords
            )
            if not has_matching_skill:
                continue # 🛑 Skip this developer completely and move to the next one
                
        # Calculate score normally for devs who pass the hard filter
        match_pct = calculate_match_percentage(dev, criteria)
        ranked_results.append({
            "id": dev["id"],
            "name": dev["name"],
            "role": dev["role"],
            "years_of_experience": dev["years_of_experience"],
            "skills": dev["skills"],
            "match_percentage": match_pct,
            "gchat_space_id": dev["gchat_space_id"]
        })
        
    # Sort candidates (highest match first)
    ranked_results = sorted(ranked_results, key=lambda x: x["match_percentage"], reverse=True)
    
    return {
        "ai_interpreted_criteria": criteria.dict(),
        "ranked_candidates": ranked_results
    }