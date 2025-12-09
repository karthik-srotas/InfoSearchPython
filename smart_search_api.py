#!/usr/bin/env python3
"""
Optimized API server for intelligent search with context-aware embeddings.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Dict
import json
import os
import logging
import traceback
from app.llm_service import llm_service
from app.elastic_service import elastic_service

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Smart Search API",
    description="Context-aware search with semantic embeddings",
    version="2.0"
)

# Enable CORS for web UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    logger.info("🚀 Starting up Smart Search API...")
    
    # Ensure Elasticsearch is connected
    if not elastic_service.client:
        logger.warning("⚠️  Elasticsearch not connected, attempting to connect...")
        if elastic_service.connect():
            logger.info("✅ Elasticsearch connected successfully")
        else:
            logger.error("❌ Failed to connect to Elasticsearch")
            logger.error("   Please ensure Elasticsearch is running: docker compose up -d")
    else:
        logger.info("✅ Elasticsearch already connected")
    
    # Verify connection
    try:
        if elastic_service.client:
            info = elastic_service.client.info()
            logger.info(f"✅ Elasticsearch cluster: {info['cluster_name']} (v{info['version']['number']})")
    except Exception as e:
        logger.error(f"❌ Elasticsearch connection test failed: {e}")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("🛑 Shutting down Smart Search API...")

# Store session contexts (in production, use Redis or similar)
session_contexts = {}

class SearchRequest(BaseModel):
    query: str
    max_results: int = 20
    session_id: Optional[str] = None
    use_context: bool = True

class SearchResponse(BaseModel):
    total: int
    results: list
    elasticsearch_query: dict
    index: str
    search_type: str
    metadata: Optional[Dict] = None

@app.post("/api/smart-search", response_model=SearchResponse)
async def smart_search(request: SearchRequest):
    """
    LLM-powered intelligent search with hybrid semantic + keyword search.
    """
    import traceback
    import logging
    
    logger = logging.getLogger(__name__)
    
    try:
        # Get or create session context
        session_id = request.session_id or "default"
        if request.use_context and session_id not in session_contexts:
            session_contexts[session_id] = []
        
        # Build context from session if available
        context_str = ""
        if request.use_context and session_id in session_contexts:
            history = session_contexts[session_id][-5:]  # Last 5 exchanges
            if history:
                context_str = "Previous conversation:\n"
                for i, ex in enumerate(history, 1):
                    context_str += f"{i}. User: {ex['query']}\n"
        
        # Build comprehensive schema info for LLM using all available keys
        schema_info = {
            "patient-snapshots": {
                "fields": {
                    "patientId": "unique patient identifier",
                    "enrollmentStatus": "values: not_started, contacted, telescreened, prescreened, inscreening, randomized",
                    "trialId": "clinical trial identifier",
                    "tenantId": "tenant identifier",
                    "siteId": "site identifier",
                    "snapshot.outreachAISummary": "AI summary of outreach (vector-enabled for semantic search)",
                    "snapshot.teleScreeningAISummary": "AI summary of telescreening (vector-enabled for semantic search)",
                    "snapshot.aiSummary.latestUpdate": "latest AI update summary (vector-enabled)",
                    "snapshot.aiSummary.comprehensive": "comprehensive AI summary (vector-enabled)",
                    "scores.outreach": "outreach score (0-100)",
                    "scores.telescreeningScore": "telescreening score (0-100)",
                    "scores.recentStage": "recent stage score",
                    "snapshot.riskIndicators.outreach": "array of risk indicators from outreach",
                    "snapshot.questionnaireStats.outreach": "outreach questionnaire statistics",
                    "snapshot.questionnaireStats.telescreening": "telescreening questionnaire statistics",
                    "snapshot.journey.transitions": "patient journey stage transitions with timestamps",
                    "snapshot.activities.call": "call activity statistics",
                    "snapshot.activities.email": "email activity statistics",
                    "snapshot.activities.sms": "SMS activity statistics",
                    "medicalProfile.conditions.name": "medical condition names (vector-enabled)",
                    "medicalProfile.conditions.details": "medical condition details (vector-enabled)",
                    "medicalProfile.conditions.status": "condition status (active, resolved, etc.)",
                    "medicalProfile.medications.name": "medication names (vector-enabled)",
                    "medicalProfile.medications.dose": "medication dosage",
                    "medicalProfile.medications.status": "medication status (active, discontinued, etc.)",
                    "medicalProfile.allergies.substance": "allergy substances (vector-enabled)",
                    "medicalProfile.allergies.reaction": "allergy reactions (vector-enabled)",
                    "medicalProfile.allergies.severity": "allergy severity (mild, moderate, severe)",
                    "medicalProfile.familyHistory.description": "family history descriptions (vector-enabled)",
                    "medicalProfile.familyHistory.relation": "family relation (Father, Mother, etc.)",
                    "medicalProfile.vaccinations.name": "vaccination names (vector-enabled)",
                    "medicalProfile.vaccinations.status": "vaccination status",
                    "medicalProfile.overview.BMI": "Body Mass Index",
                    "medicalProfile.overview.bloodPressure": "blood pressure reading",
                    "medicalProfile.overview.glucose": "glucose level",
                    "medicalProfile.overview.weight": "weight",
                    "medicalProfile.overview.height": "height",
                    "medicalProfile.enrollmentSnapshot.trialName": "trial name",
                    "medicalProfile.enrollmentSnapshot.status": "enrollment status",
                    "medicalProfile.medicalRecords": "array of medical records with file names and types"
                }
            },
            "patient-details": {
                "fields": {
                    "patientId": "unique identifier",
                    "name": "patient name",
                    "email": "patient email address",
                    "phone": "patient phone number",
                    "countryCode": "country code for phone",
                    "consent": "boolean - true if patient gave consent",
                    "currentStatus": "enrollment status",
                    "status": "patient status (active, deleted, etc.)",
                    "source": "source of patient data (outreach_form, etc.)",
                    "createdAt": "creation timestamp",
                    "updatedAt": "last update timestamp"
                }
            },
            "patient-medical-profile": {
                "fields": {
                    "patientKey": "patient identifier (links to patientId)",
                    "overview.name": "patient name (vector-enabled)",
                    "overview.email": "patient email",
                    "overview.phone": "patient phone",
                    "overview.age": "patient age",
                    "overview.gender": "patient gender",
                    "overview.dateOfBirth": "date of birth",
                    "conditions.name": "medical condition names (vector-enabled)",
                    "conditions.details": "condition details (vector-enabled)",
                    "conditions.status": "condition status",
                    "conditions.startedAt": "when condition started",
                    "medications.name": "medication names (vector-enabled)",
                    "medications.dose": "medication dosage",
                    "medications.frequency": "medication frequency",
                    "medications.status": "medication status",
                    "medications.startDate": "medication start date",
                    "allergies.substance": "allergy substances (vector-enabled)",
                    "allergies.reaction": "allergy reactions (vector-enabled)",
                    "allergies.severity": "allergy severity",
                    "familyHistory.description": "family history descriptions (vector-enabled)",
                    "familyHistory.relation": "family relation",
                    "familyHistory.ageAtDiagnosis": "age at diagnosis",
                    "vaccinations.name": "vaccination names (vector-enabled)",
                    "vaccinations.description": "vaccination descriptions (vector-enabled)",
                    "vaccinations.status": "vaccination status",
                    "vaccinations.completedAt": "vaccination completion date",
                    "vitals.BMI": "Body Mass Index",
                    "vitals.bloodPressure": "blood pressure",
                    "vitals.glucose": "glucose level",
                    "vitals.weight": "weight",
                    "vitals.height": "height",
                    "habitsAndBehaviors.smoking.status": "smoking status",
                    "habitsAndBehaviors.smoking.packYears": "smoking pack years",
                    "habitsAndBehaviors.alcoholUse.level": "alcohol use level",
                    "habitsAndBehaviors.sleep.hoursPerNight": "sleep hours per night",
                    "habitsAndBehaviors.activity.description": "activity description (vector-enabled)",
                    "habitsAndBehaviors.diet.description": "diet description (vector-enabled)",
                    "medicalRecords": "array of medical records"
                }
            }
        }
        
        schema_str = json.dumps(schema_info)
        
        system_prompt = f"""{context_str}

Convert natural language queries to Elasticsearch DSL.

Schema: {schema_str}

Rules:
0. CROSS-INDEX QUERIES: If query needs BOTH medical data (from patient-snapshots) AND consent/name data (from patient-details):
   - Set "requires_cross_index": true
   - Set "primary_index": "patient-snapshots" (for medical conditions)
   - Set "secondary_filters": {{"consent": true}} or {{"name": "..."}} etc.
   - Example: "diabetes patients who gave consent" → cross-index query
1. For consent queries ONLY (asking about who gave consent) → use patient-details index, filter by "consent: true"
2. For medical conditions/symptoms → ALWAYS use patient-snapshots index with "hybrid_search" action for semantic search
3. For enrollment status → use exact values with "elastic_search" action
4. CRITICAL: Query Decomposition - Break complex queries into components:
   - Extract FILTERS first (numeric: scores, exact: status/consent)
   - Extract MEDICAL CONDITIONS for semantic search
   - Extract NEGATIONS
   - Return JSON with: {{"action": "...", "index": "...", "filters": [], "conditions": [], "negations": [], "qualifiers": []}}
5. CRITICAL: NEGATIONS require explicit negative words like "no", "not", "without", "never", "but no", "except", "excluding"
   - "diabetes but no obesity" → negation: obesity
   - "high cholesterol without diabetes" → negation: diabetes
   - "NOT breast cancer" → negation: breast cancer
   - "patients with no obesity" → negation: obesity (pure negation query)
   - IMPORTANT: Medications mentioned WITHOUT negative words are CONDITIONS, NOT negations
   - "high blood pressure and omeprazole" → conditions: ["high blood pressure", "omeprazole"], negations: []
   - "diabetes but not taking omeprazole" → conditions: ["diabetes"], negations: ["omeprazole"]
6. CRITICAL: Conditions connected by "and", "with", "plus" are ALL POSITIVE (not negations)
   - "breast cancer and obesity" → BOTH in must array, negations: []
   - "patient with diabetes and high cholesterol" → BOTH in must array, negations: []
   - "high blood pressure and omeprazole" → BOTH in must array (both are conditions), negations: []
   - "patient taking omeprazole" → conditions: ["omeprazole"], negations: []
7. CRITICAL: For pure negation queries (ONLY negations, no positive conditions):
   - Use patient-snapshots index with hybrid_search action
   - Put {{"match_all": {{}}}} in the must array
   - Negations will be handled separately
8. CRITICAL: For qualifiers (e.g., "low cholesterol", "high blood pressure") → add them to "qualifiers" array with threshold info
9. CRITICAL: For numeric filters (scores, ages, etc.) → ALWAYS put range queries in "filter" clause, NOT in "must" clause
   - "outreach score greater than 50" → {{"bool": {{"filter": {{"range": {{"scores.outreach": {{"gt": 50}}}}}}}}}}
   - "diabetes and outreach > 60" → {{"bool": {{"must": [{{"match": ...}}], "filter": {{"range": {{"scores.outreach": {{"gt": 60}}}}}}}}}}
10. **IMPORTANT**: ALWAYS use bool query structure with "must" array for all hybrid_search queries, even single conditions

Examples (with decomposition):
- "patients who gave consent" → {{"action": "elastic_search", "filters": [{{"term": {{"consent": true}}}}], "conditions": [], "negations": []}}
- "find diabetes patients" → {{"action": "hybrid_search", "filters": [], "conditions": ["diabetes"], "negations": []}}
- "breast cancer and obesity" → {{"action": "hybrid_search", "filters": [], "conditions": ["breast cancer", "obesity"], "negations": []}}
- "diabetes but no obesity" → {{"action": "hybrid_search", "filters": [], "conditions": ["diabetes"], "negations": ["obesity"]}}
- "outreach score greater than 50" → {{"action": "elastic_search", "filters": [{{"range": {{"scores.outreach": {{"gt": 50}}}}}}], "conditions": [], "negations": []}}
- "fatty liver and outreach > 60" → {{"action": "hybrid_search", "filters": [{{"range": {{"scores.outreach": {{"gt": 60}}}}}}], "conditions": ["fatty liver disease"], "negations": []}}
- "diabetes, high cholesterol, outreach > 70, no obesity" → {{"action": "hybrid_search", "filters": [{{"range": {{"scores.outreach": {{"gt": 70}}}}}}], "conditions": ["diabetes", "high cholesterol"], "negations": ["obesity"]}}
- "randomized patients" → {{"action": "elastic_search", "filters": [{{"term": {{"enrollmentStatus": "randomized"}}}}], "conditions": [], "negations": []}} """

        # Get LLM translation
        response = llm_service.client.chat.completions.create(
            model=llm_service.deployment,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.query}
            ],
            response_format={"type": "json_object"},
            temperature=0
        )
        
        plan = json.loads(response.choices[0].message.content)
        
        # Extract decomposed query components
        index = plan.get('index', 'patient-snapshots')
        action = plan.get('action', 'elastic_search')
        filters = plan.get('filters', [])
        conditions = plan.get('conditions', [])
        negations = plan.get('negations', [])
        qualifiers = plan.get('qualifiers', [])
        requires_cross_index = plan.get('requires_cross_index', False)
        secondary_filters = plan.get('secondary_filters', {})
        
        # Build query from components
        body = {}
        
        # STEP 1: Apply filters first (hardest constraints)
        if filters:
            if len(filters) == 1:
                body['query'] = {"bool": {"filter": filters[0]}}
            else:
                body['query'] = {"bool": {"filter": filters}}
        
        # STEP 2: Add medical conditions to 'must' clause
        # Search across multiple fields for better coverage (including patient-medical-profile fields)
        if conditions:
            must_clauses = []
            for cond in conditions:
                must_clauses.append({
                    "multi_match": {
                        "query": cond,
                        "fields": [
                            # patient-snapshots fields
                            "snapshot.outreachAISummary^2",  # Boost AI summaries
                            "snapshot.teleScreeningAISummary^2",
                            "snapshot.aiSummary.latestUpdate^1.5",
                            "snapshot.aiSummary.comprehensive^1.5",
                            "medicalProfile.conditions.name^2",
                            "medicalProfile.conditions.details^1.5",
                            "medicalProfile.medications.name^1.5",
                            "medicalProfile.allergies.substance^1.5",
                            "medicalProfile.allergies.reaction^1.5",
                            "medicalProfile.familyHistory.description^1.5",
                            "snapshot.riskIndicators.outreach^1.2",
                            # patient-medical-profile fields (same field names, different index)
                            "overview.name^2",
                            "conditions.name^2",
                            "conditions.details^1.5",
                            "medications.name^1.5",
                            "allergies.substance^1.5",
                            "allergies.reaction^1.5",
                            "familyHistory.description^1.5",
                            "vaccinations.name^1.5",
                            "vaccinations.description^1.5",
                            "habitsAndBehaviors.activity.description^1.2",
                            "habitsAndBehaviors.diet.description^1.2",
                            "habitsAndBehaviors.sleep.description^1.2",
                            "habitsAndBehaviors.smoking.description^1.2",
                            "habitsAndBehaviors.alcoholUse.description^1.2"
                        ],
                        "type": "best_fields",
                        "fuzziness": "AUTO"
                    }
                })
            if 'query' not in body:
                body['query'] = {"bool": {"must": must_clauses}}
            else:
                body['query']['bool']['must'] = must_clauses
        
        # For pure filter queries with no conditions
        if filters and not conditions:
            if 'query' not in body:
                body['query'] = {"bool": {}}
        
        body['size'] = request.max_results
        
        # Handle cross-index queries (STEP 3A: Multi-stage execution)
        if requires_cross_index:
            # Stage 1: Query primary index (patient-snapshots) for medical conditions
            if action == "hybrid_search" and conditions:
                embedding_query = ' '.join(conditions)
                embedding = await llm_service.get_embedding(embedding_query)
                keyword_query = body.get("query")
                es_response = elastic_service.cross_index_search(
                    primary_index="patient-snapshots",
                    secondary_index="patient-details",
                    query_vector=embedding,
                    keyword_query=keyword_query,
                    secondary_filters=secondary_filters,
                    size=request.max_results,
                    vector_boost=1.5,
                    keyword_boost=1.0,
                    negations=negations
                )
                search_type = "Cross-Index Hybrid Search"
            else:
                # Fallback to single index if no conditions
                es_response = elastic_service.execute_query(index, body)
                search_type = "Cross-Index Filtered Search"
        # Handle hybrid search (STEP 3B: Multi-index semantic search)
        elif action == "hybrid_search" and conditions:
            # Generate embedding from conditions only (not filters/negations)
            embedding_query = ' '.join(conditions)
            embedding = await llm_service.get_embedding(embedding_query)
            
            keyword_query = body.get("query")
            # Search across both patient-snapshots and patient-medical-profile indices
            indices_to_search = ["patient-snapshots", "patient-medical-profile"]
            es_response = elastic_service.multi_index_hybrid_search(
                indices=indices_to_search,
                query_vector=embedding,
                keyword_query=keyword_query,
                size=request.max_results,
                vector_boost=1.5,
                keyword_boost=1.0,
                negations=negations  # Pass negations to hybrid_search
            )
            search_type = f"Hybrid Search (Multi-Index)"
            if filters:
                search_type += f" + {len(filters)} Filter(s)"
        elif action == "elastic_search":
            # Pure filter/exact match queries - search both indices
            indices_to_search = "patient-snapshots,patient-medical-profile"
            es_response = elastic_service.execute_query(indices_to_search, body)
            search_type = "Filtered Search (Multi-Index)"
        else:
            # Standard search - search both indices
            indices_to_search = "patient-snapshots,patient-medical-profile"
            es_response = elastic_service.execute_query(indices_to_search, body)
            search_type = "Standard Search (Multi-Index)"
        
        # Check for errors in response
        if isinstance(es_response, dict) and 'error' in es_response:
            error_msg = es_response['error']
            # Provide helpful message for missing index
            if 'index_not_found' in str(error_msg).lower() or 'no such index' in str(error_msg).lower():
                raise HTTPException(
                    status_code=404,
                    detail=f"Index '{index}' not found. Please run the sync script first: python3 check_and_sync.py"
                )
            raise HTTPException(
                status_code=500,
                detail=f"Elasticsearch error: {error_msg}"
            )
        
        # Validate response structure
        if not isinstance(es_response, dict) or 'hits' not in es_response:
            logger.error(f"Unexpected Elasticsearch response format: {es_response}")
            raise HTTPException(
                status_code=500,
                detail="Unexpected response format from Elasticsearch. Please check logs."
            )
        
        hits = es_response.get('hits', {}).get('hits', [])
        total = es_response.get('hits', {}).get('total', {}).get('value', 0)
        
        # Format results
        results = []
        for hit in hits:
            doc = hit['_source']
            snapshot = doc.get('snapshot') or {}
            summary = snapshot.get('outreachAISummary') or ''
            results.append({
                'score': hit.get('_score', 0),
                'patientId': doc.get('patientId', 'N/A'),
                'trialId': doc.get('trialId', 'N/A'),
                'enrollmentStatus': doc.get('enrollmentStatus', 'N/A'),
                'consent': doc.get('consent'),
                'name': doc.get('name'),
                'summary': summary[:200],
                'rawData': doc
            })
        
        # Store in session context
        if request.use_context:
            session_contexts[session_id].append({
                'query': request.query,
                'total': total,
                'action': action
            })
            # Keep only last 10
            session_contexts[session_id] = session_contexts[session_id][-10:]
        
        return SearchResponse(
            total=total,
            results=results,
            elasticsearch_query=body,
            index=index,
            search_type=search_type,
            metadata={
                'action': action,
                'session_id': session_id,
                'used_embeddings': action == 'hybrid_search',
                'filters': filters,
                'conditions': conditions,
                'negations': negations,
                'qualifiers': qualifiers,
                'reranked': False
            }
        )
        
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500, 
            detail=f"Failed to parse LLM response. The AI returned invalid JSON. Please try rephrasing your query."
        )
    except KeyError as e:
        logger.error(f"KeyError in search: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500,
            detail=f"Missing expected field in response: {str(e)}. This might be a temporary issue, please try again."
        )
    except Exception as e:
        logger.error(f"Unexpected error in smart_search: {str(e)}")
        logger.error(traceback.format_exc())
        
        # Provide helpful error messages based on error type
        error_msg = str(e)
        if "connection" in error_msg.lower():
            detail = "Cannot connect to Elasticsearch. Please ensure Elasticsearch is running on localhost:9200"
        elif "embedding" in error_msg.lower():
            detail = "Failed to generate embeddings. The embedding model may not be loaded properly."
        elif "timeout" in error_msg.lower():
            detail = "Request timeout. The query took too long to process. Try simplifying your search."
        else:
            detail = f"Search failed: {error_msg}. Please try again or rephrase your query."
        
        raise HTTPException(status_code=500, detail=detail)

@app.post("/api/smart-search-rerank", response_model=SearchResponse)
async def smart_search_rerank(request: SearchRequest):
    """
    Smart search endpoint WITH reranking using cross-encoder model.
    First performs hybrid search, then reranks top results for better relevance.
    """
    try:
        # Get initial results from regular smart search (reuse the logic)
        initial_response = await smart_search(request)
        
        # Rerank the results
        if initial_response.results:
            reranked_results = llm_service.rerank_results(
                query=request.query,
                results=initial_response.results,
                top_k=request.max_results  # Keep the same number
            )
            
            # Update response
            initial_response.results = reranked_results
            initial_response.search_type = initial_response.search_type + " + Reranking"
            initial_response.metadata['reranked'] = True
        
        return initial_response
        
    except Exception as e:
        logger.error(f"Reranking error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Reranking failed: {str(e)}")

@app.get("/health")
async def health():
    """Health check endpoint."""
    es_connected = False
    es_info = None
    
    if elastic_service.client:
        try:
            elastic_service.client.ping()
            es_connected = True
            es_info = elastic_service.client.info()
        except Exception:
            # Try to reconnect
            es_connected = elastic_service.connect()
            if es_connected:
                es_info = elastic_service.client.info()
    
    return {
        "status": "ok" if es_connected else "degraded",
        "elasticsearch": {
            "connected": es_connected,
            "cluster": es_info.get('cluster_name') if es_info else None,
            "version": es_info.get('version', {}).get('number') if es_info else None,
            "endpoint": elastic_service.endpoint
        } if es_info or not es_connected else None,
        "embedding_model": llm_service.embedding_model is not None,
        "reranker": llm_service.reranker is not None,
        "cache_size": len(llm_service.embedding_cache.cache)
    }

@app.post("/api/clinical-trials-search-rerank", response_model=SearchResponse, deprecated=True)
async def clinical_trials_search_rerank(request: SearchRequest):
    """
    Clinical trials search WITH reranking using cross-encoder model.
    First performs hybrid search, then reranks top results for better relevance.
    """
    try:
        # Get initial results from regular clinical trials search
        initial_response = await clinical_trials_search(request)
        
        # Rerank the results
        if initial_response.results:
            reranked_results = llm_service.rerank_results(
                query=request.query,
                results=initial_response.results,
                top_k=request.max_results
            )
            
            # Update response
            initial_response.results = reranked_results
            initial_response.search_type = initial_response.search_type + " + Reranking"
            initial_response.metadata['reranked'] = True
        
        return initial_response
        
    except Exception as e:
        logger.error(f"Clinical trials reranking error: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Reranking failed: {str(e)}")

@app.post("/api/clinical-trials-search", response_model=SearchResponse, deprecated=True)
async def clinical_trials_search(request: SearchRequest):
    """
    Search clinical trials using hybrid semantic + keyword search.
    Searches the 'clinical-trials' index specifically.
    """
    try:
        # Get or create session context
        session_id = request.session_id or "default"
        
        # Build context from session if available
        context_str = ""
        if request.use_context and session_id in session_contexts:
            history = session_contexts[session_id][-5:]
            if history:
                context_str = "Previous queries:\n"
                for i, ex in enumerate(history, 1):
                    context_str += f"{i}. {ex['query']}\n"
        
        # Schema for clinical trials
        schema_info = {
            "snapshot.outreachAISummary": "Clinical trial eligibility criteria summary with age, sex, conditions, inclusions/exclusions",
            "snapshot.nctId": "NCT ID of the trial",
            "patientId": "NCT ID (same as nctId)"
        }
        
        # Process query with LLM for proper decomposition
        full_query = f"{context_str}\n{request.query}" if context_str else request.query
        
        schema_str = "\n".join([f"- {k}: {v}" for k, v in schema_info.items()])
        
        prompt = f"""Analyze this clinical trial search query and decompose it into structured components.

Query: {full_query}

Available fields in clinical trials database:
{schema_str}

Decompose the query into:
1. "conditions" - main criteria to search for (age, diseases, conditions)
2. "negations" - things to EXCLUDE (e.g., "but no X", "without Y", "not Z")
3. "filters" - specific constraints (though less common for clinical trials)

Return a JSON object with this structure:
{{
    "action": "hybrid_search",
    "conditions": ["condition1", "condition2"],
    "negations": ["negation1"],
    "filters": [],
    "qualifiers": {{}}
}}

Examples:
- "diabetes patients aged 40-70" → conditions: ["diabetes", "aged 40-70"], negations: []
- "cancer treatment but not chemotherapy" → conditions: ["cancer treatment"], negations: ["chemotherapy"]
- "cardiovascular disease without diabetes" → conditions: ["cardiovascular disease"], negations: ["diabetes"]

Return ONLY the JSON object, no explanation."""

        try:
            response = llm_service.client.chat.completions.create(
                model=llm_service.deployment,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that returns JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0
            )
            response_text = response.choices[0].message.content
            plan = json.loads(response_text)
        except Exception as e:
            logger.warning(f"LLM decomposition failed for clinical trials: {e}, using simple approach")
            plan = {
                'action': 'hybrid_search',
                'filters': [],
                'conditions': [request.query],
                'negations': [],
                'qualifiers': {}
            }
        
        action = plan.get('action', 'hybrid_search')
        filters = plan.get('filters', [])
        conditions = plan.get('conditions', [])
        negations = plan.get('negations', [])
        qualifiers = plan.get('qualifiers', {})
        
        # Build Elasticsearch query
        body = {"query": {"bool": {}}}
        
        # Add filters
        if filters:
            body['query']['bool']['filter'] = filters[0] if len(filters) == 1 else filters
        
        # Add conditions
        if conditions:
            must_clauses = [{"match": {"snapshot.outreachAISummary": cond}} for cond in conditions]
            body['query']['bool']['must'] = must_clauses
        
        # Generate embedding
        embedding = None
        if action == "hybrid_search" and conditions:
            embedding_query = ' '.join(conditions)
            embedding = await llm_service.get_embedding(embedding_query)
        
        # Execute search
        index = "clinical-trials"
        
        if action == "hybrid_search" and embedding:
            keyword_query = body.get("query")
            # Clinical trials only have outreachAISummary_vector
            vector_fields = ["snapshot.outreachAISummary_vector"]
            es_response = elastic_service.hybrid_search(
                index_name=index,
                query_vector=embedding,
                keyword_query=keyword_query,
                vector_fields=vector_fields,
                size=request.max_results,
                vector_boost=1.5,
                keyword_boost=1.0,
                negations=negations
            )
            search_type = "Hybrid Search (Clinical Trials)"
            if filters:
                search_type += f" + {len(filters)} Filter(s)"
        else:
            es_response = elastic_service.execute_query(index, body)
            search_type = "Keyword Search (Clinical Trials)"
        
        # Check for errors
        if isinstance(es_response, dict) and 'error' in es_response:
            error_msg = es_response['error']
            # Provide helpful message for missing index
            if 'index_not_found' in str(error_msg).lower() or 'no such index' in str(error_msg).lower():
                raise HTTPException(
                    status_code=404,
                    detail=f"Clinical trials index not available. This feature has been deprecated. Please use the patient search endpoints instead."
                )
            raise HTTPException(status_code=500, detail=f"Search failed: {error_msg}")
        
        # Validate response structure
        if not isinstance(es_response, dict) or 'hits' not in es_response:
            logger.error(f"Unexpected Elasticsearch response format: {es_response}")
            raise HTTPException(
                status_code=500,
                detail="Unexpected response format from Elasticsearch. Please check logs."
            )
        
        hits = es_response.get('hits', {}).get('hits', [])
        total = es_response.get('hits', {}).get('total', {}).get('value', 0)
        
        # Format results
        results = []
        for hit in hits:
            doc = hit['_source']
            snapshot = doc.get('snapshot') or {}
            summary = snapshot.get('outreachAISummary') or ''
            results.append({
                'score': hit.get('_score', 0),
                'nctId': snapshot.get('nctId') or doc.get('patientId', 'N/A'),
                'summary': summary[:300] + ('...' if len(summary) > 300 else ''),
                'fullSummary': summary,
                'rawData': doc
            })
        
        return SearchResponse(
            total=total,
            results=results,
            elasticsearch_query=body,
            index=index,
            search_type=search_type,
            metadata={
                'action': action,
                'session_id': session_id,
                'used_embeddings': action == 'hybrid_search',
                'filters': filters,
                'conditions': conditions,
                'negations': negations,
                'qualifiers': qualifiers,
                'reranked': False
            }
        )
        
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to parse LLM response")
    except Exception as e:
        logger.error(f"Error in clinical trials search: {str(e)}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/clear-context")
async def clear_context(session_id: str = "default"):
    """Clear conversation context for a session."""
    if session_id in session_contexts:
        session_contexts[session_id] = []
    llm_service.clear_conversation()
    return {"status": "cleared", "session_id": session_id}

@app.get("/api/cache-stats")
async def cache_stats():
    """Get embedding cache statistics."""
    return {
        "cache_size": len(llm_service.embedding_cache.cache),
        "cache_capacity": llm_service.embedding_cache.capacity,
        "active_sessions": len(session_contexts)
    }

@app.get("/")
async def root():
    """Serve the search interface."""
    html_path = os.path.join(os.path.dirname(__file__), "search_interface.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    else:
        return {"message": "Search interface not found. Use /docs for API documentation."}

if __name__ == "__main__":
    import uvicorn
    print("="*80)
    print("🚀 Starting Optimized Smart Search API")
    print("="*80)
    print("\n✨ Features:")
    print("  • Hybrid Search: Semantic embeddings + keyword matching")
    print("  • Context-Aware: Remembers conversation history")
    print("  • Caching: LRU cache for embeddings")
    print("  • Session Support: Multi-user context tracking")
    print("\n📍 Endpoints:")
    print("  • POST /api/smart-search - Patient search (patient-search index)")
    print("  • POST /api/clinical-trials-search - Clinical trials search")
    print("  • POST /api/clear-context - Clear conversation history")
    print("  • GET  /api/cache-stats - View cache statistics")
    print("  • GET  /health - Health check")
    print("\n🌐 Server: http://localhost:8001")
    print("📚 Docs: http://localhost:8001/docs")
    print("="*80 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8001)
