import os
from elasticsearch import Elasticsearch
from dotenv import load_dotenv
from typing import List, Dict, Optional

load_dotenv()

class ElasticService:
    def __init__(self):
        self.client = None
        self.endpoint = os.getenv("ELASTICSEARCH_ENDPOINT")
        self.api_key = os.getenv("ELASTICSEARCH_API_KEY")
        # Default to localhost if not set
        if not self.endpoint:
            self.endpoint = "http://localhost:9200"
            print("⚠️  ELASTICSEARCH_ENDPOINT not set, defaulting to http://localhost:9200")
        
        # Try to connect on initialization
        self.connect()
    
    def connect(self):
        """Connect or reconnect to Elasticsearch."""
        try:
            # Connect with or without API key
            if self.api_key:
                # Cloud connection with API key
                self.client = Elasticsearch(
                    self.endpoint,
                    api_key=self.api_key,
                    request_timeout=30,
                    max_retries=3,
                    retry_on_timeout=True
                )
            else:
                # Local connection without authentication
                self.client = Elasticsearch(
                    self.endpoint,
                    verify_certs=False,  # Disable SSL verification for local development
                    request_timeout=30,
                    max_retries=3,
                    retry_on_timeout=True
                )
            
            # Verify connection
            info = self.client.info()
            print(f"✓ Connected to Elasticsearch: {info['version']['number']}")
            print(f"  Cluster: {info['cluster_name']}")
            print(f"  Endpoint: {self.endpoint}")
            return True
        except Exception as e:
            print(f"✗ Failed to connect to Elasticsearch: {str(e)}")
            print(f"  Endpoint: {self.endpoint}")
            print(f"  Make sure Elasticsearch is running: docker compose up -d")
            self.client = None
            return False
    
    def ensure_connected(self):
        """Ensure Elasticsearch is connected, reconnect if needed."""
        if not self.client:
            return self.connect()
        
        # Test connection
        try:
            self.client.ping()
            return True
        except Exception:
            print("⚠️  Elasticsearch connection lost, reconnecting...")
            return self.connect()

    def create_index(self, index_name: str, mapping: dict = None):
        """
        Creates an index with the specified mapping.
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}

        try:
            # Delete if exists
            if self.client.indices.exists(index=index_name):
                self.client.indices.delete(index=index_name)
                print(f"Deleted existing index: {index_name}")

            # Create with mapping
            # If mapping is already a dict with 'properties', wrap it in 'mappings'
            # Otherwise, assume it's the properties structure
            if mapping:
                if "properties" in mapping or "dynamic" in mapping:
                    # Already has properties or dynamic at root, wrap in mappings
                    body = {"mappings": mapping}
                elif "mappings" in mapping:
                    # Already wrapped
                    body = mapping
                else:
                    # Assume it's properties structure
                    body = {"mappings": {"properties": mapping}}
            else:
                body = {}
            
            self.client.indices.create(index=index_name, body=body)
            print(f"Created index: {index_name}")
            return True
        except Exception as e:
            print(f"Failed to create index {index_name}: {e}")
            import traceback
            traceback.print_exc()
            return False

    def search(self, index_name: str, query_text: str, fields: list = None):
        """
        Performs a full-text search on the specified index.
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}

        try:
            # Construct a multi-match query for broad search
            search_body = {
                "query": {
                    "multi_match": {
                        "query": query_text,
                        "fields": fields if fields else ["*"],  # Search all fields if none specified
                        "fuzziness": "AUTO"  # Enable fuzzy matching
                    }
                },
                "size": 10  # Limit results
            }
            
            response = self.client.search(index=index_name, body=search_body)
            
            # Extract relevant hits
            hits = response['hits']['hits']
            results = [hit['_source'] for hit in hits]
            
            return results
            
        except Exception as e:
            return {"error": f"Elasticsearch query failed: {str(e)}"}

    def execute_query(self, index_name: str, body: dict):
        """
        Executes a raw Elasticsearch DSL query.
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}

        try:
            response = self.client.search(index=index_name, body=body)
            
            # Return full response so caller can handle hits or aggregations
            # Handle both dict and response object formats
            if hasattr(response, 'body'):
                return response.body
            elif isinstance(response, dict):
                return response
            else:
                return {"error": f"Unexpected response type: {type(response)}"}
            
        except Exception as e:
            import traceback
            error_detail = f"Elasticsearch query failed: {str(e)}"
            print(f"❌ Elasticsearch error: {error_detail}")
            print(traceback.format_exc())
            return {"error": error_detail}
    
    def cross_index_search(
        self,
        primary_index: str,
        secondary_index: str,
        query_vector: List[float],
        keyword_query: Optional[Dict] = None,
        secondary_filters: Optional[Dict] = None,
        size: int = 20,
        vector_boost: float = 1.5,
        keyword_boost: float = 1.0,
        negations: Optional[List[str]] = None
    ):
        """
        Multi-stage cross-index search:
        1. Query secondary index (patient-details) to get patient IDs matching filters (e.g., consent=true)
        2. Query primary index (patient-snapshots) with medical conditions + filter by those patient IDs
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}
        
        try:
            # Stage 1: Get patient IDs from secondary index (patient-details)
            secondary_query = {"query": {"bool": {"must": []}}}
            
            if secondary_filters:
                # Add consent or other filters
                for field, value in secondary_filters.items():
                    if isinstance(value, bool):
                        secondary_query["query"]["bool"]["must"].append({"term": {field: value}})
                    else:
                        secondary_query["query"]["bool"]["must"].append({"match": {field: value}})
            
            # Execute secondary query to get patient IDs
            secondary_query["size"] = 10000  # Get all matching patient IDs
            secondary_query["_source"] = ["patientId"]  # Only need IDs
            
            secondary_response = self.client.search(index=secondary_index, body=secondary_query)
            patient_ids = [hit["_source"]["patientId"] for hit in secondary_response["hits"]["hits"]]
            
            if not patient_ids:
                # No patients match secondary filters
                return {"hits": {"hits": [], "total": {"value": 0}}}
            
            # Stage 2: Query primary index with medical conditions + filter by patient IDs
            # Add patient ID filter to keyword_query
            if keyword_query and "bool" in keyword_query:
                if "filter" not in keyword_query["bool"]:
                    keyword_query["bool"]["filter"] = []
                elif not isinstance(keyword_query["bool"]["filter"], list):
                    keyword_query["bool"]["filter"] = [keyword_query["bool"]["filter"]]
                
                # Add patient ID filter
                keyword_query["bool"]["filter"].append({"terms": {"patientId": patient_ids}})
            else:
                # Create new bool query with patient ID filter
                keyword_query = {
                    "bool": {
                        "filter": [{"terms": {"patientId": patient_ids}}]
                    }
                }
            
            # Now execute hybrid search on primary index with patient ID constraint
            return self.hybrid_search(
                index_name=primary_index,
                query_vector=query_vector,
                keyword_query=keyword_query,
                size=size,
                vector_boost=vector_boost,
                keyword_boost=keyword_boost,
                negations=negations
            )
            
        except Exception as e:
            import traceback
            error_detail = f"Cross-index search error: {str(e)}"
            print(f"❌ Cross-index search error: {error_detail}")
            print(traceback.format_exc())
            return {"error": error_detail}
    
    def bulk_index_documents(self, index_name: str, documents: list):
        """
        Bulk index multiple documents to Elasticsearch.
        
        Args:
            index_name: Name of the index
            documents: List of documents to index
            
        Returns:
            True if successful, False otherwise
        """
        if not self.client:
            print("❌ Elasticsearch client not initialized")
            return False
        
        try:
            from elasticsearch.helpers import bulk
            
            # Prepare actions for bulk indexing
            actions = []
            for doc in documents:
                action = {
                    "_index": index_name,
                    "_id": doc.get('id'),
                    "_source": doc
                }
                actions.append(action)
            
            # Perform bulk indexing
            success, failed = bulk(self.client, actions, raise_on_error=False)
            
            print(f"✓ Indexed: {success} documents")
            if failed:
                print(f"⚠️  Failed: {len(failed)} documents")
            
            return True
            
        except Exception as e:
            print(f"❌ Bulk indexing error: {str(e)}")
            return False

    def hybrid_search(
        self, 
        index_name: str, 
        query_vector: List[float], 
        keyword_query: Optional[Dict] = None,
        vector_fields: Optional[List[str]] = None,
        size: int = 20,
        vector_boost: float = 1.5,
        keyword_boost: float = 1.0,
        negations: Optional[List[str]] = None
    ):
        """
        Performs hybrid search combining semantic (vector) and keyword search.
        
        Args:
            index_name: Elasticsearch index to search
            query_vector: Embedding vector for semantic search
            keyword_query: Optional Elasticsearch query dict for keyword matching
            vector_fields: List of vector fields to search (default: outreach, telescreening, AI summaries)
            size: Number of results to return
            vector_boost: Boost factor for vector search results
            keyword_boost: Boost factor for keyword search results
            negations: List of negated terms from decomposed query
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}
        
        if vector_fields is None:
            # Default vector fields for patient-snapshots index
            # Note: For arrays, Elasticsearch will search across all items
            vector_fields = [
                "snapshot.outreachAISummary_vector",
                "snapshot.teleScreeningAISummary_vector",
                "snapshot.aiSummary.latestUpdate_vector",
                "snapshot.aiSummary.comprehensive_vector"
            ]
            # Add medicalProfile vector fields if they exist (they're in arrays, so we search the nested fields)
            # These will be added dynamically based on index type
        
        try:
            # Build must_not clauses from negations parameter
            enhanced_must_not = []
            must_clauses = []
            additional_filters = []
            knn_filter = None
            
            # Extract filters from keyword_query
            if keyword_query and "bool" in keyword_query:
                must_clauses = keyword_query["bool"].get("must", [])
                # Extract any filter clauses (like range queries for scores)
                if "filter" in keyword_query["bool"]:
                    filter_clause = keyword_query["bool"]["filter"]
                    if isinstance(filter_clause, list):
                        additional_filters = filter_clause
                    else:
                        additional_filters = [filter_clause]
            
            # Use negations from decomposed query
            if negations:
                for neg in negations:
                    # Exclude documents that mention the negated term in any searchable field
                    # Search across multiple text fields for better negation coverage
                    enhanced_must_not.append({
                        "multi_match": {
                            "query": neg,
                            "fields": [
                                "snapshot.outreachAISummary",
                                "snapshot.teleScreeningAISummary",
                                "snapshot.aiSummary.latestUpdate",
                                "snapshot.aiSummary.comprehensive",
                                "medicalProfile.conditions.name",
                                "medicalProfile.conditions.details",
                                "medicalProfile.medications.name",
                                "medicalProfile.allergies.substance",
                                "medicalProfile.allergies.reaction",
                                "medicalProfile.familyHistory.description"
                            ],
                            "type": "best_fields"
                        }
                    })
                
                # Build combined filter for KNN queries (must_not + additional filters like range)
                filter_conditions = []
                
                if enhanced_must_not:
                    filter_conditions.append({
                        "bool": {
                            "must_not": enhanced_must_not
                        }
                    })
                
                # Add any additional filters (like range queries for scores)
                filter_conditions.extend(additional_filters)
                
                # Create the final knn_filter
                if filter_conditions:
                    if len(filter_conditions) == 1:
                        knn_filter = filter_conditions[0]
                    else:
                        knn_filter = {
                            "bool": {
                                "must": filter_conditions
                            }
                        }
            
            # Build KNN queries for each vector field
            knn_queries = []
            for field in vector_fields:
                knn_query = {
                    "field": field,
                    "query_vector": query_vector,
                    "k": size,
                    "num_candidates": size * 5,  # Search more candidates for better recall
                    "boost": vector_boost
                }
                # Add filter to KNN query (includes both negations and additional filters)
                if knn_filter:
                    knn_query["filter"] = knn_filter
                knn_queries.append(knn_query)
            
            # Build search body
            body = {
                "knn": knn_queries,
                "size": size
            }
            
            # Add keyword query if provided
            if keyword_query:
                # Update the keyword query with enhanced must_not clauses
                if enhanced_must_not and "bool" in keyword_query:
                    keyword_query["bool"]["must_not"] = enhanced_must_not
                
                body["query"] = keyword_query
                # Apply boost to the entire query if needed
                if keyword_boost != 1.0 and "bool" not in keyword_query:
                    # Only apply boost for simple queries, not complex bool queries
                    body["query"] = {
                        "function_score": {
                            "query": keyword_query,
                            "boost": keyword_boost
                        }
                    }
            
            # CRITICAL FIX: Apply post-filter to enforce must_not AND additional filters across ALL results
            # This ensures negations and filters are applied to the final merged results, not just individual components
            if enhanced_must_not or additional_filters:
                post_filter_bool = {}
                
                if enhanced_must_not:
                    post_filter_bool["must_not"] = enhanced_must_not
                
                if additional_filters:
                    # Additional filters go in 'filter' clause of bool query
                    post_filter_bool["filter"] = additional_filters if len(additional_filters) > 1 else additional_filters[0]
                
                body["post_filter"] = {
                    "bool": post_filter_bool
                }
            
            # Debug: print the post_filter being applied
            if "post_filter" in body:
                print(f"DEBUG - Applying post_filter: {body['post_filter']}")
            
            response = self.client.search(index=index_name, body=body)
            
            # Handle both dict and response object formats
            if hasattr(response, 'body'):
                return response.body
            elif isinstance(response, dict):
                return response
            else:
                return {"error": f"Unexpected response type: {type(response)}"}
            
        except Exception as e:
            import traceback
            error_detail = f"Hybrid search failed: {str(e)}"
            print(f"❌ Hybrid search error: {error_detail}")
            print(traceback.format_exc())
            return {"error": error_detail}

    def multi_field_vector_search(
        self,
        index_name: str,
        query_vector: List[float],
        vector_fields: Optional[List[Dict]] = None,
        filters: Optional[Dict] = None,
        size: int = 20
    ):
        """
        Advanced vector search with field-specific boosting and filters.
        
        Args:
            index_name: Index to search
            query_vector: Query embedding vector
            vector_fields: List of dicts with 'field' and 'boost' keys
            filters: Optional Elasticsearch filter query
            size: Results to return
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}
        
        if vector_fields is None:
            vector_fields = [
                {"field": "snapshot.outreachAISummary_vector", "boost": 1.0},
                {"field": "snapshot.teleScreeningAISummary_vector", "boost": 1.0},
                {"field": "snapshot.aiSummary.latestUpdate_vector", "boost": 0.8}
            ]
        
        try:
            knn_queries = []
            for vf in vector_fields:
                knn_queries.append({
                    "field": vf["field"],
                    "query_vector": query_vector,
                    "k": size,
                    "num_candidates": size * 5,
                    "boost": vf.get("boost", 1.0),
                    "filter": filters if filters else None
                })
            
            body = {
                "knn": knn_queries,
                "size": size
            }
            
            response = self.client.search(index=index_name, body=body)
            
            # Handle both dict and response object formats
            if hasattr(response, 'body'):
                return response.body
            elif isinstance(response, dict):
                return response
            else:
                return {"error": f"Unexpected response type: {type(response)}"}
            
        except Exception as e:
            import traceback
            error_detail = f"Vector search failed: {str(e)}"
            print(f"❌ Vector search error: {error_detail}")
            print(traceback.format_exc())
            return {"error": error_detail}

    def multi_index_hybrid_search(
        self,
        indices: List[str],
        query_vector: List[float],
        keyword_query: Optional[Dict] = None,
        vector_fields: Optional[Dict[str, List[str]]] = None,
        size: int = 20,
        vector_boost: float = 1.5,
        keyword_boost: float = 1.0,
        negations: Optional[List[str]] = None
    ):
        """
        Performs hybrid search across multiple indices simultaneously.
        
        Args:
            indices: List of index names to search (e.g., ["patient-snapshots", "patient-medical-profile"])
            query_vector: Embedding vector for semantic search
            keyword_query: Optional Elasticsearch query dict for keyword matching
            vector_fields: Dict mapping index name to list of vector fields for that index
            size: Number of results to return
            vector_boost: Boost factor for vector search results
            keyword_boost: Boost factor for keyword search results
            negations: List of negated terms from decomposed query
        """
        if not self.ensure_connected():
            return {"error": "Elasticsearch client not initialized. Please ensure Elasticsearch is running."}
        
        # Default vector fields per index
        if vector_fields is None:
            vector_fields = {
                "patient-snapshots": [
                    "snapshot.outreachAISummary_vector",
                    "snapshot.teleScreeningAISummary_vector",
                    "snapshot.aiSummary.latestUpdate_vector",
                    "snapshot.aiSummary.comprehensive_vector",
                    "medicalProfile.conditions.name_vector",
                    "medicalProfile.conditions.details_vector",
                    "medicalProfile.medications.name_vector",
                    "medicalProfile.allergies.substance_vector",
                    "medicalProfile.allergies.reaction_vector",
                    "medicalProfile.familyHistory.description_vector",
                    "medicalProfile.vaccinations.name_vector",
                    "medicalProfile.vaccinations.description_vector"
                ],
                "patient-medical-profile": [
                    "overview.name_vector",
                    "conditions.name_vector",
                    "conditions.details_vector",
                    "medications.name_vector",
                    "allergies.substance_vector",
                    "allergies.reaction_vector",
                    "familyHistory.description_vector",
                    "vaccinations.name_vector",
                    "vaccinations.description_vector",
                    "habitsAndBehaviors.activity.description_vector",
                    "habitsAndBehaviors.diet.description_vector",
                    "habitsAndBehaviors.sleep.description_vector",
                    "habitsAndBehaviors.smoking.description_vector",
                    "habitsAndBehaviors.alcoholUse.description_vector"
                ]
            }
        
        try:
            # Build must_not clauses from negations parameter (applies to all indices)
            enhanced_must_not = []
            must_clauses = []
            additional_filters = []
            
            # Extract filters from keyword_query
            if keyword_query and "bool" in keyword_query:
                must_clauses = keyword_query["bool"].get("must", [])
                # Extract any filter clauses (like range queries for scores)
                if "filter" in keyword_query["bool"]:
                    filter_clause = keyword_query["bool"]["filter"]
                    if isinstance(filter_clause, list):
                        additional_filters = filter_clause
                    else:
                        additional_filters = [filter_clause]
            
            # Use negations from decomposed query (applies to all indices)
            if negations:
                for neg in negations:
                    enhanced_must_not.append({
                        "multi_match": {
                            "query": neg,
                            "fields": [
                                # patient-snapshots fields
                                "snapshot.outreachAISummary",
                                "snapshot.teleScreeningAISummary",
                                "snapshot.aiSummary.latestUpdate",
                                "snapshot.aiSummary.comprehensive",
                                "medicalProfile.conditions.name",
                                "medicalProfile.conditions.details",
                                "medicalProfile.medications.name",
                                "medicalProfile.allergies.substance",
                                "medicalProfile.allergies.reaction",
                                "medicalProfile.familyHistory.description",
                                # patient-medical-profile fields
                                "overview.name",
                                "conditions.name",
                                "conditions.details",
                                "medications.name",
                                "allergies.substance",
                                "allergies.reaction",
                                "familyHistory.description",
                                "vaccinations.name",
                                "vaccinations.description",
                                "habitsAndBehaviors.activity.description",
                                "habitsAndBehaviors.diet.description",
                                "habitsAndBehaviors.sleep.description",
                                "habitsAndBehaviors.smoking.description",
                                "habitsAndBehaviors.alcoholUse.description"
                            ],
                            "type": "best_fields"
                        }
                    })
            
            # Build KNN queries for each index and their vector fields
            knn_queries = []
            for index_name in indices:
                index_vector_fields = vector_fields.get(index_name, [])
                for field in index_vector_fields:
                    knn_query = {
                        "field": field,
                        "query_vector": query_vector,
                        "k": size,
                        "num_candidates": size * 5,
                        "boost": vector_boost
                    }
                    # Add filter for negations and additional filters
                    filter_conditions = []
                    if enhanced_must_not:
                        filter_conditions.append({
                            "bool": {
                                "must_not": enhanced_must_not
                            }
                        })
                    if additional_filters:
                        filter_conditions.extend(additional_filters)
                    
                    if filter_conditions:
                        if len(filter_conditions) == 1:
                            knn_query["filter"] = filter_conditions[0]
                        else:
                            knn_query["filter"] = {
                                "bool": {
                                    "must": filter_conditions
                                }
                            }
                    knn_queries.append(knn_query)
            
            # Build search body
            body = {
                "knn": knn_queries,
                "size": size
            }
            
            # Add keyword query if provided
            if keyword_query:
                # Update keyword query with enhanced must_not clauses
                if enhanced_must_not and "bool" in keyword_query:
                    if "must_not" not in keyword_query["bool"]:
                        keyword_query["bool"]["must_not"] = []
                    keyword_query["bool"]["must_not"].extend(enhanced_must_not)
                
                body["query"] = keyword_query
            
            # Apply post-filter to enforce negations across ALL results
            if enhanced_must_not or additional_filters:
                post_filter_bool = {}
                
                if enhanced_must_not:
                    post_filter_bool["must_not"] = enhanced_must_not
                
                if additional_filters:
                    post_filter_bool["filter"] = additional_filters if len(additional_filters) > 1 else additional_filters[0]
                
                body["post_filter"] = {
                    "bool": post_filter_bool
                }
            
            # Search across all indices
            index_string = ",".join(indices)
            response = self.client.search(index=index_string, body=body)
            
            # Handle both dict and response object formats
            if hasattr(response, 'body'):
                return response.body
            elif isinstance(response, dict):
                return response
            else:
                return {"error": f"Unexpected response type: {type(response)}"}
            
        except Exception as e:
            import traceback
            error_detail = f"Multi-index hybrid search failed: {str(e)}"
            print(f"❌ Multi-index hybrid search error: {error_detail}")
            print(traceback.format_exc())
            return {"error": error_detail}

elastic_service = ElasticService()

