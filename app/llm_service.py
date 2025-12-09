import os
import json
from openai import AzureOpenAI
from dotenv import load_dotenv
from .cosmos_service import cosmos_service
from .api_service import api_service
from .elastic_service import elastic_service
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional, Tuple
import hashlib
from collections import OrderedDict

load_dotenv()

class LRUCache:
    """Simple LRU cache for embeddings."""
    def __init__(self, capacity: int = 1000):
        self.cache = OrderedDict()
        self.capacity = capacity
    
    def get(self, key: str) -> Optional[List[float]]:
        if key not in self.cache:
            return None
        self.cache.move_to_end(key)
        return self.cache[key]
    
    def put(self, key: str, value: List[float]):
        if key in self.cache:
            self.cache.move_to_end(key)
        self.cache[key] = value
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)

class LLMService:
    def __init__(self):
        self.client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version="2024-02-15-preview",
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
        )
        self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")
        
        # Initialize local embedding model
        print("Loading local embedding model (all-MiniLM-L6-v2)...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✓ Local embedding model loaded")
        
        # Initialize reranking model
        print("Loading reranking model (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
        from sentence_transformers import CrossEncoder
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        print("✓ Reranking model loaded")
        
        # Initialize cache
        self.embedding_cache = LRUCache(capacity=1000)
        
        # Conversation context for multi-turn awareness
        self.conversation_history: List[Dict] = []
        self.max_history = 5  # Keep last 5 exchanges

    def _get_cache_key(self, text: str) -> str:
        """Generate cache key from text."""
        return hashlib.md5(text.encode()).hexdigest()

    async def get_embedding(self, text: str, use_cache: bool = True) -> Optional[List[float]]:
        """
        Generates an embedding vector for the given text using local model with caching.
        """
        try:
            # Clean text
            text = text.replace("\n", " ").strip()
            
            if not text:
                return None
            
            # Check cache
            if use_cache:
                cache_key = self._get_cache_key(text)
                cached_embedding = self.embedding_cache.get(cache_key)
                if cached_embedding:
                    return cached_embedding
            
            # Generate embedding
            embedding = self.embedding_model.encode(text, normalize_embeddings=True)
            embedding_list = embedding.tolist()
            
            # Store in cache
            if use_cache:
                self.embedding_cache.put(cache_key, embedding_list)
            
            return embedding_list
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return None

    async def get_embeddings_batch(self, texts: List[str]) -> List[Optional[List[float]]]:
        """
        Generate embeddings for multiple texts efficiently.
        """
        try:
            # Clean texts
            cleaned_texts = [text.replace("\n", " ").strip() for text in texts]
            
            # Check cache first
            results = []
            texts_to_encode = []
            text_indices = []
            
            for i, text in enumerate(cleaned_texts):
                if not text:
                    results.append(None)
                    continue
                    
                cache_key = self._get_cache_key(text)
                cached = self.embedding_cache.get(cache_key)
                
                if cached:
                    results.append(cached)
                else:
                    results.append(None)  # Placeholder
                    texts_to_encode.append(text)
                    text_indices.append(i)
            
            # Batch encode uncached texts
            if texts_to_encode:
                embeddings = self.embedding_model.encode(texts_to_encode, normalize_embeddings=True)
                
                for idx, embedding in zip(text_indices, embeddings):
                    embedding_list = embedding.tolist()
                    results[idx] = embedding_list
                    
                    # Cache it
                    cache_key = self._get_cache_key(cleaned_texts[idx])
                    self.embedding_cache.put(cache_key, embedding_list)
            
            return results
        except Exception as e:
            print(f"Error in batch embedding: {e}")
            return [None] * len(texts)

    def add_to_conversation(self, user_query: str, response: str):
        """Track conversation history for context awareness."""
        self.conversation_history.append({
            "query": user_query,
            "response": response
        })
        
        # Keep only recent history
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def get_conversation_context(self) -> str:
        """Get formatted conversation history."""
        if not self.conversation_history:
            return ""
        
        context = "Previous conversation:\n"
        for i, exchange in enumerate(self.conversation_history, 1):
            context += f"{i}. User: {exchange['query']}\n"
            context += f"   Assistant: {exchange['response'][:100]}...\n"
        
        return context
    
    def clear_conversation(self):
        """Clear conversation history."""
        self.conversation_history = []

    async def process_query(self, user_query: str, use_context: bool = True) -> Tuple[str, Dict]:
        """
        Main entry point with context awareness. Decides search strategy and executes.
        Returns: (response_text, metadata)
        """
        
        # 1. Gather Context
        cosmos_schema = cosmos_service.get_schema_info()
        api_endpoints = api_service.get_available_endpoints()
        
        # Include conversation context if available
        conversation_context = self.get_conversation_context() if use_context else ""
        
        context_prefix = f"\n{conversation_context}\n" if conversation_context else ""
        
        system_prompt = f"""{context_prefix}
        You are an intelligent search assistant for a healthcare platform.
        Your goal is to answer the user's question by fetching data from the Search Engine (Elasticsearch) or the API.
        
        ### Capabilities:
        1. **Elasticsearch**: PRIMARY source for all data retrieval, filtering, and aggregations.
           - Index: `patient-snapshots`
           - Schema (same as Cosmos DB): {json.dumps(cosmos_schema)}
           - Output Format: JSON with key "action": "elastic_search" or "hybrid_search", "index": "patient-snapshots", "body": {{ ... DSL Query ... }}
           - Field paths use dot notation (e.g., `snapshot.riskIndicators.outreach`)
           
        2. **API**: Use this for fetching specific resource details, real-time status, or actions.
           - Available Endpoints: {json.dumps(api_endpoints[:20])} ... (truncated for brevity)
           - Output Format: JSON with key "action": "api_call", "path": "/api/v1/...", "method": "GET", "params": {{...}}

        ### IMPORTANT: Use "hybrid_search" for semantic queries about medical conditions, symptoms, or complex criteria.
        
        ### Elasticsearch Query Examples for patient-snapshots:
        
        **IMPORTANT: Use `query_string` to search ALL fields automatically (Elasticsearch handles nested paths).**
        
        **Example 1: Find patients with a medical condition:**
        ```json
        {{
          "action": "elastic_search",
          "index": "patient-snapshots",
          "body": {{
            "query": {{
              "query_string": {{
                "query": "breast cancer"
              }}
            }}
          }}
        }}
        ```
        
        **Example 2: Find patients by enrollment status:**
        ```json
        {{
          "action": "elastic_search",
          "index": "patient-snapshots",
          "body": {{
            "query": {{
              "query_string": {{
                "query": "enrollmentStatus:telescreened"
              }}
            }}
          }}
        }}
        ```
        
        **Example 3: Complex query (AND/OR):**
        ```json
        {{
          "action": "elastic_search",
          "index": "patient-snapshots",
          "body": {{
            "query": {{
              "query_string": {{
                "query": "diabetes AND enrollmentStatus:completed"
              }}
            }}
          }}
        }}
        ```
        
        **Example 4: Count/aggregation:**
        ```json
        {{
          "action": "elastic_search",
          "index": "patient-snapshots",
          "body": {{
            "size": 0,
            "aggs": {{
              "status_count": {{
                "terms": {{
                  "field": "enrollmentStatus.keyword"
                }}
              }}
            }}
          }}
        }}
        ```
        
        **Tips:**
        - `query_string` searches ALL fields by default
        - For specific fields: `fieldName:value`
        - For phrases: `"exact phrase"`
        - Operators: AND, OR, NOT
           
        ### Final Steps:
        - Return ONLY a valid JSON object with the plan. Do not explain.
        """

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                response_format={"type": "json_object"}
            )
            
            plan_json = response.choices[0].message.content
            plan = json.loads(plan_json)
            
            print(f"\n[DEBUG] Generated Plan: {json.dumps(plan, indent=2)}\n")
            
            raw_result, metadata = await self._execute_plan(plan, user_query)
            summary = self._summarize_result(user_query, raw_result)
            
            # Add to conversation history
            if use_context:
                self.add_to_conversation(user_query, summary)
            
            # Append metadata to the summary
            if metadata:
                summary += f"\n\n---\n**Source**: {metadata.get('source')}"
                if metadata.get('index'):
                    summary += f"\n**Index**: `{metadata.get('index')}`"
                if metadata.get('endpoint'):
                    summary += f"\n**Endpoint**: `{metadata.get('endpoint')}`"
                if metadata.get('search_type'):
                    summary += f"\n**Search Type**: {metadata.get('search_type')}"
            
            return summary, metadata
            
        except Exception as e:
            return f"I encountered an error processing your request: {str(e)}"

    def _summarize_result(self, query, result):
        """
        Uses the LLM to convert the raw data into a natural language response.
        """
        # If it's an error dict, just return the error message
        if isinstance(result, dict) and "error" in result:
            return f"Error: {result['error']}"

        # Handle Elasticsearch Response Structure
        actual_count = 0
        result_sample = result
        
        if isinstance(result, dict):
            # Check for hits
            if 'hits' in result and 'hits' in result['hits']:
                hits = result['hits']['hits']
                actual_count = result['hits']['total']['value'] if isinstance(result['hits']['total'], dict) else result['hits']['total']
                result_sample = [hit['_source'] for hit in hits]
            
            # Check for aggregations
            if 'aggregations' in result:
                result_sample = result['aggregations']
                actual_count = "N/A (Aggregation)"

        # Truncate result if it's too large to avoid token limits
        result_str = str(result_sample)
        if len(result_str) > 10000:
            result_str = result_str[:10000] + "... (truncated)"

        summary_prompt = f"""
        You are a helpful assistant. 
        The user asked: "{query}"
        The system retrieved data from Elasticsearch.
        Count/Total: {actual_count}
        Data Sample: {result_str}
        
        Please answer the user's question concisely based on the data provided. 
        Do not mention "JSON" or "database" or "query" or "Elasticsearch" in your answer. Just give the facts.
        """

        try:
            response = self.client.chat.completions.create(
                model=self.deployment,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": summary_prompt}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Data retrieved, but failed to summarize: {str(e)}"

    async def _execute_plan(self, plan: Dict, user_query: str):
        """Execute the query plan with hybrid search support."""
        action = plan.get("action")
        
        if action == "cosmos_query":
            query = plan.get("query")
            collection_name = plan.get("collectionName", "patient-snapshots") 
            result = cosmos_service.execute_query(collection_name, query)
            
            metadata = {
                "source": "Cosmos DB",
                "collection": collection_name,
                "query": query,
                "search_type": "Direct Query"
            }
            return result, metadata
        
        elif action == "hybrid_search":
            # Use semantic + keyword search
            index = plan.get("index", "patient-snapshots")
            body = plan.get("body", {})
            
            # Generate embedding for semantic search
            query_embedding = await self.get_embedding(user_query)
            
            if not query_embedding:
                # Fallback to keyword search only
                result = elastic_service.execute_query(index, body)
                metadata = {
                    "source": "Elasticsearch",
                    "index": index,
                    "search_type": "Keyword Only (embedding failed)"
                }
                return result, metadata
            
            # Extract keyword query from body
            keyword_query = body.get("query") if body else None
            size = body.get("size", 20)
            
            # Perform hybrid search
            result = elastic_service.hybrid_search(
                index_name=index,
                query_vector=query_embedding,
                keyword_query=keyword_query,
                size=size,
                vector_boost=1.5,
                keyword_boost=1.0
            )
            
            metadata = {
                "source": "Elasticsearch",
                "index": index,
                "search_type": "Hybrid (Semantic + Keyword)",
                "embedding_dims": len(query_embedding)
            }
            return result, metadata
            
        elif action == "elastic_search":
            index = plan.get("index", "patient-snapshots")
            
            # Check if it's a legacy simple query or new DSL body
            if "body" in plan:
                body = plan.get("body")
                result = elastic_service.execute_query(index, body)
                metadata = {
                    "source": "Elasticsearch",
                    "index": index,
                    "search_type": "Keyword Search"
                }
            else:
                # Fallback for simple query
                query_text = plan.get("query")
                result = elastic_service.search(index, query_text)
                metadata = {
                    "source": "Elasticsearch",
                    "index": index,
                    "search_type": "Simple Search"
                }
            
            return result, metadata
            
        elif action == "api_call":
            path = plan.get("path")
            result = await api_service.call_api(
                path,
                plan.get("method"),
                plan.get("params"),
                plan.get("body")
            )
            
            metadata = {
                "source": "API",
                "endpoint": f"{plan.get('method')} {path}",
                "search_type": "API Call"
            }
            return result, metadata
            
        else:
            return {"error": "Unknown action plan"}, None
    
    def rerank_results(self, query: str, results: List[Dict], top_k: int = None) -> List[Dict]:
        """
        Rerank search results using cross-encoder model.
        
        Args:
            query: The search query
            results: List of result dicts with 'summary' field
            top_k: Number of top results to return (default: return all, reranked)
        
        Returns:
            Reranked list of results with updated scores
        """
        if not results:
            return results
        
        try:
            # Prepare query-document pairs
            pairs = []
            valid_indices = []
            
            for idx, result in enumerate(results):
                summary = result.get('summary', '')
                if summary:
                    pairs.append([query, summary])
                    valid_indices.append(idx)
            
            if not pairs:
                return results
            
            # Get reranking scores
            rerank_scores = self.reranker.predict(pairs)
            
            # Create new results list with rerank scores
            reranked_results = []
            for idx, score in zip(valid_indices, rerank_scores):
                result_copy = results[idx].copy()
                result_copy['original_score'] = result_copy.get('score', 0)
                result_copy['score'] = float(score)
                result_copy['reranked'] = True
                reranked_results.append(result_copy)
            
            # Sort by rerank score
            reranked_results.sort(key=lambda x: x['score'], reverse=True)
            
            # Return top_k if specified
            if top_k:
                return reranked_results[:top_k]
            
            return reranked_results
            
        except Exception as e:
            print(f"Error during reranking: {e}")
            return results

llm_service = LLMService()
