import os
import logging
from typing import Any, Dict, List, Optional
from azure.cosmos import CosmosClient, exceptions, PartitionKey
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CosmosService:
    """
    Azure CosmosDB client for platform data operations.
    Supports dynamic query execution and schema introspection.
    """

    def __init__(self):
        self.endpoint = os.getenv("COSMOS_DB_ENDPOINT")
        self.key = os.getenv("COSMOS_DB_KEY")
        self.database_name = os.getenv("COSMOS_DB_DATABASE_NAME", "SrotasDB")
        
        if not self.endpoint or not self.key:
            logger.warning("CosmosDB credentials not configured.")
            self.client = None
            self.database = None
        else:
            try:
                # Create client with retry policy
                self.client = CosmosClient(
                    self.endpoint, 
                    credential=self.key,
                    timeout=60,
                    connection_timeout=30,
                    retry_total=3,
                    retry_backoff_factor=0.5
                )
                self.database = self.client.get_database_client(self.database_name)
                logger.info(f"Connected to CosmosDB: {self.database_name}")
            except Exception as e:
                logger.error(f"Failed to connect to CosmosDB: {e}")
                self.client = None
                self.database = None

    def execute_query(self, collection_name: str, query: str):
        """
        Executes a SQL query against a specific Cosmos DB container.
        Enforces READ-ONLY access.
        """
        if not self.client or not self.database:
            return {"error": "Cosmos DB client not initialized"}

        # SECURITY: Enforce Read-Only
        if not query.strip().upper().startswith("SELECT"):
            return {"error": "Security Alert: Only SELECT queries are allowed."}

        try:
            container = self.database.get_container_client(collection_name)
            
            logger.info(f"Executing query on {collection_name}: {query}")
            
            items = list(container.query_items(
                query=query,
                enable_cross_partition_query=True
            ))
            return items
        except exceptions.CosmosHttpResponseError as e:
            logger.error(f"CosmosDB query error: {e.message}")
            return {"error": f"CosmosDB Error: {e.message}"}
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return {"error": str(e)}

    def get_schema_info(self):
        """
        Returns the schema information loaded from the local JSON file.
        """
        import json
        schema_path = os.path.join(os.path.dirname(__file__), "../data/cosmos_schema.json")
        try:
            with open(schema_path, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            return {"error": "Schema file not found"}

# Singleton instance
cosmos_service = CosmosService()
