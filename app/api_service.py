import os
import json
import httpx
from dotenv import load_dotenv

load_dotenv()

class ApiService:
    def __init__(self):
        self.base_url = os.getenv("API_BASE_URL")
        self.swagger_path = os.path.join(os.path.dirname(__file__), "../data/api_swagger.json")
        self.api_docs = self._load_swagger()

    def _load_swagger(self):
        try:
            with open(self.swagger_path, "r") as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    def get_available_endpoints(self):
        """
        Returns a simplified list of available endpoints and their descriptions
        to help the LLM decide which API to call.
        """
        paths = self.api_docs.get("paths", {})
        endpoints = []
        for path, methods in paths.items():
            for method, details in methods.items():
                endpoints.append({
                    "path": path,
                    "method": method.upper(),
                    "description": details.get("summary") or details.get("description", ""),
                    "operationId": details.get("operationId")
                })
        return endpoints

    async def call_api(self, path: str, method: str, params: dict = None, body: dict = None):
        """
        Makes a dynamic API call.
        """
        if not self.base_url:
            return {"error": "API_BASE_URL not set"}

        url = f"{self.base_url}{path}"
        
        # Simple parameter substitution for path variables like {id}
        if params:
            for key, value in params.items():
                if f"{{{key}}}" in url:
                    url = url.replace(f"{{{key}}}", str(value))
                    # Remove from query params if it was a path param
                    # (In a real implementation, we'd separate them more carefully)
        
        async with httpx.AsyncClient() as client:
            try:
                if method.upper() == "GET":
                    response = await client.get(url, params=params)
                elif method.upper() == "POST":
                    response = await client.post(url, json=body, params=params)
                elif method.upper() == "PUT":
                    response = await client.put(url, json=body, params=params)
                else:
                    return {"error": f"Method {method} not supported"}
                
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as e:
                return {"error": f"HTTP Error: {e.response.status_code} - {e.response.text}"}
            except Exception as e:
                return {"error": str(e)}

api_service = ApiService()
