from mcp.server.fastmcp import FastMCP
from .llm_service import llm_service

# Initialize the MCP server
mcp = FastMCP("GlobalSearchPlatform")

@mcp.tool()
async def global_search(query: str) -> str:
    """
    Performs a global search across the platform's data (CosmosDB) and APIs.
    Use this tool when the user asks a question about patients, sites, trials, or any other platform data.
    
    Args:
        query: The natural language query from the user.
    """
    result = await llm_service.process_query(query)
    return str(result)

if __name__ == "__main__":
    mcp.run()
