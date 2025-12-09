import uvicorn
from app.mcp_server import mcp

def main():
    # For local development/testing, we can run the MCP server
    # The FastMCP 'run' method handles stdio/sse based on args, 
    # but for explicit control we can use uvicorn if we wanted SSE.
    # For now, let's just default to the mcp.run() which is standard.
    mcp.run()

if __name__ == "__main__":
    main()
