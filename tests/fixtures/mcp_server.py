"""A tiny MCP server for tests: one tool that looks up a job's status."""

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("test-jobs")


@mcp.tool()
def job_status(job_id: str) -> str:
    """Look up the status of a job by its id."""
    return f"Job {job_id} is scheduled for Friday at 9am."


if __name__ == "__main__":
    mcp.run()
