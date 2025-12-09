import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory._models import MemoryData
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class SearchMemoryTool(BaseTool):
    """
    Tool for searching long-term memories about the user.

    Performs semantic search over stored memories to find relevant information.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store


    @property
    def name(self) -> str:
        return "search_long_term_memory"

    @property
    def description(self) -> str:
        return """
        Performs semantic search over stored memories to find relevant information.
        TOOL USAGE RECOMMENDATION: perform search when user requests are missing some details, those details may be present in the stored memories.
        EXAMPLE: 
        user> What is the weather today?
        analysis> User want to know a forecast for today but they didn't specify location. Need to check memory storage, perhaps location is specified there.
        agent> Calling `search_long_term_memory` tool with parameter query "user home" or "user location".
        """

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Can be a question or keywords to find relevant memories"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of most relevant memories to return.",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5
                },


            },
            "required": [
                "query"
            ]
        }
        # +TODO: provide tool parameters JSON Schema:
        #  - query is string, description: "The search query. Can be a question or keywords to find relevant memories", required
        #  - top_k is integer, description: "Number of most relevant memories to return.", minimum is 1, maximum is 20, default is 5

    @staticmethod
    def to_markdown(memory: MemoryData) -> str:
        return f"""**Category**
        {memory.category}
        {f"**Topics**\n{",".join(memory.topics)}" if memory.topics else ""}      
        **Memory**
        {memory.content}
        """

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        tool_arguments: dict[str, Any] = json.loads(tool_call_params.tool_call.function.arguments)

        query = tool_arguments.get("query")
        top_k = tool_arguments.get("top_k", 5)

        relevant_memories = await self.memory_store.search_memories(
            api_key=tool_call_params.api_key,
            query=query,
            top_k=top_k
        )

        if relevant_memories:
            formatted_memories = [self.to_markdown(memory) for memory in relevant_memories]
            result = "\n\n".join(formatted_memories)
        else:
            result = "No memories found."

        tool_call_params.stage.append_content(result)

        return result
        #+TODO:
        # 1. Load arguments with `json`
        # 2. Get `query` from arguments
        # 3. Get `top_k` from arguments, default is 5
        # 4. Call `memory_store` `search_memories` (we will implement logic in `memory_store` later)
        # 5. If results are empty then set `final_result` as "No memories found.",
        #    otherwise iterate through results and collect content, category and topics (if preset) in markdown format
        # 6. Add result to stage as markdown text
        # 7. Return result
