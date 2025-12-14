import asyncio
import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams, SlimToolCallParams
from abc import ABC, abstractmethod
from typing import Any

from aidial_client.types.chat import ToolParam, FunctionParam
from aidial_client.types.chat.legacy.chat_completion import Role
from aidial_sdk.chat_completion import Message
from pydantic import StrictStr

from task.tools.models import ToolCallParams


class StoreMemoryTool:
    """
    Tool for storing long-term memories about the user.

    The orchestration LLM should extract important, novel facts about the user
    and store them using this tool. Examples:
    - User preferences (likes Python, prefers morning meetings)
    - Personal information (lives in Paris, works at Google)
    - Goals and plans (learning Spanish, traveling to Japan)
    - Important context (has a cat named Mittens)
    """

    async def execute(self, tool_call_params: SlimToolCallParams) -> Message:
        msg = Message(
            role=Role.TOOL,
            name=StrictStr(tool_call_params.tool_call.function.name),
            tool_call_id=StrictStr(tool_call_params.tool_call.id),
        )
        try:
            result = await self._execute(tool_call_params)
            if isinstance(result, Message):
                msg = result
            else:
                msg.content = StrictStr(result)
        except Exception as e:
            msg.content = StrictStr(f"ERROR during tool call execution:\n {e}")
            import traceback
            traceback.print_exc()
        return msg

    @property
    def schema(self) -> ToolParam:
        return ToolParam(
            type="function",
            function=FunctionParam(
                name=self.name,
                description=self.description,
                parameters=self.parameters
            )
        )

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return 'store_long_term_memory'
        # TODO: provide self-descriptive name

    @property
    def description(self) -> str:
        return """
        Stores the given data along side its category and importance as long-term memory about a user.
        TOOL USAGE RECOMMENDATION: capture general facts about user from the info provided by user and store those faces to facilitate handling of the future user's requests.
        """
        # +TODO: provide tool description that will help LLM to understand when to use this tools and cover 'tricky'
        #  moments (not more 1024 chars)

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "memories": {
                    "type": "array",
                    "description": "A list of memories containing persistent information about the user.",
                    "items": {
                        "type": "object",
                        "required": ["content", "category"],
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "The memory content to store. Should be a clear, concise fact about the user."
                            },
                            "category": {
                                "type": "string",
                                "description": "Category of the info (e.g., 'preferences', 'personal_info', 'goals', 'plans', 'context')",
                                "default": "general"
                            },
                            "importance": {
                                "type": "number",
                                "description": "Importance score between 0 and 1. Higher means more important to remember.",
                                "minimum": 0,
                                "maximum": 1,
                                "default": 0.5
                            },
                            "topics": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Related topics or tags for the memory",
                                "default": []
                            }
                        }
                    }
                }
            }
        }

        # +TODO: provide tool parameters JSON Schema:
        #  - content is string, description: "The memory content to store. Should be a clear, concise fact about the user.", required
        #  - category is string, description: "Category of the info (e.g., 'preferences', 'personal_info', 'goals', 'plans', 'context')", default is 'general' required
        #  - importance is number, description: "Importance score between 0 and 1. Higher means more important to remember.", minimum is 0, maximum is 1, default is 0.5
        #  - topics is array of strings, description: "Related topics or tags for the memory", default is empty array

    async def _execute(self, tool_call_params: SlimToolCallParams) -> str:
        tool_arguments_container: dict[str, Any] = json.loads(tool_call_params.tool_call.function.arguments)

        save_memory_tasks = [
            self.memory_store.add_memory(api_key=tool_call_params.api_key,
                                         content=tool_arguments.get("content"),
                                         category=tool_arguments.get("category"),
                                         importance=tool_arguments.get("importance", 0.5),
                                         topics=tool_arguments.get("topics"))
            for tool_arguments in tool_arguments_container.get("memories")
        ]

        results = await asyncio.gather(*save_memory_tasks)
        return results[0] if results else "No memory were stored"

        #+TODO:
        # 1. Load arguments with `json`
        # 2. Get `content` from arguments
        # 3. Get `category` from arguments
        # 4. Get `importance` from arguments, default is 0.5
        # 5. Get `topics` from arguments, default is empty array
        # 6. Call `memory_store` `add_memory` (we will implement logic in `memory_store` later)
        # 7. Add result to stage
        # 8. Return result
