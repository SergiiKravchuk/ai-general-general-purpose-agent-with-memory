import asyncio
import json
from typing import Any

from aidial_client import AsyncDial
from aidial_client.types.chat.legacy.chat_completion import CustomContent, ToolCall
from aidial_sdk.chat_completion import Message, Role, Choice, Request, Response

from task.prompts import SYSTEM_PROMPT_MEMORY_CAPTURE
from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.memory.memory_store_tool import StoreMemoryTool
from task.tools.models import ToolCallParams, SlimToolCallParams
from task.utils.constants import TOOL_CALL_HISTORY_KEY
from task.utils.history import unpack_messages
from task.utils.stage import StageProcessor


class GeneralPurposeAgent:

    def __init__(
            self,
            endpoint: str,
            system_prompt: str,
            tools: list[BaseTool],
            memory_store: LongTermMemoryStore  # TODO: remove tmp parameter
    ):
        self.endpoint = endpoint
        self.system_prompt = system_prompt
        self.tools = tools
        self._tools_dict: dict[str, BaseTool] = {
            tool.name: tool
            for tool in tools
        }
        self.state = {
            TOOL_CALL_HISTORY_KEY: []
        }
        self.memory_store = memory_store

    @staticmethod
    def find_last_user_message(conversation: list[Message]) -> Message | None:
        for message in conversation[::-1]:
            if message.role == Role.USER:
                return message

        return None


    # TODO: consider moving this to a separate, standalone class
    async def update_user_storage(self, api_key: str, deployment_name: str, user_message: Message, assistant: Message):
        print(f"Updating user info with user_message={user_message}, assistant_message={assistant}")

        client: AsyncDial = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version='2025-01-01-preview'
        )

        system_message: Message = Message(
            role=Role.SYSTEM,
            content=SYSTEM_PROMPT_MEMORY_CAPTURE
        )

        unpacked_messages = [
            {
                "role": message.role,
                "content": message.content
            }
            for message in [system_message, user_message, assistant]
        ]

        tool = StoreMemoryTool(memory_store=self.memory_store)
        response = await client.chat.completions.create(
            messages=unpacked_messages,
            tools=[tool.schema],
            stream=False,
            deployment_name=deployment_name,
        )

        choice = response.choices[0]
        if choice.message.content and choice.message.content == "No info for memories found":
            print("No new info for memories found")
            return choice.message.content
        if choice.message.tool_calls:
            print("Got new info for memories")
            tool_call = choice.message.tool_calls[0]
            await self._process_memory_tool_call_(tool, tool_call=ToolCall.validate(tool_call), api_key=api_key)

    async def _process_memory_tool_call_(self, tool: StoreMemoryTool, tool_call: ToolCall, api_key: str):
        if tool_call.function.name != tool.name:
            print(f"DEBUG: Unknown tool {tool_call.function.name}:\n{tool_call.model_dump_json(indent=2)}")
            return

        await tool.execute(SlimToolCallParams(tool_call=tool_call, api_key=api_key))

    async def handle_request(self, deployment_name: str, choice: Choice,
                             request: Request, response: Response) -> Message:
        latest_user_message = self.find_last_user_message(request.messages)
        latest_assistant_message = await self.handle_request_internal(
            deployment_name=deployment_name,
            choice=choice,
            request=request,
            response=response)

        await self.update_user_storage(
            api_key=request.api_key,
            deployment_name=deployment_name,
            user_message=latest_user_message,
            assistant=latest_assistant_message)

        return latest_assistant_message

    async def handle_request_internal(
            self, deployment_name: str, choice: Choice, request: Request, response: Response) -> Message:
        api_key = request.api_key

        client: AsyncDial = AsyncDial(
            base_url=self.endpoint,
            api_key=api_key,
            api_version='2025-01-01-preview'
        )

        chunks = await client.chat.completions.create(
            messages=await self._prepare_messages(request.messages, api_key=api_key),
            tools=[tool.schema for tool in self.tools],
            stream=True,
            deployment_name=deployment_name,
        )

        tool_call_index_map = {}
        content = ''
        custom_content: CustomContent = CustomContent(attachments=[])
        async for chunk in chunks:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    choice.append_content(delta.content)
                    content += delta.content

                if delta.tool_calls:
                    for tool_call_delta in delta.tool_calls:
                        if tool_call_delta.id:
                            tool_call_index_map[tool_call_delta.index] = tool_call_delta
                        else:
                            tool_call = tool_call_index_map[tool_call_delta.index]
                            if tool_call_delta.function:
                                argument_chunk = tool_call_delta.function.arguments or ''
                                tool_call.function.arguments += argument_chunk

        assistant_message = Message(
            role=Role.ASSISTANT,
            content=content,
            custom_content=custom_content,
            tool_calls=[ToolCall.validate(tool_call) for tool_call in tool_call_index_map.values()]
        )

        if assistant_message.tool_calls:
            tasks = [
                self._process_tool_call(
                    tool_call=tool_call,
                    choice=choice,
                    api_key=api_key,
                    conversation_id=request.headers['x-conversation-id']
                )
                for tool_call in assistant_message.tool_calls
            ]
            tool_messages = await asyncio.gather(*tasks)

            self.state[TOOL_CALL_HISTORY_KEY].append(assistant_message.dict(exclude_none=True))
            self.state[TOOL_CALL_HISTORY_KEY].extend(tool_messages)

            return await self.handle_request_internal(
                deployment_name=deployment_name,
                choice=choice,
                request=request,
                response=response
            )

        choice.set_state(self.state)

        return assistant_message

    # TODO: check the current solution is correct
    async def _prepare_system_prompt(self, api_key: str):
        memories_about_user = await self.memory_store.load_memories(api_key=api_key)

        if memories_about_user.memories:
            formatted_memories = "\n".join([memo.data.content for memo in memories_about_user.memories]) # TODO: sort by importance OR consider highlighting important memories
        else:
            formatted_memories = "<EMPTY>"
        print(f"formatted_memories={formatted_memories}")

        return {
                "role": Role.SYSTEM.value,
                "content": self.system_prompt.format(USER_INFO=formatted_memories)
            }

    async def _prepare_messages(self, messages: list[Message], api_key: str) -> list[dict[str, Any]]:
        unpacked_messages = unpack_messages(messages, self.state[TOOL_CALL_HISTORY_KEY])
        unpacked_messages.insert(
            0,
            await self._prepare_system_prompt(api_key=api_key)
        )

        print("\nHistory:")
        for msg in unpacked_messages:
            print(f"     {json.dumps(msg)}")

        print(f"{'-' * 100}\n")

        return unpacked_messages

    async def _process_tool_call(self, tool_call: ToolCall, choice: Choice, api_key: str, conversation_id: str) -> dict[
        str, Any]:
        tool_name = tool_call.function.name
        stage = StageProcessor.open_stage(
            choice,
            tool_name
        )

        tool = self._tools_dict[tool_name]

        if tool.show_in_stage:
            stage.append_content("## Request arguments: \n")
            stage.append_content(
                f"```json\n\r{json.dumps(json.loads(tool_call.function.arguments), indent=2)}\n\r```\n\r")
            stage.append_content("## Response: \n")

        tool_message = await tool.execute(
            ToolCallParams(
                tool_call=tool_call,
                stage=stage,
                choice=choice,
                api_key=api_key,
                conversation_id=conversation_id
            )
        )

        StageProcessor.close_stage_safely(stage)

        return tool_message.dict(exclude_none=True)
