import os
os.environ['OMP_NUM_THREADS'] = '1'

import json
from datetime import datetime, UTC, timedelta
import numpy as np
import faiss
from aidial_client import AsyncDial
from sentence_transformers import SentenceTransformer

from task.tools.memory._models import Memory, MemoryData, MemoryCollection


class LongTermMemoryStore:
    """
    Manages long-term memory storage for users.

    Storage format: Single JSON file per user in DIAL bucket
    - File: {user_id}/long-memories.json
    - Caching: In-memory cache with conversation_id as key
    - Deduplication: O(n log n) using FAISS batch search
    """

    DEDUP_INTERVAL_HOURS = 24

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.model = SentenceTransformer(model_name_or_path="all-MiniLM-L6-v2")
        self.cache: dict[str, MemoryCollection] = {}

        # Setting single-threaded mode for faiss, for development purposes
        faiss.omp_set_num_threads(1)
        #+TODO:
        # 1. Set endpoint
        # 2. Create SentenceTransformer as model, model name is `all-MiniLM-L6-v2`
        # 3. Create cache, dict of str and MemoryCollection (it is imitation of cache, normally such cache should be set aside)
        # 4. Make `faiss.omp_set_num_threads(1)` (without this set up you won't be able to work in debug mode in `_deduplicate_fast` method


    async def _get_memory_file_path(self, dial_client: AsyncDial) -> str:
        """Get the path to the memory file in DIAL bucket."""

        bucket_with_app_home = await dial_client.my_appdata_home()
        return f"files/{bucket_with_app_home}/__long-memories/data.json"
        #+TODO:
        # 1. Get DIAL app home path
        # 2. Return string with path in such format: `files/{bucket_with_app_home}/__long-memories/data.json`
        #    The memories will persist in appdata for this agent in `__long-memories` folder and `data.json` file
        #    (You will be able to check it also in Chat UI in attachments)

    async def _load_memories(self, api_key: str) -> MemoryCollection:
        print("DEBUG: Loading memories")
        adial_client = AsyncDial(base_url=self.endpoint, api_key=api_key, api_version="2025-01-01-preview")

        memory_storage_path = await self._get_memory_file_path(adial_client)
        memory_collection = self.cache.get(memory_storage_path)

        if memory_collection:
            return memory_collection

        try:
            response = await adial_client.files.download(memory_storage_path)
            content = response.get_content().decode('utf-8')
            data = json.loads(content)
            new_memory_collection = MemoryCollection.model_validate(data)
        except Exception as e:
            print(f"Error during loading memories about user: {e}")
            import traceback
            traceback.print_exc()
            new_memory_collection = MemoryCollection()

        self.cache[memory_storage_path] = new_memory_collection

        return new_memory_collection
        #+TODO:
        # 1. Create AsyncDial client (api_version is 2025-01-01-preview)
        # 2. Get memory file path
        # 3. Check cache: cache is dict of str and MemoryCollection, for the key we will use `memory file path` to make
        #    it simple. Such key will be unique for user and will allow to access memories across different
        #    conversations and only user can access them. In case if cache is present return its MemoryCollection.
        # ---
        # Below is logic when cache is not present:
        # 4. Open try-except block:
        #   - in try:
        #       - download file content
        #       - in response get content and decode it with 'utf-8'
        #       - load content with `json`
        #       - create MemoryCollection (it is pydentic model, use `model_validate` method)
        #   - in except:
        #       - create MemoryCollection (it will have empty memories, set up time for updated_at, more detailed take
        #         a look at MemoryCollection pydentic model and it Fields)
        # 5. Return created MemoryCollection

    async def _save_memories(self, api_key: str, memories: MemoryCollection):
        """Save memories to DIAL bucket and update cache."""
        print(f"DEBUG: Saving memories: {memories.model_dump_json(indent=2)}")

        adial_client = AsyncDial(base_url=self.endpoint, api_key=api_key, api_version="2025-01-01-preview")
        memory_storage_path = await self._get_memory_file_path(adial_client)

        # Note: can be done in immutable way using `model_copy` function
        memories.updated_at = datetime.now(UTC)

        memories_json = memories.model_dump_json(exclude_none=True)
        await adial_client.files.upload(url=memory_storage_path, file=memories_json.encode(encoding="utf-8"))

        self.cache[memory_storage_path] = memories

        #+TODO:
        # 1. Create AsyncDial client
        # 2. Get memory file path
        # 3. Update `updated_at` of memories (now)
        # 4. Converts memories to json string (it's pydentic model and it have model dump json method for this). Don't
        #    make any indentations because it will make file 'bigger'. Here is the point that we store all the memories
        #    in one file and 'one memory' with its embeddings takes ~6-8Kb, we expect that there are won't be more that
        #    1000 memories but anyway for 1000 memories it will be ~6-8Mb, so, we need to make at least these small
        #    efforts to make it smaller 😉
        # 5. Put to cache (kind reminder the key is memory file path)

    async def add_memory(self, api_key: str, content: str, importance: float, category: str, topics: list[str]) -> str:
        """Add a new memory to storage."""
        print(f"DEBUG: Adding a new memory: content = {content}, importance = {importance}, category = {category}, topics = {topics}")

        memory_collection = await self._load_memories(api_key=api_key)

        content_embedding = self.model.encode([content])[0].tolist()

        new_memory = Memory(
            data=MemoryData(
                id=int(datetime.now(UTC).timestamp()),
                content=content,
                importance=importance,
                category=category,
                topics=topics
            ),
            embedding=content_embedding
        )
        memory_collection.memories.append(new_memory)

        await self._save_memories(api_key=api_key, memories=memory_collection)

        return "Successfully saved a new memory for the current user"

        #+TODO:
        # 1. Load memories
        # 2. Make embeddings for content with embedding model.
        #    Hint: provide content as list, and after encoding get first result (encode will return list) and convert it `tolist`
        # 3. Create Memory
        #    - for id use `int(datetime.now(UTC).timestamp())` it will provide time now as int, it will be super enough
        #      to avoid collisions. Also, we won't use id but we added it because maybe in future you will make enhanced
        #      version of long-term memory and after that it will be additional 'headache' to add such ids 😬
        # 4. Add to memories created memory
        # 5. Save memories (it is PUT request btw, -> https://dialx.ai/dial_api#tag/Files/operation/uploadFile)
        # 6. Return information that content has been successfully stored

    async def search_memories(self, api_key: str, query: str, top_k: int = 5) -> list[MemoryData]:
        """
        Search memories using semantic similarity.

        Returns:
            List of MemoryData objects (without embeddings)
        """
        print(f"DEBUG: Searching for a memory match: query = {query}")

        memory_collection = await self._load_memories(api_key=api_key)

        if not memory_collection.memories:
            return []

        if self._needs_deduplication(memory_collection):
            await self._deduplicate_and_save(api_key=api_key, collection=memory_collection)

        memory_embeddings = np.array([m.embedding for m in memory_collection.memories]).astype('float32')

        index = faiss.IndexFlatIP(memory_embeddings.shape[1])
        faiss.normalize_L2(memory_embeddings)
        index.add(memory_embeddings)

        query_embedding = self.model.encode(sentences=[query]).astype("float32")
        faiss.normalize_L2(query_embedding)

        k = min(top_k, len(memory_collection.memories))
        distances, indices = index.search(query_embedding, k=k)

        relevant_memories = [memory_collection.memories[idx].data for idx in indices[0]]

        return relevant_memories
        #+TODO:
        # 1. Load memories
        # 2. If they are empty return empty array
        # ---
        # 3. Check if they needs_deduplication, if yes then deduplicate_and_save (need to implements both of these methods)
        # 4. Make vector search (embeddings are part of memory)😈
        # 5. Return `top_k` MemoryData based on vector search

    @staticmethod
    def _needs_deduplication(collection: MemoryCollection) -> bool:
        """Check if deduplication is needed (>24 hours since last deduplication)."""

        current_memory_size = len(collection.memories)
        datetime_now = datetime.now(UTC)
        # TODO: fix hack
        last_deduplicated_at = collection.last_deduplicated_at if collection.last_deduplicated_at else datetime_now
        difference_in_hours = (datetime_now - last_deduplicated_at).total_seconds() / 3600

        return (current_memory_size > 10 and difference_in_hours > 24) or (
                current_memory_size > 10 and not collection.last_deduplicated_at)
        #+TODO:
        # The criteria for deduplication (collection length > 10 and >24 hours since last deduplication) or
        # (collection length > 10 last deduplication is None)

    async def _deduplicate_and_save(self, api_key: str, collection: MemoryCollection) -> MemoryCollection:
        """
        Deduplicate memories synchronously and save the result.
        Returns the updated collection.
        """
        if self._needs_deduplication(collection):
            deduplicated_memories = self._deduplicate_fast(collection.memories)
            collection.memories = deduplicated_memories
            collection.last_deduplicated_at = datetime.now(UTC)

            await self._save_memories(api_key=api_key, memories=collection)
        return collection
        #+TODO:
        # 1. Make fast deduplication (need to implement)
        # 2. Update last_deduplicated_at as now
        # 3. Save deduplicated memories
        # 4. Return deduplicated collection

    def _deduplicate_fast(self, memories: list[Memory]) -> list[Memory]:
        """
        Fast deduplication using FAISS batch search with cosine similarity.

        Strategy:
        - Find k nearest neighbors for each memory using cosine similarity
        - Mark duplicates based on similarity threshold (cosine similarity > 0.75)
        - Keep memory with higher importance
        """

        memory_embeddings = np.array([m.embedding for m in memories]).astype('float32')
        faiss.normalize_L2(memory_embeddings)

        dimensions = memory_embeddings.shape[1]  # Dimension of memory embeddings
        storage_index = faiss.IndexFlatIP(dimensions)
        storage_index.add(memory_embeddings)

        distance_matrix, index_matrix = storage_index.search(memory_embeddings, k=3)

        processed_indices = []
        deduplicated = []
        for index, memory in enumerate(memories):
            if index in processed_indices:
                continue

            relevant_indexes = [
                index_matrix[index][distance_index]
                for distance_index, distance in enumerate(distance_matrix[index])
                if distance > 0.75 and index_matrix[index][distance_index] not in processed_indices
            ]
            duplicates: list[Memory] = [
                memories[memory_index]
                for memory_index in relevant_indexes
            ]
            duplicate_to_keep = max(duplicates, default=memory, key=lambda duplicate: duplicate.data.importance)
            if duplicate_to_keep:
                deduplicated.append(duplicate_to_keep)
            processed_indices.extend([index, *relevant_indexes])

        print(f"DEBUG: Deduplicated memories from {len(memories)} to {len(deduplicated)}({len(memories)-len(deduplicated)})")

        return deduplicated
        #+TODO:
        # This is the hard part 🔥🔥🔥
        # You need to deduplicate memories, duplicates are the memories that have 75% similarity.
        # Among duplicates remember about `importance`, most important have more priorities to survive
        # It must be fast, it is possible to do for O(n log n), probably you can find faster way (share with community if do 😉)
        # Return deduplicated memories

    async def delete_all_memories(self, api_key: str, ) -> str:
        """
        Delete all memories for the user.

        Removes the memory file from DIAL bucket and clears the cache
        for the current conversation.
        """
        print(f"DEBUG: Deleting all available memories")

        adial_client = AsyncDial(base_url=self.endpoint, api_key=api_key, api_version="2025-01-01-preview")
        memory_storage_path = await self._get_memory_file_path(adial_client)

        try:
            await adial_client.files.delete(url=memory_storage_path)
            self.cache = {}
        except Exception as e:
            print(f"Error during deleting all memory data: {e}")
            return "Error during deleting all memory data. Try again later, if issue persist contact system administrator"

        return "Successfully removed all memories for the current user"
        #+TODO:
        # 1. Create AsyncDial client
        # 2. Get memory file path
        # 3. Delete file
        # 4. Return info about successful memory deletion
