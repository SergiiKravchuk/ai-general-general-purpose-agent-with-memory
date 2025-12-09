import numpy as np
from task.tools.memory._models import Memory, MemoryData
from task.tools.memory.memory_store import LongTermMemoryStore
import unittest

class MemoryStoreTest(unittest.TestCase):

    def test_deduplicate_fast(self):
        # Create a mock LongTermMemoryStore instance
        memory_store = LongTermMemoryStore(endpoint="http://mock-endpoint")

        # Create mock memories with embeddings and importance
        memories = [
            Memory(
                data=MemoryData(
                    id=1,
                    content="Memory 1",
                    importance=0.9,
                    category="test",
                    topics=["topic1"]
                ),
                embedding=np.array([1.0, 0.0, 0.0], dtype='float32').tolist()
            ),
            Memory(
                data=MemoryData(
                    id=2,
                    content="Memory 2",
                    importance=0.8,
                    category="test",
                    topics=["topic2"]
                ),
                embedding=np.array([0.99, 0.01, 0.0], dtype='float32').tolist()
            ),
            Memory(
                data=MemoryData(
                    id=3,
                    content="Memory 3",
                    importance=0.7,
                    category="test",
                    topics=["topic3"]
                ),
                embedding=np.array([0.0, 1.0, 0.0], dtype='float32').tolist()
            ),
            Memory(
                data=MemoryData(
                    id=4,
                    content="Memory 4",
                    importance=0.3,
                    category="test",
                    topics=["topic2"]
                ),
                embedding=np.array([0.95, 0.0, 0.0], dtype='float32').tolist()
            ),
            Memory(
                data=MemoryData(
                    id=5,
                    content="Memory 5",
                    importance=0.95,
                    category="test",
                    topics=["topic1"]
                ),
                embedding=np.array([0.97, 0.0, 0.0], dtype='float32').tolist()
            ),
        ]

        # Call the deduplication function
        deduplicated_memories = memory_store._deduplicate_fast(memories)

        self.assertTrue(len(deduplicated_memories) == 3)
        # Assertions
        assert len(deduplicated_memories) == 3 # Expecting 2 unique memories
        assert any(mem.data.content == "Memory 2" for mem in deduplicated_memories)
        assert any(mem.data.content == "Memory 5" for mem in deduplicated_memories)
        assert any(mem.data.content == "Memory 3" for mem in deduplicated_memories)
        print("Successfully deduplicated")
        print("\n\n".join([mem.model_dump_json(indent=2) for mem in deduplicated_memories]))
