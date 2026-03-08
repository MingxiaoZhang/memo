"""Debug script to test ChromaDB directly"""
import asyncio
from pathlib import Path
from selective_forgetting import SelectiveForgettingAgent, Settings

async def main():
    print("Creating agent...")
    settings = Settings(
        llm_provider="ollama",
        llm_model="llama3.1",
        chroma_persist_dir="/tmp/debug_chroma"
    )

    agent = SelectiveForgettingAgent(settings=settings)
    print(f"Agent created, ChromaDB at: {settings.chroma_persist_dir}")

    print("\nInserting 10 memories...")
    for i in range(10):
        print(f"  Inserting memory {i}...")
        memory_id = await agent.remember(f"Memory number {i}")
        print(f"    -> ID: {memory_id[:8]}")

    print("\nCounting memories...")
    count = agent.store.count_memories()
    print(f"Total memories: {count}")

    print("\nQuerying memories...")
    results = await agent.recall("Memory number", top_k=5)
    print(f"Found {len(results)} results")

    print("\nTest completed successfully!")

    # Try cleanup
    print("\nTrying cleanup...")
    try:
        agent.store.client.delete_collection(name=agent.store.collection_name)
        print("Cleanup successful")
    except Exception as e:
        print(f"Cleanup failed: {e}")

if __name__ == "__main__":
    asyncio.run(main())
