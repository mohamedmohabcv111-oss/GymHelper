import json
import time

from dotenv import load_dotenv

from agent.rag import INDEX, embed, load_markdown_chunks


def main():
    """Embed knowledge/*.md sections and save data/index.json."""
    load_dotenv()
    chunks = []
    for item in load_markdown_chunks():
        item["vector"] = embed(f"title: {item['title']} | text: {item['text']}")
        chunks.append(item)
        time.sleep(2)  # Stay under free-tier per-minute embedding limits.

    INDEX.parent.mkdir(exist_ok=True)
    INDEX.write_text(json.dumps(chunks), encoding="utf-8")
    print(f"Indexed {len(chunks)} chunks")


if __name__ == "__main__":
    main()

