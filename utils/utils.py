import os
import uuid
import yaml
import hashlib
from typing import Any, List, Optional, Union, Sequence
from langchain_core.documents import Document

def load_config(file_path: str = "config.yaml") -> dict:
    """
    Loads the configuration from the YAML file.
    """
    if not os.path.exists(file_path):
        return {}
    with open(file_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    return config

def new_uuid() -> str:
    """
    Generates a new random UUID string.
    """
    return str(uuid.uuid4())

def generate_document_uuid(page_content: str) -> str:
    """
    Generate a deterministic UUID for a document based on its page content.
    """
    md5_hash = hashlib.md5(page_content.encode("utf-8")).hexdigest()
    return str(uuid.UUID(md5_hash))

def reduce_docs(
    existing: Optional[Sequence[Document]] = None,
    new: Union[Sequence[Document], Sequence[dict[str, Any]], Sequence[str], str, None] = None
) -> List[Document]:
    """
    Reduces and normalizes documents for state updates in LangGraph.
    """
    existing_list = list(existing) if existing else []
    
    if new is None:
        return existing_list
    
    if isinstance(new, str):
        if new == "delete":
            return []
        new_list = [Document(page_content=new)]
    elif isinstance(new, list):
        new_list = []
        for item in new:
            if isinstance(item, str):
                new_list.append(Document(page_content=item))
            elif isinstance(item, dict):
                content = item.get("page_content", "")
                metadata = item.get("metadata", {})
                new_list.append(Document(page_content=content, metadata=metadata))
            elif isinstance(item, Document):
                new_list.append(item)
    else:
        new_list = []

    # Merge unique documents based on page content hash
    existing_contents = {doc.page_content for doc in existing_list}
    for doc in new_list:
        if doc.page_content not in existing_contents:
            existing_list.append(doc)
            existing_contents.add(doc.page_content)

    return existing_list

# بارگذاری پیش‌فرض کانفیگ پروژه
config = load_config()