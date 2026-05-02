import re
from typing import List
from configs import CHUNK_SIZE, CHUNK_OVERLAP

def fixed_size_chunking(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    words = text.split(" ")
    
    overlap_int = int(CHUNK_SIZE * CHUNK_OVERLAP)
    chunks = []
    
    for i in range(0, len(words), CHUNK_SIZE - overlap_int):
        chunk_words = words[i : i + CHUNK_SIZE]
        chunks.append(" ".join(chunk_words))
        if i + CHUNK_SIZE >= len(words):
            break
            
    return chunks
