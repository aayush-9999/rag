import tiktoken
from utils.logger import get_logger

logger = get_logger(__name__)

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """
    Counts tokens in a string.
    Used before sending chunks to LLM — avoid context overflow.
    """
    try:
        enc = tiktoken.encoding_for_model(model)
        count = len(enc.encode(text))
        logger.debug(f"Token count: {count}")
        return count
    except Exception as e:
        # Fallback — rough estimate
        logger.warning(f"Tiktoken failed, using estimate: {e}")
        return len(text.split()) * 2