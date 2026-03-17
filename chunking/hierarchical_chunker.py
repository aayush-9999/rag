from utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# HIERARCHICAL CHUNKER
# Takes raw chunks from parsers
# Builds parent → child relationships
# Enables small-to-big retrieval later
# ============================================================
def build_hierarchy(chunks: list[dict]) -> list[dict]:
    """
    Main entry point.
    Takes flat list of chunks from any parser.
    Returns same chunks with parent_chunk_id assigned.
    Builds: heading → text/table/image parent-child tree.
    """
    if not chunks:
        return []

    logger.info(f"Building hierarchy for {len(chunks)} chunks")

    # Step 1 — assign unique IDs to every chunk
    chunks = _assign_ids(chunks)

    # Step 2 — build parent child relationships
    chunks = _assign_parents(chunks)

    # Step 3 — build parent summary chunks
    chunks = _build_parent_chunks(chunks)

    logger.info(f"Hierarchy built — total chunks: {len(chunks)}")
    return chunks


# ============================================================
# STEP 1 — ASSIGN IDS
# ============================================================
def _assign_ids(chunks: list[dict]) -> list[dict]:
    """
    Assigns unique chunk_id to every chunk.
    Format: {file_hash}_{chunk_index}
    """
    for chunk in chunks:
        file_hash = chunk.get("file_hash", "unknown")[:8]
        chunk_index = chunk.get("chunk_index", 0)
        chunk["chunk_id"] = f"{file_hash}_{chunk_index}"

    logger.debug(f"Assigned IDs to {len(chunks)} chunks")
    return chunks


# ============================================================
# STEP 2 — ASSIGN PARENTS
# ============================================================
def _assign_parents(chunks: list[dict]) -> list[dict]:
    """
    Walks chunks in order.
    Each text/table/image chunk gets assigned
    the most recent heading chunk as its parent.

    Hierarchy logic:
    H1 heading    → parent = None (top level)
    H2 heading    → parent = nearest H1
    H3 heading    → parent = nearest H2
    text/table    → parent = nearest heading (any level)
    image         → parent = nearest heading (any level)
    """
    current_h1_id = None
    current_h2_id = None
    current_h3_id = None
    last_heading_id = None

    for chunk in chunks:
        chunk_type = chunk.get("chunk_type")
        chunk_id = chunk.get("chunk_id")

        if chunk_type == "heading":
            h1 = chunk.get("section_h1")
            h2 = chunk.get("section_h2")
            h3 = chunk.get("section_h3")

            # Determine heading level
            if h1 and not h2 and not h3:
                # H1 level heading
                chunk["parent_chunk_id"] = None
                current_h1_id = chunk_id
                current_h2_id = None
                current_h3_id = None
                last_heading_id = chunk_id

            elif h2 and not h3:
                # H2 level heading
                chunk["parent_chunk_id"] = current_h1_id
                current_h2_id = chunk_id
                current_h3_id = None
                last_heading_id = chunk_id

            elif h3:
                # H3 level heading
                chunk["parent_chunk_id"] = current_h2_id or current_h1_id
                current_h3_id = chunk_id
                last_heading_id = chunk_id

        else:
            # text / table / image
            # parent = most specific heading available
            chunk["parent_chunk_id"] = (
                current_h3_id or
                current_h2_id or
                current_h1_id or
                last_heading_id
            )

    logger.debug("Parent IDs assigned to all chunks")
    return chunks


# ============================================================
# STEP 3 — BUILD PARENT SUMMARY CHUNKS
# ============================================================
def _build_parent_chunks(chunks: list[dict]) -> list[dict]:
    """
    For each heading chunk — builds a parent summary chunk.
    Parent chunk = heading text + first 3 child chunk contents merged.
    Stored alongside children in Qdrant.

    Why:
    Small chunk retrieved → fetch parent → LLM gets full context
    This is the small-to-big retrieval pattern.
    """
    # Group children by parent_chunk_id
    parent_map: dict[str, list[dict]] = {}

    for chunk in chunks:
        parent_id = chunk.get("parent_chunk_id")
        if parent_id:
            if parent_id not in parent_map:
                parent_map[parent_id] = []
            parent_map[parent_id].append(chunk)

    # Build parent summary chunks
    new_parent_chunks = []

    for chunk in chunks:
        if chunk.get("chunk_type") != "heading":
            continue

        chunk_id = chunk.get("chunk_id")
        children = parent_map.get(chunk_id, [])

        if not children:
            continue

        # Merge heading + first 3 children into parent summary
        parent_content_parts = [chunk.get("content", "")]

        for child in children[:3]:
            child_content = child.get("content", "")
            if child_content and child_content != "[IMAGE]":
                parent_content_parts.append(child_content)

        parent_content = "\n\n".join(parent_content_parts)

        # Build parent chunk
        parent_chunk = {
            **chunk,                          # inherit all metadata from heading
            "chunk_id":       f"{chunk_id}_parent",
            "chunk_type":     "parent",
            "content":        parent_content,
            "is_parent":      True,
            "child_count":    len(children),
            "child_ids":      [c["chunk_id"] for c in children],
            "parent_chunk_id": chunk.get("parent_chunk_id"),
        }

        new_parent_chunks.append(parent_chunk)

    # Add parent chunks to main list
    chunks.extend(new_parent_chunks)
    logger.info(f"Built {len(new_parent_chunks)} parent summary chunks")

    return chunks


# ============================================================
# UTILITY — get children of a chunk
# ============================================================
def get_children(
    chunk_id: str,
    all_chunks: list[dict]
) -> list[dict]:
    """
    Returns all direct children of a given chunk_id.
    Used by small-to-big retrieval in retrieval layer.
    """
    return [
        c for c in all_chunks
        if c.get("parent_chunk_id") == chunk_id
    ]


# ============================================================
# UTILITY — get full lineage of a chunk
# ============================================================
def get_lineage(
    chunk: dict,
    all_chunks: list[dict]
) -> dict:
    """
    Returns full lineage of a chunk.
    Useful for building citation string:
    "Financial Overview > Revenue Analysis > Q3 Breakdown"
    """
    chunk_map = {c["chunk_id"]: c for c in all_chunks}

    lineage = {
        "section_h1": chunk.get("section_h1"),
        "section_h2": chunk.get("section_h2"),
        "section_h3": chunk.get("section_h3"),
        "parent":     None
    }

    parent_id = chunk.get("parent_chunk_id")
    if parent_id and parent_id in chunk_map:
        parent = chunk_map[parent_id]
        lineage["parent"] = {
            "chunk_id": parent_id,
            "content":  parent.get("content", "")[:100]
        }

    return lineage


# ============================================================
# UTILITY — format citation from chunk
# ============================================================
def format_citation(chunk: dict) -> str:
    """
    Builds human readable citation string from chunk metadata.
    Used in frontend to display sources.

    Example output:
    "annual_report.pdf > Financial Overview > Revenue Analysis | Page 12"
    """
    parts = []

    file_name = chunk.get("file_name", "Unknown file")
    parts.append(file_name)

    h1 = chunk.get("section_h1")
    h2 = chunk.get("section_h2")
    h3 = chunk.get("section_h3")

    if h1:
        parts.append(h1)
    if h2:
        parts.append(h2)
    if h3:
        parts.append(h3)

    citation = " > ".join(parts)

    page = chunk.get("page_number")
    if page:
        citation += f" | Page {page}"

    chunk_type = chunk.get("chunk_type", "")
    if chunk_type in ("table", "image"):
        citation += f" [{chunk_type.upper()}]"

    return citation
# ```

# ---

# ## Key Things to Understand
# ```
# _assign_ids()           →  every chunk gets unique ID
#                            format: {file_hash}_{index}
#                            file_hash ensures no collision across files

# _assign_parents()       →  walks chunks in document order
#                            heading seen? update current heading tracker
#                            text/table/image? assign nearest heading as parent
#                            this is what makes "what is under what" work

# _build_parent_chunks()  →  creates summary chunks for each heading
#                            heading + first 3 children merged
#                            stored in Qdrant as "parent" type chunk
#                            small-to-big retrieval fetches these

# format_citation()       →  builds the reference string shown in UI
#                            "annual_report.pdf > Revenue > Q3 | Page 12"
#                            called by frontend citation_card component

# get_lineage()           →  full ancestry of any chunk
#                            used when you need to show full path
#                            from document root to specific chunk
# ```

# ---

# ## What the Chunk Tree Looks Like
# ```
# H1: Financial Overview              (parent=None)
# ├── H2: Revenue Analysis            (parent=H1)
# │   ├── H3: Q3 Breakdown            (parent=H2)
# │   │   ├── text chunk              (parent=H3)
# │   │   ├── table chunk             (parent=H3)
# │   │   └── parent_chunk of H3     (summary of H3 + children)
# │   └── parent_chunk of H2         (summary of H2 + children)
# └── parent_chunk of H1             (summary of H1 + children)