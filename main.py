import logging
import os
import warnings
from typing import Any, Optional

import gradio as gr
import requests
from datasets import load_dataset

# Haystack imports
from haystack import Document, Pipeline
from haystack.utils import Secret
from haystack.components.builders import PromptBuilder
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.generators import OpenAIGenerator
from haystack.components.joiners import DocumentJoiner
from haystack.components.rankers import TransformersSimilarityRanker
from haystack.components.retrievers.in_memory import (
    InMemoryBM25Retriever,
    InMemoryEmbeddingRetriever,
)
from haystack.document_stores.in_memory import InMemoryDocumentStore

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# Configure logging for better debugging and monitoring
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# =============================================================================
# Configuration Constants
# =============================================================================

# Ollama API configuration (OpenAI-compatible endpoint)
OLLAMA_BASE_URL: str = "http://localhost:11434"
OLLAMA_API_BASE: str = f"{OLLAMA_BASE_URL}/v1"
OLLAMA_TAGS_ENDPOINT: str = f"{OLLAMA_BASE_URL}/api/tags"

# Model configurations
EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"

# Default retrieval parameters
DEFAULT_BM25_TOP_K: int = 10
DEFAULT_VECTOR_TOP_K: int = 10
DEFAULT_FUSION_TOP_K: int = 15
DEFAULT_RERANK_TOP_K: int = 5

# HuggingFace dataset configuration
DATASET_NAME: str = "bilgeyucel/seven-wonders"

# Example prompts for the Gradio interface
EXAMPLE_PROMPTS: list[str] = [
    "What is the Great Pyramid of Giza?",
    "Tell me about the Hanging Gardens of Babylon.",
    "What happened to the Colossus of Rhodes?",
    "Describe the Lighthouse of Alexandria.",
    "Who built the Mausoleum at Halicarnassus?",
    "What is special about the Temple of Artemis?",
    "Tell me about the Status of Zeus at Olympia.",
]

# RAG prompt template
RAG_PROMPT_TEMPLATE: str = """You are a helpful assistant that answers questions based on the provided context.
Use the following context to answer the question accurately and comprehensively.
If the answer cannot be found in the context, say so clearly.

Context:
{% for doc in documents %}
[{{ loop.index }}] {{ doc.meta.get('title', 'Document') }}:
{{ doc.content }}

{% endfor %}

Question: {{ query }}

Answer:"""

# HyDE prompt template for generating hypothetical documents
HYDE_PROMPT_TEMPLATE: str = """You are a helpful assistant. Please write a detailed, informative passage that would directly answer the following question.
Write as if you are writing an encycylopedia entry for factual document.
Do not include any preamble or meta-commentary, just write the content directly.
Keep it concise (2-4 sentences).

Question: {{ query }}

Answer:"""

# =============================================================================
# Data Validation Functions
# =============================================================================


def validate_positive_integer(value: int, name: str, min_val: int = 1) -> int:
    """
    Validate that a value is a positive integer above a minimum threshold.

    Args:
        value: The integer value to validate.
        name: The name of the parameter for error messages.
        min_val: The minimum acceptable value (default: 1).

    Returns:
        The validated integer value.

    Raises:
        ValueError: If the value is not a positive integer or below minimum.
        TypeError: If the value is not an integer.
    """
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < min_val:
        raise ValueError(f"{name} must be at least {min_val}, got {value}")
    return value


def validate_string_not_empty(value: str, name: str) -> str:
    """
    Validate that a string is not empty or whitespace-only.

    Args:
        value: The string value to validate.
        name: The name of the parameter for error messages.

    Returns:
        The validated and stripped string.

    Raises:
        ValueError: If the string is empty or whitespace-only.
        TypeError: If the value is not a string.
    """
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} cannot be empty or whitespace-only")
    return stripped


def validate_temperature(value: float, name: str = "temperature") -> float:
    """
    Validate that temperature is within valid range [0.0, 2.0].

    Args:
        value: The temperature value to validate.
        name: The name of the parameter for error messages.

    Returns:
        The validated temperature value.

    Raises:
        ValueError: If the temperature is outside valid range.
        TypeError: If the value is not a number.
    """
    if not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not 0.0 <= value <= 2.0:
        raise ValueError(f"{name} must be between 0.0 and 2.0, got {value}")
    return float(value)


def validate_documents(
    documents: list[Document], name: str = "documents"
) -> list[Document]:
    """
    Validate that documents list is not empty and contains valid Document objects.

    Args:
        documents: List of Haystack Document objects.
        name: The name of the parameter for error messages.

    Returns:
        The validated list of documents.

    Raises:
        ValueError: If the list is empty.
        TypeError: If items are not Document objects.
    """
    if not isinstance(documents, list):
        raise TypeError(f"{name} must be a list, got {type(documents).__name__}")
    if not documents:
        raise ValueError(f"{name} cannot be empty")
    for i, doc in enumerate(documents):
        if not isinstance(doc, Document):
            raise TypeError(f"{name}[{i}] must be a Document, got {type(doc).__name__}")
    return documents


# =============================================================================
# Ollama Model Discovery Functions
# =============================================================================


def get_available_ollama_models() -> list[str]:
    """
    Fetch the list of available models from the local Ollama instance.

    Returns:
        A list of model names available in Ollama.

    """
    try:
        # Send GET request to Ollama tags endpoint
        response = requests.get(OLLAMA_TAGS_ENDPOINT, timeout=10)
        response.raise_for_status()
        models_data = response.json()

        # Extract model names from the response
        models = [model["name"] for model in models_data.get("models", [])]
        logger.info(f"Found {len(models)} Ollama models: {models}")
        return models

    except requests.exceptions.ConnectionError:
        logger.error(
            f"Failed to connect to Ollama. Ensure Ollama is running at {OLLAMA_BASE_URL}"
        )
        return []

    except requests.exceptions.Timeout:
        logger.error("Timeout whilte connecting to Ollama")
        return []

    except (KeyError, TypeError) as e:
        logger.error(f"Error parsing Ollama response: {e}")
        return []


# =============================================================================
# Dataset Loading Functions
# =============================================================================


def load_seven_wonders_dataset() -> list[Document]:
    """
    Load the Seven Wonders dataset from HuggingFace.

    Returns:
        A list of Haystack Document objects containing the dataset content.

    Raises:
        RuntimeError: If the dataset failst o load.
    """
    try:
        logger.info(f"Loading dataset: {DATASET_NAME}")
        dataset = load_dataset(DATASET_NAME, split="train")

        documents = []
        for idx, item in enumerate(dataset):
            # Extract content from the dataset item
            content = item.get("content", "") or item.get("text", "")
            title = item.get("title", f"Document {idx}")
            url = item.get("url", "")

            # Only add non-empty documents
            if content and isinstance(content, str) and content.strip():
                doc = Document(
                    content=content,
                    meta={
                        "title": title,
                        "url": url,
                        "source": "seven-wonders",
                        "index": idx,
                    },
                )
                documents.append(doc)

        logger.info(f"Loaded {len(documents)} documents from the dataset")
        return documents

    except Exception as e:
        error_msg = f"Failed to load dataset {DATASET_NAME}: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


# =============================================================================
# Document Store and Indexing Functions
# =============================================================================


def create_document_store_with_embeddings(
    documents: list[Document],
    embedding_model: str = EMBEDDING_MODEL_NAME,
) -> InMemoryDocumentStore:
    """
    Create an InMemory document store and index documents with embeddings.

    Args:
        documents: List of Haystack Documents to index.
        embedding_model: Name of the embedding model to use.

    Returns:
        InMemoryDocumentStore with embedded documents.

    Raises:
        RuntimeError: If document store creation or indexing fails.
    """
    documents = validate_documents(documents)

    try:
        logger.info("Creating InMemory document store...")
        document_store = InMemoryDocumentStore()

        logger.info(f"Generating embeddings using {embedding_model}...")
        # Create document embedder using SentenceTransformers
        doc_embedder = SentenceTransformersDocumentEmbedder(
            model=embedding_model,
            progress_bar=True,
        )
        # Warm up the embedder (load model)
        doc_embedder.warm_up()

        # Generate embeddings for all documents
        embedded_doc_result = doc_embedder.run(documents=documents)
        embedded_docs = embedded_doc_result["documents"]

        # Write embedded documents to the store
        logger.info("Indexing documents...")
        document_store.write_documents(embedded_docs)

        logger.info(f"Indexed {document_store.count_documents()} documents")
        return document_store

    except Exception as e:
        error_msg = f"Failed to create document store: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


# =============================================================================
# Haystack Pipeline Creation Functions
# =============================================================================


def create_text_embedder(
    embedding_model: str = EMBEDDING_MODEL_NAME,
) -> SentenceTransformersTextEmbedder:
    """
    Create a text embedder for query embedding.

    Args:
        embedding_model: Name of the embedding model to use.

    Returns:
        Initializing SentenceTransformersTextEmbedder.
    """
    logger.info(f"Creating text embedder with {embedding_model}...")
    text_embedder = SentenceTransformersTextEmbedder(
        model=embedding_model,
        progress_bar=False,
    )
    text_embedder.warm_up()
    return text_embedder


def create_hybrid_retrieval_pipeline(
    document_store: InMemoryDocumentStore,
    text_embedder: SentenceTransformersTextEmbedder,
    vector_top_k: int = DEFAULT_VECTOR_TOP_K,
    bm25_top_k: int = DEFAULT_BM25_TOP_K,
    fusion_top_k: int = DEFAULT_FUSION_TOP_K,
) -> Pipeline:
    """
    Create a hybrid retrieval pipeline combining vector search and BM25.

    Args:
        document_store: The document store to retrieve from.
        text_embedder: Pre-warmed text embedder for query embedding.
        vector_top_k: Number of documents to retrieve from vector search.
        bm25_top_k: Number of documents to retrieve from BM25.
        fusion_top_k: Number of documents to return after fusion.

    Returns:
        Configured hybrid retrieval Pipeline.

    Raises:
        RuntimeError: If pipeline creation fails.
    """
    try:
        logger.info("Building hybrid retrieval pipeline...")

        pipeline = Pipeline()

        # Vector retriever (semantic search)
        embedding_retriever = InMemoryEmbeddingRetriever(
            document_store=document_store,
            top_k=vector_top_k,
        )

        # BM25 retriever (keyword search)
        bm25_retriever = InMemoryBM25Retriever(
            document_store=document_store,
            top_k=bm25_top_k,
        )

        # Document joiner with Reciprocal Rank Fusion
        document_joiner = DocumentJoiner(
            join_mode="reciprocal_rank_fusion",
            top_k=fusion_top_k,
        )

        # Add components to pipeline
        pipeline.add_component("text_embedder", text_embedder)
        pipeline.add_component("embedding_retriever", embedding_retriever)
        pipeline.add_component("bm25_retriever", bm25_retriever)
        pipeline.add_component("document_joiner", document_joiner)

        # Connect components
        pipeline.connect(
            "text_embedder.embedding", "embedding_retriever.query_embedding"
        )

        pipeline.connect("embedding_retriever.documents", "document_joiner.documents")
        pipeline.connect("bm25_retriever.documents", "document_joiner.documents")

        logger.info("Hybrid retrieval pipeline created successfully")
        return pipeline

    except Exception as e:
        error_msg = f"Failed to create hybrid retrieval pipeline: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


def create_reranker(
    reranker_model: str = RERANKER_MODEL_NAME,
    top_k: int = DEFAULT_RERANK_TOP_K,
) -> TransformersSimilarityRanker:
    """
    Create a reranker using TransformersSimilarityRanker.

    Args:
        reranker_model: Name of the reranker model to use.
        top_k: Number of top documents to return after reranking.

    Returns:
        Initialized TransformersSimilarityRanker.
    """
    logger.info(f"Creating reranker with {reranker_model}...")
    reranker = TransformersSimilarityRanker(
        model=reranker_model,
        top_k=top_k,
    )
    reranker.warm_up()
    return reranker


def create_hyde_generator(
    model: str,
    temperature: float = 0.3,
) -> tuple[PromptBuilder, OpenAIGenerator]:
    """
    Create components for HyDE (Hypothetical Document Embeddings) generation.

    Args:
        model: Ollama model name to use for generation.
        temperature: Generation temperature (lower = more focused).

    Returns:
        Tuple of (PromptBuilder, OpenAIGenerator) for HyDE.
    """
    logger.info("Creating HyDE generator components...")

    # Prompt builder for HyDE
    hyde_prompt_builder = PromptBuilder(template=HYDE_PROMPT_TEMPLATE)

    # Generator using Ollama's OpenAI-compatible API
    hyde_generator = OpenAIGenerator(
        api_key=Secret.from_token("ollama"),
        model=model,
        api_base_url=OLLAMA_API_BASE,
        generation_kwargs={
            "temperature": temperature,
            "max_tokens": 256,
        },
    )

    return hyde_prompt_builder, hyde_generator


def create_rag_generator(
    model: str,
    temperature: float = 0.7,
    max_tokens: int = 1024,
) -> tuple[PromptBuilder, OpenAIGenerator]:
    """
    Create components for RAG answer generation.

    Args:
        model: Ollama model name to use for generation.
        temperature: Generation temperature.
        max_tokens: Maximum tokens to generate.

    Returns:
        Tuple of (PromptBuilder, OpenAIGenerator) for RAG.
    """
    logger.info("Creating RAG generator components...")

    # Prompt builder for RAG
    rag_prompt_builder = PromptBuilder(template=RAG_PROMPT_TEMPLATE)

    # Generator using Ollama's OpenAI-compatible API
    rag_generator = OpenAIGenerator(
        api_key=Secret.from_token("ollama"),
        model=model,
        api_base_url=OLLAMA_API_BASE,
        generation_kwargs={
            "temperature": temperature,
            "max_tokens": max_tokens,
        },
    )

    return rag_prompt_builder, rag_generator


# =============================================================================
# RAG Query Execution Functions
# =============================================================================


def run_hybrid_retrieval(
    query: str,
    retrieval_pipeline: Pipeline,
) -> list[Document]:
    """
    Run hybrid retrieval (Vector + BM25 with RRF) for a query.

    Args:
        query: The search query.
        retrieval_pipeline: The hybrid retrieval pipeline.

    Returns:
        List of retrieved and fused documents.

    Raises:
        RuntimeError: If retrieval fails.
    """
    query = validate_string_not_empty(query, "query")

    try:
        logger.info(f"Running hybrid retrieval for: {query[:50]}...")

        # Run the pipeline with the query
        result = retrieval_pipeline.run(
            {
                "text_embedder": {"text": query},
                "bm25_retriever": {"query": query},
            }
        )

        # Extract fused documents from document joiner
        documents = result["document_joiner"]["documents"]
        logger.info(f"Hybrid retrieval returned {len(documents)} documents")

        return documents

    except Exception as e:
        error_msg = f"Hybrid retrieval failed: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


def run_reranking(
    query: str,
    documents: list[Document],
    reranker: TransformersSimilarityRanker,
) -> list[Document]:
    """
    Run reranking on retrieved documents.

    Args:
        query: The search query.
        documents: List of retrieved documents.
        reranker: The TransformersSimilarityRanker instance.

    Returns:
        List of reranked documents.

    Raises:
        RuntimeError: If reranking fails
    """
    if not documents:
        return []

    query = validate_string_not_empty(query, "query")

    try:
        logger.info(f"Reranking {len(documents)} documents...")

        result = reranker.run(query=query, documents=documents)
        reranked_docs = result["documents"]

        logger.info(f"Reranking returned {len(reranked_docs)} documents")
        return reranked_docs

    except Exception as e:
        error_msg = f"Reranking failed: {e}"
        logger.error(error_msg)
        # Return original documents if reranking fails
        logger.warning("Falling back to original documents")
        return documents


def generate_hypothetical_document(
    query: str,
    hyde_prompt_builder: PromptBuilder,
    hyde_generator: OpenAIGenerator,
) -> str:
    """
    Generate a hypothetical document for HyDE.

    Args:
        query: The user's search query.
        hyde_prompt_builder: PromptBuilder for HyDE prompt.
        hyde_generator: OpenAIGenerator for HyDE generation.

    Returns:
        The generated hypothetical document, or original query if generation fails.
    """
    query = validate_string_not_empty(query, "query")

    try:
        logger.info("Generating hypothetical document for HyDE...")

        # Build the prompt
        prompt_result = hyde_prompt_builder.run(query=query)
        prompt = prompt_result["prompt"]

        # Generate hypothetical document
        gen_result = hyde_generator.run(prompt=prompt)
        hypothetical_doc = gen_result["replies"][0] if gen_result["replies"] else ""

        if hypothetical_doc:
            logger.info(f"Generated hypothetical document: {hypothetical_doc[:100]}...")
            return hypothetical_doc

        else:
            logger.warning("Empty hypothetical document, using original query")
            return query

    except Exception as e:
        logger.warning(f"HyDE generation failed: {e}. Using original query.")
        return query


def generate_rag_answer(
    query: str,
    documents: list[Document],
    rag_prompt_builder: PromptBuilder,
    rag_generator: OpenAIGenerator,
) -> str:
    """
    Generate an answer using RAG.

    Args:
        query: The user's question.
        documents: List of retrieved documents for context.
        rag_prompt_builder: PromptBuilder for RAG prompt.
        rag_generator: OpenAIGenerator for answer generation.

    Returns:
        The generated answer.

    Raises:
        RuntimeError: If generation fails.
    """
    query = validate_string_not_empty(query, "query")

    try:
        logger.info("Generating RAG answer...")

        # Build the prompt with documents as context
        prompt_result = rag_prompt_builder.run(query=query, documents=documents)
        prompt = prompt_result["prompt"]

        # Generate answer
        gen_result = rag_generator.run(prompt=prompt)
        answer = gen_result["replies"][0] if gen_result["replies"] else ""

        if not answer:
            raise RuntimeError("Empty answer received from generator")

        logger.info("RAG answer generated successfully")
        return answer

    except Exception as e:
        error_msg = f"RAG generation failed: {e}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


def run_rag_query(
    query: str,
    retrieval_pipeline: Pipeline,
    reranker: TransformersSimilarityRanker,
    hyde_prompt_builder: Optional[PromptBuilder],
    hyde_generator: Optional[OpenAIGenerator],
    rag_prompt_builder: PromptBuilder,
    rag_generator: OpenAIGenerator,
    use_hyde: bool = True,
) -> tuple[str, list[Document]]:
    """
    Execute a complete RAG query with optional HyDE enhancement.

    Args:
        query: The user's question.
        retrieval_pipeline: The hybrid retrieval pipeline.
        reranker: The reranker model.
        hyde_prompt_builder: PromptBuilder for HyDE (optional).
        hyde_generator: Generator for HyDE (optional).
        rag_prompt_builder: PromptBuilder for RAG.
        rag_generator: Generator for RAG answer.
        use_hyde: Whether to use HyDE for retrieval enhancement.

    Returns:
        Tuple of (generated_answer, retrieval_documents).

    Raises:
        ValueError: If query is empty.
        RuntimeError: If any step fails.
    """
    query = validate_string_not_empty(query, "query")

    logger.info(f"Running RAG query: {query}")

    # Step 1: Optionally enhance query with HyDE
    search_query = query
    if use_hyde and hyde_prompt_builder and hyde_generator:
        hypothetical_doc = generate_hypothetical_document(
            query, hyde_prompt_builder, hyde_generator
        )
        # Combine original query with hypothetical document
        search_query = f"{query} {hypothetical_doc}"

    # Step 2: Hybrid retrieval
    retrieved_docs = run_hybrid_retrieval(search_query, retrieval_pipeline)

    # Step 3: Reranking
    reranked_docs = run_reranking(query, retrieved_docs, reranker)

    # Step 4: Generate answer
    answer = generate_rag_answer(
        query, reranked_docs, rag_prompt_builder, rag_generator
    )

    return answer, reranked_docs


# =============================================================================
# Gradio Interface Functions
# =============================================================================


def create_gradio_interface(
    document_store: InMemoryDocumentStore,
    text_embedder: SentenceTransformersTextEmbedder,
    reranker: TransformersSimilarityRanker,
) -> gr.Blocks:
    """
    Create the Gradio web interface for the RAG system.

    Args:
        document_store: The document store with indexed documents.
        text_embedder: Pre-warmed text embedder for queries.
        reranker: Pre-warmed reranker model.

    Returns:
        A Gradio Blocks interface.
    """
    # Get available Ollama models
    available_models = get_available_ollama_models()
    if not available_models:
        # Fallback defaults if Ollama is not running
        available_models = ["llama3.2", "llama2", "mistral", "gemma2"]
        logger.warning("No Ollama models found, using defaults")

    # Cache for pipelines and generators (keyed by model name)
    pipeline_cache: dict[str, Any] = {}

    def get_or_create_components(
        model: str,
        temperature: float,
        max_tokens: int,
        vector_top_k: int,
        bm25_top_k: int,
        fusion_top_k: int,
    ) -> tuple:
        """Get or create pipeline components for the given model."""
        cache_key = f"{model}_{temperature}_{max_tokens}_{vector_top_k}_{bm25_top_k}_{fusion_top_k}"

        if cache_key not in pipeline_cache:
            # Create retrieval pipeline
            retrieval_pipeline = create_hybrid_retrieval_pipeline(
                document_store=document_store,
                text_embedder=text_embedder,
                vector_top_k=vector_top_k,
                bm25_top_k=bm25_top_k,
                fusion_top_k=fusion_top_k,
            )

            # Create HyDE components
            hyde_prompt_builder, hyde_generator = create_hyde_generator(
                model=model,
                temperature=0.3,
            )

            # Create RAG components
            rag_prompt_builder, rag_generator = create_rag_generator(
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            pipeline_cache[cache_key] = (
                retrieval_pipeline,
                hyde_prompt_builder,
                hyde_generator,
                rag_prompt_builder,
                rag_generator,
            )

        return pipeline_cache[cache_key]

    def query_rag(
        query: str,
        model: str,
        temperature: float,
        max_tokens: int,
        use_hyde: bool,
        bm25_top_k: int,
        vector_top_k: int,
        rerank_top_k: int,
    ) -> tuple[str, str]:
        """
        Handle RAG query from the Gradio interface.

        Args:
            query: User's question.
            model: Selected Ollama model.
            temperature: Generation temperature.
            max_tokens: Maximum tokens to generate.
            use_hyde: Whether to use HyDE.
            bm25_top_k: BM25 retrieval top-k.
            vector_top_k: Vector search top-k.
            rerank_top_k: Reranking top-k.

        Returns:
            Tuple of (answer, sources) for display.
        """
        try:
            # Validate inputs
            if not query.strip():
                return "Please enter a question.", ""

            if not model:
                return "Please select a model.", ""

            # Calculate fusion top-k
            fusion_top_k = int(max(bm25_top_k, vector_top_k)) + 5

            # Get or create components
            (
                retrieval_pipeline,
                hyde_prompt_builder,
                hyde_generator,
                rag_prompt_builder,
                rag_generator,
            ) = get_or_create_components(
                model=model,
                temperature=temperature,
                max_tokens=int(max_tokens),
                vector_top_k=int(vector_top_k),
                bm25_top_k=int(bm25_top_k),
                fusion_top_k=fusion_top_k,
            )

            # Update reranker top_k
            reranker.top_k = int(rerank_top_k)

            # Execute RAG query
            answer, retrieved_docs = run_rag_query(
                query=query,
                retrieval_pipeline=retrieval_pipeline,
                reranker=reranker,
                hyde_prompt_builder=hyde_prompt_builder if use_hyde else None,
                hyde_generator=hyde_generator if use_hyde else None,
                rag_prompt_builder=rag_prompt_builder,
                rag_generator=rag_generator,
                use_hyde=use_hyde,
            )

            # Format sources for display
            sources_text = "### Retrieved Documents:\n\n"
            for i, doc in enumerate(retrieved_docs, start=1):
                title = doc.meta.get("title", f"Document {i}")
                score = doc.score if doc.score else 0.0
                sources_text += f"**[{i}] {title}** (score: {score:.4f})\n"
                # Show first 300 chars of content as preview
                preview = (
                    doc.content[:300] + "..." if len(doc.content) > 300 else doc.content
                )
                sources_text += f"{preview}\n\n"

            return answer, sources_text

        except Exception as e:
            logger.error(f"Error in RAG query: {e}")
            return f"Error: {str(e)}", ""

    def refresh_models_list():
        """Refresh the list of available Ollama models."""
        models = get_available_ollama_models()
        if not models:
            models = ["llama3.2", "llama2", "mistral", "gemma2"]
        return gr.Dropdown(choices=models, value=models[0] if models else None)

    # Build the Gradio interface
    with gr.Blocks(
        title="RAG System - Seven Wonders",
        theme=gr.themes.Soft(),
    ) as interface:
        gr.Markdown(
            """
            # AG System - Seven Wonders of the Ancient World
            
            Ask questions about the Seven Wonders of the Ancient World!
            
            This system uses:
            - **Haystack** for document processing and retrieval
            - **Hybrid Search**: Vector Search + BM25
            - **Reciprocal Rank Fusion** for combining search results
            - **HyDE** (Hypothetical Document Embeddings) for better retrieval
            - **BGE-M3** for embeddings
            - **BGE Reranker v2** for final relevance scoring
            - **Ollama** for LLM inference
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                # Query input field
                query_input = gr.Textbox(
                    label="Your Question",
                    placeholder="Ask a question about the Seven Wonders...",
                    lines=2,
                )

                # Example prompts section
                gr.Markdown("### Example Prompts (click to use)")
                with gr.Row():
                    for example in EXAMPLE_PROMPTS[:4]:
                        btn = gr.Button(example, size="sm")
                        btn.click(fn=lambda e=example: e, outputs=query_input)

                with gr.Row():
                    for example in EXAMPLE_PROMPTS[4:]:
                        btn = gr.Button(example, size="sm")
                        btn.click(fn=lambda e=example: e, outputs=query_input)

            with gr.Column(scale=1):
                # Model selection dropdown
                model_dropdown = gr.Dropdown(
                    choices=available_models,
                    value=available_models[0] if available_models else None,
                    label="Ollama Model",
                )

                # Refresh models button
                refresh_btn = gr.Button("Refresh Models", size="sm")
                refresh_btn.click(fn=refresh_models_list, outputs=model_dropdown)

        with gr.Row():
            with gr.Column():
                gr.Markdown("### ⚙️ Generation Parameters")
                temperature_slider = gr.Slider(
                    minimum=0.0,
                    maximum=2.0,
                    value=0.7,
                    step=0.1,
                    label="Temperature",
                    info="Higher = more creative, Lower = more focused",
                )
                max_tokens_slider = gr.Slider(
                    minimum=128,
                    maximum=4096,
                    value=1024,
                    step=128,
                    label="Max Tokens",
                    info="Maximum length of generated response",
                )

            with gr.Column():
                gr.Markdown("### Retrieval Parameters")
                use_hyde_checkbox = gr.Checkbox(
                    value=True,
                    label="Use HyDE (Hypothetical Document Embeddings)",
                    info="Generate hypothetical answer to improve retrieval",
                )
                bm25_top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=DEFAULT_BM25_TOP_K,
                    step=1,
                    label="BM25 Top-K",
                    info="Number of documents from keyword search",
                )
                vector_top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=DEFAULT_VECTOR_TOP_K,
                    step=1,
                    label="Vector Search Top-K",
                    info="Number of documents from semantic search",
                )
                rerank_top_k_slider = gr.Slider(
                    minimum=1,
                    maximum=10,
                    value=DEFAULT_RERANK_TOP_K,
                    step=1,
                    label="Rerank Top-K (Final Results)",
                    info="Number of final documents after reranking",
                )

        # Submit button
        submit_btn = gr.Button("Ask Question", variant="primary", size="lg")

        # Output areas
        with gr.Row():
            with gr.Column(scale=2):
                answer_output = gr.Textbox(
                    label="Answer",
                    lines=10,
                    interactive=False,
                )
            with gr.Column(scale=1):
                sources_output = gr.Markdown(label="Sources")

        # Connect the submit button to the query function
        submit_btn.click(
            fn=query_rag,
            inputs=[
                query_input,
                model_dropdown,
                temperature_slider,
                max_tokens_slider,
                use_hyde_checkbox,
                bm25_top_k_slider,
                vector_top_k_slider,
                rerank_top_k_slider,
            ],
            outputs=[answer_output, sources_output],
        )

        # Also allow Enter key to submit
        query_input.submit(
            fn=query_rag,
            inputs=[
                query_input,
                model_dropdown,
                temperature_slider,
                max_tokens_slider,
                use_hyde_checkbox,
                bm25_top_k_slider,
                vector_top_k_slider,
                rerank_top_k_slider,
            ],
            outputs=[answer_output, sources_output],
        )

    return interface


# =============================================================================
# Initialization Function
# =============================================================================


def initialize_rag_system() -> tuple[
    InMemoryDocumentStore,
    SentenceTransformersTextEmbedder,
    TransformersSimilarityRanker,
]:
    """
    Initialize the RAG system by loading all required models and data.

    Returns:
        A tuple of (document_store, text_embedder, reranker).

    Raises:
        RuntimeError: If initialization fails.
    """
    logger.info("=" * 60)
    logger.info("Initializing RAG System")
    logger.info("=" * 60)

    # Load dataset
    documents = load_seven_wonders_dataset()

    # Create document store with embeddings
    document_store = create_document_store_with_embeddings(
        documents=documents,
        embedding_model=EMBEDDING_MODEL_NAME,
    )

    # Create text embedder for queries
    text_embedder = create_text_embedder(embedding_model=EMBEDDING_MODEL_NAME)

    # Create reranker
    reranker = create_reranker(
        reranker_model=RERANKER_MODEL_NAME,
        top_k=DEFAULT_RERANK_TOP_K,
    )

    logger.info("=" * 60)
    logger.info("RAG System initialized successfully!")
    logger.info(f"Document store contains {document_store.count_documents()} documents")
    logger.info(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    logger.info(f"Reranker model: {RERANKER_MODEL_NAME}")
    logger.info("=" * 60)

    return document_store, text_embedder, reranker


# =============================================================================
# Main Function
# =============================================================================


def main() -> None:
    """
    Main entry point for the RAG system.

    This function initializes the system and launches the Gradio interface.
    """
    try:
        # Set environment variable to avoid OpenAI API key requirement
        # Ollama uses its own API and doesn't need a real key
        os.environ.setdefault("OPENAI_API_KEY", "ollama")

        # Initialize the RAG system (load models and data)
        document_store, text_embedder, reranker = initialize_rag_system()

        # Create and launch the Gradio interface
        interface = create_gradio_interface(
            document_store=document_store,
            text_embedder=text_embedder,
            reranker=reranker,
        )

        logger.info("Launching Gradio interface...")
        interface.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False,
            show_error=True,
        )

    except KeyboardInterrupt:
        logger.info("Shutting down RAG system...")
    except Exception as e:
        logger.error(f"Failed to start RAG system: {e}")
        raise


# =============================================================================
# Script Entry Point
# =============================================================================

if __name__ == "__main__":
    main()
