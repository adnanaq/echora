"""Multi-Vector Embedding Manager for coordinated embedding generation.

This module coordinates the generation of hierarchical vector points (Anime, Character, Episode)
for the comprehensive anime search system.
"""

import asyncio
import logging
from typing import Any, cast

from common.models.anime import AnimeRecord
from common.utils.id_generation import (
    generate_deterministic_id,
)
from vector_db_interface import SparseVectorData, VectorDocument

from .anime_field_mapper import AnimeFieldMapper
from .text_processor import TextProcessor
from .vision_processor import VisionProcessor

logger = logging.getLogger(__name__)


class MultiVectorEmbeddingManager:
    """Manager for coordinated generation of hierarchical vector points."""

    def __init__(
        self,
        text_processor: TextProcessor,
        vision_processor: VisionProcessor,
        field_mapper: AnimeFieldMapper,
        sparse_vector_name: str = "text_sparse_vector",
    ):
        """Initialize the embedding manager with injected processors.

        Args:
            text_processor: An initialized TextProcessor instance.
            vision_processor: An initialized VisionProcessor instance.
            field_mapper: An initialized AnimeFieldMapper instance.
            sparse_vector_name: Named sparse vector field for generated payloads.
        """
        self.text_processor = text_processor
        self.vision_processor = vision_processor
        self.field_mapper = field_mapper
        self.sparse_vector_name = sparse_vector_name

        logger.info("Initialized Hierarchical EmbeddingManager")

    async def process_anime_vectors(self, record: AnimeRecord) -> list[VectorDocument]:
        """Process a single anime record into multiple vector documents.

        Creates:
        - 1 Anime Point (text_vector + image_vector as multivector)
        - N Character Points (text_vector + image_vector as multivector each)
        - M Episode Points (text_vector only)

        Images are embedded as multivector matrices within parent entities,
        eliminating the need for separate Image points.

        Args:
            record: The AnimeRecord containing anime, characters, and episodes.

        Returns:
            A list of VectorDocuments for the anime, its characters, and episodes.
        """
        documents: list[VectorDocument] = []

        # 1. Create Anime Point (text + images as multivector)
        anime_doc = await self._create_anime_point(record)
        documents.append(anime_doc)

        # 2. Create Character Points (text + images as multivector)
        character_docs = await self._create_character_points(record)
        documents.extend(character_docs)

        # 3. Create Episode Points (text only)
        episode_docs = await self._create_episode_points(record)
        documents.extend(episode_docs)

        logger.info(
            f"Processed anime '{record.anime.title}': "
            f"1 anime, {len(character_docs)} characters, {len(episode_docs)} episodes"
        )

        return documents

    async def process_anime_batch(
        self, records: list[AnimeRecord]
    ) -> list[VectorDocument]:
        """Process multiple anime records concurrently.

        Processes all records in parallel using asyncio.gather, flattening
        the results into a single list of VectorDocuments.

        Args:
            records: List of AnimeRecord instances to process.

        Returns:
            A flattened list of all VectorDocuments from all records.
            Returns empty list if processing fails entirely.
        """
        try:
            logger.info(f"Processing batch of {len(records)} anime")

            # Process all anime concurrently
            tasks = [self.process_anime_vectors(record) for record in records]
            results_list = await asyncio.gather(*tasks, return_exceptions=True)

            all_documents: list[VectorDocument] = []

            for i, result in enumerate(results_list):
                if isinstance(result, BaseException):
                    logger.error(f"Batch processing error for anime {i}: {result}")
                    continue

                all_documents.extend(result)

            logger.info(
                f"Batch processing complete. Generated {len(all_documents)} total points."
            )
        except Exception:
            logger.exception("Batch processing failed")
        else:
            return all_documents
        return []

    # ============================================================================
    # POINT GENERATION HELPER METHODS
    # ============================================================================

    async def _create_anime_point(self, record: AnimeRecord) -> VectorDocument:
        """Create the parent Anime VectorDocument with text and image embeddings.

        Extracts text content via the field_mapper and encodes it using the
        text_processor. Also extracts all image URLs and encodes them into a
        multivector matrix using the vision_processor.

        Args:
            record: The AnimeRecord containing the anime to process.

        Returns:
            A VectorDocument with text_vector and optionally image_vector (multivector).
        """
        anime = record.anime

        # 1. Extract text using field_mapper
        full_text = self.field_mapper.extract_anime_text(anime)

        # 2. Generate Text Vector (dense + sparse in one pass when supported)
        embeddings: dict[str, list[float] | list[list[float]] | SparseVectorData] = {}

        text_vec, sparse_embedding = await self.text_processor.encode_text_with_sparse(
            full_text
        )
        if text_vec:
            embeddings["text_vector"] = text_vec
        else:
            embeddings["text_vector"] = self.text_processor.get_zero_embedding()

        if sparse_embedding:
            embeddings[self.sparse_vector_name] = sparse_embedding

        # 3. Generate Image Vector (multivector matrix)
        image_urls = self.field_mapper.extract_image_urls(anime)
        if image_urls:
            image_matrix = await self.vision_processor.encode_images_batch(image_urls)
            if image_matrix:
                embeddings["image_vector"] = image_matrix

        # 4. Construct Payload (exclude spoiler text so search results never leak spoilers)
        payload = anime.model_dump(exclude_none=True, exclude={"spoilers"})
        payload["entity_type"] = "anime"

        return VectorDocument(
            id=cast(str, anime.id), vectors=embeddings, payload=payload
        )

    async def _create_character_points(
        self, record: AnimeRecord
    ) -> list[VectorDocument]:
        """Create Character VectorDocuments linked to this anime.

        Extracts text for each character via field_mapper and batch-encodes
        them using text_processor. Also extracts character image URLs and
        encodes them into a multivector matrix. Characters without IDs get
        deterministic IDs generated from anime_id and character name.

        Args:
            record: The AnimeRecord containing characters to process.

        Returns:
            A list of VectorDocuments, one per character with text_vector
            and optionally image_vector (multivector).
        """
        if not record.characters:
            return []

        characters = list(record.characters)
        anime_id = cast(str, record.anime.id)
        texts_to_embed = [
            self.field_mapper.extract_character_text(character)
            for character in characters
        ]
        (
            embeddings_batch,
            sparse_embeddings_batch,
        ) = await self.text_processor.encode_texts_batch_with_sparse(texts_to_embed)

        documents: list[VectorDocument] = []
        for character, text_embedding, sparse_embedding in zip(
            characters,
            embeddings_batch,
            sparse_embeddings_batch,
            strict=True,
        ):
            if not text_embedding:
                continue
            documents.append(
                await self._build_character_document(
                    anime_id, character, text_embedding, sparse_embedding
                )
            )

        return documents

    async def _build_character_document(
        self,
        anime_id: str,
        character: Any,
        text_embedding: list[float],
        sparse_embedding: SparseVectorData | None,
    ) -> VectorDocument:
        """Build a VectorDocument for a single character entity.

        Args:
            anime_id: Parent anime identifier.
            character: Character model instance.
            text_embedding: Dense text embedding vector for the character.
            sparse_embedding: Optional sparse lexical vector for the character.

        Returns:
            Populated VectorDocument for the character point.
        """
        char_id = character.id or generate_deterministic_id(
            f"{anime_id}_{character.name}"
        )
        vectors = self._build_text_vectors(text_embedding, sparse_embedding)

        image_urls = self.field_mapper.extract_character_image_urls(character)
        if image_urls:
            image_matrix = await self.vision_processor.encode_images_batch(image_urls)
            if image_matrix:
                vectors["image_vector"] = image_matrix

        payload = character.model_dump(
            exclude_none=True, exclude={"spoilers", "spoiler_attributes"}
        )
        payload["entity_type"] = "character"
        existing_anime_ids = payload.get("anime_ids") or []
        if anime_id not in existing_anime_ids:
            existing_anime_ids.append(anime_id)
        payload["anime_ids"] = existing_anime_ids

        return VectorDocument(id=char_id, vectors=vectors, payload=payload)

    def _build_text_vectors(
        self,
        text_embedding: list[float],
        sparse_embedding: SparseVectorData | None,
    ) -> dict[str, list[float] | list[list[float]] | SparseVectorData]:
        """Build the vector dictionary with dense and optional sparse embeddings.

        Args:
            text_embedding: Dense text embedding vector.
            sparse_embedding: Optional sparse lexical vector.

        Returns:
            Vector dictionary keyed by Qdrant named vector names.
        """
        vectors: dict[str, list[float] | list[list[float]] | SparseVectorData] = {
            "text_vector": text_embedding
        }
        if sparse_embedding:
            vectors[self.sparse_vector_name] = sparse_embedding
        return vectors

    async def _create_episode_points(self, record: AnimeRecord) -> list[VectorDocument]:
        """Create Episode VectorDocuments linked to this anime.

        Extracts text for each episode via field_mapper and batch-encodes
        them using text_processor. Episodes without IDs get generated IDs
        based on anime_id and episode number.

        Args:
            record: The AnimeRecord containing episodes to process.

        Returns:
            A list of VectorDocuments, one per episode with text_vector.
        """
        if not record.episodes:
            return []

        anime_id = record.anime.id
        documents: list[VectorDocument] = []

        texts_to_embed: list[str] = []
        valid_episodes = []

        for ep in record.episodes:
            # Use field_mapper directly
            full_text = self.field_mapper.extract_episode_text(ep)
            texts_to_embed.append(full_text)
            valid_episodes.append(ep)

        # Batch Embed (dense + sparse in one pass when supported)
        (
            embeddings_batch,
            sparse_embeddings_batch,
        ) = await self.text_processor.encode_texts_batch_with_sparse(texts_to_embed)

        for i, ep in enumerate(valid_episodes):
            embedding = embeddings_batch[i]
            if not embedding:
                continue

            ep_id = ep.id
            if not ep_id:
                ep_id = generate_deterministic_id(f"{anime_id}_{ep.episode_number}")

            payload = ep.model_dump(exclude_none=True, exclude={"spoilers"})
            payload["entity_type"] = "episode"
            payload["anime_id"] = anime_id

            vectors = self._build_text_vectors(embedding, sparse_embeddings_batch[i])

            documents.append(
                VectorDocument(
                    id=ep_id,
                    vectors=vectors,
                    payload=payload,
                )
            )

        return documents

    def get_embedding_stats(self) -> dict[str, Any]:
        """Get statistics and model info from all processors.

        Returns:
            A dictionary containing model info from text_processor and
            vision_processor, or an error message if retrieval fails.
        """
        try:
            return {
                "text_processor": self.text_processor.get_model_info(),
                "vision_processor": self.vision_processor.get_model_info(),
            }
        except Exception as e:
            return {"error": str(e)}
