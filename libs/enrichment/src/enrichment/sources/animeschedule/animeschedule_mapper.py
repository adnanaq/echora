"""AnimeSchedule → canonical model mapper.

Pure value normalization. No I/O, no side effects.

AnimeSchedule returns clean structured JSON, so mapping is straightforward.
Key quirks handled here:
- ``websites`` values are partial URLs (no https:// scheme)
- ``stats.averageScore`` is 0–100 → normalize to 0–10
- ``relations`` values are slugs; slug is used as fallback title until
  MAL/AniList fill in the real title during consolidation
"""

from collections.abc import Sequence
from typing import Any

from common.models.anime import (
    AiredDates,
    Anime,
    AnimeHiatus,
    AnimeImages,
    AnimeRelationType,
    AnimeSeason,
    AnimeStatus,
    AnimeType,
    Broadcast,
    CompanyEntry,
    ExternalLink,
    RelatedAnime,
    SourceMaterialType,
    Statistics,
    StreamingEntry,
    build_defined_terms,
)
from common.utils.datetime_utils import (
    normalize_to_utc,
    parse_broadcast_time,
    parse_hiatus_date,
)
from enrichment.sources.animeschedule.animeschedule_models import AnimeScheduleAnime
from enrichment.sources.base.companies import companies_from_roles
from enrichment.sources.base.external_links import external_link, host_of
from enrichment.sources.base.page_fetcher import (
    index_responses_by_name,
    parse_json_response,
)
from enrichment.utils.text_utils import normalize_score
from shared_proto.v1.merge_pb2 import PageResponse

# ── Constants ────────────────────────────────────────────────────────────────

_IMAGE_CDN = "https://img.animeschedule.net/production/assets/public/img/"
_BASE_URL = "https://animeschedule.net/anime/"

# AnimeSchedule website keys that map to cross-source source URLs
_WEBSITE_KEYS = ("mal", "aniList", "kitsu", "animePlanet", "anidb")


# ── Helpers ──────────────────────────────────────────────────────────────────


def _full_url(partial: str) -> str:
    """Prepend https:// to a partial URL if no scheme is present.

    AnimeSchedule sends a few URLs with a space around them, and one in front would hide
    the scheme.

    Args:
        partial: The URL as AnimeSchedule sent it.

    Returns:
        The URL with its scheme and without surrounding whitespace.

    Examples:
        >>> _full_url("myanimelist.net/anime/21")
        'https://myanimelist.net/anime/21'
        >>> _full_url(" https://www.disneyplus.com/series/x")
        'https://www.disneyplus.com/series/x'
    """
    url = partial.strip()
    return url if url.startswith("http") else f"https://{url}"


# ── Public mapper ────────────────────────────────────────────────────────────


def anime_from_animeschedule(anime: AnimeScheduleAnime) -> dict[str, Any]:
    """Normalize an AnimeScheduleAnime into canonical Anime field values.

    Args:
        anime: Validated AnimeSchedule API response model.

    Returns:
        Dict of canonical field name → normalized value (exclude_none applied).
    """
    # ── Scalars ───────────────────────────────────────────────────────────
    title = anime.title
    title_japanese = anime.names.native if anime.names else None
    synonyms = anime.names.synonyms if anime.names else []
    status = AnimeStatus(anime.status)
    year = anime.year
    episode_count = anime.episodes or 0
    duration_seconds = anime.length_min * 60 if anime.length_min else None

    season_str = anime.season.season if anime.season else None
    season = AnimeSeason(season_str.upper()) if season_str else None

    source_material: SourceMaterialType | None = None
    if anime.sources:
        source_material = SourceMaterialType(anime.sources[0]["name"])

    anime_type = AnimeType(anime.media_types[0]["name"] if anime.media_types else None)

    # ── Sources list (own URL + cross-source links) ───────────────────────
    sources: list[str] = [f"{_BASE_URL}{anime.route}"]
    for key in _WEBSITE_KEYS:
        raw = anime.websites.get(key)
        if isinstance(raw, str) and raw:
            sources.append(_full_url(raw))

    # ── External sources (official website) ──────────────────────────────
    external_sources: list[ExternalLink] = []
    official = anime.websites.get("official")
    if isinstance(official, str) and official:
        link = external_link(_full_url(official), label="official")
        if link:
            external_sources.append(link)

    # ── Genres ───────────────────────────────────────────────────────────
    genres = [g["name"] for g in anime.genres if g.get("name")]

    # ── Studios ──────────────────────────────────────────────────────────
    studios = [
        CompanyEntry(
            name=s["name"],
            sources=[f"https://animeschedule.net/studios/{s['route']}"],
        )
        for s in anime.studios
        if s.get("name")
    ]

    # ── Images ───────────────────────────────────────────────────────────
    covers: list[str] = []
    if anime.image_version_route:
        covers.append(f"{_IMAGE_CDN}{anime.image_version_route}")
    images = AnimeImages(covers=covers)

    # ── Statistics ───────────────────────────────────────────────────────
    statistics: dict[str, Statistics] = {}
    if anime.stats and anime.stats.rating_count:
        stats_data: dict[str, Any] = {}
        if anime.stats.average_score is not None:
            stats_data["score"] = normalize_score(anime.stats.average_score)
        if anime.stats.rating_count is not None:
            stats_data["scored_by"] = anime.stats.rating_count
        if anime.stats.tracked_count is not None:
            stats_data["members"] = anime.stats.tracked_count
        statistics["animeschedule"] = Statistics(**stats_data)

    # ── Aired dates ───────────────────────────────────────────────────────
    aired_dates: AiredDates | None = None
    if anime.premier:
        aired_dates = AiredDates(aired_from=normalize_to_utc(anime.premier))

    # ── Broadcast ────────────────────────────────────────────────────────
    broadcast_fields: dict[str, Any] = {}
    if jp_time := parse_broadcast_time(anime.jpn_time):
        broadcast_fields["jp_time"] = jp_time
    if sub_time := parse_broadcast_time(anime.sub_time):
        broadcast_fields["sub_time"] = sub_time
    if dub_time := parse_broadcast_time(anime.dub_time):
        broadcast_fields["dub_time"] = dub_time
    if anime.premier:
        broadcast_fields["premiere_jp"] = normalize_to_utc(anime.premier)
    if anime.sub_premier:
        broadcast_fields["premiere_sub"] = normalize_to_utc(anime.sub_premier)
    if anime.dub_premier:
        broadcast_fields["premiere_dub"] = normalize_to_utc(anime.dub_premier)
    broadcast = Broadcast(**broadcast_fields) if broadcast_fields else None

    # ── Hiatus ───────────────────────────────────────────────────────────
    hiatus: AnimeHiatus | None = None
    if hiatus_from := parse_hiatus_date(anime.delayed_from):
        hiatus = AnimeHiatus(
            reason=anime.delayed_reason,
            hiatus_from=hiatus_from,
            hiatus_until=parse_hiatus_date(anime.delayed_until),
        )

    # ── Streaming ────────────────────────────────────────────────────────
    # AnimeSchedule sends placeholder text such as "page-stream-link" for a few links.
    streaming_sources: list[StreamingEntry] = []
    raw_streams = anime.websites.get("streams")
    if isinstance(raw_streams, list):
        for s in raw_streams:
            if isinstance(s, dict) and s.get("platform") and s.get("url"):
                stream_url = _full_url(s["url"])
                if host_of(stream_url):
                    streaming_sources.append(
                        StreamingEntry(platform=s["platform"], source=stream_url)
                    )

    # ── Related anime ─────────────────────────────────────────────────────
    # AnimeSchedule provides slugs only; slug is used as fallback title until
    # MAL/AniList consolidation fills in real titles and types.
    related_anime: dict[AnimeRelationType, list[RelatedAnime]] = {}
    for rel_key, slugs in anime.relations.items():
        rel_type = AnimeRelationType(rel_key)
        entries = related_anime.setdefault(rel_type, [])
        for slug in slugs:
            entries.append(
                RelatedAnime(
                    title=slug,
                    type=AnimeType.UNKNOWN,
                    sources=[f"{_BASE_URL}{slug}"],
                )
            )

    # ── Assemble ──────────────────────────────────────────────────────────
    result = Anime(
        title=title,
        title_japanese=title_japanese,
        status=status,
        type=anime_type,
        year=year,
        season=season,
        month=anime.month,
        episode_count=episode_count,
        duration_seconds=duration_seconds,
        source_material=source_material,
        synopsis=anime.description,
        synonyms=synonyms,
        genres=build_defined_terms(genres),
        companies=companies_from_roles(
            studios=studios,
        ),
        sources=sources,
        images=images,
        statistics=statistics,
        aired_dates=aired_dates,
        broadcast=broadcast,
        hiatus=hiatus,
        streaming_sources=streaming_sources,
        related_anime=related_anime,
        external_sources=external_sources,
    )

    return result.model_dump(mode="json", exclude_none=True)


def map_animeschedule_anime_responses(
    responses: Sequence[PageResponse],
) -> dict[str, Any]:
    """Map stored AnimeSchedule JSON response into a canonical Anime dict.

    Args:
        responses: Stored PageResponse sequence containing a ``main`` JSON response.

    Returns:
        Dict of canonical Anime field values.

    Raises:
        ValueError: If the ``main`` response is missing.
    """
    by_name = index_responses_by_name(responses)
    main_response = by_name.get("main")
    if main_response is None:
        error_message = "AnimeSchedule anime responses missing required 'main' response"
        raise ValueError(error_message)
    raw_data = parse_json_response(main_response)
    return anime_from_animeschedule(AnimeScheduleAnime.model_validate(raw_data))
