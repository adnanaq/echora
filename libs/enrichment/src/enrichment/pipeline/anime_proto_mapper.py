"""Conversion from canonical Anime dicts to protobuf messages and field overrides."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime, time
from typing import Any

from enrichment.pipeline.proto_enum_maps import (
    ANIME_RATING_MAP as _ANIME_RATING_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    ANIME_RELATION_TYPE_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    ANIME_SEASON_MAP as _ANIME_SEASON_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    ANIME_STATUS_MAP as _ANIME_STATUS_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    ANIME_TYPE_MAP as _ANIME_TYPE_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    COMPANY_ROLE_MAP as _COMPANY_ROLE_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    ENTITY_TYPE_MAP as _ENTITY_TYPE_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    SOURCE_MATERIAL_MAP as _SOURCE_MATERIAL_MAP,
)
from enrichment.pipeline.proto_enum_maps import (
    resolve_enum_key as _enum_key,
)
from google.protobuf.timestamp_pb2 import Timestamp  # ty: ignore[unresolved-import]
from shared_proto.v1 import anime_pb2

__all__ = [
    "ANIME_RELATION_TYPE_MAP",
    "build_anime_proto",
    "sort_anime_proto_lists",
    "to_proto_timestamp",
]


def to_proto_timestamp(value: datetime | str | None) -> Timestamp | None:
    """Convert a datetime or ISO-8601 string into a protobuf Timestamp.

    Args:
        value: Datetime object or ISO-8601 timestamp string.

    Returns:
        Populated ``Timestamp``, or ``None`` when input is empty or invalid.
    """
    if value is None or value == "":
        return None
    if isinstance(value, str):
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = f"{normalized[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    elif isinstance(value, datetime):
        parsed = value
    else:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    ts = Timestamp()
    ts.FromDatetime(parsed.astimezone(UTC))
    return ts


def _format_time_value(value: time | str | None) -> str | None:
    """Format a time-of-day value as ``HH:MM:SS`` or ``HH:MM``.

    Args:
        value: Time object or string.

    Returns:
        Formatted time string, or ``None`` when unset.
    """
    if value is None or value == "":
        return None
    if isinstance(value, time):
        return value.strftime("%H:%M:%S")
    return str(value)


def _format_date_value(value: date | datetime | str | None) -> str | None:
    """Format a date value as an ISO-8601 calendar date string.

    Args:
        value: Date, datetime, or string.

    Returns:
        ISO date string, or ``None`` when unset.
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _build_aired_dates(raw: dict[str, Any] | None) -> anime_pb2.AiredDates | None:
    """Build an ``AiredDates`` proto message from a canonical aired_dates dict.

    Args:
        raw: Canonical aired_dates dictionary.

    Returns:
        Populated ``AiredDates`` message, or ``None`` when empty.
    """
    if not raw:
        return None
    aired_from = to_proto_timestamp(raw.get("aired_from"))
    aired_to = to_proto_timestamp(raw.get("aired_to"))
    if aired_from is None and aired_to is None:
        return None
    msg = anime_pb2.AiredDates()
    if aired_from is not None:
        msg.aired_from.CopyFrom(aired_from)
    if aired_to is not None:
        msg.aired_to.CopyFrom(aired_to)
    return msg


def _build_broadcast(raw: dict[str, Any] | None) -> anime_pb2.Broadcast | None:
    """Build a ``Broadcast`` proto message from a canonical broadcast dict.

    Args:
        raw: Canonical broadcast dictionary.

    Returns:
        Populated ``Broadcast`` message, or ``None`` when empty.
    """
    if not raw:
        return None
    msg = anime_pb2.Broadcast()
    if raw.get("day") is not None:
        msg.day = int(raw["day"])
    if raw.get("timezone"):
        msg.timezone = str(raw["timezone"])
    for field in ("jp_time", "sub_time", "dub_time"):
        formatted = _format_time_value(raw.get(field))
        if formatted is not None:
            setattr(msg, field, formatted)
    for field in ("sub_delay_days", "dub_delay_days", "next_episode_number"):
        if raw.get(field) is not None:
            setattr(msg, field, int(raw[field]))
    for field in ("premiere_jp", "premiere_sub", "premiere_dub", "next_episode_at"):
        ts = to_proto_timestamp(raw.get(field))
        if ts is not None:
            getattr(msg, field).CopyFrom(ts)
    return msg


def _build_hiatus(raw: dict[str, Any] | None) -> anime_pb2.AnimeHiatus | None:
    """Build an ``AnimeHiatus`` proto message from a canonical hiatus dict.

    Args:
        raw: Canonical hiatus dictionary.

    Returns:
        Populated ``AnimeHiatus`` message, or ``None`` when empty.
    """
    if not raw:
        return None
    msg = anime_pb2.AnimeHiatus()
    if raw.get("reason"):
        msg.reason = str(raw["reason"])
    if (hiatus_from := _format_date_value(raw.get("hiatus_from"))) is not None:
        msg.hiatus_from = hiatus_from
    if (hiatus_until := _format_date_value(raw.get("hiatus_until"))) is not None:
        msg.hiatus_until = hiatus_until
    return msg


def _join_episode_ranges(
    ranges: Sequence[tuple[int, int | None]],
) -> list[tuple[int, int | None]]:
    """Join episode ranges that touch or overlap, in ascending order.

    The database stores a song's ranges as one multirange, which joins such ranges itself,
    so joining them here keeps the merged record and the stored song the same. A range
    with no end runs to the last episode and absorbs every range after its start.

    >>> _join_episode_ranges([(13, 24), (1, 12), (30, None), (40, 41)])
    [(1, 24), (30, None)]

    Args:
        ranges: ``(range_start, range_end)`` pairs, ``range_end`` None for a range still in
            use.

    Returns:
        The joined ranges, sorted by start.
    """
    joined: list[tuple[int, int | None]] = []
    for range_start, range_end in sorted(
        ranges, key=lambda episode_range: episode_range[0]
    ):
        if joined:
            last_start, last_end = joined[-1]
            if last_end is None or range_start <= last_end + 1:
                joined_end = (
                    None
                    if last_end is None or range_end is None
                    else max(last_end, range_end)
                )
                joined[-1] = (last_start, joined_end)
                continue
        joined.append((range_start, range_end))
    return joined


def _build_theme_songs(items: Sequence[dict[str, Any]]) -> list[anime_pb2.ThemeSong]:
    """Build one ``ThemeSong`` per title and artist from canonical theme dicts.

    The merge takes the union of every provider's songs, so one song can arrive as several
    entries, for example with ranges that differ by provider or season. A song is stored once
    per list under its title and artist, so those entries become one song carrying all their
    ranges, joined where they touch.

    Args:
        items: Sequence of canonical theme song dictionaries.

    Returns:
        One ``ThemeSong`` message per title and artist.
    """
    ranges_by_song: dict[tuple[str, str | None], list[tuple[int, int | None]]] = {}
    for entry in items:
        song_key = (
            str(entry.get("title") or ""),
            str(entry["artist"]) if entry.get("artist") else None,
        )
        song_ranges = ranges_by_song.setdefault(song_key, [])
        for ep_range in entry.get("episodes") or []:
            range_end = ep_range.get("range_end")
            song_ranges.append(
                (
                    int(ep_range["range_start"]),
                    int(range_end) if range_end is not None else None,
                )
            )

    songs: list[anime_pb2.ThemeSong] = []
    for (title, artist), song_ranges in ranges_by_song.items():
        song = anime_pb2.ThemeSong(title=title)
        if artist is not None:
            song.artist = artist
        for range_start, range_end in _join_episode_ranges(song_ranges):
            proto_range = anime_pb2.EpisodeRange(range_start=range_start)
            if range_end is not None:
                proto_range.range_end = range_end
            song.episodes.append(proto_range)
        songs.append(song)
    return songs


def _build_statistics(raw: dict[str, Any]) -> dict[str, anime_pb2.Statistics]:
    """Convert per-provider statistics dicts into protobuf ``Statistics`` maps.

    Args:
        raw: Mapping of provider slug to canonical statistics dictionary.

    Returns:
        Mapping of provider slug to ``anime_pb2.Statistics``.
    """
    mapped: dict[str, anime_pb2.Statistics] = {}
    for provider, stats in raw.items():
        if not isinstance(stats, dict):
            continue
        proto_stats = anime_pb2.Statistics()
        if stats.get("score") is not None:
            proto_stats.score = float(stats["score"])
        for int_field in ("scored_by", "rank", "popularity", "members", "favorites"):
            if stats.get(int_field) is not None:
                setattr(proto_stats, int_field, int(stats[int_field]))
        for rank_entry in stats.get("contextual_ranks") or []:
            ctx = anime_pb2.ContextualRank(
                rank=int(rank_entry["rank"]),
                context=str(rank_entry.get("context") or ""),
            )
            if rank_entry.get("format"):
                ctx.format = str(rank_entry["format"])
            if rank_entry.get("year") is not None:
                ctx.year = int(rank_entry["year"])
            if rank_entry.get("season"):
                ctx.season = str(rank_entry["season"])
            if rank_entry.get("is_all_time") is not None:
                ctx.is_all_time = bool(rank_entry["is_all_time"])
            proto_stats.contextual_ranks.append(ctx)
        mapped[provider] = proto_stats
    return mapped


def _populate_related_source_material(
    msg: anime_pb2.Anime,
    related_source_material: dict[Any, list[dict[str, Any]]],
) -> None:
    """Populate the ``related_source_material`` map on ``Anime``.

    Args:
        msg: Target ``anime_pb2.Anime`` protobuf message.
        related_source_material: Canonical ``related_source_material`` mapping.
    """
    for rel_key, entries in related_source_material.items():
        target_list = msg.related_source_material[_enum_key(rel_key)]
        for entry in entries:
            item = anime_pb2.RelatedSourceMaterial(
                title=str(entry.get("title") or ""),
                type=_SOURCE_MATERIAL_MAP.get(
                    _enum_key(entry.get("type") or "UNKNOWN"),
                    anime_pb2.SOURCE_MATERIAL_TYPE_UNKNOWN,
                ),
                sources=sorted(str(s) for s in (entry.get("sources") or []) if s),
                images=sorted(str(i) for i in (entry.get("images") or []) if i),
            )
            if entry.get("status"):
                item.status = _ANIME_STATUS_MAP.get(
                    _enum_key(entry["status"]), anime_pb2.ANIME_STATUS_UNKNOWN
                )
            if entry.get("score") is not None:
                item.score = float(entry["score"])
            if entry.get("chapters") is not None:
                item.chapters = int(entry["chapters"])
            if entry.get("volumes") is not None:
                item.volumes = int(entry["volumes"])
            target_list.items.append(item)


def _fill_defined_term(
    defined_term: anime_pb2.DefinedTerm | anime_pb2.ThemeEntry,
    merged_defined_term: dict[str, Any],
) -> None:
    """Fill the name, key and rank of one word, leaving a key or rank the merge did not set unset.

    Args:
        defined_term: Target message mutated in place.
        merged_defined_term: ``{"name", "key", "provider_rank"}`` entry from the merge.
    """
    defined_term.name = str(merged_defined_term["name"])
    if merged_defined_term.get("key"):
        defined_term.key = str(merged_defined_term["key"])
    if merged_defined_term.get("provider_rank") is not None:
        defined_term.provider_rank = int(merged_defined_term["provider_rank"])


def build_defined_term_entries(
    merged_terms: Sequence[Any],
) -> list[anime_pb2.DefinedTerm]:
    """Build the defined terms of one list field, each with its key and rank when the merge set them.

    Args:
        merged_terms: ``{"name", "key", "provider_rank"}`` entries from the merge.

    Returns:
        One ``DefinedTerm`` per entry that has a name.
    """
    defined_terms: list[anime_pb2.DefinedTerm] = []
    for merged_term in merged_terms:
        if not merged_term.get("name"):
            continue
        defined_term = anime_pb2.DefinedTerm()
        _fill_defined_term(defined_term, merged_term)
        defined_terms.append(defined_term)
    return defined_terms


def _build_theme_entries(
    merged_themes: Sequence[Any],
) -> list[anime_pb2.ThemeEntry]:
    """Build the theme entries, each a defined term with its description when it has one.

    Args:
        merged_themes: ``{"name", "key", "provider_rank", "description"}`` entries from
            the merge.

    Returns:
        One ``ThemeEntry`` per theme that has a name.
    """
    theme_entries: list[anime_pb2.ThemeEntry] = []
    for merged_theme in merged_themes:
        if not merged_theme.get("name"):
            continue
        theme_entry = anime_pb2.ThemeEntry()
        _fill_defined_term(theme_entry, merged_theme)
        if merged_theme.get("description"):
            theme_entry.description = str(merged_theme["description"])
        theme_entries.append(theme_entry)
    return theme_entries


def _populate_media_and_links(msg: anime_pb2.Anime, record: dict[str, Any]) -> None:
    """Populate themes, trailers, external links, streaming, and companies.

    Args:
        msg: Target ``anime_pb2.Anime`` protobuf message.
        record: Canonical merged Anime dictionary.
    """
    msg.opening_themes.extend(_build_theme_songs(record.get("opening_themes") or []))
    msg.ending_themes.extend(_build_theme_songs(record.get("ending_themes") or []))
    msg.themes.extend(_build_theme_entries(record.get("themes") or []))
    for trailer in record.get("trailers") or []:
        entry = anime_pb2.TrailerEntry()
        for field in ("source", "title", "thumbnail_source"):
            if trailer.get(field):
                setattr(entry, field, str(trailer[field]))
        msg.trailers.append(entry)
    for ext in record.get("external_sources") or []:
        entry = anime_pb2.ExternalLink(
            platform=str(ext.get("platform") or ""),
            source=str(ext.get("source") or ""),
        )
        for field in ("label", "language"):
            if ext.get(field):
                setattr(entry, field, str(ext[field]))
        msg.external_sources.append(entry)
    for stream in record.get("streaming_sources") or []:
        entry = anime_pb2.StreamingEntry(
            platform=str(stream.get("platform") or ""),
            source=str(stream.get("source") or ""),
            subtitle_languages=sorted(
                str(lang) for lang in (stream.get("subtitle_languages") or []) if lang
            ),
        )
        if stream.get("region"):
            entry.region = str(stream["region"])
        for bool_field in ("is_free", "is_premium_required", "has_dub"):
            if stream.get(bool_field) is not None:
                setattr(entry, bool_field, bool(stream[bool_field]))
        msg.streaming_sources.append(entry)


def _populate_companies_and_nested(
    msg: anime_pb2.Anime, record: dict[str, Any]
) -> None:
    """Populate companies, images, schedule, score, titles, and statistics.

    Args:
        msg: Target ``anime_pb2.Anime`` protobuf message.
        record: Canonical merged Anime dictionary.
    """
    for comp in record.get("companies") or []:
        entry = anime_pb2.CompanyEntry(
            name=str(comp.get("name") or ""),
            sources=sorted(str(s) for s in (comp.get("sources") or []) if s),
            roles=sorted(
                _COMPANY_ROLE_MAP.get(_enum_key(role), anime_pb2.COMPANY_ROLE_UNKNOWN)
                for role in (comp.get("roles") or [])
            ),
        )
        if comp.get("description"):
            entry.description = str(comp["description"])
        msg.companies.append(entry)
    if images := record.get("images"):
        msg.images.covers.extend(str(u) for u in (images.get("covers") or []) if u)
        msg.images.posters.extend(str(u) for u in (images.get("posters") or []) if u)
        msg.images.banners.extend(str(u) for u in (images.get("banners") or []) if u)
    if aired_dates := _build_aired_dates(record.get("aired_dates")):
        msg.aired_dates.CopyFrom(aired_dates)
    if broadcast := _build_broadcast(record.get("broadcast")):
        msg.broadcast.CopyFrom(broadcast)
    if hiatus := _build_hiatus(record.get("hiatus")):
        msg.hiatus.CopyFrom(hiatus)
    if score := record.get("score"):
        for field in ("weighted", "mean", "median"):
            if score.get(field) is not None:
                setattr(msg.score, field, float(score[field]))
    for lang, title_val in (record.get("titles") or {}).items():
        if lang and title_val:
            msg.titles[str(lang)] = str(title_val)
    for prov, stats_msg in _build_statistics(record.get("statistics") or {}).items():
        msg.statistics[prov].CopyFrom(stats_msg)


def _populate_scalar_and_list_fields(
    msg: anime_pb2.Anime,
    record: dict[str, Any],
) -> None:
    """Populate optional scalar, enum, and repeated string fields on ``Anime``.

    Args:
        msg: Target ``anime_pb2.Anime`` protobuf message.
        record: Canonical merged Anime dictionary.
    """
    for str_field in (
        "country_of_origin",
        "plot",
        "setting",
        "spoilers",
        "synopsis",
        "title_english",
        "title_japanese",
    ):
        if record.get(str_field):
            setattr(msg, str_field, str(record[str_field]))
    for int_field in ("duration_seconds", "month", "year"):
        if record.get(int_field) is not None:
            setattr(msg, int_field, int(record[int_field]))
    if record.get("is_nsfw") is not None:
        msg.is_nsfw = bool(record["is_nsfw"])
    if record.get("rating"):
        msg.rating = _ANIME_RATING_MAP.get(
            _enum_key(record["rating"]), anime_pb2.ANIME_RATING_UNKNOWN
        )
    if (
        record.get("season")
        and (season_val := _ANIME_SEASON_MAP.get(_enum_key(record["season"])))
        is not None
    ):
        msg.season = season_val
    if record.get("source_material"):
        msg.source_material = _SOURCE_MATERIAL_MAP.get(
            _enum_key(record["source_material"]),
            anime_pb2.SOURCE_MATERIAL_TYPE_UNKNOWN,
        )
    for list_field in (
        "atmosphere",
        "mood",
        "sources",
        "partial_sources",
        "synonyms",
    ):
        getattr(msg, list_field).extend(
            str(item) for item in (record.get(list_field) or []) if item
        )
    for term_field in ("content_warnings", "demographics", "genres", "tags"):
        getattr(msg, term_field).extend(
            build_defined_term_entries(record.get(term_field) or [])
        )


def build_anime_proto(record: dict[str, Any]) -> anime_pb2.Anime:
    """Convert a canonical merged Anime dictionary into a protobuf ``Anime`` message.

    Args:
        record: Canonical merged Anime dictionary.

    Returns:
        Populated ``shared_proto.v1.anime_pb2.Anime`` message.
    """
    msg = anime_pb2.Anime(
        id=str(record.get("id") or ""),
        entity_type=_ENTITY_TYPE_MAP.get(
            _enum_key(record.get("entity_type") or "ANIME"),
            anime_pb2.ENTITY_TYPE_ANIME,
        ),
        title=str(record.get("title") or ""),
        episode_count=int(record.get("episode_count") or 0),
        status=_ANIME_STATUS_MAP.get(
            _enum_key(record.get("status") or "UNKNOWN"),
            anime_pb2.ANIME_STATUS_UNKNOWN,
        ),
        type=_ANIME_TYPE_MAP.get(
            _enum_key(record.get("type") or "UNKNOWN"),
            anime_pb2.ANIME_TYPE_UNKNOWN,
        ),
    )
    _populate_scalar_and_list_fields(msg, record)
    _populate_media_and_links(msg, record)
    _populate_companies_and_nested(msg, record)
    _populate_related_source_material(msg, record.get("related_source_material") or {})
    sort_anime_proto_lists(msg)
    return msg


def _sort_anime_nested_lists(anime: anime_pb2.Anime) -> None:
    """Sort nested repeated fields inside composite entries on ``Anime``.

    Args:
        anime: Target ``anime_pb2.Anime`` message mutated in place.
    """
    for theme_list in (anime.opening_themes, anime.ending_themes):
        for theme_song in theme_list:
            theme_song.episodes.sort(
                key=lambda ep_range: (
                    ep_range.range_start,
                    ep_range.HasField("range_end"),
                    ep_range.range_end,
                )
            )
    for stats_entry in anime.statistics.values():
        stats_entry.contextual_ranks.sort(
            key=lambda rank_entry: (
                rank_entry.rank,
                rank_entry.context,
                rank_entry.format,
                rank_entry.year,
                rank_entry.season,
                rank_entry.is_all_time,
            )
        )
    for streaming_entry in anime.streaming_sources:
        streaming_entry.subtitle_languages[:] = sorted(
            streaming_entry.subtitle_languages
        )
    for company in anime.companies:
        company.sources[:] = sorted(company.sources)
        company.roles[:] = sorted(company.roles)
    for rel_list in anime.related_source_material.values():
        for related in rel_list.items:
            related.sources[:] = sorted(related.sources)
            related.images[:] = sorted(related.images)


def _sort_related_source_material(anime: anime_pb2.Anime) -> None:
    """Sort the related source material item lists on ``Anime``.

    Args:
        anime: Target ``anime_pb2.Anime`` message mutated in place.
    """
    for rel_list in anime.related_source_material.values():
        rel_list.items.sort(
            key=lambda rel: (
                rel.title,
                rel.type,
                tuple(rel.sources),
                rel.status,
                rel.score,
                rel.chapters,
                rel.volumes,
                tuple(rel.images),
            )
        )


def _theme_sort_key(theme: anime_pb2.ThemeSong) -> tuple[Any, ...]:
    """Build a deterministic comparison key for a ``ThemeSong`` message.

    Args:
        theme: Protobuf ``ThemeSong`` message with sorted episode ranges.

    Returns:
        Tuple of title, artist, and episode range tuples.
    """
    return (
        theme.title,
        theme.artist,
        tuple(
            (ep.range_start, ep.HasField("range_end"), ep.range_end)
            for ep in theme.episodes
        ),
    )


def _sort_defined_term_lists(anime: anime_pb2.Anime) -> None:
    """Sort the genres, tags, demographics, content warnings and themes by key, then name.

    Args:
        anime: Target ``anime_pb2.Anime`` message mutated in place.
    """
    for defined_terms in (
        anime.content_warnings,
        anime.demographics,
        anime.genres,
        anime.tags,
        anime.themes,
    ):
        defined_terms.sort(
            key=lambda defined_term: (defined_term.key, defined_term.name)
        )


def sort_anime_proto_lists(anime: anime_pb2.Anime) -> None:
    """Sort the repeated fields on ``Anime`` for deterministic change hashing.

    The images keep the order the merge gives them, the best provider's first.

    Args:
        anime: Target ``anime_pb2.Anime`` message mutated in place.
    """
    for scalar_list in (
        "atmosphere",
        "mood",
        "sources",
        "partial_sources",
        "synonyms",
    ):
        items = sorted(getattr(anime, scalar_list))
        del getattr(anime, scalar_list)[:]
        getattr(anime, scalar_list).extend(items)
    _sort_defined_term_lists(anime)
    _sort_anime_nested_lists(anime)
    anime.opening_themes.sort(key=_theme_sort_key)
    anime.ending_themes.sort(key=_theme_sort_key)
    anime.trailers.sort(
        key=lambda trailer: (trailer.source, trailer.title, trailer.thumbnail_source)
    )
    anime.external_sources.sort(
        key=lambda link: (link.platform, link.source, link.label, link.language)
    )
    anime.streaming_sources.sort(
        key=lambda entry: (
            entry.platform,
            entry.source,
            entry.region,
            entry.is_free,
            entry.is_premium_required,
            entry.has_dub,
            tuple(entry.subtitle_languages),
        )
    )
    anime.companies.sort(
        key=lambda company: (
            company.name,
            tuple(company.roles),
            tuple(company.sources),
            company.description,
        )
    )
    _sort_related_source_material(anime)
