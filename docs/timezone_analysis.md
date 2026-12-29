# Time Zones

**Last updated**: 2026-12-29

How Echora stores dates and times, and what each provider's dates really mean. The conversion code is `libs/common/src/common/utils/datetime_utils.py`, and every provider's mapper calls it.

## Rules

- **A moment is stored in UTC.** Every column holding a date with a time, such as `aired_from`, `aired_to`, `aired_at` and `next_episode_at`, is a PostgreSQL `timestamptz`.
- **An air date without a time means midnight in Japan.** Providers give the Japanese calendar day, so 4 October 2024 is stored as 3 October 2024, 15:00 UTC.
- **A time of exactly midnight is read the same way, whatever zone it claims.** MyAnimeList's API and AnimeSchedule label a Japanese calendar day as midnight UTC, and no provider sends a true midnight in another zone.
- **Any other time keeps the zone it states** and is converted to UTC.
- **Season, year and month come from the Japanese date**, never from the stored UTC moment. A premiere on 1 April is stored as 31 March, 15:00 UTC, and would otherwise move to the wrong month.
- **Only the page shown to a visitor converts to their own time zone.** The database never holds a visitor's zone.

| Input | Stored |
|---|---|
| `2024-10-04` | `2024-10-03T15:00:00Z` |
| `04.10.2024` (AniSearch) | `2024-10-03T15:00:00Z` |
| `2024-10-04T00:00:00Z` | `2024-10-03T15:00:00Z` |
| `2024-10-04T00:00:00+09:00` | `2024-10-03T15:00:00Z` |
| `2025-09-28T09:30:00+09:00` | `2025-09-28T00:30:00Z` |
| `1759673760` (Unix seconds) | `2025-10-05T14:16:00Z` |
| `2024-10` or `2027` | No date, only the year and the month |

Japan has no daylight saving time, so the offset is nine hours all year.

## Functions

| Function | Use |
|---|---|
| `normalize_to_utc` | Turns a provider's date, time or Unix timestamp into a UTC datetime, by the rules above |
| `to_japan_time` | Reads a stored moment as Japan time, to get back the day the provider stated |
| `determine_anime_season`, `determine_anime_year` | Read the season and year from the date the provider gave |
| `parse_iana_timezone` | Turns `JST` into `Asia/Tokyo` for `anime_broadcast.timezone` |
| `parse_broadcast_time` | Reads a weekly broadcast time as a time of day without a zone |
| `parse_hiatus_date` | Reads a hiatus date as a plain calendar day |

## Values that are not moments

- **The weekly broadcast slot** is a weekday, a time of day and a zone, such as Sunday, 23:15, `Asia/Tokyo`. It is a repeating slot, so it is not converted to UTC. `next_episode_at` holds the exact moment of the next episode.
- **Hiatus dates** are calendar days, stored as `date`, without the midnight rule.

## What each provider gives

| Provider | Field | Example | What it means |
|---|---|---|---|
| **AniList** | `nextAiringEpisode.airingAt` | `1727969160` | The exact moment, in Unix seconds |
| **AniList** | `startDate`, `endDate` | Year, month and day | Japanese calendar day, sometimes without the day or month |
| **Kitsu** | `nextRelease` | `2025-09-28T09:30:00.000+09:00` | The exact moment, in Japan time |
| **Kitsu** | `startDate`, `endDate`, `airdate` | `1999-10-20` | Japanese calendar day |
| **MyAnimeList** | "Aired" on work and episode pages | `Oct 4, 2024` | Japanese calendar day |
| **MyAnimeList** | "Broadcast" | `Sundays at 23:15 (JST)` | Weekly slot in Japan time |
| **AniDB** | `startdate`, `enddate`, `airdate` | `2024-10-04` | Japanese calendar day |
| **Anime-Planet** | `startDate`, `endDate` | `2024-10-04` | Japanese calendar day |
| **AniSearch** | "Published" | `04.10.2024` | Japanese calendar day |
| **AniSearch** | Episode release date | `04. Oct 2024` | Japanese calendar day, read from the episode's Japanese block |
| **AniSearch** | "Broadcast" | `Sunday 23:15 (JST)` | Weekly slot in Japan time |
| **AnimeSchedule** | `premier`, `subPremier`, `dubPremier` | `2024-10-03T00:00:00Z` | A calendar day labelled as midnight UTC |
| **AnimeSchedule** | `jpnTime`, `subTime`, `dubTime` | `2024-11-07T15:26:00Z` | A weekly time of day, in UTC. The date means nothing |
| **AnimeSchedule** | `delayedFrom`, `delayedUntil` | `2025-08-31T00:00:00Z` | Calendar day of a hiatus |

- **Exact moments come only from AniList's `airingAt` and Kitsu's `nextRelease`.** Every other date is a day, whatever time it shows.
- **AnimeSchedule's `jpnTime`, `subTime` and `dubTime` are used for their time of day only.** The date beside it is often old, and it is in the year 2 or 3 when AnimeSchedule knows the time but not the date.
- **AnimeSchedule writes `0001-01-01T00:00:00Z` for a date it does not have.** It is read as no date.
- **AniSearch lists releases per language.** Only the Japanese block gives the air date. The others can name an earlier or later release abroad, such as 13 September 2024 for the first episode of Dandadan, a cinema showing, where the Japanese broadcast was on 4 October.

### One episode as every provider shows it

The first episode of Dandadan aired on 4 October 2024 at 00:26 in Japan, which is 3 October, 15:26 UTC.

| Provider | Value | Stored as |
|---|---|---|
| AniList `airingAt` | `1727969160` | `2024-10-03T15:26:00Z` |
| MyAnimeList, AniDB, Anime-Planet, AniSearch | 4 October 2024 | `2024-10-03T15:00:00Z` |
| AnimeSchedule `premier` | `2024-10-03T00:00:00Z` | `2024-10-02T15:00:00Z` |

## Known gaps

- **AnimeSchedule's premiere can be a day early for a show after midnight.** It gives the UTC day, so Dandadan's premiere reads as 3 October where the Japanese date is 4 October. (ECHO-318)
- **AnimeSchedule's broadcast times lose their zone.** `parse_broadcast_time` keeps only the clock time, so `15:26` UTC is stored as `jp_time` `15:26`, next to the zone `Asia/Tokyo`. The right value is `00:26`. It happens when AnimeSchedule is the provider that supplies `jp_time`. `sub_time` and `dub_time` are in UTC too, and nothing beside them says so. (ECHO-318)

## References

- [Python datetime](https://docs.python.org/3/library/datetime.html)
- [ISO 8601](https://en.wikipedia.org/wiki/ISO_8601)
- [Unix time](https://en.wikipedia.org/wiki/Unix_time)
- [Japan Standard Time](https://en.wikipedia.org/wiki/Japan_Standard_Time)
- [AniList API](https://docs.anilist.co/)
- [Kitsu API](https://kitsu.docs.apiary.io/)
