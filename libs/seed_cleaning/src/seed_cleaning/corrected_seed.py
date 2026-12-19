"""Build the corrected seed for the second pass, and write the cleaned seed.

The cleaned seed, ``cleaned_seed.jsonl``, is every work entry as all of the
run's corrections leave it, one work per line with its source and
partial-source page keys (``write_cleaned_seed``), leaving out the entries
an unsettled review case still holds. The seed load reads it, checked against
its hash in ``cleaned_seed.jsonl.sha256`` (``write_work_page_keys_file``).

Split works are looked for in a second pass, over the entries the first pass
leaves (doubled providers resolved, linked pages added), so a page moved or
added in the first pass is grouped where it now is. Corrections still name the
downloaded seed, though, since the cleaned seed is built from the release plus
corrections. So the corrected seed keeps two things for the second pass:

Each item reads ``<kept>: <why>``.

- Each entry's identity, the seed entry it stands in for or the new entry key
  its pages share: a second-pass correction moving a page into the entry names
  it this way.
- Each page's origin, the seed entry listing it (or the entry it was added
  to), its address, and whether it was added: a second-pass correction names
  the page this way, and an added page stays marked added wherever it goes.

Entries keep the seed's order; corrected entries take their seed entry's place,
entries left without pages are dropped, and new entries come last.
"""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from seed_cleaning.corrected_entries import build_corrected_entries
from seed_cleaning.models import (
    CorrectedEntry,
    CorrectedSeed,
    EntryIdentity,
    PageOrigin,
    SeedCorrection,
)
from work_matching import (
    KnownWorkEntriesFromSeed,
    ProviderPageStore,
    WorkEntry,
    WorkPageKeys,
    find_held_back_entries,
    write_work_page_keys_file,
)


class UnknownPageOriginError(LookupError):
    """A page of a new entry has no correction bringing it in."""

    def __init__(self, page_key: str, identity: EntryIdentity) -> None:
        """Name the page and the new entry holding it.

        Args:
            page_key: The page key with no joining correction.
            identity: The identity of the new entry holding the page.
        """
        super().__init__(
            f"Page {page_key} of new entry {identity.new_entry_key} has no "
            "correction bringing it in"
        )


def build_corrected_seed(
    corrections: Iterable[SeedCorrection],
    known_work_entries: KnownWorkEntriesFromSeed,
    store: ProviderPageStore,
) -> CorrectedSeed:
    """Build every work entry as the corrections leave it, with names for corrections.

    Args:
        corrections: The first pass's seed corrections.
        known_work_entries: Every seed entry.
        store: The fetched pages, for the details of new entries.

    Returns:
        The corrected seed, in the order the module docstring gives.
    """
    corrections = list(corrections)
    identified_entries = list_identified_entries(
        build_corrected_entries(corrections, known_work_entries, store),
        known_work_entries,
    )
    joining_corrections = _index_joining_corrections(corrections)
    return CorrectedSeed(
        KnownWorkEntriesFromSeed.index_work_entries(
            entry for entry, _ in identified_entries
        ),
        {entry.reference_page_key: identity for entry, identity in identified_entries},
        {
            (entry.reference_page_key, page_key): _find_origin(
                identity, page_key, address, joining_corrections
            )
            for entry, identity in identified_entries
            for page_key, address in entry.addresses_by_page_key.items()
        },
    )


def list_identified_entries(
    corrected_entries: Iterable[CorrectedEntry],
    known_work_entries: KnownWorkEntriesFromSeed,
) -> list[tuple[WorkEntry, EntryIdentity]]:
    """List every work entry the corrected entries leave, with its identity.

    Args:
        corrected_entries: The entries some corrections change or create.
        known_work_entries: Every seed entry.

    Returns:
        Each entry with its identity, in the order the module docstring gives.
    """
    corrected_entry_by_seed_reference_page: dict[str, WorkEntry | None] = {}
    identified_new_entries: list[tuple[WorkEntry, EntryIdentity]] = []
    for corrected_entry in corrected_entries:
        if corrected_entry.seed_entry_reference_page is not None:
            corrected_entry_by_seed_reference_page[
                corrected_entry.seed_entry_reference_page
            ] = corrected_entry.entry
        elif corrected_entry.entry is not None:
            identified_new_entries.append(
                (
                    corrected_entry.entry,
                    EntryIdentity(None, corrected_entry.new_entry_key),
                )
            )
    identified_seed_entries = [
        (entry, EntryIdentity(seed_entry.reference_page_key, None))
        for seed_entry in known_work_entries
        if (
            entry := corrected_entry_by_seed_reference_page.get(
                seed_entry.reference_page_key, seed_entry
            )
        )
        is not None
    ]
    return identified_seed_entries + identified_new_entries


def write_cleaned_seed(
    path: str | Path,
    corrected_entries: Iterable[CorrectedEntry],
    known_work_entries: KnownWorkEntriesFromSeed,
    reasons_by_page_key: Mapping[str, Sequence[str]],
) -> dict[str, tuple[str, ...]]:
    """Write the cleaned seed in place of its file, one work per line, with its hash.

    The downloaded release is only read: the cleaned seed is the release with
    every correction applied, written to a file of its own.

    The entries the cases hold back have no line
    (``work_matching.find_held_back_entries``).

    Args:
        path: The cleaned seed JSON Lines file path.
        corrected_entries: The entries every correction of the run changes or
            creates.
        known_work_entries: Every seed entry.
        reasons_by_page_key: The cases holding each page back: the
            unsettled cases the corrections were built from, and the entries
            waiting on them (``split_work_pass.index_holding_reasons``).

    Returns:
        Each held-back entry's reference page, mapped to the sorted names of
        the cases holding it, in the seed's order.
    """
    entries = [
        entry
        for entry, _ in list_identified_entries(corrected_entries, known_work_entries)
    ]
    held_back_entries = find_held_back_entries(entries, reasons_by_page_key)
    write_work_page_keys_file(
        path,
        (
            WorkPageKeys.from_work_entry(entry)
            for entry in entries
            if entry.reference_page_key not in held_back_entries
        ),
    )
    return held_back_entries


def find_move_destination(correction: SeedCorrection) -> EntryIdentity | None:
    """Find the entry a correction moves its page to, as corrections name entries.

    Args:
        correction: A seed correction.

    Returns:
        The seed entry or the new entry the page moves to; None when the page
        stays in the entry listing it.
    """
    if correction.target_entry_reference_page:
        return EntryIdentity(correction.target_entry_reference_page, None)
    if correction.new_entry_key:
        return EntryIdentity(None, correction.new_entry_key)
    return None


def _index_joining_corrections(
    corrections: Iterable[SeedCorrection],
) -> dict[tuple[EntryIdentity, str], SeedCorrection]:
    """Index each correction bringing a page into an entry by that entry and page.

    A page joins the entry its correction moves it to, or, when added without
    a move, the entry it is added to.

    Args:
        corrections: The first pass's seed corrections.

    Returns:
        Each joining correction, by the entry the page joins and the page key.
    """
    joining_corrections: dict[tuple[EntryIdentity, str], SeedCorrection] = {}
    for correction in corrections:
        destination = find_move_destination(correction)
        if destination is None and correction.is_added_page:
            destination = EntryIdentity(correction.entry_reference_page, None)
        if destination is not None:
            joining_corrections[destination, correction.page_key] = correction
    return joining_corrections


def _find_origin(
    identity: EntryIdentity,
    page_key: str,
    address: str,
    joining_corrections: dict[tuple[EntryIdentity, str], SeedCorrection],
) -> PageOrigin:
    """Return a page's origin: the correction that brought it in, else its own entry.

    Args:
        identity: The identity of the entry holding the page.
        page_key: The page key within the entry.
        address: The page's address on the entry.
        joining_corrections: Corrections indexed by destination entry identity
            and page key.

    Returns:
        The page's origin in the downloaded seed.

    Raises:
        UnknownPageOriginError: A page of a new entry has no joining correction.
    """
    joining_correction = joining_corrections.get((identity, page_key))
    if joining_correction is not None:
        return PageOrigin(
            joining_correction.entry_reference_page,
            joining_correction.address,
            joining_correction.is_added_page,
        )
    if identity.seed_entry_reference_page is None:
        raise UnknownPageOriginError(page_key, identity)
    return PageOrigin(identity.seed_entry_reference_page, address)


def translate_corrected_seed_corrections(
    corrections: Iterable[SeedCorrection],
    corrected_seed: CorrectedSeed,
) -> tuple[SeedCorrection, ...]:
    """Translate corrections written against a corrected seed to the downloaded seed.

    Args:
        corrections: Corrections produced by placing groups of ``corrected_seed``.
        corrected_seed: The corrected seed holding each page's origin and each
            entry's identity in the downloaded seed.

    Returns:
        The corrections rewritten to name pages by their origin and entries by
        their downloaded-seed identity.
    """
    return tuple(
        _translate_correction(correction, corrected_seed) for correction in corrections
    )


def _translate_correction(
    correction: SeedCorrection,
    corrected_seed: CorrectedSeed,
) -> SeedCorrection:
    """Translate one correction from corrected-seed names to downloaded-seed names.

    Args:
        correction: A correction written against an entry of ``corrected_seed``.
        corrected_seed: The corrected seed holding each page's origin and each
            entry's identity in the downloaded seed.

    Returns:
        The correction rewritten with downloaded-seed origin and destination names.
    """
    origin = corrected_seed.find_page_origin(
        correction.entry_reference_page, correction.page_key
    )
    target_entry_reference_page, new_entry_key = _translate_primary_destination(
        correction, origin, corrected_seed
    )
    partial_entry_reference_pages, partial_new_entry_keys = (
        _translate_partial_destinations(correction, corrected_seed)
    )
    return correction.model_copy(
        update={
            "entry_reference_page": origin.entry_reference_page,
            "address": origin.address,
            "is_added_page": origin.is_added_page,
            "target_entry_reference_page": target_entry_reference_page,
            "new_entry_key": new_entry_key,
            "partial_entry_reference_pages": partial_entry_reference_pages,
            "partial_new_entry_keys": partial_new_entry_keys,
        }
    )


def _translate_primary_destination(
    correction: SeedCorrection,
    origin: PageOrigin,
    corrected_seed: CorrectedSeed,
) -> tuple[str | None, str | None]:
    """Translate a correction's primary destination to downloaded-seed names.

    Args:
        correction: The second-pass correction to translate.
        origin: The page's downloaded-seed origin.
        corrected_seed: The corrected seed holding each entry's identity.

    Returns:
        A ``(target_entry_reference_page, new_entry_key)`` pair, both None when
        dropped or staying in ``origin.entry_reference_page``.
    """
    if correction.is_dropped_page:
        return None, None
    if correction.target_entry_reference_page is not None:
        identity = corrected_seed.identity_by_reference_page[
            correction.target_entry_reference_page
        ]
        destination = (identity.seed_entry_reference_page, identity.new_entry_key)
    elif correction.new_entry_key is not None:
        destination = (None, correction.new_entry_key)
    else:
        identity = corrected_seed.identity_by_reference_page[
            correction.entry_reference_page
        ]
        destination = (identity.seed_entry_reference_page, identity.new_entry_key)
    if destination == (origin.entry_reference_page, None):
        return None, None
    return destination


def _translate_partial_destinations(
    correction: SeedCorrection,
    corrected_seed: CorrectedSeed,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Translate a correction's partial destinations to downloaded-seed names.

    Args:
        correction: The second-pass correction whose partial destinations are
            translated.
        corrected_seed: The corrected seed holding each entry's identity.

    Returns:
        The translated ``(partial_entry_reference_pages, partial_new_entry_keys)``
        tuples.
    """
    partial_entry_reference_pages: list[str] = []
    partial_new_entry_keys = list(correction.partial_new_entry_keys)
    for reference_page in correction.partial_entry_reference_pages:
        identity = corrected_seed.identity_by_reference_page[reference_page]
        if identity.seed_entry_reference_page is not None:
            partial_entry_reference_pages.append(identity.seed_entry_reference_page)
        if identity.new_entry_key is not None:
            partial_new_entry_keys.append(identity.new_entry_key)
    return tuple(partial_entry_reference_pages), tuple(partial_new_entry_keys)
