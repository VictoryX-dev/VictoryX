//! Transient-zero validity and range invalidation helpers shared between
//! `victory-prebuild` and `victory-gpu` (`VICTORY_NO_CACHE_ZEROS=1`).
//!
//! When a guest virtual-memory read fails because pages are concurrently
//! unmapped or remapped, host copies must neither overwrite authoritative GPU
//! or previously valid data with zeros nor leave cached page / whole-range
//! freshness entries stamped as up to date.

/// Returns `true` if two half-open byte intervals `[a_start, a_end)` and
/// `[b_start, b_end)` have a non-empty intersection.
#[inline]
pub fn ranges_overlap(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> bool {
    a_start < a_end && b_start < b_end && a_start < b_end && b_start < a_end
}

/// Clears every cached whole-range freshness entry `(r_from, r_to, gen)` in
/// `ranges` that overlaps `[from, to)` back to `(0, 0, 0)`.
///
/// Returns the number of range slots invalidated.
#[inline]
pub fn invalidate_overlapping_ranges(
    ranges: &mut [(usize, usize, u64)],
    from: usize,
    to: usize,
) -> usize {
    if from >= to {
        return 0;
    }
    let mut cleared = 0usize;
    for slot in ranges.iter_mut() {
        if slot.2 != 0 && ranges_overlap(slot.0, slot.1, from, to) {
            *slot = (0, 0, 0);
            cleared += 1;
        }
    }
    cleared
}

/// Invalidates both per-page freshness stamps (`pages`) and cached whole-range
/// freshness entries (`ranges`) covering guest byte interval `[from, to)`.
///
/// Every page overlapping `[from, to)` is cleared to `0` unconditionally (so
/// both full-page and partial-page transient failures are forced to re-read on
/// the next refresh even if an earlier whole-page or whole-range generation was
/// cached).
///
/// Returns the number of per-page entries cleared.
pub fn invalidate_copied_state(
    pages: &mut [u64],
    ranges: &mut [(usize, usize, u64)],
    base_page: usize,
    page_size: usize,
    from: usize,
    to: usize,
) -> usize {
    if from >= to || page_size == 0 {
        return 0;
    }
    invalidate_overlapping_ranges(ranges, from, to);
    let first_page = from / page_size;
    let last_page = (to - 1) / page_size;
    let mut cleared = 0usize;
    for page in first_page..=last_page {
        if let Some(idx) = page.checked_sub(base_page)
            && let Some(slot) = pages.get_mut(idx)
            && *slot != 0
        {
            *slot = 0;
            cleared += 1;
        }
    }
    cleared
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 64 << 10;

    #[test]
    fn overlapping_ranges_are_cleared_while_disjoint_ranges_survive() {
        let mut ranges = [(0x1000, 0x5000, 5), (0x8000, 0xC000, 7)];
        let cleared = invalidate_overlapping_ranges(&mut ranges, 0x4000, 0x6000);
        assert_eq!(cleared, 1);
        assert_eq!(ranges[0], (0, 0, 0));
        assert_eq!(ranges[1], (0x8000, 0xC000, 7));

        // Adjacent (touching, non-overlapping) range must not be invalidated.
        let cleared_adj = invalidate_overlapping_ranges(&mut ranges, 0xC000, 0xD000);
        assert_eq!(cleared_adj, 0);
        assert_eq!(ranges[1], (0x8000, 0xC000, 7));
    }

    #[test]
    fn copied_state_clears_prior_gen_pages_and_cached_ranges_for_partial_and_full_spans() {
        let base = 0x10_0000 / PAGE;
        let mut pages = [5u64, 5, 10, 5];
        let mut ranges = [(0x10_0000, 0x14_0000, 5), (0x12_0000, 0x13_0000, 10)];

        // Transient zero across a partial subrange touching pages 1 and 2.
        let cleared =
            invalidate_copied_state(&mut pages, &mut ranges, base, PAGE, 0x11_8000, 0x12_4000);
        assert_eq!(cleared, 2);
        assert_eq!(pages, [5, 0, 0, 5]);
        // Both whole-range entries overlapped [0x11_8000, 0x12_4000) and must be cleared.
        assert_eq!(ranges, [(0, 0, 0), (0, 0, 0)]);
    }
}
