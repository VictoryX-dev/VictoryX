//! Unified backing identity and unbounded cross-segment span index (F-07, F-08).
//!
//! `BackingId` wraps the runtime's monotonic, globally unique shadow identifier
//! (`Shadow::id()` in `victory-gpu`), eliminating secondary ID allocators,
//! reverse maps, and ABA collisions on guest VA reuse.
//!
//! [`SpanOverlapIndex`] tracks live loose windows and named buffers with dynamic
//! maximum span tracking (`lens`), supporting exact covering-span lookup and
//! overlapping-sibling queries without any arbitrary `.take(N)` truncation.

use std::collections::{BTreeMap, HashMap};

/// Guest memory page granularity (64 KiB, matching VictoryX write-watch blocks).
pub const PAGE_SIZE: u64 = 64 * 1024;
/// Sub-page dirty/copy granularity (4 KiB, matching Windows virtual pages).
pub const SUBPAGE_SIZE: u64 = 4 * 1024;
/// Canonical loose window segment size (4 MiB = 64 x 64 KiB pages).
pub const SEGMENT_BYTES: u64 = 4 * 1024 * 1024;
/// Number of 64 KiB pages in one canonical 4 MiB loose segment.
pub const SEGMENT_PAGES: usize = (SEGMENT_BYTES / PAGE_SIZE) as usize;
/// Full 16-bit subpage mask covering all sixteen 4 KiB subpages in a 64 KiB page.
pub const FULL_SUBPAGE_MASK: u16 = 0xFFFF;

/// Globally unique, monotonic backing resource identity (ABA-free).
///
/// In `victory-gpu`, this directly wraps `Shadow::id()` (allocated from a single
/// monotonic `AtomicU64` starting at 1), so a recreated buffer at a reused guest
/// VA always receives a strictly distinct `BackingId`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackingId(pub u64);

/// Maps a guest virtual range `[address, end)` onto its canonical 4 MiB-aligned
/// loose segment span `(span_start, span_len)`:
///
/// * If `[address, end)` lies within a single 4 MiB cell, returns
///   `(cell_base, SEGMENT_BYTES)`.
/// * If `[address, end)` crosses one or more 4 MiB boundaries (for example a
///   vertex, index, indirect, or root buffer straddling cell `K` and `K+1`),
///   returns the contiguous 4 MiB-aligned multi-cell span covering `[address, end)`
///   so host views are never truncated.
#[inline]
pub fn canonical_loose_span(address: u64, end: u64) -> (u64, u64) {
    let first_cell = (address / SEGMENT_BYTES) * SEGMENT_BYTES;
    let effective_end = end.max(address.saturating_add(1));
    let last_byte = effective_end.saturating_sub(1);
    let last_cell = (last_byte / SEGMENT_BYTES) * SEGMENT_BYTES;
    let span_len = last_cell
        .saturating_sub(first_cell)
        .saturating_add(SEGMENT_BYTES);
    (first_cell, span_len)
}

/// Active backing entry tracked by [`SpanOverlapIndex`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanEntry {
    pub id: BackingId,
    pub start: u64,
    pub len: u64,
    pub is_loose: bool,
}

impl SpanEntry {
    #[inline]
    pub fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }

    #[inline]
    pub fn covers(&self, start: u64, end: u64) -> bool {
        self.start <= start && self.end() >= end
    }

    #[inline]
    pub fn overlaps(&self, start: u64, end: u64) -> bool {
        start < end && self.start < end && start < self.end()
    }
}

/// Live backing span index with dynamic maximum-length tracking and exact
/// removal on shadow retirement.
///
/// Eliminates both unbounded metadata leaks (F-07) and hardcoded `.take(16)`
/// truncation bugs across nested or staggered cross-4 MiB spans (F-08).
#[derive(Debug, Default)]
pub struct SpanOverlapIndex {
    by_id: HashMap<BackingId, SpanEntry>,
    by_start: BTreeMap<(u64, BackingId), SpanEntry>,
    lens: BTreeMap<u64, usize>,
    loose_count: usize,
    named_count: usize,
    loose_bytes: u64,
}

impl SpanOverlapIndex {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts or replaces an active backing span.
    pub fn insert(&mut self, id: BackingId, start: u64, len: u64, is_loose: bool) {
        if len == 0 {
            return;
        }
        if self.by_id.contains_key(&id) {
            self.remove(id);
        }
        let entry = SpanEntry {
            id,
            start,
            len,
            is_loose,
        };
        self.by_id.insert(id, entry);
        self.by_start.insert((start, id), entry);
        *self.lens.entry(len).or_insert(0) += 1;
        if is_loose {
            self.loose_count += 1;
            self.loose_bytes = self.loose_bytes.saturating_add(len);
        } else {
            self.named_count += 1;
        }
    }

    /// Removes a retired backing span, updating `max_span_len()` and counters.
    pub fn remove(&mut self, id: BackingId) -> Option<SpanEntry> {
        let entry = self.by_id.remove(&id)?;
        self.by_start.remove(&(entry.start, id));
        if let Some(count) = self.lens.get_mut(&entry.len) {
            if *count <= 1 {
                self.lens.remove(&entry.len);
            } else {
                *count -= 1;
            }
        }
        if entry.is_loose {
            self.loose_count = self.loose_count.saturating_sub(1);
            self.loose_bytes = self.loose_bytes.saturating_sub(entry.len);
        } else {
            self.named_count = self.named_count.saturating_sub(1);
        }
        Some(entry)
    }

    /// Maximum byte length among all currently live spans (`0` when empty).
    #[inline]
    pub fn max_span_len(&self) -> u64 {
        self.lens.last_key_value().map_or(0, |(&len, _)| len)
    }

    /// Returns whether `id` is currently tracked.
    #[inline]
    pub fn contains(&self, id: BackingId) -> bool {
        self.by_id.contains_key(&id)
    }

    /// Total number of live tracked spans (loose + named).
    #[inline]
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Returns `true` if no spans are tracked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    #[inline]
    pub fn loose_count(&self) -> usize {
        self.loose_count
    }

    #[inline]
    pub fn named_count(&self) -> usize {
        self.named_count
    }

    #[inline]
    pub fn loose_bytes(&self) -> u64 {
        self.loose_bytes
    }

    /// Finds a live loose span covering `[start, start + len)`, preferring the
    /// longest covering span (matching `shadow::within_of`).
    ///
    /// Uses `max_span_len()` to bound the backward `BTreeMap` scan exactly, so
    /// wide multi-cell spans are never missed regardless of how many smaller
    /// spans start between `span.start` and `start`.
    pub fn find_covering_loose(&self, start: u64, len: u64) -> Option<SpanEntry> {
        let max_len = self.max_span_len();
        if max_len == 0 || len == 0 {
            return None;
        }
        let end = start.saturating_add(len);
        let low = start.saturating_sub(max_len);
        let mut best: Option<SpanEntry> = None;
        for (_, &entry) in self
            .by_start
            .range((low, BackingId(0))..=(start, BackingId(u64::MAX)))
        {
            if entry.is_loose && entry.covers(start, end) && best.is_none_or(|b| entry.len > b.len)
            {
                best = Some(entry);
            }
        }
        best
    }

    /// Appends every live backing (`BackingId`) — both loose windows AND named
    /// buffers — whose byte range overlaps `[start, end)`, excluding `exclude`.
    ///
    /// Bounded dynamically by `max_span_len()`, with no arbitrary entry cap.
    pub fn overlapping_siblings(
        &self,
        start: u64,
        end: u64,
        exclude: Option<BackingId>,
        out: &mut Vec<BackingId>,
    ) {
        let max_len = self.max_span_len();
        if max_len == 0 || start >= end {
            return;
        }
        let low = start.saturating_sub(max_len);
        for (_, &entry) in self
            .by_start
            .range((low, BackingId(0))..(end, BackingId(0)))
        {
            if exclude != Some(entry.id) && entry.overlaps(start, end) {
                out.push(entry.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_loose_span_handles_single_and_multi_cell_ranges() {
        let s = SEGMENT_BYTES;
        assert_eq!(canonical_loose_span(s * 2 + 128, s * 2 + 512), (s * 2, s));
        assert_eq!(
            canonical_loose_span(s * 2 + s - 4096, s * 3 + 4096),
            (s * 2, s * 2)
        );
        assert_eq!(
            canonical_loose_span(s * 2 + s - 4096, s * 4 + 4096),
            (s * 2, s * 3)
        );
    }

    #[test]
    fn span_overlap_index_handles_25_nested_cross_spans_and_named_siblings_without_truncation() {
        let mut idx = SpanOverlapIndex::new();
        let s = SEGMENT_BYTES;

        // Wide 32-cell loose cross-span starting at cell 0.
        idx.insert(BackingId(1), 0, s * 32, true);
        // 25 smaller nested loose spans starting at cells 1..=25 (exceeds former .take(16) cap!).
        for i in 1..=25u64 {
            idx.insert(BackingId(100 + i), s * i, s, true);
        }
        // Named buffer inside cell 26.
        idx.insert(BackingId(500), s * 26 + 0x1000, 0x20000, false);

        // Query in cell 26 MUST still find the wide span BackingId(1) starting at cell 0!
        let cov = idx.find_covering_loose(s * 26 + 0x4000, 0x1000).unwrap();
        assert_eq!(cov.id, BackingId(1));

        // Overlapping siblings for [cell 26 + 0x1000, cell 26 + 0x5000) excluding BackingId(1)
        // MUST include named buffer BackingId(500).
        let mut sibs = Vec::new();
        idx.overlapping_siblings(
            s * 26 + 0x1000,
            s * 26 + 0x5000,
            Some(BackingId(1)),
            &mut sibs,
        );
        assert_eq!(sibs, vec![BackingId(500)]);

        // Overlapping siblings excluding named buffer BackingId(500) MUST include wide BackingId(1).
        sibs.clear();
        idx.overlapping_siblings(
            s * 26 + 0x1000,
            s * 26 + 0x5000,
            Some(BackingId(500)),
            &mut sibs,
        );
        assert_eq!(sibs, vec![BackingId(1)]);

        // Removing all entries shrinks max_span_len and leaves zero leaked metadata.
        assert!(idx.remove(BackingId(1)).is_some());
        assert_eq!(idx.max_span_len(), s);
        for i in 1..=25u64 {
            assert!(idx.remove(BackingId(100 + i)).is_some());
        }
        assert!(idx.remove(BackingId(500)).is_some());
        assert!(idx.is_empty());
        assert_eq!(idx.max_span_len(), 0);
        assert_eq!(idx.loose_bytes(), 0);
    }
}
