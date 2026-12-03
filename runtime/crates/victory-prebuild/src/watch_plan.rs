//! Reservation-safe write-watch range planner (`F-11`, `F-13`, `N-08`).
//!
//! Coalesces strictly overlapping write-watch spans (`a < last.1`) **only** when
//! they belong to the same non-zero Win32 `AllocationBase` (`region_id != 0`)
//! using reusable scratch buffers so `victory-gpu`'s `Host::submit` Pass 1
//! avoids per-submission `Vec` churn while **never** merging:
//! * merely touching ranges (`a == last.1`), or
//! * strictly overlapping spans from distinct Win32 `VirtualAlloc` / `MapViewOfFile`
//!   allocations (`region_id_a != region_id_b` or `region_id == 0`), which would
//!   poison a valid write-watched range into a refused `GetWriteWatch` call.

/// Reusable reservation-safe write-watch range coalescer.
#[derive(Debug, Default)]
pub struct WatchRangePlanner {
    entries: Vec<(usize, usize, usize)>, // (region_id, from, to)
    output: Vec<(usize, usize)>,
}

impl WatchRangePlanner {
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            output: Vec::new(),
        }
    }

    /// Resets the scratch buffers for a new submission without releasing their
    /// backing allocations.
    #[inline]
    pub fn begin(&mut self) {
        self.entries.clear();
        self.output.clear();
    }

    /// Appends a candidate byte range `[from, to)` tagged with Win32
    /// `AllocationBase` `region_id`.
    ///
    /// Pass `region_id = 0` for spans with unknown or mixed reservation
    /// identity so they are emitted intact and **never** merged into any
    /// neighboring span (`N-08`). Empty/inverted ranges are ignored.
    #[inline]
    pub fn push_in_region(&mut self, from: usize, to: usize, region_id: usize) {
        if from < to {
            self.entries.push((region_id, from, to));
        }
    }

    /// Convenience wrapper tagging `[from, to)` into a single default region
    /// (`region_id = 1`) for callers whose inputs are already known to share
    /// one allocation or for strict-overlap boundary tests (`F-13`).
    #[inline]
    pub fn push(&mut self, from: usize, to: usize) {
        self.push_in_region(from, to, 1);
    }

    /// Sorts and merges **strictly overlapping** ranges (`a < last.1`) that
    /// share the same non-zero `region_id`, returning the coalesced slice.
    ///
    /// * Merely touching ranges (`a == last.1`) are kept separate (`F-13`).
    /// * Overlapping ranges with different `region_id`s or `region_id == 0` are
    ///   kept separate so a cross-reservation span can never poison a valid
    ///   write-watched reservation (`N-08`).
    pub fn finish(&mut self) -> &[(usize, usize)] {
        self.output.clear();
        if self.entries.is_empty() {
            return &self.output;
        }
        if self.entries.len() == 1 {
            let (_, a, b) = self.entries[0];
            self.output.push((a, b));
            return &self.output;
        }
        self.entries.sort_unstable();
        let (mut cur_region, mut cur_from, mut cur_to) = self.entries[0];
        for &(region, from, to) in &self.entries[1..] {
            if region != 0 && region == cur_region && from < cur_to {
                cur_to = cur_to.max(to);
            } else {
                self.output.push((cur_from, cur_to));
                cur_region = region;
                cur_from = from;
                cur_to = to;
            }
        }
        self.output.push((cur_from, cur_to));
        // Restore canonical ascending `(from, to)` address order after
        // region-scoped coalescing so mixed `region_id == 0` / `region_id > 0`
        // spans are emitted monotonically (R3-1).
        self.output.sort_unstable();
        &self.output
    }

    /// Copies the finalized spans into `dst` (reusing `dst`'s capacity) so
    /// callers can release any planner borrow/lock before `watch::ask_once` or
    /// GPU waits (`N-08`).
    pub fn copy_into(&self, dst: &mut Vec<(usize, usize)>) {
        dst.clear();
        dst.extend_from_slice(&self.output);
    }

    /// Returns the currently prepared slice.
    #[inline]
    pub fn as_slice(&self) -> &[(usize, usize)] {
        &self.output
    }

    /// Current scratch capacity (for zero-allocation reuse tests).
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.capacity().min(self.output.capacity())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_strictly_overlapping_but_never_touching_reservations_f13() {
        let mut planner = WatchRangePlanner::new();
        // Two touching 64 KiB reservations meeting at 0x1_0040_0000 MUST NOT merge.
        planner.begin();
        planner.push(0x1_003F_0000, 0x1_0040_0000);
        planner.push(0x1_0040_0000, 0x1_0041_0000);
        assert_eq!(
            planner.finish(),
            &[
                (0x1_003F_0000, 0x1_0040_0000),
                (0x1_0040_0000, 0x1_0041_0000)
            ],
            "touching ranges across a 64 KiB reservation boundary MUST NOT merge (F-13)"
        );

        // Strictly overlapping ranges inside one reservation DO merge.
        let cap_before = planner.capacity();
        planner.begin();
        planner.push(0x2_0002_0000, 0x2_0005_0000);
        planner.push(0x2_0000_0000, 0x2_0003_0000);
        planner.push(0x2_0004_0000, 0x2_0004_8000);
        planner.push(0x2_0005_0000, 0x2_0006_0000); // touches 0x2_0005_0000 -> kept separate!
        planner.push(0x2_0001_0000, 0x2_0001_0000); // empty -> ignored
        assert_eq!(
            planner.finish(),
            &[
                (0x2_0000_0000, 0x2_0005_0000),
                (0x2_0005_0000, 0x2_0006_0000)
            ]
        );
        assert!(planner.capacity() >= cap_before);
    }

    #[test]
    fn strictly_overlapping_cross_reservation_spans_never_poison_valid_region_n08() {
        let mut planner = WatchRangePlanner::new();
        planner.begin();
        // Valid write-watched buffer wholly inside reservation R1 (AllocationBase 0x1_0000_0000).
        planner.push_in_region(0x1_003E_0000, 0x1_0040_0000, 0x1_0000_0000);
        // Overlapping sibling inside the SAME reservation R1 merges cleanly.
        planner.push_in_region(0x1_003D_0000, 0x1_003F_0000, 0x1_0000_0000);
        // Cross-reservation / unsplit span (region_id = 0) overlapping R1 | V2 MUST NOT merge!
        planner.push_in_region(0x1_003F_0000, 0x1_0041_0000, 0);
        // Output MUST be strictly sorted in ascending `(from, to)` order even when
        // mixing `region_id == 0` with `region_id > 0` (R3-1).
        assert_eq!(
            planner.finish(),
            &[
                (0x1_003D_0000, 0x1_0040_0000),
                (0x1_003F_0000, 0x1_0041_0000),
            ],
            "region-scoped coalescing must return ranges in exact ascending address order (R3-1)"
        );

        // Exact reproduction of CI failure R3-1: overlapping ranges in R1 (`region_id > 0`)
        // followed by a touching non-overlapping range in R2 (`region_id == 0`).
        planner.begin();
        planner.push_in_region(0x2_0000_0000, 0x2_0000_A000, 0x2_0000_0000);
        planner.push_in_region(0x2_0000_6000, 0x2_0001_0000, 0x2_0000_0000);
        planner.push_in_region(0x2_0001_0000, 0x2_0002_0000, 0);
        assert_eq!(
            planner.finish(),
            &[
                (0x2_0000_0000, 0x2_0001_0000),
                (0x2_0001_0000, 0x2_0002_0000),
            ],
            "mixed region_id > 0 and region_id == 0 touching spans must stay in ascending order (R3-1)"
        );
    }
}
