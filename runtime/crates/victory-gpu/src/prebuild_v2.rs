//! Reversible integration bridge for VictoryX Prebuilding Architecture v2
//! (`VICTORY_PREBUILD_V2=1`; off by default to preserve the existing public
//! implementation as a rollback baseline; strictly startup-only).
//!
//! Also hosts the narrowly scoped standalone correctness switch
//! `VICTORY_NO_CACHE_ZEROS=1` (independently A/B-capable via `VICTORY_AB` in
//! diagnostics builds, and automatically active under `VICTORY_PREBUILD_V2=1`)
//! which prevents transient guest remap/unmap zero-reads from overwriting
//! authoritative GPU/prior bytes or stamping pages/ranges fresh.
//!
//! Connects [`victory_prebuild`]'s 5 production primitives into `victory-gpu`:
//!
//! 1. **Unified backing identity & cross-segment overlap coherence (`shadow.rs`, `backing.rs`)**:
//!    Uses `BackingId(shadow.id())` directly with `SpanOverlapIndex` (pruned on
//!    every shadow retirement path), canonical 4 MiB loose spans and contiguous
//!    multi-cell spans, unbounded `served_within` lookup, and overlap stale fan-out.
//! 2. **Transient-zero protection (`shadow.rs`, `host.rs`, `host/send.rs`, `transient_zero.rs`)**:
//!    Preserves fallback GPU/prior bytes on unmapped guest holes and invalidates
//!    both `copied.pages` and overlapping `copied.ranges` across direct and
//!    deferred paths using exact per-worker `thread_source_zero_count()`.
//! 3. **Submission-ordered GPU coherence (`host/draw_inputs.rs`, `host/place.rs`, `host.rs`, `queue.rs`, `coherence.rs`)**:
//!    Recording-time draw-input aliasing uses strictly per-list state honoring
//!    `can_alias_inputs(p)` and explicit `RequiresSync` GPU subrange merges;
//!    global `CoherenceTracker` publishes in submission order with real queue
//!    sync edges, cross-queue WAR reader hazard checks, and unconditional fence
//!    retirement in `on_fence_landed`.
//! 4. **Unified close-time prep & reservation-safe watch planning (`host/fold.rs`, `host.rs`, `watch_plan.rs`)**:
//!    Enables `fold::on()` at `HostList::close()` (accelerating all 4 submission
//!    passes without a duplicate template pass) and coalesces dynamic
//!    `shadow.asked_ahead()` spans through reusable `WatchRangePlanner` without
//!    merging touching Win32 `VirtualAlloc` reservations.
//! 5. **Guest-safe compact recording retention, adaptive eviction & off-lane rematerialization (`list/thin.rs`, `list.rs`, `eviction.rs`)**:
//!    Retains eligible closed thin recordings via weak watcher invalidation
//!    (never `AddRef`-ing guest COM objects), fails loudly on rematerialization
//!    errors instead of dropping lists, evicts lazily via `AdaptiveEvictionPolicy`,
//!    and schedules rematerialization off `victory-submit` onto `victory-list-*`.
//! 6. **Stall-free concurrent replay for immutable lists (`host/replay.rs`, `host.rs`)**:
//!    Precomputes lock-free `AtomicBool` replay safety at `HostList::close()`
//!    (disqualifying any GPU UAV write even on in-place/`VICTORY_WC_NO_BACK` early
//!    returns) with zero hot-path overhead when `VICTORY_PREBUILD_V2=0`.

use std::sync::OnceLock;

#[cfg(test)]
thread_local! {
    static TEST_PREBUILD_V2: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// RAII thread-local override for [`on`] in unit/integration tests so CI runs
/// can exercise `VICTORY_PREBUILD_V2=1` production paths without mutating
/// process environment variables or racing with parallel test threads.
#[cfg(test)]
pub(crate) struct ScopedPrebuildV2(Option<bool>);

#[cfg(test)]
impl ScopedPrebuildV2 {
    pub(crate) fn enable() -> Self {
        let prev = TEST_PREBUILD_V2.with(|c| c.replace(Some(true)));
        Self(prev)
    }

    pub(crate) fn disable() -> Self {
        let prev = TEST_PREBUILD_V2.with(|c| c.replace(Some(false)));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for ScopedPrebuildV2 {
    fn drop(&mut self) {
        TEST_PREBUILD_V2.with(|c| c.set(self.0));
    }
}

/// Whether Prebuilding Architecture v2 is enabled (`VICTORY_PREBUILD_V2=1`).
///
/// Defaults to `false` so the existing public implementation remains intact as
/// a rollback baseline. Strictly startup-only (never toggled mid-run via
/// `VICTORY_AB`, because V2 changes shadow keying, coherence tracking, and
/// recording lifecycle invariants across submissions).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_PREBUILD_V2.with(std::cell::Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = crate::switch::on("VICTORY_PREBUILD_V2");
        if enabled {
            tracing::info!(
                "VICTORY_PREBUILD_V2=1: canonical loose segments, compact idle eviction & rematerialization, submission-ordered coherence, and transient-zero guard enabled"
            );
        }
        enabled
    })
}

#[cfg(test)]
thread_local! {
    static TEST_NO_CACHE_ZEROS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// RAII thread-local override for [`no_cache_zeros`] in unit/integration tests
/// so CI runs can exercise `VICTORY_NO_CACHE_ZEROS=1` without mutating process
/// environment variables or racing with parallel test threads.
#[cfg(test)]
pub(crate) struct ScopedNoCacheZeros(Option<bool>);

#[cfg(test)]
impl ScopedNoCacheZeros {
    pub(crate) fn enable() -> Self {
        let prev = TEST_NO_CACHE_ZEROS.with(|c| c.replace(Some(true)));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for ScopedNoCacheZeros {
    fn drop(&mut self) {
        TEST_NO_CACHE_ZEROS.with(|c| c.set(self.0));
    }
}

/// Whether transient zero-filled guest reads during concurrent remaps are
/// prevented from being stamped fresh into shadow page tables
/// (`VICTORY_NO_CACHE_ZEROS=1`, or implied by `VICTORY_PREBUILD_V2=1`).
///
/// Defaults to `false` when both switches are off so legacy behavior is
/// preserved verbatim. Supports live A/B toggling via `VICTORY_AB` in
/// diagnostics builds so the transient-zero correctness fix can be validated
/// independently of the broader Prebuild v2 architecture.
pub fn no_cache_zeros() -> bool {
    #[cfg(test)]
    if let Some(forced) = TEST_NO_CACHE_ZEROS.with(std::cell::Cell::get) {
        return forced;
    }
    if on() {
        return true;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(active) = crate::ab::pick("VICTORY_NO_CACHE_ZEROS") {
        return active;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = crate::switch::on("VICTORY_NO_CACHE_ZEROS");
        if enabled {
            tracing::info!(
                "VICTORY_NO_CACHE_ZEROS=1: transient remap/unmap zero-reads will not be stamped fresh in shadow page tables"
            );
        }
        enabled
    })
}

#[cfg(windows)]
mod win {
    use std::cell::Cell;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

    use victory_prebuild::{
        BackingId, CoherenceTracker, InputResolution, QueueId, SpanOverlapIndex, WatchRangePlanner,
        WriteKind, canonical_loose_span,
    };

    use crate::shadow::Shadow;

    thread_local! {
        /// Active guest queue identity (unique per guest `ID3D12CommandQueue`
        /// instance, >= 16, or reserved `0`/`2`/`3` for fallback/internal copy
        /// queue) for the submission currently executing on this thread (R3-2).
        static CURRENT_SUBMIT_QUEUE: Cell<u32> = const { Cell::new(0) };
    }

    /// RAII guard restoring the active submission queue identity on drop.
    pub(crate) struct ScopedSubmitQueue(u32);

    impl Drop for ScopedSubmitQueue {
        fn drop(&mut self) {
            CURRENT_SUBMIT_QUEUE.with(|c| c.set(self.0));
        }
    }

    /// Sets the active guest queue identity for the current submission scope.
    pub(crate) fn enter_submit_queue(queue_id: u32) -> ScopedSubmitQueue {
        let prev = CURRENT_SUBMIT_QUEUE.with(|c| c.replace(queue_id));
        ScopedSubmitQueue(prev)
    }

    /// Maps a raw queue identity (`0` = DIRECT fallback, `2` = COMPUTE,
    /// `3` = internal COPY, `>= 16` = unique per-guest-queue handle) to [`QueueId`].
    #[inline]
    pub(crate) fn queue_id_for_kind(raw: u32) -> QueueId {
        QueueId(raw)
    }

    /// Returns the active [`QueueId`] for the current submission thread.
    #[inline]
    pub(crate) fn current_submit_queue() -> QueueId {
        queue_id_for_kind(CURRENT_SUBMIT_QUEUE.with(Cell::get))
    }

    /// Global submission-ordered [`CoherenceTracker`].
    pub(crate) fn coherence() -> &'static CoherenceTracker {
        static TRACKER: OnceLock<CoherenceTracker> = OnceLock::new();
        TRACKER.get_or_init(CoherenceTracker::new)
    }

    /// Unified non-owning backing registry combining `BackingId(shadow.id()) -> Weak<Shadow>`
    /// and [`SpanOverlapIndex`] under a **single** `RwLock` so registration,
    /// retirement, overlap lookup, and periodic pruning are atomic with zero
    /// lock-drop TOCTOU leaks (F-07, F-08, N-07).
    #[derive(Default)]
    struct BackingRegistry {
        shadows: HashMap<BackingId, Weak<Shadow>>,
        spans: SpanOverlapIndex,
    }

    static BACKINGS: OnceLock<RwLock<BackingRegistry>> = OnceLock::new();

    /// Provenance history for a single guest `ID3D12Fence` (R3-2, R4-2).
    #[derive(Default)]
    struct FenceHistory {
        external_or_retired_max: u64,
        live: Vec<(u64, QueueId, u64)>,
    }

    /// Unified atomic queue + fence provenance state combining:
    /// * `last_submissions`: per-queue most recently submitted host submission ID
    ///   (dynamic guest queues `>= 16` are explicitly inserted by `on_queue_created`
    ///   and removed in `Drop for Queue -> on_queue_released`, so stale queued
    ///   operations can NEVER republish metadata for a destroyed queue; static/reserved
    ///   queues `< 16` are populated on demand).
    /// * `fences`: live fence provenance histories keyed by strictly monotonic
    ///   `fence_id: u64` (`Fence::v2_id`), inserted by `on_fence_created` and
    ///   removed in `Drop for Fence -> on_fence_released`, immune to heap address
    ///   recycling and stale delayed signals/waits (F-02, N-05, R3-2, R4-2).
    #[derive(Default)]
    struct QueueFenceProvenance {
        last_submissions: HashMap<QueueId, u64>,
        fences: HashMap<u64, FenceHistory>,
    }

    static PROVENANCE: OnceLock<RwLock<QueueFenceProvenance>> = OnceLock::new();

    /// Short-lived reusable scratch for [`plan_watch_ranges_into`] (`Host::submit`
    /// Pass 1). The mutex is acquired ONLY during the microsecond sort/split pass
    /// and dropped immediately before `watch::ask_once` or any GPU `settle()` (N-08).
    #[derive(Default)]
    struct WatchPlanScratch {
        raw: Vec<(usize, usize)>,
        planner: WatchRangePlanner,
    }

    static WATCH_PLANNER: OnceLock<Mutex<WatchPlanScratch>> = OnceLock::new();

    /// Diagnostics counters:
    /// [0] canonical loose lookups
    /// [1] same-list multi-write draw input aliases
    /// [2] transient-zero pages kept stale
    /// [3] unused (retained slot for stable index numbering)
    /// [4] reservation-safe watch-range merges
    /// [5] stall-free concurrent replays avoided
    /// [6] compact persistent recordings retained
    /// [7] recordings pinned (external host API touched)
    /// [8] recordings pinned (referenced COM object already released)
    /// [9] idle recordings whose host materialization was evicted
    /// [10] host RootSlots window holds released on idle eviction
    /// [11] host RootSlots window bytes released on idle eviction
    /// [12] evicted recordings rematerialized on replay
    /// [13] explicit RequiresSync GPU subrange merges & submission coherence settles
    static COUNTS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

    fn backings() -> &'static RwLock<BackingRegistry> {
        BACKINGS.get_or_init(|| RwLock::new(BackingRegistry::default()))
    }

    fn provenance() -> &'static RwLock<QueueFenceProvenance> {
        PROVENANCE.get_or_init(|| RwLock::new(QueueFenceProvenance::default()))
    }

    /// Splits `[from, to)` along Win32 `VirtualQuery` `AllocationBase`
    /// boundaries and pushes each committed sub-piece into `planner` tagged
    /// with its `AllocationBase` (`region_id`), or `0` (non-merging) for
    /// uncommitted / unqueryable spans so a cross-reservation span can never
    /// poison a valid write-watched reservation (N-08).
    fn push_span_win32_regions(planner: &mut WatchRangePlanner, from: usize, to: usize) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        let mut cur = from;
        while cur < to {
            // SAFETY: `VirtualQuery` only queries OS virtual-memory metadata.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            let got = unsafe { VirtualQuery(cur as *const _, &mut info, size_of_val(&info)) };
            if got != size_of_val(&info) || info.RegionSize == 0 {
                planner.push_in_region(cur, to, 0);
                break;
            }
            let region_end = (info.BaseAddress as usize).saturating_add(info.RegionSize);
            let piece_end = region_end.min(to);
            if piece_end <= cur {
                planner.push_in_region(cur, to, 0);
                break;
            }
            let region_id = if info.State == MEM_COMMIT {
                info.AllocationBase as usize
            } else {
                0
            };
            planner.push_in_region(cur, piece_end, region_id);
            cur = piece_end;
        }
    }

    /// Plans reservation-safe write-watch ranges for `Host::submit` Pass 1
    /// (`watch::ask_once`) into caller-owned `out`, releasing the planner scratch
    /// lock immediately before returning (never held across `watch::ask_once` or
    /// GPU `settle()`, N-08).
    ///
    /// * Disjoint/touching fast path: zero `VirtualQuery` syscalls.
    /// * Strictly overlapping spans: split along actual Win32 `AllocationBase`
    ///   boundaries so overlapping cross-reservation spans merge only within
    ///   matching committed reservations and never poison valid `GetWriteWatch`
    ///   reservations (`F-13`, `N-08`).
    pub(crate) fn plan_watch_ranges_into(
        spans: impl IntoIterator<Item = (usize, usize)>,
        out: &mut Vec<(usize, usize)>,
    ) {
        let mut guard = WATCH_PLANNER
            .get_or_init(|| Mutex::new(WatchPlanScratch::default()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let scratch = &mut *guard;
        scratch.raw.clear();
        for (from, to) in spans {
            if from < to {
                scratch.raw.push((from, to));
            }
        }
        COUNTS[4].fetch_add(1, Ordering::Relaxed);
        if scratch.raw.len() <= 1 {
            out.clear();
            out.extend_from_slice(&scratch.raw);
            return;
        }
        scratch.raw.sort_unstable();
        let mut any_overlap = false;
        let mut max_end = scratch.raw[0].1;
        for &(from, to) in &scratch.raw[1..] {
            if from < max_end {
                any_overlap = true;
                break;
            }
            max_end = max_end.max(to);
        }
        if !any_overlap {
            out.clear();
            out.extend_from_slice(&scratch.raw);
            return;
        }
        scratch.planner.begin();
        let len = scratch.raw.len();
        let mut prefix_max_end = 0usize;
        for i in 0..len {
            let (from, to) = scratch.raw[i];
            let overlaps_prev = from < prefix_max_end;
            let overlaps_next = i + 1 < len && scratch.raw[i + 1].0 < to;
            if overlaps_prev || overlaps_next {
                push_span_win32_regions(&mut scratch.planner, from, to);
            } else {
                scratch.planner.push_in_region(from, to, 0);
            }
            prefix_max_end = prefix_max_end.max(to);
        }
        let _ = scratch.planner.finish();
        scratch.planner.copy_into(out);
    }

    /// Maps any loose window request `[address, end)` onto the canonical 4 MiB
    /// aligned loose segment span (or contiguous multi-4 MiB span when a view
    /// crosses a 4 MiB boundary), eliminating overlapping sized/tail windows.
    #[inline]
    pub(crate) fn canonical_loose_key(address: u64, end: u64) -> (u64, u64) {
        COUNTS[0].fetch_add(1, Ordering::Relaxed);
        canonical_loose_span(address, end)
    }

    /// Returns the authoritative ABA-free [`BackingId`] directly wrapping
    /// `Shadow::id()`, atomically registering `Weak<Shadow>` and its guest span
    /// in [`BACKINGS`] under a single write lock (zero lock-drop TOCTOU leak,
    /// F-07, N-07).
    pub(crate) fn ensure_backing_id(shadow: &Arc<Shadow>) -> BackingId {
        let id = BackingId(shadow.id());
        if backings()
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .shadows
            .contains_key(&id)
        {
            return id;
        }
        let (start, len) = shadow.span();
        let is_loose = shadow.window_bytes().is_some();
        let mut reg = backings().write().unwrap_or_else(|e| e.into_inner());
        if let std::collections::hash_map::Entry::Vacant(e) = reg.shadows.entry(id) {
            e.insert(Arc::downgrade(shadow));
            reg.spans.insert(id, start, len, is_loose);
        }
        id
    }

    /// Registers a newly published loose, named, or exact `Shadow` in
    /// [`BACKINGS`] when `VICTORY_PREBUILD_V2=1` so overlapping multi-cell
    /// windows maintain explicit overlap coherence (F-08, N-07).
    pub(crate) fn register_shadow(shadow: &Arc<Shadow>) {
        if !super::on() {
            return;
        }
        let _ = ensure_backing_id(shadow);
    }

    /// Atomically retires a shadow from [`BACKINGS`] (`shadows` + `spans` under
    /// one write lock) and `CoherenceTracker` upon unregistration, idle
    /// eviction, replacement, or `Drop` (F-07, N-07).
    pub(crate) fn on_shadow_retired(shadow_id: u64) {
        if !super::on() {
            return;
        }
        let id = BackingId(shadow_id);
        let removed = {
            let mut reg = backings().write().unwrap_or_else(|e| e.into_inner());
            let had_shadow = reg.shadows.remove(&id).is_some();
            let had_span = reg.spans.remove(id).is_some();
            had_shadow || had_span
        };
        if removed {
            let _ = coherence().invalidate_backing(id);
        }
    }

    /// Marks overlapping sibling shadows stale over `[from, to)` when a GPU
    /// write lands or a guest remap occurs, maintaining explicit coherence
    /// across partially overlapping multi-cell spans and named buffers (F-08, N-07).
    pub(crate) fn notify_overlapping_shadows_stale(
        exclude_shadow_id: Option<u64>,
        from: usize,
        to: usize,
    ) {
        if !super::on() || from >= to {
            return;
        }
        let live: Vec<Arc<Shadow>> = {
            let reg = backings().read().unwrap_or_else(|e| e.into_inner());
            let mut sibling_ids = Vec::new();
            reg.spans.overlapping_siblings(
                from as u64,
                to as u64,
                exclude_shadow_id.map(BackingId),
                &mut sibling_ids,
            );
            sibling_ids
                .into_iter()
                .filter_map(|id| reg.shadows.get(&id).and_then(Weak::upgrade))
                .collect()
        };
        for sibling in live {
            sibling.mark_pages_stale(from, to);
        }
    }

    /// Test helper: returns `(shadows_map_len, span_index_len)`.
    #[cfg(test)]
    pub(crate) fn tracked_backing_counts() -> (usize, usize) {
        let reg = backings().read().unwrap_or_else(|e| e.into_inner());
        (reg.shadows.len(), reg.spans.len())
    }

    fn record_signal_in_history(
        history: &mut FenceHistory,
        producer_q: QueueId,
        fence_val: u64,
        host_submission: u64,
    ) {
        if host_submission == 0 {
            history.external_or_retired_max = history.external_or_retired_max.max(fence_val);
            return;
        }
        history.live.push((fence_val, producer_q, host_submission));
        if history.live.len() > 64 {
            let drain = history.live.len() - 64;
            for &(v, _, _) in &history.live[..drain] {
                history.external_or_retired_max = history.external_or_retired_max.max(v);
            }
            history.live.drain(..drain);
        }
    }

    /// Registers a newly created guest `ID3D12CommandQueue` (`queue_id >= 16`)
    /// in [`PROVENANCE`] BEFORE `object::hand_out` publishes it (R4-2).
    pub(crate) fn on_queue_created(queue_id: u32) {
        if !super::on() || queue_id < 16 {
            return;
        }
        provenance()
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .last_submissions
            .insert(queue_id_for_kind(queue_id), 0);
    }

    /// Records that the active submission queue submitted `submission_id` inside
    /// `Host::submit` (under `self.submitted`) so subsequent `Signal()` calls on
    /// this queue attribute their exact producer submission ID rather than
    /// global `STARTED` (N-05, R3-2, R4-2).
    ///
    /// For dynamic guest queues (`>= 16`), updates only if the queue is still
    /// live in [`PROVENANCE`] — a delayed submission for a destroyed queue can
    /// never republish stale metadata.
    pub(crate) fn note_queue_submitted(submission_id: u64) {
        if !super::on() || submission_id == 0 {
            return;
        }
        let queue = current_submit_queue();
        let mut prov = provenance().write().unwrap_or_else(|e| e.into_inner());
        if queue.0 >= 16 {
            if let Some(entry) = prov.last_submissions.get_mut(&queue) {
                *entry = (*entry).max(submission_id);
            }
        } else {
            let entry = prov.last_submissions.entry(queue).or_insert(0);
            *entry = (*entry).max(submission_id);
        }
    }

    /// Removes per-queue submission tracking and retires any live signals
    /// produced by `queue_id` inside `Drop for Queue` strictly BEFORE
    /// deallocation (R3-2, R4-2).
    ///
    /// Intentionally does not gate on `super::on()` so cleanup always runs if a
    /// queue constructed with `v2_id != 0` drops after a scoped toggle exits;
    /// when `VICTORY_PREBUILD_V2=0`, `Queue::v2_id == 0` skips calling this.
    pub(crate) fn on_queue_released(queue_id: u32) {
        if queue_id < 16 {
            return;
        }
        let Some(lock) = PROVENANCE.get() else {
            return;
        };
        let q = queue_id_for_kind(queue_id);
        let mut prov = lock.write().unwrap_or_else(|e| e.into_inner());
        prov.last_submissions.remove(&q);
        for history in prov.fences.values_mut() {
            history.live.retain(|&(v, pq, _)| {
                if pq == q {
                    history.external_or_retired_max = history.external_or_retired_max.max(v);
                    false
                } else {
                    true
                }
            });
        }
    }

    /// Registers a newly created guest `ID3D12Fence` (`fence_id`) with its
    /// initial value BEFORE `object::hand_out` publishes it (R3-2, R4-2).
    pub(crate) fn on_fence_created(fence_id: u64, initial: u64) {
        if !super::on() || fence_id == 0 {
            return;
        }
        provenance().write().unwrap_or_else(|e| e.into_inner()).fences.insert(
            fence_id,
            FenceHistory {
                external_or_retired_max: initial,
                live: Vec::new(),
            },
        );
    }

    /// Records a guest CPU `ID3D12Fence::Signal(value)` call on a live fence so
    /// any subsequent `Wait(F, v)` with `v <= value` conservatively retains GPU
    /// hazards (R3-2, R4-2). Ignored if `fence_id` has already been destroyed.
    pub(crate) fn note_cpu_fence_signal(fence_id: u64, value: u64) {
        if !super::on() || fence_id == 0 {
            return;
        }
        let mut prov = provenance().write().unwrap_or_else(|e| e.into_inner());
        if let Some(history) = prov.fences.get_mut(&fence_id) {
            history.external_or_retired_max = history.external_or_retired_max.max(value);
        }
    }

    /// Removes provenance history inside `Drop for Fence` strictly BEFORE
    /// deallocation so a recycled fence address can never inherit stale history
    /// and delayed operations can never republish entries (R3-2, R4-2).
    pub(crate) fn on_fence_released(fence_id: u64) {
        if fence_id == 0 {
            return;
        }
        let Some(lock) = PROVENANCE.get() else {
            return;
        };
        lock.write().unwrap_or_else(|e| e.into_inner()).fences.remove(&fence_id);
    }

    /// Records a guest queue `Signal(fence, value)` attributed to that producer
    /// queue's own most recent submitted host submission ID (N-05, R3-2, R4-2).
    pub(crate) fn note_queue_signal(queue_id: u32, fence_id: u64, fence_val: u64) {
        if !super::on() || fence_id == 0 {
            return;
        }
        let producer_q = queue_id_for_kind(queue_id);
        let mut prov = provenance().write().unwrap_or_else(|e| e.into_inner());
        let host_submission = if queue_id < 16 {
            prov.last_submissions.get(&producer_q).copied().unwrap_or(0)
        } else if let Some(&sub) = prov.last_submissions.get(&producer_q) {
            sub
        } else {
            // Producer queue already dropped: never add a dead queue to `live`,
            // conservatively bump `external_or_retired_max` if `fence_id` is live.
            0
        };
        if let Some(history) = prov.fences.get_mut(&fence_id) {
            record_signal_in_history(history, producer_q, fence_val, host_submission);
        }
    }

    /// Records a guest queue `Signal(fence, value)` at an explicit
    /// `host_submission` ID for `queue_id` (F-02, N-05, R3-2, R4-2).
    ///
    /// If `host_submission == 0` (idle queue signaling before submitting GPU
    /// work) or the dynamic producer queue was already released, bumps
    /// `external_or_retired_max` without inserting into `live`, and ignores
    /// destroyed fences.
    #[cfg(test)]
    pub(crate) fn note_queue_signal_at(
        queue_id: u32,
        fence_id: u64,
        fence_val: u64,
        host_submission: u64,
    ) {
        if !super::on() || fence_id == 0 {
            return;
        }
        let producer_q = queue_id_for_kind(queue_id);
        let mut prov = provenance().write().unwrap_or_else(|e| e.into_inner());
        let queue_live = queue_id < 16 || prov.last_submissions.contains_key(&producer_q);
        let effective_sub = if queue_live { host_submission } else { 0 };
        if let Some(history) = prov.fences.get_mut(&fence_id) {
            record_signal_in_history(history, producer_q, fence_val, effective_sub);
        }
    }

    /// Returns `true` if `PROVENANCE` currently holds any live signal on
    /// `fence_id` produced by a queue other than `consumer_id`, so
    /// `Job::take_along` only splits `Job::Joined` on waits that carry a real
    /// cross-queue synchronization edge (N-05, R3-2, R4-2).
    pub(crate) fn has_cross_queue_signal(consumer_id: u32, fence_id: u64) -> bool {
        if !super::on() || fence_id == 0 {
            return false;
        }
        let Some(lock) = PROVENANCE.get() else {
            return false;
        };
        let consumer_q = queue_id_for_kind(consumer_id);
        lock.read()
            .unwrap_or_else(|e| e.into_inner())
            .fences
            .get(&fence_id)
            .is_some_and(|h| h.live.iter().any(|&(_, pq, _)| pq != consumer_q))
    }

    /// Records a satisfied guest queue `Wait(fence, value)`, publishing a
    /// cross-queue synchronization edge into `CoherenceTracker` **ONLY** when
    /// both fence and consumer queue are live and provenance is completely
    /// unambiguous (F-02, N-05, R3-2, R4-2):
    ///
    /// 1. `fence_val > history.external_or_retired_max` (no initial value, CPU
    ///    `ID3D12Fence::Signal`, idle-queue signal, retired GPU signal, or
    ///    evicted history entry could have satisfied this wait independently).
    /// 2. Every live signal on `fence_id` with `v >= fence_val` belongs to
    ///    the **exact same single `producer_q`** (`!= consumer_q`), so no second
    ///    producer on a shared fence could have satisfied the wait out of order.
    /// 3. That unambiguous producer recorded an exact `v == fence_val` signal
    ///    (never inferring completion of an uncompleted future `v > fence_val`
    ///    solely from `v >= fence_val`).
    /// 4. Synchronizes strictly to `min(host_sub)` over that producer's
    ///    `v >= fence_val` signals (handling repeated values & later signals
    ///    conservatively).
    ///
    /// Whenever provenance is ambiguous or either object was released,
    /// conservatively retains the hazard.
    pub(crate) fn note_queue_wait(consumer_id: u32, fence_id: u64, fence_val: u64) {
        if !super::on() || fence_id == 0 {
            return;
        }
        let Some(lock) = PROVENANCE.get() else {
            return;
        };
        let consumer_q = queue_id_for_kind(consumer_id);
        let sync: Option<(QueueId, u64)> = {
            let prov = lock.read().unwrap_or_else(|e| e.into_inner());
            if consumer_id >= 16 && !prov.last_submissions.contains_key(&consumer_q) {
                return;
            }
            prov.fences.get(&fence_id).and_then(|history| {
                // Condition 1: any initial, CPU, idle, or retired signal >= fence_val
                // could have satisfied this Wait without waiting on live GPU work.
                if fence_val <= history.external_or_retired_max {
                    return None;
                }
                let mut sole_producer: Option<QueueId> = None;
                let mut saw_exact_value = false;
                let mut min_host_sub = u64::MAX;
                for &(v, producer_q, host_sub) in &history.live {
                    if v < fence_val {
                        continue;
                    }
                    // Condition 2: every live signal with v >= fence_val MUST
                    // belong to one unambiguous producer queue.
                    match sole_producer {
                        None => sole_producer = Some(producer_q),
                        Some(existing) if existing != producer_q => return None,
                        Some(_) => {}
                    }
                    if v == fence_val {
                        saw_exact_value = true;
                    }
                    min_host_sub = min_host_sub.min(host_sub);
                }
                // Conditions 3 & 4: exact value present, distinct producer, non-zero sub.
                let producer_q = sole_producer?;
                if !saw_exact_value || producer_q == consumer_q || min_host_sub == 0 || min_host_sub == u64::MAX {
                    return None;
                }
                Some((producer_q, min_host_sub))
            })
        };
        if let Some((producer_q, host_sub)) = sync {
            coherence().record_queue_sync(producer_q, host_sub, consumer_q);
        }
    }

    /// Records that the current queue waited on the internal copy queue
    /// (`Host::wait_ahead`), syncing up to the copy queue's actual last
    /// submitted ID rather than the consumer queue's own ID (N-05).
    pub(crate) fn note_copy_queue_sync() {
        if !super::on() {
            return;
        }
        let consumer_q = current_submit_queue();
        if consumer_q == QueueId::COPY {
            return;
        }
        let Some(lock) = PROVENANCE.get() else {
            return;
        };
        let copy_sub = lock
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .last_submissions
            .get(&QueueId::COPY)
            .copied()
            .unwrap_or(0);
        if copy_sub != 0 {
            coherence().record_queue_sync(QueueId::COPY, copy_sub, consumer_q);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_has_fence_provenance(fence_id: u64) -> bool {
        PROVENANCE.get().is_some_and(|lock| {
            lock.read()
                .unwrap_or_else(|e| e.into_inner())
                .fences
                .contains_key(&fence_id)
        })
    }

    #[cfg(test)]
    pub(crate) fn test_has_queue_submission(queue_id: u32) -> bool {
        PROVENANCE.get().is_some_and(|lock| {
            lock.read()
                .unwrap_or_else(|e| e.into_inner())
                .last_submissions
                .contains_key(&queue_id_for_kind(queue_id))
        })
    }

    #[cfg(test)]
    pub(crate) fn test_fence_live_signal_count(fence_id: u64) -> usize {
        PROVENANCE.get().map_or(0, |lock| {
            lock.read()
                .unwrap_or_else(|e| e.into_inner())
                .fences
                .get(&fence_id)
                .map_or(0, |h| h.live.len())
        })
    }

    /// Publishes an actual submitted GPU write (`Step::Placed` or `Step::GpuWrite`)
    /// into the global `CoherenceTracker` strictly in submission order on the
    /// active queue with a concrete non-zero `submission_id` / fence (F-02, F-03).
    pub(crate) fn record_submitted_gpu_write(
        shadow: &Arc<Shadow>,
        dst: u64,
        len: u64,
        submission_id: u64,
        kind: WriteKind,
    ) {
        if !super::on() || len == 0 || submission_id == 0 {
            return;
        }
        let backing_id = ensure_backing_id(shadow);
        let (base, _) = shadow.span();
        let base_gpu = shadow.gpu(base);
        let queue = current_submit_queue();
        coherence().record_gpu_write_on_queue(
            queue,
            dst,
            len,
            backing_id,
            base,
            base_gpu,
            submission_id,
            submission_id,
            kind,
        );
    }

    /// Registers an active in-flight GPU reader (`Step::Refresh`) on the active
    /// submission queue so cross-queue writes detect WAR hazards before
    /// overwriting live reader data (F-02).
    pub(crate) fn register_in_flight_reader(addr: u64, len: u64, submission_id: u64) {
        if !super::on() || len == 0 || submission_id == 0 {
            return;
        }
        coherence().register_in_flight_reader(current_submit_queue(), submission_id, addr, len);
    }

    /// Returns `true` if refreshing `default` over `[address, address + len)` on
    /// the current submission queue overlaps an active in-flight GPU write on a
    /// distinct backing, an unsynchronized cross-queue producer, or multiple
    /// overlapping writers — requiring an explicit settle before refresh (F-01, F-02).
    pub(crate) fn submission_read_requires_sync(
        address: u64,
        len: u64,
        default: &Arc<Shadow>,
    ) -> bool {
        if !super::on() || len == 0 {
            return false;
        }
        let default_id = BackingId(default.id());
        let queue = current_submit_queue();
        match coherence().resolve_draw_input_on_queue(address, len, default_id, queue) {
            InputResolution::UseDefault => false,
            InputResolution::AliasToWriter(_) | InputResolution::RequiresSync { .. } => true,
        }
    }

    /// Returns `true` if `[address, address + len)` overlaps an unsynchronized
    /// cross-queue in-flight GPU write (used for `card_steps` `own.list()`,
    /// where same-queue GPU ordering is already proven by `holder()`, N-05).
    pub(crate) fn submission_read_requires_cross_queue_sync(address: u64, len: u64) -> bool {
        if !super::on() || len == 0 {
            return false;
        }
        coherence().has_unsynchronized_cross_queue_write(address, len, current_submit_queue())
    }

    /// Returns `true` if a GPU write to `[address, address + len)` on the current
    /// submission queue overlaps an unsynchronized in-flight reader on another
    /// queue (cross-queue WAR hazard, F-02).
    pub(crate) fn submission_write_has_reader_hazard(address: u64, len: u64) -> bool {
        if !super::on() || len == 0 {
            return false;
        }
        let queue = current_submit_queue();
        !coherence()
            .overlapping_in_flight_readers(address, len, Some(queue))
            .is_empty()
    }

    /// Records a CPU overwrite (`Step::Copy` or write-watch detected CPU store
    /// in `Shadow::copy_stale`), superseding older GPU write intervals over
    /// `[dst, dst + len)` (F-02).
    pub(crate) fn record_cpu_copy(dst: u64, len: u64) {
        if !super::on() || len == 0 {
            return;
        }
        coherence().record_cpu_overwrite(dst, len);
    }

    /// Propagates guest virtual-memory remaps/unmaps to `CoherenceTracker`
    /// and invalidates cached freshness on any overlapping tracked shadows.
    pub(crate) fn on_guest_remap(start: u64, len: u64) {
        if !super::on() || len == 0 {
            return;
        }
        coherence().invalidate_remap(start, len);
        notify_overlapping_shadows_stale(None, start as usize, start.saturating_add(len) as usize);
    }

    /// Notes a same-list multi-write draw-input alias hit.
    pub(crate) fn note_draw_input_alias() {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes a stall-free concurrent replay avoided in `replay::prepare`.
    pub(crate) fn note_concurrent_replay() {
        COUNTS[5].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes an explicit `RequiresSync` GPU subrange merge or submission
    /// coherence settle (F-01).
    pub(crate) fn note_sync_merge() {
        COUNTS[13].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes that a guest read encountered a transient unmapped/remapping page
    /// and substituted zeros; the caller must NOT stamp that page fresh.
    pub(crate) fn note_transient_zero() {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes that a closed recording retained a compact command stream for
    /// idle eviction and safe rematerialization.
    pub(crate) fn note_compact_retained() {
        COUNTS[6].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes that a closed recording stayed pinned because an external host API
    /// recorded directly onto its back list.
    pub(crate) fn note_pinned_external() {
        COUNTS[7].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes that a closed recording stayed pinned because a referenced title
    /// COM object had already reached refcount 0 before translation finished.
    pub(crate) fn note_pinned_released_object() {
        COUNTS[8].fetch_add(1, Ordering::Relaxed);
    }

    /// Notes that an idle closed recording evicted its host materialization
    /// (`HostList`, `RootSlots`, `RecordingDescriptors`) via adaptive eviction,
    /// releasing `root_windows` strong window holds (`root_bytes` bytes).
    pub(crate) fn note_idle_evicted(root_windows: u64, root_bytes: u64) {
        COUNTS[9].fetch_add(1, Ordering::Relaxed);
        COUNTS[10].fetch_add(root_windows, Ordering::Relaxed);
        COUNTS[11].fetch_add(root_bytes, Ordering::Relaxed);
    }

    /// Notes that an evicted closed recording was safely rematerialized from
    /// its compact command stream upon re-execution.
    pub(crate) fn note_rematerialized() {
        COUNTS[12].fetch_add(1, Ordering::Relaxed);
    }

    /// Retires completed GPU fences unconditionally in the global
    /// `CoherenceTracker`, updates per-queue completion watermarks, prunes
    /// landed fence signal edges, and sweeps dead weak shadows (F-02, F-07).
    pub(crate) fn on_fence_landed(finished_fence: u64) {
        if !super::on() {
            return;
        }
        let coh = coherence();
        let _ = coh.retire_through(finished_fence);
        coh.retire_queue_through(QueueId::DIRECT, finished_fence);
        coh.retire_queue_through(QueueId::COMPUTE, finished_fence);
        coh.retire_queue_through(QueueId::COPY, finished_fence);
        if let Some(lock) = PROVENANCE.get() {
            let mut prov = lock.write().unwrap_or_else(|e| e.into_inner());
            for history in prov.fences.values_mut() {
                history.live.retain(|&(v, _, host_sub)| {
                    if host_sub <= finished_fence {
                        history.external_or_retired_max = history.external_or_retired_max.max(v);
                        false
                    } else {
                        true
                    }
                });
            }
        }
        if finished_fence.is_multiple_of(64) {
            let dead: Vec<BackingId> = {
                let mut reg = backings().write().unwrap_or_else(|e| e.into_inner());
                let mut dead = Vec::new();
                reg.shadows.retain(|&id, w| {
                    if w.strong_count() > 0 {
                        true
                    } else {
                        dead.push(id);
                        false
                    }
                });
                for &id in &dead {
                    reg.spans.remove(id);
                }
                dead
            };
            for id in dead {
                let _ = coh.invalidate_backing(id);
            }
        }
    }

    /// Snapshot of current counters (for unit tests and diagnostics).
    #[cfg(test)]
    pub(crate) fn counts_snapshot() -> [u64; 14] {
        COUNTS.each_ref().map(|a| a.load(Ordering::Relaxed))
    }

    /// Periodic telemetry line for the frame summary.
    pub(crate) fn line(frames: f64) {
        if !super::on() && !super::no_cache_zeros() {
            return;
        }
        let frames = frames.max(1.0);
        let c = COUNTS.each_ref().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames);
        if !super::on() {
            if c[2] > 0.0 {
                tracing::info!(
                    "transient-zero guard per frame (VICTORY_NO_CACHE_ZEROS=1): {:.2} transient-zero pages kept stale",
                    c[2],
                );
            }
            return;
        }
        let (loose_count, named_count, loose_bytes) = {
            let reg = backings().read().unwrap_or_else(|e| e.into_inner());
            (
                reg.spans.loose_count(),
                reg.spans.named_count(),
                reg.spans.loose_bytes(),
            )
        };
        tracing::info!(
            "prebuild v2 per frame (VICTORY_PREBUILD_V2=1): {:.1} canonical loose lookups, {:.1} multi-write aliases, \
             {:.1} sync merges/settles, {:.2} transient-zero pages kept stale, {:.1} reservation-safe watch merges, \
             {:.1} stall-free concurrent replays; retention: {:.1} compact retained, {:.1} idle evicted \
             ({:.1} root windows / {:.1} MiB released), {:.1} rematerialized, {:.2} pinned(ext) / {:.2} pinned(released); \
             tracked: {} loose ({} MiB) + {} named backings",
            c[0],
            c[1],
            c[13],
            c[2],
            c[4],
            c[5],
            c[6],
            c[9],
            c[10],
            c[11] / (1024.0 * 1024.0),
            c[12],
            c[7],
            c[8],
            loose_count,
            loose_bytes >> 20,
            named_count,
        );
    }
}

#[cfg(windows)]
pub(crate) use win::*;

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn canonical_loose_key_handles_single_cell_and_cross_cell_spans() {
        let seg = victory_prebuild::SEGMENT_BYTES;
        // Single-cell sized and lengthless asks inside cell 3 collapse identically.
        assert_eq!(canonical_loose_key(seg * 3 + 0x100, seg * 3 + 0x200), (seg * 3, seg));
        assert_eq!(canonical_loose_key(seg * 3 + 0x3F_0000, seg * 3 + 0x3F_0001), (seg * 3, seg));
        // Cross-cell view spanning cell 3 -> cell 4 produces a contiguous 8 MiB span.
        assert_eq!(
            canonical_loose_key(seg * 3 + seg - 4096, seg * 4 + 8192),
            (seg * 3, seg * 2)
        );
    }

    #[test]
    fn default_switches_preserve_legacy_behavior() {
        // Unless explicitly enabled via env vars, both switches default off.
        if std::env::var_os("VICTORY_PREBUILD_V2").is_none() {
            assert!(!on());
            if std::env::var_os("VICTORY_NO_CACHE_ZEROS").is_none() {
                assert!(!no_cache_zeros());
            }
        }
    }
}
