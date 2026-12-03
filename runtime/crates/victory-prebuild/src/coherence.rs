//! Unified range-level write-hazard and backing coherence tracker.
//!
//! VictoryX's legacy `host/draw_inputs.rs` (`VICTORY_DRAW_INPUT_ALIAS=1`) tracks
//! only a **single** `Option<ExactWrite>` per `HostList` for same-list `place_copy`
//! calls. A second copy in the same list overwrites `latest`, any shader store
//! clears it completely, and cross-list / cross-submission GPU producers (such
//! as compute skinning, culling, or indirect argument generation in List A
//! consumed by draws in List B) are completely invisible.
//!
//! [`CoherenceTracker`] maintains a non-overlapping, interval-partitioned table
//! of authoritative GPU writes across within-list, cross-list, and
//! cross-submission boundaries:
//!
//! * Multiple disjoint GPU copies or compute writes coexist simultaneously.
//! * Overlapping writes cleanly split or supersede older intervals without
//!   corrupting untouched neighboring ranges.
//! * CPU copies (`Step::Copy`) and title writes supersede/split GPU write
//!   intervals over the overwritten subrange.
//! * Guest memory remaps immediately invalidate all cached write ownership
//!   over the remapped range.
//! * Draw-input consumers (`Vertex`, `Index`, `IndirectArgs`, `IndirectCount`)
//!   resolve to either:
//!   - [`InputResolution::UseDefault`] when the canonical backing is authoritative,
//!   - [`InputResolution::AliasToWriter`] when an exact GPU overwrite covers the
//!     entire consumer range in a newer backing, or
//!   - [`InputResolution::RequiresSync`] when a partial GPU write or mixed
//!     producer range overlaps the consumer and requires synchronization/merge.

use std::collections::{BTreeMap, HashMap};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backing::BackingId;

/// Logical command queue identity (Direct, Compute, Copy, or custom title queue).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QueueId(pub u32);

impl QueueId {
    /// Primary graphics / direct queue (`D3D12_COMMAND_LIST_TYPE_DIRECT = 0`).
    pub const DIRECT: Self = Self(0);
    /// Async compute queue (`D3D12_COMMAND_LIST_TYPE_COMPUTE = 2`).
    pub const COMPUTE: Self = Self(2);
    /// Copy / DMA queue (`D3D12_COMMAND_LIST_TYPE_COPY = 3`).
    pub const COPY: Self = Self(3);
}

/// Classification of the producer that wrote a guest byte interval.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteKind {
    /// Exact full-range GPU copy (`CopyBufferRegion` / `place_copy`).
    ExactGpuCopy,
    /// GPU compute or graphics shader UAV write.
    GpuShaderUav,
}

/// An authoritative GPU write interval over `[guest_start, guest_end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthoritativeWrite {
    pub guest_start: u64,
    pub guest_end: u64,
    pub backing_id: BackingId,
    /// Guest base address of `backing_id` (so offset = `guest_addr - backing_base`).
    pub backing_base: u64,
    /// Host GPU virtual address of `backing_id` base.
    pub backing_gpu_va: u64,
    /// Monotonic version assigned when this write was recorded.
    pub write_version: u64,
    /// Logical queue that produced this write.
    pub producer_queue: QueueId,
    /// Submission that produced this write (0 if recorded in-list before submit).
    pub submission_id: u64,
    /// GPU fence at which this write lands and is merged back (0 if in-list / pending).
    pub fence: u64,
    /// Kind of GPU producer.
    pub kind: WriteKind,
}

impl AuthoritativeWrite {
    /// Computes the host GPU virtual address for `guest_addr` inside this writer's backing.
    #[inline]
    pub fn gpu_va_for(&self, guest_addr: u64) -> Option<u64> {
        let offset = guest_addr.checked_sub(self.backing_base)?;
        Some(self.backing_gpu_va.saturating_add(offset))
    }

    /// Returns whether this interval completely covers `[addr, addr + len)`.
    #[inline]
    pub fn covers(&self, addr: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        self.guest_start <= addr && end <= self.guest_end
    }
}

/// An active in-flight GPU reader over `[guest_start, guest_end)` on `queue`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InFlightReader {
    pub queue: QueueId,
    pub fence: u64,
    pub guest_start: u64,
    pub guest_end: u64,
}

/// Resolution result for a draw or dispatch input `[guest_addr, guest_addr + len)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputResolution {
    /// No newer external GPU writer covers this range; use the default canonical backing.
    UseDefault,
    /// An exact authoritative GPU writer backing covers the entire requested range
    /// and is synchronized with the consuming queue.
    AliasToWriter(AuthoritativeWrite),
    /// One or more GPU writes partially overlap this range, span multiple
    /// distinct backings, or originate from an unsynchronized producer queue;
    /// synchronization/merge is required before reading.
    RequiresSync {
        overlapping: Vec<AuthoritativeWrite>,
    },
}

/// Interval-partitioned coherence table tracking authoritative GPU writes,
/// cross-queue synchronization watermarks, and active in-flight readers.
///
/// Invariant: entries in `intervals` (keyed by `guest_start`) are strictly
/// non-overlapping and non-empty (`guest_start < guest_end`).
pub struct CoherenceTracker {
    next_version: AtomicU64,
    intervals: RwLock<BTreeMap<u64, AuthoritativeWrite>>,
    /// Highest `producer_fence` on `producer_queue` that `consumer_queue` has
    /// explicitly waited for via a queue fence wait (`(consumer_queue, producer_queue) -> fence`).
    queue_sync: RwLock<HashMap<(QueueId, QueueId), u64>>,
    /// Highest completed (landed) fence per queue.
    queue_completed: RwLock<HashMap<QueueId, u64>>,
    /// Active in-flight reader ranges for detecting reader/writer overlap hazards.
    in_flight_readers: RwLock<Vec<InFlightReader>>,
}

impl Default for CoherenceTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl CoherenceTracker {
    pub fn new() -> Self {
        Self {
            next_version: AtomicU64::new(1),
            intervals: RwLock::new(BTreeMap::new()),
            queue_sync: RwLock::new(HashMap::new()),
            queue_completed: RwLock::new(HashMap::new()),
            in_flight_readers: RwLock::new(Vec::new()),
        }
    }

    /// Current monotonic write version counter.
    #[inline]
    pub fn current_version(&self) -> u64 {
        self.next_version.load(Ordering::Acquire)
    }

    /// Records a GPU write over `[start, start + len)` into `backing_id` on
    /// [`QueueId::DIRECT`].
    #[allow(clippy::too_many_arguments)]
    pub fn record_gpu_write(
        &self,
        start: u64,
        len: u64,
        backing_id: BackingId,
        backing_base: u64,
        backing_gpu_va: u64,
        submission_id: u64,
        fence: u64,
        kind: WriteKind,
    ) -> u64 {
        self.record_gpu_write_on_queue(
            QueueId::DIRECT,
            start,
            len,
            backing_id,
            backing_base,
            backing_gpu_va,
            submission_id,
            fence,
            kind,
        )
    }

    /// Records a GPU write over `[start, start + len)` into `backing_id` on
    /// `producer_queue`.
    ///
    /// Any existing intervals overlapping `[start, end)` are cleanly split or
    /// replaced so untouched neighboring bytes retain their prior writer.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gpu_write_on_queue(
        &self,
        producer_queue: QueueId,
        start: u64,
        len: u64,
        backing_id: BackingId,
        backing_base: u64,
        backing_gpu_va: u64,
        submission_id: u64,
        fence: u64,
        kind: WriteKind,
    ) -> u64 {
        if len == 0 {
            return self.current_version();
        }
        let Some(end) = start.checked_add(len) else {
            return self.current_version();
        };
        let version = self.next_version.fetch_add(1, Ordering::AcqRel);
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        Self::carve_out(&mut map, start, end);
        map.insert(
            start,
            AuthoritativeWrite {
                guest_start: start,
                guest_end: end,
                backing_id,
                backing_base,
                backing_gpu_va,
                write_version: version,
                producer_queue,
                submission_id,
                fence,
                kind,
            },
        );
        version
    }

    /// Records a cross-queue synchronization edge: `consumer_queue` has waited
    /// on `producer_queue` through `producer_fence`, making all writes on
    /// `producer_queue` with `fence <= producer_fence` visible to `consumer_queue`.
    pub fn record_queue_sync(
        &self,
        producer_queue: QueueId,
        producer_fence: u64,
        consumer_queue: QueueId,
    ) {
        let mut sync = self.queue_sync.write().unwrap_or_else(|e| e.into_inner());
        let entry = sync.entry((consumer_queue, producer_queue)).or_insert(0);
        *entry = (*entry).max(producer_fence);
    }

    /// Registers an active in-flight GPU reader on `queue` for `[start, start + len)`.
    pub fn register_in_flight_reader(&self, queue: QueueId, fence: u64, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let Some(end) = start.checked_add(len) else {
            return;
        };
        self.in_flight_readers
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(InFlightReader {
                queue,
                fence,
                guest_start: start,
                guest_end: end,
            });
    }

    /// Returns all active in-flight readers overlapping `[start, start + len)`
    /// that have not yet been synchronized with `writer_queue` (or any reader on
    /// any queue when `writer_queue` is `None`, e.g., a CPU writer).
    pub fn overlapping_in_flight_readers(
        &self,
        start: u64,
        len: u64,
        writer_queue: Option<QueueId>,
    ) -> Vec<InFlightReader> {
        if len == 0 {
            return Vec::new();
        }
        let Some(end) = start.checked_add(len) else {
            return Vec::new();
        };
        let sync = self.queue_sync.read().unwrap_or_else(|e| e.into_inner());
        let completed = self
            .queue_completed
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let readers = self
            .in_flight_readers
            .read()
            .unwrap_or_else(|e| e.into_inner());
        readers
            .iter()
            .copied()
            .filter(|r| {
                if r.guest_end <= start || r.guest_start >= end {
                    return false;
                }
                if completed.get(&r.queue).is_some_and(|&done| r.fence <= done) {
                    return false;
                }
                match writer_queue {
                    // Same queue executes in FIFO order.
                    Some(wq) if wq == r.queue => false,
                    // Another queue that has already waited past the reader's fence.
                    Some(wq) => sync
                        .get(&(wq, r.queue))
                        .is_none_or(|&waited| waited < r.fence),
                    // CPU writer conflicts with any uncompleted GPU reader.
                    None => true,
                }
            })
            .collect()
    }

    /// Records a CPU overwrite (e.g. `Step::Copy` or write-watch dirtying after
    /// GPU completion) over `[start, start + len)`, superseding any older GPU
    /// write intervals in that subrange.
    pub fn record_cpu_overwrite(&self, start: u64, len: u64) -> u64 {
        if len == 0 {
            return self.current_version();
        }
        let end = start.saturating_add(len);
        let version = self.next_version.fetch_add(1, Ordering::AcqRel);
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        Self::carve_out(&mut map, start, end);
        version
    }

    /// Invalidates all write tracking over a remapped or unmapped guest range.
    pub fn invalidate_remap(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        Self::carve_out(&mut map, start, end);
    }

    /// Removes all authoritative write intervals targeting a retired/unregistered
    /// `backing_id`, preventing stale intervals from ever referencing a destroyed
    /// resource (F-07).
    pub fn invalidate_backing(&self, backing_id: BackingId) -> usize {
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|_, w| w.backing_id != backing_id);
        before - map.len()
    }

    /// Retires GPU write intervals and in-flight readers across all queues
    /// whose fence has completed (`fence != 0 && fence <= completed_fence`).
    pub fn retire_through(&self, completed_fence: u64) -> usize {
        {
            let mut readers = self
                .in_flight_readers
                .write()
                .unwrap_or_else(|e| e.into_inner());
            readers.retain(|r| r.fence == 0 || r.fence > completed_fence);
        }
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|_, w| w.fence == 0 || w.fence > completed_fence);
        before - map.len()
    }

    /// Retires GPU write intervals and in-flight readers on a specific `queue`
    /// through `completed_fence` (supporting independent per-queue fence timelines).
    pub fn retire_queue_through(&self, queue: QueueId, completed_fence: u64) -> usize {
        {
            let mut done = self
                .queue_completed
                .write()
                .unwrap_or_else(|e| e.into_inner());
            let entry = done.entry(queue).or_insert(0);
            *entry = (*entry).max(completed_fence);
        }
        {
            let mut readers = self
                .in_flight_readers
                .write()
                .unwrap_or_else(|e| e.into_inner());
            readers.retain(|r| r.queue != queue || r.fence == 0 || r.fence > completed_fence);
        }
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        let before = map.len();
        map.retain(|_, w| w.producer_queue != queue || w.fence == 0 || w.fence > completed_fence);
        before - map.len()
    }

    /// Clears all tracked intervals and in-flight readers (used for per-list
    /// invalidation in `draw_inputs::Inputs`).
    pub fn clear(&self) {
        self.intervals
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.in_flight_readers
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Stamps pending writes explicitly matching a non-zero `submission_id`
    /// with `fence`. Never hijacks unrelated `submission_id == 0` entries (F-03).
    pub fn assign_fence(&self, submission_id: u64, fence: u64) {
        if submission_id == 0 || fence == 0 {
            return;
        }
        let mut map = self.intervals.write().unwrap_or_else(|e| e.into_inner());
        for w in map.values_mut() {
            if w.submission_id == submission_id && w.fence == 0 {
                w.fence = fence;
            }
        }
    }

    /// Resolves the authoritative backing for draw input `[address, address + len)`
    /// against submitted global writes on [`QueueId::DIRECT`].
    pub fn resolve_draw_input(
        &self,
        address: u64,
        len: u64,
        default_backing: BackingId,
    ) -> InputResolution {
        self.resolve_draw_input_on_queue(address, len, default_backing, QueueId::DIRECT)
    }

    /// Resolves draw input `[address, address + len)` inside a **private per-list**
    /// `CoherenceTracker` where pending `fence == 0` writes were recorded earlier
    /// on this exact command list.
    pub fn resolve_in_list_draw_input(
        &self,
        address: u64,
        len: u64,
        default_backing: BackingId,
    ) -> InputResolution {
        self.resolve_draw_input_in_context(address, len, default_backing, QueueId::DIRECT, true)
    }

    /// Resolves the authoritative backing for draw input `[address, address + len)`
    /// consumed by `consumer_queue` against submitted global writes (`fence > 0`),
    /// verifying cross-queue fence ordering when the producer ran on another queue.
    pub fn resolve_draw_input_on_queue(
        &self,
        address: u64,
        len: u64,
        default_backing: BackingId,
        consumer_queue: QueueId,
    ) -> InputResolution {
        self.resolve_draw_input_in_context(address, len, default_backing, consumer_queue, false)
    }

    /// Core draw-input resolution:
    ///
    /// * Pending unsubmitted writes (`w.fence == 0`) are NEVER visible unless
    ///   `allow_pending_unsubmitted` is explicitly true (per-list tracker only).
    /// * Only [`WriteKind::ExactGpuCopy`] covering `[address, address + len)`
    ///   may return [`InputResolution::AliasToWriter`].
    /// * [`WriteKind::GpuShaderUav`] has unknown byte-level write coverage and
    ///   always returns [`InputResolution::RequiresSync`] when targeting a
    ///   non-default backing (F-03).
    pub fn resolve_draw_input_in_context(
        &self,
        address: u64,
        len: u64,
        default_backing: BackingId,
        consumer_queue: QueueId,
        allow_pending_unsubmitted: bool,
    ) -> InputResolution {
        if len == 0 {
            return InputResolution::UseDefault;
        }
        let Some(end) = address.checked_add(len) else {
            return InputResolution::UseDefault;
        };
        let map = self.intervals.read().unwrap_or_else(|e| e.into_inner());
        let overlapping = Self::collect_overlapping(&map, address, end);
        if overlapping.is_empty() {
            return InputResolution::UseDefault;
        }
        let sync = self.queue_sync.read().unwrap_or_else(|e| e.into_inner());
        let completed = self
            .queue_completed
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let is_visible = |w: &AuthoritativeWrite| -> bool {
            if w.fence == 0 {
                // Pending unsubmitted writes are ONLY visible inside a private
                // per-list tracker on the same queue (never globally across lists).
                return allow_pending_unsubmitted && w.producer_queue == consumer_queue;
            }
            if w.producer_queue == consumer_queue {
                return true;
            }
            if completed
                .get(&w.producer_queue)
                .is_some_and(|&done| w.fence <= done)
            {
                return true;
            }
            sync.get(&(consumer_queue, w.producer_queue))
                .is_some_and(|&waited| waited >= w.fence)
        };
        if overlapping
            .iter()
            .all(|w| is_visible(w) && w.backing_id == default_backing)
        {
            return InputResolution::UseDefault;
        }
        if overlapping.len() == 1 {
            let w = overlapping[0];
            if !is_visible(&w) {
                return InputResolution::RequiresSync { overlapping };
            }
            if w.kind == WriteKind::ExactGpuCopy && w.covers(address, len) {
                return InputResolution::AliasToWriter(w);
            }
        }
        // Multiple disjoint writers, coarse shader UAV writes with unknown
        // byte coverage, unsynchronized cross-queue producers, or partial
        // overlap with the default backing: caller must synchronize / merge.
        InputResolution::RequiresSync { overlapping }
    }

    /// Returns `true` if `[address, address + len)` overlaps any active write
    /// produced on a queue other than `consumer_queue` that has neither
    /// completed nor been synchronized via `record_queue_sync` (N-05).
    pub fn has_unsynchronized_cross_queue_write(
        &self,
        address: u64,
        len: u64,
        consumer_queue: QueueId,
    ) -> bool {
        if len == 0 {
            return false;
        }
        let Some(end) = address.checked_add(len) else {
            return false;
        };
        let map = self.intervals.read().unwrap_or_else(|e| e.into_inner());
        let overlapping = Self::collect_overlapping(&map, address, end);
        if overlapping.is_empty() {
            return false;
        }
        let sync = self.queue_sync.read().unwrap_or_else(|e| e.into_inner());
        let completed = self
            .queue_completed
            .read()
            .unwrap_or_else(|e| e.into_inner());
        overlapping.iter().any(|w| {
            w.producer_queue != consumer_queue
                && (w.fence == 0
                    || (!completed
                        .get(&w.producer_queue)
                        .is_some_and(|&done| w.fence <= done)
                        && !sync
                            .get(&(consumer_queue, w.producer_queue))
                            .is_some_and(|&waited| waited >= w.fence)))
        })
    }

    /// Returns the number of currently tracked active write intervals.
    pub fn active_interval_count(&self) -> usize {
        self.intervals
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Returns the number of currently tracked active in-flight readers.
    pub fn active_reader_count(&self) -> usize {
        self.in_flight_readers
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    /// Removes `[start, end)` from `map`, splitting any partially overlapped
    /// intervals into left/right remainders.
    fn carve_out(map: &mut BTreeMap<u64, AuthoritativeWrite>, start: u64, end: u64) {
        if start >= end {
            return;
        }
        let affected_keys: Vec<u64> = {
            let mut keys = Vec::new();
            // Check the interval starting immediately before `start`, if it extends past `start`.
            if let Some((&k, w)) = map.range(..start).next_back()
                && w.guest_end > start
            {
                keys.push(k);
            }
            for (&k, _) in map.range(start..end) {
                keys.push(k);
            }
            keys
        };
        let mut remainders = Vec::new();
        for key in affected_keys {
            if let Some(w) = map.remove(&key) {
                if w.guest_start < start {
                    remainders.push(AuthoritativeWrite {
                        guest_end: start,
                        ..w
                    });
                }
                if w.guest_end > end {
                    remainders.push(AuthoritativeWrite {
                        guest_start: end,
                        ..w
                    });
                }
            }
        }
        for rem in remainders {
            map.insert(rem.guest_start, rem);
        }
    }

    fn collect_overlapping(
        map: &BTreeMap<u64, AuthoritativeWrite>,
        start: u64,
        end: u64,
    ) -> Vec<AuthoritativeWrite> {
        let mut out = Vec::new();
        if let Some((_, w)) = map.range(..start).next_back()
            && w.guest_end > start
        {
            out.push(*w);
        }
        for (_, w) in map.range(start..end) {
            out.push(*w);
        }
        out
    }
}
