//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;
#[cfg(windows)]
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod thin;

/// Microseconds threads of ours translated thin lists in since the frame
/// line took them (`crate::frame_metrics::costs`).
#[cfg(windows)]
pub(crate) fn thin_translated_us() -> u64 {
    thin::translated_us()
}

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    /// Once the closed recording is first submitted, retain it for later
    /// executions until this guest list is reset or released.
    #[cfg(windows)]
    submitted: Mutex<Option<Arc<SubmittedRecording>>>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    /// With `VICTORY_THIN=1`, of a list the title has: what it wrote down
    /// ([`thin`]; then there is no `host`).
    #[cfg(windows)]
    thin: thin::Front,
    /// Under `VICTORY_PREBUILD_V2=1`, compact persistent command stream and its
    /// shared [`PendingSubmitState`] captured at `Close()` for idle host eviction
    /// and safe rematerialization (F-04, N-01, R3-4).
    #[cfg(windows)]
    compact: Mutex<Option<(Arc<thin::CompactRecording>, Arc<PendingSubmitState>)>>,
    /// Open for recording: made or reset, and not closed since
    /// (`crate::host::list_recording`: the quiet watch drops nothing retired
    /// while a list is).
    #[cfg(windows)]
    open: std::sync::atomic::AtomicBool,
    /// Closed by the title and not executed, reset or released since
    /// (`crate::host::list_unsent`: the quiet watch drops nothing retired
    /// while a list is, for a while). Never for a bundle.
    #[cfg(windows)]
    unsent: std::sync::atomic::AtomicBool,
    /// Its number among the lists begun and not executed, reset or released
    /// since ([`list_begins`]; 0: none, and always without
    /// `VICTORY_NUMBERS_WAIT_LISTS`).
    #[cfg(windows)]
    begun: std::sync::atomic::AtomicU64,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
    #[cfg(feature = "diagnostics")]
    crate::copystat::recorded(started);
}

/// For tests elsewhere: a new list of ours, and its allocator (each to be
/// released).
#[cfg(test)]
pub(crate) fn test_list() -> (This, This) {
    let null = std::ptr::null();
    let (mut allocator, mut list) = (null, null);
    assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
    assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
    (list, allocator)
}

/// For tests elsewhere: the title's copy and resolve methods of a list of
/// ours ([`test_list`]), as its table has them.
#[cfg(all(test, windows))]
pub(crate) mod entry {
    use crate::object::This;

    /// `CopyResource`.
    pub(crate) fn copy_resource(this: This, dst: This, src: This) {
        super::copy_resource(this, dst, src);
    }

    /// `CopyTextureRegion` of a whole subresource into another, both given
    /// by index.
    pub(crate) fn copy_subresource(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32) {
        let at = |resource: This, sub: u32| super::CopyLocation {
            resource,
            kind: 0,
            footprint: crate::resource::PlacedFootprint::subresource(sub),
        };
        let (to, from) = (at(dst, dst_sub), at(src, src_sub));
        super::copy_texture_region(this, &to, 0, 0, 0, &from, std::ptr::null());
    }

    /// `ResolveSubresource`.
    pub(crate) fn resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32) {
        super::resolve(this, dst, dst_sub, src, src_sub, format);
    }

    /// `Release` of a list or allocator of [`super::test_list`].
    pub(crate) fn release(this: This) {
        crate::object::slot::<extern "system" fn(This) -> u32>(this, 0x10)(this);
    }
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: recording methods run on the title's single recording thread.
    // Submission methods use the closed recording under its own lock.
    unsafe { (&*std::ptr::addr_of!((*this.cast::<List>()).host)).as_ref() }
}

/// The heavy host D3D12 materialization of a closed recording: host command
/// lists, shared command allocators, `Deferred` shadow references, `RootSlots`
/// window holds, and `RecordingDescriptors` dynamic heap slots.
///
/// Under `VICTORY_PREBUILD_V2=1`, eligible recordings drop this payload as soon
/// as all in-flight executions land and rematerialize it on demand from
/// [`SubmittedRecording::compact`] if executed again.
#[cfg(windows)]
struct Materialized {
    parts: Vec<Arc<SubmittedPart>>,
    memory: Arc<RecordingMemory>,
}

/// Shared pending-submission counter and last-used frame timestamp linking a
/// `thin::Recording`, every queued [`PendingSubmitLease`] in `queue/behind.rs`,
/// and the resulting [`SubmittedRecording`] (N-01, R3-4).
///
/// Because `thin::Recording` owns this `Arc` from its first submission and
/// hands a clone through `List::compact` to `SubmittedRecording`, EVERY queued
/// submission — including repeated submissions while `rematerializing == true`
/// (`done == false`) and multiple submissions arriving before the first
/// `Job::unfold()` creates `SubmittedRecording` — holds an eviction-blocking
/// lease until `detach()` acquires `active_flights` or the queued job is
/// cancelled/dropped.
#[cfg(windows)]
pub(super) struct PendingSubmitState {
    count: std::sync::atomic::AtomicUsize,
    last_used_frame: std::sync::atomic::AtomicU64,
}

#[cfg(windows)]
impl PendingSubmitState {
    pub(super) fn new() -> Arc<Self> {
        Arc::new(Self {
            count: std::sync::atomic::AtomicUsize::new(0),
            last_used_frame: std::sync::atomic::AtomicU64::new(crate::frame::current()),
        })
    }

    pub(super) fn acquire(self: &Arc<Self>) -> PendingSubmitLease {
        self.count.fetch_add(1, Ordering::AcqRel);
        self.last_used_frame.store(crate::frame::current(), Ordering::Release);
        PendingSubmitLease(Arc::clone(self))
    }

    #[inline]
    fn count(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }

    #[inline]
    fn touch(&self, frame: u64) {
        self.last_used_frame.store(frame, Ordering::Release);
    }

    #[inline]
    fn last_used_frame(&self) -> u64 {
        self.last_used_frame.load(Ordering::Acquire)
    }
}

/// Storage backing a closed [`SubmittedRecording`].
///
/// * [`Self::Pinned`] is used whenever `VICTORY_PREBUILD_V2=0` (legacy
///   rollback baseline) or for non-compact recordings: lock-free, zero
///   `active_flights` atomic traffic, and zero extra `Arc` clones per
///   [`Detached`] lease.
/// * [`Self::Evictable`] is used under `VICTORY_PREBUILD_V2=1` for
///   compact-retained thin recordings that may release idle host payloads
///   and rematerialize on demand.
#[cfg(windows)]
enum RecordingBody {
    Pinned(Arc<Materialized>),
    Evictable {
        compact: Arc<thin::CompactRecording>,
        materialized: Mutex<Option<Arc<Materialized>>>,
        active_flights: std::sync::atomic::AtomicUsize,
        /// Shared pending-submission count and last-used frame timestamp
        /// across `thin::Recording`, every queued [`PendingSubmitLease`], and
        /// this [`SubmittedRecording`] (N-01, R3-4).
        pending: Arc<PendingSubmitState>,
        exec_count: std::sync::atomic::AtomicU64,
        remat_count: std::sync::atomic::AtomicU32,
        root_bytes_hint: std::sync::atomic::AtomicU64,
    },
}

/// RAII ownership guard preventing idle eviction of a closed recording while
/// a submission is queued in `queue/behind.rs` or prewarming on
/// `victory-list-*` prior to `Job::unfold()` -> `detach()` (N-01, R3-4).
#[cfg(windows)]
pub(crate) struct PendingSubmitLease(Arc<PendingSubmitState>);

#[cfg(windows)]
impl Drop for PendingSubmitLease {
    fn drop(&mut self) {
        self.0.touch(crate::frame::current());
        let prev = self.0.count.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "pending_submits underflow");
    }
}

/// Global non-owning registry of evictable closed recordings swept lazily by
/// [`sweep_idle_recordings`] (called from `shadow::let_go_idle` and
/// `list::shed_idle`) using [`victory_prebuild::AdaptiveEvictionPolicy`] (F-10).
#[cfg(windows)]
static EVICTABLE_RECORDINGS: Mutex<Vec<std::sync::Weak<SubmittedRecording>>> =
    Mutex::new(Vec::new());

/// The immutable commands of a closed recording and its retained allocations.
#[cfg(windows)]
struct SubmittedRecording {
    /// Guest `allocate_upload` memory arenas retained until `List::reset()` or
    /// `List::drop()` (never released during idle host eviction so guest-written
    /// upload data remains valid across rematerializations).
    _uploads: Arc<Vec<Upload>>,
    /// Either pinned (legacy/non-compact) or evictable (`VICTORY_PREBUILD_V2=1`).
    body: RecordingBody,
    /// Whether this closed recording has multiple parts or waits (cached so
    /// `cut_list()` never triggers rematerialization while idle).
    is_cut: bool,
    /// Counted once in [`SENT_KEEPS`] for evictable recordings: every
    /// submission it was sent in has landed, and the title has not reset it.
    landed: AtomicBool,
}

#[cfg(windows)]
struct RecordingMemory {
    _state: crate::draw::State,
    /// Counted once in [`SENT_KEEPS`] for pinned recordings (exact legacy
    /// `VICTORY_PREBUILD_V2=0` path).
    landed: AtomicBool,
}

#[cfg(windows)]
struct SubmittedPart {
    waits: Vec<ValueWait>,
    host: Option<crate::host::HostList>,
    ran: AtomicBool,
}

// SAFETY: A `SubmittedPart` owns a closed `HostList`. D3D12 command lists and
// allocators are free-threaded; all interior state accessed through
// `&SubmittedPart` is synchronized via `Mutex`, `OnceLock`, or atomics, and
// `host` is only mutated on drop (unique ownership) when returned to `IDLE`.
#[cfg(windows)]
unsafe impl Send for SubmittedPart {}
#[cfg(windows)]
unsafe impl Sync for SubmittedPart {}

#[cfg(windows)]
impl SubmittedRecording {
    /// Rebuilds the [`Materialized`] payload from `compact` with one bounded
    /// recovery pass (`shed_idle_host_lists()`) on transient host list
    /// allocation failure, never silently dropping the recording (F-05) and
    /// never publishing a translation invalidated mid-flight (N-01).
    fn rematerialize_into(
        compact: &thin::CompactRecording,
        guard: &mut Option<Arc<Materialized>>,
        remat_count: &std::sync::atomic::AtomicU32,
        root_bytes_hint: &std::sync::atomic::AtomicU64,
    ) -> Result<Arc<Materialized>, thin::RematerializeError> {
        if let Some(existing) = guard.as_ref() {
            return Ok(Arc::clone(existing));
        }
        let (raw_parts, mut state) = match compact.rematerialize() {
            Ok(ok) => ok,
            Err(thin::RematerializeError::HostListAllocFailed) => {
                let _ = shed_idle_host_lists();
                compact.rematerialize()?
            }
            Err(err) => return Err(err),
        };
        // Reject publication if a concurrent guest Release() invalidated any
        // watched object before we install `rebuilt` under `materialized.lock()` (N-01).
        if compact.is_invalidated() {
            return Err(thin::RematerializeError::Invalidated);
        }
        state.root_phase(2);
        let (_, root_bytes) = state.root_windows();
        let parts = raw_parts
            .into_iter()
            .map(|part| {
                Arc::new(SubmittedPart {
                    waits: part.waits,
                    host: Some(part.host),
                    ran: AtomicBool::new(false),
                })
            })
            .collect();
        let rebuilt = Arc::new(Materialized {
            parts,
            memory: Arc::new(RecordingMemory {
                _state: state,
                landed: AtomicBool::new(false),
            }),
        });
        remat_count.fetch_add(1, Ordering::Relaxed);
        root_bytes_hint.store(root_bytes, Ordering::Relaxed);
        *guard = Some(Arc::clone(&rebuilt));
        Ok(rebuilt)
    }

    /// Acquires a [`PendingSubmitLease`] pinning this recording against idle
    /// eviction while a submission is queued or prewarming (N-01, R3-4).
    #[cfg(test)]
    fn acquire_pending_submit(&self) -> Option<PendingSubmitLease> {
        let RecordingBody::Evictable { pending, .. } = &self.body else {
            return None;
        };
        Some(pending.acquire())
    }

    /// Ensures a live [`Materialized`] payload is present and returns
    /// `Ok((materialized, track_flight))` or a structured
    /// [`thin::RematerializeError`] (never silently dropping lists — F-05).
    ///
    /// For [`RecordingBody::Pinned`] (`VICTORY_PREBUILD_V2=0` or non-compact
    /// lists), this performs no mutex lock and no flight-counter atomic RMW.
    fn acquire_materialized<F>(
        &self,
        count_fn: F,
    ) -> Result<(Arc<Materialized>, bool), thin::RematerializeError>
    where
        F: FnOnce(&Materialized) -> usize,
    {
        match &self.body {
            RecordingBody::Pinned(mat) => Ok((Arc::clone(mat), false)),
            RecordingBody::Evictable {
                compact,
                materialized,
                active_flights,
                pending,
                exec_count,
                remat_count,
                root_bytes_hint,
            } => {
                let mut guard = materialized.lock().unwrap_or_else(|e| e.into_inner());
                let mat = Self::rematerialize_into(
                    compact,
                    &mut guard,
                    remat_count,
                    root_bytes_hint,
                )?;
                let count = count_fn(&mat);
                if count > 0 {
                    active_flights.fetch_add(count, Ordering::AcqRel);
                }
                exec_count.fetch_add(1, Ordering::Relaxed);
                pending.touch(crate::frame::current());
                Ok((mat, true))
            }
        }
    }

    /// Returns `true` if this recording is currently evicted and will need
    /// rematerialization before its next execution.
    fn needs_rematerialization(&self) -> bool {
        match &self.body {
            RecordingBody::Pinned(_) => false,
            RecordingBody::Evictable { materialized, .. } => {
                materialized.lock().unwrap_or_else(|e| e.into_inner()).is_none()
            }
        }
    }

    /// Pre-warms an evicted recording's [`Materialized`] payload on a
    /// `victory-list-*` worker thread off the submitting lane (F-10), updating
    /// `last_used_frame` to the current frame so sweeps never immediately
    /// re-evict the rebuilt payload (N-02).
    /// Any error is left for `acquire_materialized` on submission to surface loudly.
    fn prewarm(&self) {
        let RecordingBody::Evictable {
            compact,
            materialized,
            pending,
            remat_count,
            root_bytes_hint,
            ..
        } = &self.body
        else {
            return;
        };
        let mut guard = materialized.lock().unwrap_or_else(|e| e.into_inner());
        if Self::rematerialize_into(compact, &mut guard, remat_count, root_bytes_hint).is_ok() {
            pending.touch(crate::frame::current());
        }
    }

    fn is_landed(&self) -> bool {
        match &self.body {
            RecordingBody::Pinned(mat) => mat.memory.landed.load(Ordering::Relaxed),
            RecordingBody::Evictable { .. } => self.landed.load(Ordering::Relaxed),
        }
    }

    #[cfg(feature = "diagnostics")]
    fn last_host_address(&self) -> Option<usize> {
        match &self.body {
            RecordingBody::Pinned(mat) => {
                Some(std::ptr::from_ref(mat.parts.last()?.host.as_ref()?) as usize)
            }
            RecordingBody::Evictable { materialized, .. } => {
                let guard = materialized.lock().unwrap_or_else(|e| e.into_inner());
                Some(std::ptr::from_ref(guard.as_ref()?.parts.last()?.host.as_ref()?) as usize)
            }
        }
    }

    /// Releases one in-flight execution lease for an evictable recording.
    ///
    /// Never evicts eagerly on `active_flights: 1 -> 0` (which caused
    /// frame-by-frame rematerialization thrashing on reused closed lists, F-10);
    /// instead records `crate::frame::current()` so [`sweep_idle_recordings`]
    /// applies [`victory_prebuild::AdaptiveEvictionPolicy`] (N-02).
    fn release_flight(&self, count_sent_keeps: bool, list_still_owns: bool) {
        let RecordingBody::Evictable {
            materialized,
            active_flights,
            pending,
            root_bytes_hint,
            ..
        } = &self.body
        else {
            return;
        };
        let prev = active_flights.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(prev > 0, "active_flights underflow");
        if prev != 1 {
            return;
        }
        pending.touch(crate::frame::current());
        if count_sent_keeps
            && list_still_owns
            && crate::window_holds::on()
            && !self.landed.swap(true, Ordering::Relaxed)
        {
            let guard = materialized.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mat) = guard.as_ref() {
                let (windows, bytes) = mat.memory._state.root_windows();
                root_bytes_hint.store(bytes, Ordering::Relaxed);
                SENT_KEEPS[0].fetch_add(1, Ordering::Relaxed);
                SENT_KEEPS[1].fetch_add(windows, Ordering::Relaxed);
                SENT_KEEPS[2].fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }

    /// Snapshot of reuse/footprint metrics for [`victory_prebuild::AdaptiveEvictionPolicy`],
    /// returning `None` if pinned, currently in-flight, pending submission,
    /// already evicted, or invalidated by a guest object release (F-04, F-10, N-01, R3-4).
    fn eviction_candidate_state(&self) -> Option<victory_prebuild::RecordingEvictionState> {
        let RecordingBody::Evictable {
            compact,
            materialized,
            active_flights,
            pending,
            exec_count,
            remat_count,
            root_bytes_hint,
        } = &self.body
        else {
            return None;
        };
        if active_flights.load(Ordering::Acquire) != 0
            || pending.count() != 0
            || compact.is_invalidated()
        {
            return None;
        }
        let guard = materialized.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref()?;
        Some(victory_prebuild::RecordingEvictionState {
            last_used_frame: pending.last_used_frame(),
            exec_count: exec_count.load(Ordering::Relaxed),
            remat_count: remat_count.load(Ordering::Relaxed),
            word_count: compact.word_count(),
            root_bytes: root_bytes_hint.load(Ordering::Relaxed),
        })
    }

    /// Attempts to evict this recording's heavy [`Materialized`] payload if it
    /// is still idle, has no pending submissions, and its [`CompactRecording`]
    /// has not been invalidated (F-04, N-01, R3-4).
    /// Returns `(windows_released, bytes_released)` if evicted.
    fn try_evict_if_idle(&self) -> Option<(u64, u64)> {
        let RecordingBody::Evictable {
            compact,
            materialized,
            active_flights,
            pending,
            ..
        } = &self.body
        else {
            return None;
        };
        let evicted = {
            let mut guard = materialized.lock().unwrap_or_else(|e| e.into_inner());
            if active_flights.load(Ordering::Acquire) == 0
                && pending.count() == 0
                && !compact.is_invalidated()
            {
                guard.take()
            } else {
                None
            }
        }?;
        let (windows, bytes) = evicted.memory._state.root_windows();
        crate::prebuild_v2::note_idle_evicted(windows, bytes);
        drop(evicted);
        Some((windows, bytes))
    }

    /// Whether the heavy host materialization is currently evicted (for tests).
    #[cfg(test)]
    fn is_evicted(&self) -> bool {
        match &self.body {
            RecordingBody::Pinned(_) => false,
            RecordingBody::Evictable { materialized, .. } => {
                materialized.lock().unwrap_or_else(|e| e.into_inner()).is_none()
            }
        }
    }
}

/// Sweeps registered evictable closed recordings using
/// [`victory_prebuild::AdaptiveEvictionPolicy`] with bounded per-sweep
/// eviction count and byte budgets (called lazily from `shadow::let_go_idle`
/// and emergency `list::shed_idle`, F-10, N-02).
///
/// Returns `(recordings_evicted, root_bytes_released)`.
#[cfg(windows)]
pub(crate) fn sweep_idle_recordings(
    current_frame: u64,
    pressured: bool,
    hard_pressure: bool,
) -> (u64, u64) {
    if !crate::prebuild_v2::on() {
        return (0, 0);
    }
    let live: Vec<Arc<SubmittedRecording>> = {
        let mut reg = EVICTABLE_RECORDINGS.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(reg.len());
        reg.retain(|w| match w.upgrade() {
            Some(rec) => {
                out.push(rec);
                true
            }
            None => false,
        });
        out
    };
    if live.is_empty() {
        return (0, 0);
    }
    let policy = victory_prebuild::AdaptiveEvictionPolicy::default();
    let (max_evictions, target_bytes) = policy.sweep_budget(pressured, hard_pressure);
    let mut victims: Vec<(u64, Arc<SubmittedRecording>)> = Vec::new();
    for rec in live {
        if let Some(state) = rec.eviction_candidate_state()
            && policy.should_evict(&state, current_frame, pressured, hard_pressure)
        {
            victims.push((policy.victim_score(&state), rec));
        }
    }
    victims.sort_unstable_by_key(|(score, _)| std::cmp::Reverse(*score));
    let mut evicted_count = 0u64;
    let mut freed_bytes = 0u64;
    for (_, rec) in victims {
        if (evicted_count as usize) >= max_evictions
            || (!hard_pressure && target_bytes > 0 && freed_bytes >= target_bytes)
        {
            break;
        }
        if let Some((_, bytes)) = rec.try_evict_if_idle() {
            evicted_count += 1;
            freed_bytes = freed_bytes.saturating_add(bytes);
        }
    }
    (evicted_count, freed_bytes)
}

/// One submitted use of an immutable recording. A queue can retain this
/// after the guest object has been reset or released.
#[cfg(windows)]
pub(crate) struct Detached {
    part: Arc<SubmittedPart>,
    memory: Option<Arc<RecordingMemory>>,
    recording: Option<Arc<SubmittedRecording>>,
}

#[cfg(windows)]
impl Clone for Detached {
    fn clone(&self) -> Self {
        if let Some(rec) = &self.recording
            && let RecordingBody::Evictable { active_flights, .. } = &rec.body
        {
            active_flights.fetch_add(1, Ordering::AcqRel);
        }
        Self {
            part: Arc::clone(&self.part),
            memory: self.memory.clone(),
            recording: self.recording.clone(),
        }
    }
}

#[cfg(windows)]
impl Drop for Detached {
    fn drop(&mut self) {
        // Drop memory lease first so `RecordingMemory` drops immediately if
        // `release_flight` evicts `Materialized`.
        drop(self.memory.take());
        if let Some(recording) = self.recording.take() {
            let list_still_owns = Arc::strong_count(&recording) >= 2;
            recording.release_flight(false, list_still_owns);
        }
    }
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        self.part.host.as_ref().expect("live submitted part")
    }

    /// Releases this execution's allocation ownership after landing. The
    /// closed guest recording and any other queued uses remain owners.
    pub(crate) fn release_tables(&mut self) {
        if let Some(recording) = self.recording.take() {
            // Drop `memory` BEFORE `release_flight` so `Arc<RecordingMemory>` hits
            // refcount 0 immediately when `SubmittedRecording` evicts `Materialized`.
            let had_memory = self.memory.take().is_some();
            let list_still_owns = Arc::strong_count(&recording) >= 2;
            recording.release_flight(had_memory, list_still_owns);
            return;
        }
        // Legacy (`VICTORY_PREBUILD_V2=0`) and non-evictable path: exact
        // `SENT_KEEPS` refcount check with zero extra locks or atomics.
        let Some(memory) = self.memory.take() else { return };
        if crate::window_holds::on()
            && Arc::strong_count(&memory) == 2
            && !memory.landed.swap(true, Ordering::Relaxed)
        {
            let (windows, bytes) = memory._state.root_windows();
            SENT_KEEPS[0].fetch_add(1, Ordering::Relaxed);
            SENT_KEEPS[1].fetch_add(windows, Ordering::Relaxed);
            SENT_KEEPS[2].fetch_add(bytes, Ordering::Relaxed);
        }
    }
}

/// Attaches a compact persistent recording and its shared [`PendingSubmitState`]
/// captured by `thin::Recording::run()` to its back `List` before translation
/// completes (F-04, N-01, R3-4).
#[cfg(windows)]
fn set_compact_recording_with_pending(
    this: This,
    compact: Arc<thin::CompactRecording>,
    pending: Arc<PendingSubmitState>,
) {
    if this.is_null() {
        return;
    }
    // SAFETY: `this` is a back `List` owned by the translating thread.
    let slot = unsafe { &(*this.cast::<List>()).compact };
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some((compact, pending));
}

#[cfg(all(test, windows))]
fn set_compact_recording(this: This, compact: Arc<thin::CompactRecording>) {
    set_compact_recording_with_pending(this, compact, PendingSubmitState::new());
}

/// Clears ALL retained recording state (`submitted`, `compact`, `uploads`,
/// `earlier`, `gate`) on a thin back `List` before returning it to LIFO
/// `BACKS`, preventing closed recordings from leaking inside pooled back lists
/// (F-04).
#[cfg(windows)]
fn clear_back_recording(this: This) {
    if this.is_null() {
        return;
    }
    // SAFETY: `this` is a back `List` uniquely owned by `Recording::drop`
    // before pushing onto `BACKS`.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    drop(list.submitted.lock().unwrap_or_else(|e| e.into_inner()).take());
    drop(list.compact.lock().unwrap_or_else(|e| e.into_inner()).take());
    list.uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    list.earlier.clear();
    list.gate.clear();
}

/// Acquires a [`PendingSubmitLease`] on `this`'s existing [`SubmittedRecording`]
/// (if already materialized/registered), for unit tests verifying lease behavior
/// directly on a back `List` (N-01, R3-4).
#[cfg(all(test, windows))]
fn acquire_pending_submit(this: This) -> Option<PendingSubmitLease> {
    if this.is_null() {
        return None;
    }
    // SAFETY: `this` is a closed back `List` held by `thin::Recording`.
    let saved = unsafe { &(*this.cast::<List>()).submitted }
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;
    saved.acquire_pending_submit()
}

/// Returns `true` if `this` has an idle-evicted [`SubmittedRecording`] that
/// needs off-lane rematerialization on the `victory-list-*` worker pool (F-10).
#[cfg(windows)]
fn needs_rematerialization(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: `this` is a closed back `List` held by `thin::Recording`.
    let saved = unsafe { &(*this.cast::<List>()).submitted }
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    saved.as_ref().is_some_and(|s| s.needs_rematerialization())
}

/// Pre-warms an idle-evicted closed recording on a `victory-list-*` worker
/// thread off `victory-submit` (F-10).
#[cfg(windows)]
fn prewarm_rematerialized(this: This) {
    if this.is_null() {
        return;
    }
    let saved = {
        // SAFETY: `this` is a closed back `List` held by `thin::Recording`.
        let guard = unsafe { &(*this.cast::<List>()).submitted }
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    if let Some(saved) = saved {
        saved.prewarm();
    }
}

/// Extracts `(parts, state)` from a temporary rematerialized `List`.
#[cfg(windows)]
fn extract_materialized(list: &mut List) -> Option<(Vec<Part>, crate::draw::State)> {
    let host = list.host.take()?;
    let earlier = std::mem::take(&mut list.earlier);
    let gate = std::mem::take(&mut list.gate);
    let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
    let parts = earlier
        .into_iter()
        .chain(std::iter::once(Part { waits: gate, host }))
        .collect();
    Some((parts, state))
}

/// A host list that has run and waits to be used again, and the bytes of
/// upload memory it keeps.
#[cfg(windows)]
struct Idle(crate::host::HostList, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle, and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`). The count is
/// `VICTORY_LIST_IDLE_MOST` (192; it was 512: 128 were too few while every
/// title list held a host list of its own after its submission, flights
/// landing several at a time, profile cpu-1). Each idle list keeps its
/// budget buffers and its indirect scratch on the card, and before shared
/// allocators (`crate::host::cmdalloc`) two allocators of the PC's memory:
/// 512 of them were some 4.5 GB.
#[cfg(windows)]
fn idle_most() -> (usize, u64) {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_LIST_IDLE_MOST").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(192).clamp(8, 4096)
    });
    (most, 256 << 20)
}

/// Idle host lists that were never taken over a while are let go: the pool
/// keeps what the busiest moment of the last [`TRIM_MS`] needed, and
/// [`TRIM_MARGIN`] more.
#[cfg(windows)]
const TRIM_MS: u64 = 5000;
#[cfg(windows)]
const TRIM_MARGIN: usize = 24;

/// Of a pool whose fewest idle lists over the last while were `low_water`,
/// how many to let go: what nobody took then, past `margin`.
pub(crate) fn idle_excess(low_water: usize, margin: usize) -> usize {
    low_water.saturating_sub(margin)
}

/// The fewest idle lists since the last trim, and when that was.
#[cfg(windows)]
static IDLE_LOW: std::sync::Mutex<(usize, u64)> = std::sync::Mutex::new((usize::MAX, 0));
/// Idle host lists let go by the trim, since the start.
#[cfg(windows)]
pub(crate) static IDLE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes the idle count in `low` (the fewest since the last trim, and when
/// that was); every [`TRIM_MS`] lets go of the idle lists nobody took
/// meanwhile (the oldest: the pool is used from its end).
#[cfg(windows)]
fn idle_trim(idle: &mut (Vec<Idle>, u64), low: &mut (usize, u64), now: u64) -> Vec<Idle> {
    low.0 = low.0.min(idle.0.len());
    if low.1 == 0 {
        low.1 = now;
    }
    if now < low.1 + TRIM_MS {
        return Vec::new();
    }
    let excess = idle_excess(low.0.min(idle.0.len()), TRIM_MARGIN);
    *low = (idle.0.len() - excess, now);
    let gone: Vec<Idle> = idle.0.drain(..excess).collect();
    idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
    IDLE_TRIMMED.fetch_add(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
    gone
}

#[cfg(windows)]
fn shed_idle_host_lists() -> u64 {
    const KEPT: usize = 8;
    let gone: Vec<Idle> = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let excess = idle.0.len().saturating_sub(KEPT);
        let gone: Vec<Idle> = idle.0.drain(..excess).collect();
        idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
        gone
    };
    IDLE_TRIMMED.fetch_add(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
    gone.iter().map(|i| i.1).sum()
}

/// Short of commit (`crate::commit`): the idle host lists past a few go
/// now (plus idle V2 closed recordings under hard pressure, F-10); returns
/// the upload/root bytes they kept.
#[cfg(windows)]
pub(crate) fn shed_idle() -> u64 {
    let mut freed = shed_idle_host_lists();
    if crate::prebuild_v2::on() {
        let (_, root_bytes) = sweep_idle_recordings(crate::frame::current(), true, true);
        freed = freed.saturating_add(root_bytes);
    }
    freed
}

/// Host lists idle now.
#[cfg(windows)]
pub(crate) fn idle_count() -> usize {
    IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len()
}

/// Whether a title list gives its host list up with its submission and takes
/// one at its next reset (`VICTORY_LIST_LAZY_HOST`, on unless `0`). Before,
/// it was given a new one at once, which it held unused, closed, until the
/// title reset it: a recording of ours is held by its title list until then,
/// so every title list alive held one (about 900 of the run's 1,459).
#[cfg(windows)]
fn lazy_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_LAZY_HOST").is_none_or(|v| v != "0"))
}

/// A host list for a submitted list's next recording: none with
/// [`lazy_host`] (its reset takes one), else a new one, closed.
#[cfg(windows)]
fn after_submission() -> Option<Option<crate::host::HostList>> {
    if lazy_host() {
        return Some(None);
    }
    let fresh = fresh_list()?;
    // A new host list is open; the title's next call on its list is a
    // reset, which wants it closed.
    fresh.close();
    Some(Some(fresh))
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list() -> Option<crate::host::HostList> {
    // (A list may be recorded from here on: the quiet watch buries nothing
    // for a while, `crate::host::quiet_sweep`.)
    crate::host::list_opened();
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = idle.0.pop();
        if let Some(Idle(_, bytes)) = &taken {
            idle.1 -= bytes;
        }
        let mut low = IDLE_LOW.lock().unwrap_or_else(|e| e.into_inner());
        low.0 = low.0.min(idle.0.len());
        taken
    };
    match idle {
        Some(Idle(list, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list().ok()),
    }
}

/// A completed part can enter the idle pool once no replay or queued
/// execution can refer to its commands.
#[cfg(windows)]
impl Drop for SubmittedPart {
    fn drop(&mut self) {
        if !self.ran.load(Ordering::Acquire) || !pools() {
            return;
        }
        let most = idle_most();
        if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= most.0 {
            return;
        }
        let list = self.host.take().expect("final submitted part");
        list.reset();
        let bytes = list.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < most.0 && idle.1 + bytes <= most.1 {
            idle.0.push(Idle(list, bytes));
            idle.1 += bytes;
        }
    }
}

/// Mark physical commands complete and let this submission's owners go.
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    for &index in ran {
        lists[index].part.ran.store(true, Ordering::Release);
    }
    drop(lists);
    if pools() {
        let gone = {
            let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
            let mut low = IDLE_LOW.lock().unwrap_or_else(|e| e.into_inner());
            idle_trim(&mut idle, &mut low, crate::host::coarse_ms())
        };
        drop(gone);
    }
}

/// Close the recorded prefix, keep its gates and GPU resources, and resume
/// recording with the same guest state. A failed allocation leaves the
/// recording unchanged, so the caller can report the failed boundary.
#[cfg(windows)]
fn split_recording(list: &mut List, fresh: Option<crate::host::HostList>) -> Option<()> {
    let current = list.host.as_ref()?;
    let fresh = fresh?;
    current.close();
    let host = list.host.replace(fresh).expect("recording has a host list");
    list.earlier.push(Part {
        waits: std::mem::take(&mut list.gate),
        host,
    });
    let next = list.host.as_ref().expect("new host list was installed");
    list.state.lock().unwrap_or_else(|e| e.into_inner()).replay(next);
    Some(())
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into lists (`crate::queue::cuts`). On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    if split_recording(list, fresh_list()).is_none() {
        // The prefix can produce the value this wait needs.
        crate::host::fail(format_args!(
            "could not allocate the command-list part after a wait for memory at {:#x}",
            wait.address
        ));
    }
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 1, "a list is cut at a wait for a memory value");
    }
    list.gate.push(wait);
}

/// Whether list `this` recorded a wait for a memory value (with waits cut
/// into lists).
#[cfg(windows)]
pub(crate) fn cut_list(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: one of our lists. A closed list can be submitted by two
    // queues, so inspect its recording only while holding its handoff lock.
    let list = this.cast::<List>();
    let saved = unsafe { &(*list).submitted }
        .lock().unwrap_or_else(|e| e.into_inner());
    if let Some(saved) = &*saved {
        return saved.is_cut;
    }
    unsafe { !(*list).earlier.is_empty() || !(*list).gate.is_empty() }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn recording_address(this: This) -> Option<usize> {
    if this.is_null() {
        return None;
    }
    let list = this.cast::<List>();
    // SAFETY: a closed shared guest list. First handoff cannot move
    // its fields while the lock is held.
    let saved = unsafe { &(*list).submitted }
        .lock().unwrap_or_else(|e| e.into_inner());
    if let Some(saved) = &*saved {
        return saved.last_host_address();
    }
    unsafe { (*list).host.as_ref().map(|list| std::ptr::from_ref(list) as usize) }
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Since the start: times a closed recording was sent again without a reset
/// between (the same list twice in one submission too). Such a list reads
/// what its recording holds a second time: its holds cannot go before its
/// reset. For the memory accounts line (`crate::window_holds`).
#[cfg(windows)]
pub(crate) static SENT_AGAIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With `VICTORY_WINDOW_HOLDS=1`, since the start, a count and nothing more:
/// recordings whose every submission landed while the title's list still
/// kept them (their holds stay until the list's reset or release); the
/// windows their root views held then, each once a recording, and those
/// windows' bytes; and recordings sent again after that. Under legacy
/// `VICTORY_PREBUILD_V2=0` none is let go; under `VICTORY_PREBUILD_V2=1`,
/// compact-retained recordings may evict idle host materializations and
/// rematerialize safely on demand if submitted again.
#[cfg(windows)]
pub(crate) static SENT_KEEPS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Retain the closed recording once. Every execution gets a reference to
/// the same immutable parts (or a freshly rematerialized copy after idle
/// eviction under `VICTORY_PREBUILD_V2=1`) and a lease on their memory.
#[cfg(windows)]
fn submitted_recording(this: This) -> Option<Arc<SubmittedRecording>> {
    if this.is_null() {
        return None;
    }
    let list = this.cast_mut().cast::<List>();
    // SAFETY: this is a closed guest recording. Concurrent submits hold
    // this lock and valid recording methods cannot run at the same time.
    let mut submitted = unsafe { &(*list).submitted }
        .lock().unwrap_or_else(|e| e.into_inner());
    if let Some(saved) = &*submitted {
        // (For the holder line: a list sent again as it is, without a reset.)
        SENT_AGAIN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if saved.is_landed() {
            SENT_KEEPS[3].fetch_add(1, Ordering::Relaxed);
        }
        return Some(Arc::clone(saved));
    }
    let (host, earlier, gate, uploads, state, compact) = unsafe {
        if (*list).host.is_none() {
            return None;
        }
        // Failure to allocate the next idle host list can be retried at
        // reset. It does not invalidate the closed recording.
        let host = std::mem::replace(&mut (*list).host, after_submission().unwrap_or(None))?;
        let compact = if crate::prebuild_v2::on() {
            (*list).compact.lock().unwrap_or_else(|e| e.into_inner()).take()
        } else {
            None
        };
        (
            host,
            std::mem::take(&mut (*list).earlier),
            std::mem::take(&mut (*list).gate),
            std::mem::take(&mut *(*list).uploads.lock().unwrap_or_else(|e| e.into_inner())),
            std::mem::take(&mut *(*list).state.lock().unwrap_or_else(|e| e.into_inner())),
            compact,
        )
    };
    // (The holder line: a sent list's, until its reset drops them or idle eviction runs.)
    let mut state = state;
    state.root_phase(2);
    let parts: Vec<Arc<SubmittedPart>> = earlier
        .into_iter()
        .chain(std::iter::once(Part { waits: gate, host }))
        .map(|part| {
            Arc::new(SubmittedPart {
                waits: part.waits,
                host: Some(part.host),
                ran: AtomicBool::new(false),
            })
        })
        .collect();
    let is_cut = parts.len() > 1 || parts.first().is_some_and(|p| !p.waits.is_empty());
    let (_, initial_root_bytes) = state.root_windows();
    let materialized = Arc::new(Materialized {
        parts,
        memory: Arc::new(RecordingMemory {
            _state: state,
            landed: AtomicBool::new(false),
        }),
    });
    let is_evictable = compact.is_some();
    let body = match compact {
        Some((compact, pending)) => {
            pending.touch(crate::frame::current());
            RecordingBody::Evictable {
                compact,
                materialized: Mutex::new(Some(materialized)),
                active_flights: std::sync::atomic::AtomicUsize::new(0),
                pending,
                exec_count: std::sync::atomic::AtomicU64::new(0),
                remat_count: std::sync::atomic::AtomicU32::new(0),
                root_bytes_hint: std::sync::atomic::AtomicU64::new(initial_root_bytes),
            }
        }
        None => RecordingBody::Pinned(materialized),
    };
    let saved = Arc::new(SubmittedRecording {
        _uploads: Arc::new(uploads),
        body,
        is_cut,
        landed: AtomicBool::new(false),
    });
    if is_evictable {
        EVICTABLE_RECORDINGS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::downgrade(&saved));
    }
    *submitted = Some(Arc::clone(&saved));
    Some(saved)
}

/// Retain parts in guest order. Each recorded wait is evaluated for every
/// execution, including a duplicate guest list within one submission.
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::new(), Vec::new())];
    for &this in lists {
        let Some(saved) = submitted_recording(this) else { continue };
        let (mat, track_flight) = match saved.acquire_materialized(|m| m.parts.len()) {
            Ok(acquired) => acquired,
            Err(err) => crate::host::fail(format_args!(
                "failed to rematerialize evicted command list ({err}): cannot silently drop GPU commands or sync writes"
            )),
        };
        for part in &mat.parts {
            if !part.waits.is_empty() {
                parts.push((part.waits.clone(), Vec::new(), Vec::new()));
            }
            let (_, taken, order) = parts.last_mut().expect("submission part");
            order.push(taken.len());
            taken.push(Detached {
                part: Arc::clone(part),
                memory: Some(Arc::clone(&mat.memory)),
                recording: track_flight.then(|| Arc::clone(&saved)),
            });
        }
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

/// Hold uncut recordings for this submission and preserve their run order.
#[cfg(windows)]
pub(crate) fn detach(lists: &[This]) -> (Vec<Detached>, Vec<usize>) {
    let mut taken: Vec<(This, Detached)> = Vec::new();
    let mut order = Vec::new();
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(i) = taken.iter().position(|(t, _)| *t == this) {
            order.push(i);
            continue;
        }
        let Some(saved) = submitted_recording(this) else { continue };
        let (mat, track_flight) = match saved
            .acquire_materialized(|m| usize::from(m.parts.len() == 1))
        {
            Ok(acquired) => acquired,
            Err(err) => crate::host::fail(format_args!(
                "failed to rematerialize evicted command list ({err}): cannot silently drop GPU commands or sync writes"
            )),
        };
        let [part] = mat.parts.as_slice() else {
            crate::host::fail(format_args!("a cut command list reached the uncut submission path"));
        };
        order.push(taken.len());
        taken.push((
            this,
            Detached {
                part: Arc::clone(part),
                memory: Some(Arc::clone(&mat.memory)),
                recording: track_flight.then(|| Arc::clone(&saved)),
            },
        ));
    }
    (taken.into_iter().map(|(_, d)| d).collect(), order)
}

/// Reusing a host list also reuses its prelude, scratch and readbacks.
/// Separate repeated executions before their preparation begins, unless
/// `VICTORY_PREBUILD_V2=1` proves the closed recording is immutable and safe
/// for concurrent replay without mutable per-execution state.
#[cfg(windows)]
pub(crate) fn execution_ends(lists: &[Detached], order: &[usize]) -> Vec<usize> {
    if order.len() < 2 {
        return Vec::new();
    }
    let mut ends = Vec::new();
    let mut seen = std::collections::HashSet::with_capacity(lists.len());
    for (position, &index) in order.iter().enumerate() {
        let part = Arc::as_ptr(&lists[index].part);
        if !seen.insert(part) {
            if lists[index].host().is_concurrent_replay_safe() {
                continue;
            }
            ends.push(position);
            seen.clear();
            seen.insert(part);
        }
    }
    ends
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    if thin::on() {
        let mut list = boxed(kind, pipeline, true);
        list.thin.begin(kind, pipeline);
        return object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    }
    object::hand_out(LIST, boxed(kind, pipeline, false), iid, &LIST_IIDS, out)
}

/// A list; with `thin` one whose calls are written down (it has no host list).
fn boxed(kind: u32, pipeline: This, thin: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = thin;
    let list = Box::new(List {
        object: match (crate::device::newer(), thin) {
            (true, false) => Object::new(&NEWER_LIST_FUNCTIONS),
            (false, false) => Object::new(&LIST_FUNCTIONS),
            #[cfg(windows)]
            (true, true) => Object::new(&NEWER_THIN_FUNCTIONS),
            #[cfg(windows)]
            (false, true) => Object::new(&THIN_FUNCTIONS),
            #[cfg(not(windows))]
            _ => Object::new(&LIST_FUNCTIONS),
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: crate::host::host().filter(|_| !thin).and_then(|h| match h.new_list() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        submitted: Mutex::default(),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        thin: Default::default(),
        #[cfg(windows)]
        compact: Mutex::default(),
        #[cfg(windows)]
        open: std::sync::atomic::AtomicBool::new(true),
        #[cfg(windows)]
        unsent: std::sync::atomic::AtomicBool::new(false),
        #[cfg(windows)]
        begun: std::sync::atomic::AtomicU64::new(0),
    });
    // (A list is made open.)
    #[cfg(windows)]
    crate::host::list_recording(true);
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

/// A temporary closed list backed lazily by the `IDLE` host-list pool, used
/// exclusively by `thin::CompactRecording::rematerialize` to replay a compact
/// stream without touching global title-list recording counts until `RESET`.
#[cfg(windows)]
fn boxed_for_rematerialize(kind: u32) -> Result<Box<List>, thin::RematerializeError> {
    if crate::host::host().is_none() {
        return Err(thin::RematerializeError::NoHost);
    }
    Ok(Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        host: None,
        submitted: Mutex::default(),
        state: std::sync::Mutex::new(crate::draw::State::default()),
        earlier: Vec::new(),
        gate: Vec::new(),
        thin: Default::default(),
        compact: Mutex::default(),
        open: std::sync::atomic::AtomicBool::new(false),
        unsent: std::sync::atomic::AtomicBool::new(false),
        begun: std::sync::atomic::AtomicU64::new(0),
    }))
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}

impl Drop for List {
    fn drop(&mut self) {
        // (Released open.)
        #[cfg(windows)]
        if *self.open.get_mut() {
            crate::host::list_recording(false);
        }
        // (Released closed and not executed.)
        #[cfg(windows)]
        if *self.unsent.get_mut() {
            crate::host::list_unsent(false);
        }
        #[cfg(windows)]
        list_begins(&self.begun, false);
        let address = std::ptr::from_ref(self) as usize;
        VALUE_WAITS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&(list, _)| list != address);
    }
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    close_list(this);
    #[cfg(windows)]
    set_unsent(this, true);
    S_OK
}

/// Closes list `this`: the title's Close, less the count of lists closed and
/// not executed, which the runtime's own lists (the thin lists' backs) are
/// not part of.
pub(super) fn close_list(this: This) {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    // (The holder line: its root views' holds are a closed list's now.)
    #[cfg(windows)]
    if crate::window_holds::on() {
        with_state(this, |_, state| state.root_phase(1));
    }
    #[cfg(windows)]
    set_open(this, false);
}

/// The title closed list `this` (`true`), or executed, reset or released it
/// ([`List::unsent`], `crate::host::list_unsent`): thin lists too; a bundle
/// is never counted (it runs only inside other lists, and is often kept
/// closed for good). A load and, when it changes, a swap.
#[cfg(windows)]
pub(super) fn set_unsent(this: This, unsent: bool) {
    /// `D3D12_COMMAND_LIST_TYPE_BUNDLE`.
    const BUNDLE: u32 = 1;
    if this.is_null() {
        return;
    }
    // SAFETY: one of our lists; the flag is atomic.
    let list = unsafe { &*this.cast::<List>() };
    if unsent && list.kind == BUNDLE {
        return;
    }
    let flag = &list.unsent;
    if flag.load(std::sync::atomic::Ordering::Relaxed) != unsent
        && flag.swap(unsent, std::sync::atomic::Ordering::Relaxed) != unsent
    {
        crate::host::list_unsent(unsent);
    }
}

/// Test only: a retained translated title recording.
#[cfg(all(test, windows))]
pub(crate) struct ClosedList(Box<List>);

#[cfg(all(test, windows))]
impl ClosedList {
    pub(crate) fn as_this(&mut self) -> This {
        std::ptr::from_mut(self.0.as_mut()).cast_const().cast()
    }
}

/// A title recording closed without recording commands or submitting it.
#[cfg(all(test, windows))]
pub(crate) fn test_closed_list() -> ClosedList {
    test_recorded_list(|_| {})
}

/// A translated recording with test commands, independent of how guest
/// calls get translated in this process.
#[cfg(all(test, windows))]
pub(crate) fn test_recorded_list(record: impl FnOnce(&crate::host::HostList)) -> ClosedList {
    let mut list = boxed(0, std::ptr::null(), false);
    let this = std::ptr::from_mut(list.as_mut()) as This;
    with_state(this, |host, _| record(host));
    let _ = close(this);
    ClosedList(list)
}

/// The title executes `lists` (`ExecuteCommandLists`): none of them is
/// closed and not executed any more ([`set_unsent`]).
#[cfg(windows)]
pub(crate) fn executed(lists: &[This]) {
    for &list in lists {
        set_unsent(list, false);
    }
}

/// The title's `ExecuteCommandLists` of these lists: when it is dropped, at
/// the call's end, they leave the lists begun and not executed
/// ([`list_begins`]). At the end, not the start: a number that waited for
/// them cools next behind the submissions made by then
/// (`crate::memory`), and theirs is made, or in the line, only by the end.
/// (Not one the line holds back for a fence or a memory value: that one is
/// in no count yet, as for everything retired.)
#[cfg(windows)]
pub(crate) struct Executing<'a>(pub(crate) &'a [This]);

#[cfg(windows)]
impl Drop for Executing<'_> {
    fn drop(&mut self) {
        if !numbers_wait_lists() {
            return;
        }
        for &list in self.0 {
            not_counted(list);
        }
    }
}

/// Whether a directory number of title memory by address, taken back as
/// its buffer was released, waits for the title's lists begun before that
/// release to be executed (or reset or released) before it is given to
/// another copy (`VICTORY_NUMBERS_WAIT_LISTS=1`; off by default; retirement
/// by ownership, G2 and F6a): `crate::memory`'s `take_back`. Today the
/// number waits only for the submissions made by then, and for whatever
/// `VICTORY_BURY_LAG` adds; a list recorded before the release and
/// executed after it then reads another copy's bytes through the number.
/// No list can hold a number, so the rule is by the lists themselves.
///
/// Read once, not one of `VICTORY_AB`'s: a release must find every list
/// begun before it, and a list begun while the rule was off has no number.
pub(crate) fn numbers_wait_lists() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NUMBERS_WAIT_LISTS").is_some_and(|v| v == "1"))
}

/// The title's lists made or reset, numbered from 1 ([`numbers_wait_lists`]
/// only), and the numbers of those not executed, reset or released since:
/// open, or closed and waiting. Never a bundle (as [`set_unsent`]), and not
/// a list the title made and has not reset yet: titles make lists they
/// close at once and keep, which would hold every number for good.
static LISTS_BEGUN: std::sync::Mutex<(u64, std::collections::BTreeSet<u64>)> =
    std::sync::Mutex::new((0, std::collections::BTreeSet::new()));
/// The oldest of them (`u64::MAX`: none), for one load.
static OLDEST_BEGUN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// A list whose number was `number` (0: none) begins a recording (`again`)
/// or was executed, reset or released: its new number. A lock a list made,
/// reset, executed or released, with the rule on; nothing without it.
#[cfg_attr(not(windows), allow(dead_code))]
fn list_begins(number: &std::sync::atomic::AtomicU64, again: bool) {
    use std::sync::atomic::Ordering;
    if !numbers_wait_lists() {
        return;
    }
    let mut begun = LISTS_BEGUN.lock().unwrap_or_else(|e| e.into_inner());
    let oldest = list_begins_in(&mut begun, number, again);
    OLDEST_BEGUN.store(oldest, Ordering::SeqCst);
}

/// [`list_begins`] in `begun` (the last number given, the numbers out):
/// the oldest out after it (`u64::MAX`: none).
#[cfg_attr(not(windows), allow(dead_code))]
fn list_begins_in(begun: &mut (u64, std::collections::BTreeSet<u64>), number: &std::sync::atomic::AtomicU64, again: bool) -> u64 {
    use std::sync::atomic::Ordering;
    let was = number.load(Ordering::Relaxed);
    if was != 0 || again {
        begun.1.remove(&was);
        let now = if again {
            begun.0 += 1;
            begun.1.insert(begun.0);
            begun.0
        } else {
            0
        };
        number.store(now, Ordering::Relaxed);
    }
    begun.1.first().copied().unwrap_or(u64::MAX)
}

/// List `this` is one of the runtime's own (a thin list's back, reset as
/// its recording is translated): the title executes the list it stands
/// for, which has its own number, so this one has none.
#[cfg(windows)]
pub(crate) fn not_counted(this: This) {
    if !this.is_null() {
        // SAFETY: one of our lists; the number is atomic.
        list_begins(unsafe { &(*this.cast::<List>()).begun }, false);
    }
}

/// For a number taken back: the number of the newest list begun, if any
/// list begun is not executed yet (`None`: no list can read through it).
pub(crate) fn begun_unsent() -> Option<u64> {
    let begun = LISTS_BEGUN.lock().unwrap_or_else(|e| e.into_inner());
    (!begun.1.is_empty()).then_some(begun.0)
}

/// The oldest list begun and not executed, reset or released
/// (`u64::MAX`: none).
pub(crate) fn oldest_begun_unsent() -> u64 {
    OLDEST_BEGUN.load(std::sync::atomic::Ordering::SeqCst)
}

/// List `this` was made or reset (`true`), or closed, for recording
/// ([`List::open`], `crate::host::list_recording`): thin lists too.
#[cfg(windows)]
pub(super) fn set_open(this: This, open: bool) {
    /// `D3D12_COMMAND_LIST_TYPE_BUNDLE`.
    const BUNDLE: u32 = 1;
    if this.is_null() {
        return;
    }
    // SAFETY: one of our lists; the number is atomic.
    let list = unsafe { &*this.cast::<List>() };
    if open && list.kind != BUNDLE {
        list_begins(&list.begun, true);
    }
    // SAFETY: one of our lists; the flag is atomic.
    let flag = unsafe { &(*this.cast::<List>()).open };
    if flag.swap(open, std::sync::atomic::Ordering::Relaxed) != open {
        crate::host::list_recording(open);
    }
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    // (Recorded from here on: the quiet watch buries nothing for a while,
    // `crate::host::quiet_sweep`.)
    #[cfg(windows)]
    crate::host::list_opened();
    // A wait recorded and never submitted goes with the recording.
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(list, _)| list != this as usize);
    #[cfg(windows)]
    set_open(this, true);
    #[cfg(windows)]
    set_unsent(this, false);
    // SAFETY: the title passes one of our lists and neither records nor
    // submits it during reset. Pending submissions have their own owners.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    list.uploads.get_mut().unwrap_or_else(|e| e.into_inner()).clear();
    #[cfg(windows)]
    let taken = {
        drop(list.submitted.get_mut().unwrap_or_else(|e| e.into_inner()).take());
        drop(list.compact.get_mut().unwrap_or_else(|e| e.into_inner()).take());
        list.earlier.clear();
        list.gate.clear();
        // Its host list went with its submission ([`lazy_host`]): one that
        // is open and reset already.
        let taken = list.host.is_none() && crate::host::host().is_some();
        if taken {
            list.host = fresh_list();
            if let Some(host) = &list.host {
                host.opened();
            }
        }
        taken
    };
    #[cfg(windows)]
    with_state(this, |host, state| {
        if !taken {
            host.reset();
        }
        state.reset(pipeline);
    });
    crate::pipeline::bound(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// Translates a title barrier onto host resources and pushes any resulting
/// host `D3D12_RESOURCE_BARRIER` entries into `out` (zero entries if the
/// barrier names a resource the host GPU does not have, or no state changed).
#[cfg(windows)]
fn push_host_barrier(
    list: &crate::host::HostList,
    b: &Barrier,
    out: &mut Vec<windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER>,
) {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_STATES as State,
    };
    use windows::core::Interface;
    const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return;
            }
            let wanted = crate::host::texture_state(b.last as u32);
            if !crate::host::depth_planes() {
                // Old path (`VICTORY_DEPTH_PLANES=0`): whole resource, single state.
                if let Some((texture, before)) = list.transition(b.first, wanted) {
                    let after = crate::host::legal_state(texture, wanted);
                    out.push(crate::host::transition(
                        texture,
                        State(before as i32),
                        State(after as i32),
                    ));
                }
                return;
            }
            let Some(copy) = crate::resource::host_copy(b.first) else {
                return;
            };
            if !copy.two_planes() {
                if let Some((texture, before, after)) =
                    list.transition_one_plane(&copy, wanted, false)
                {
                    out.push(crate::host::transition(
                        texture,
                        State(before as i32),
                        State(after as i32),
                    ));
                }
                return;
            }
            let sub = b.second as u32;
            if sub == 0xffff_ffff {
                let (texture, before, legal) =
                    list.transition_both_planes(&copy, [wanted, wanted], [false, false]);
                crate::host::push_two_plane_barriers(
                    out,
                    texture,
                    copy.plane_stride(),
                    before,
                    legal,
                );
            } else {
                // Single-plane title barrier: find the plane from the title
                // resource's own description (not the host copy's mip count),
                // and transition only that plane instead of widening to
                // `ALL_SUBRESOURCES`.
                let plane = u8::from(sub >= crate::resource::title_plane_stride(b.first));
                if let Some((texture, before, after)) =
                    list.transition_plane(&copy, plane, wanted, false)
                {
                    crate::host::push_plane_barriers(
                        out,
                        texture,
                        copy.plane_stride(),
                        plane,
                        before,
                        after,
                    );
                }
            }
        }
        1 => {
            // Named by raw pointer: the copy is looked up once, its texture
            // recorded and the same copy held by the list (as for kind 2).
            let named = |r: This| -> Option<This> {
                let copy = crate::resource::host_copy(r)?;
                let texture: This = copy.texture.as_raw().cast_const().cast();
                crate::host::audit::named(list, &copy.texture);
                list.hold(copy);
                Some(texture)
            };
            let first = if b.first.is_null() {
                b.first
            } else {
                let Some(f) = named(b.first) else { return };
                f
            };
            let second = if b.second == 0 {
                0
            } else {
                let Some(s) = named(b.second as This) else { return };
                s as u64
            };
            let translated = Barrier { first, second, ..*b };
            // SAFETY: identical layout (asserted above); borrowed resource pointers.
            out.push(unsafe { std::mem::transmute_copy(&translated) });
        }
        2 => {
            let raw = |t: &windows::Win32::Graphics::Direct3D12::ID3D12Resource| -> This {
                t.as_raw().cast_const().cast()
            };
            let (first, plane) = if b.first.is_null() {
                (b.first, None)
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write. With a stencil plane, the
                // view of its depth plane writes a twin of its own
                // (`HostList::twin_use`), which the barrier covers too
                // (`VICTORY_UAV_TWINS`).
                // The barrier names the twins (or the host copy) by raw
                // pointer: one look gives the copy and its twins, the
                // pointers are taken from what it gave, and the list holds
                // that until its reset, as its states hold the copies it
                // moves (retirement by ownership, G1: the title may release
                // the texture before it executes the list; a replacement
                // between two looks would leave it holding one copy and
                // naming another).
                let Some((copy, twin)) = crate::resource::host_copy_and_twin(b.first) else { return };
                match twin {
                    Some(twin) => {
                        let plane = if crate::toggled!("VICTORY_UAV_TWINS") {
                            twin.plane.as_ref().map(|p| raw(&p.texture))
                        } else {
                            None
                        };
                        // (Whether the switch's path ran: by what it recorded.)
                        let which = if plane.is_some() { 0 } else { 1 + usize::from(twin.plane.is_none()) };
                        UAV_TWIN_BARRIERS[which].fetch_add(1, Ordering::Relaxed);
                        let colour = raw(&twin.colour.texture);
                        crate::host::audit::named(list, &twin.colour.texture);
                        if let (Some(_), Some(p)) = (plane, twin.plane.as_ref()) {
                            crate::host::audit::named(list, &p.texture);
                        }
                        list.hold(twin);
                        (colour, plane)
                    }
                    None => {
                        let texture = raw(&copy.texture);
                        crate::host::audit::named(list, &copy.texture);
                        list.hold(copy);
                        (texture, None)
                    }
                }
            };
            let translated = Barrier { first, ..*b };
            // SAFETY: identical layout (asserted above); borrowed resource pointer.
            out.push(unsafe { std::mem::transmute_copy(&translated) });
            if let Some(on_plane) = uav_on_plane(b, plane) {
                // SAFETY: as above.
                out.push(unsafe { std::mem::transmute_copy(&on_plane) });
            }
        }
        _ => {}
    }
}

/// Since the last frame line, a title's unordered access barriers on depth
/// textures with twins: recorded on the depth plane's twin too
/// (`VICTORY_UAV_TWINS`), on the colour twin alone with the switch off, and
/// on the colour twin alone as there is no plane twin (`crate::host::rec`'s line).
#[cfg(windows)]
pub(crate) static UAV_TWIN_BARRIERS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The unordered access barrier `b`, a title's on a depth texture, on the
/// twin of its depth plane, if it has one.
#[cfg(windows)]
fn uav_on_plane(b: &Barrier, plane: Option<This>) -> Option<Barrier> {
    plane.map(|plane| Barrier { first: plane, ..*b })
}

/// Tests: what a title's unordered access barrier on `resource` records
/// into `list`, as [`barrier`] records it: the resources the host barriers
/// name.
#[cfg(all(test, windows))]
pub(crate) fn test_uav_barrier(list: &crate::host::HostList, resource: This) -> Vec<This> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
    let b = Barrier {
        kind: 2,
        flags: 0,
        first: resource,
        second: 0,
        last: 0,
    };
    let mut out: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
    push_host_barrier(list, &b, &mut out);
    // SAFETY: an open list and live resources.
    unsafe { list.list.barriers(&out) };
    out.iter()
        // SAFETY: identical layout (asserted in `push_host_barrier`).
        .map(|d| unsafe { std::mem::transmute_copy::<_, Barrier>(d) }.first)
        .collect()
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        let mut host: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(barriers.len());
        for b in barriers {
            push_host_barrier(list, b, &mut host);
        }
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it.
        if barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        }) {
            // SAFETY: identical layout (asserted in `push_host_barrier`).
            host.push(unsafe { std::mem::transmute_copy(&UAV_BARRIER) });
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
        }
        if !host.is_empty() {
            // SAFETY: an open list and live resources.
            unsafe { list.list.barriers(&host) };
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
/// For one-plane/colour textures, consults only `HostList::states` (zero cost
/// from two-plane tracking). For two-plane depth/stencil textures when
/// `VICTORY_DEPTH_PLANES` is on, transitions both planes cleanly.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    if !copy.two_planes() || !crate::host::depth_planes() {
        if let Some((texture, before, after)) = list.transition_one_plane(&copy, state, false) {
            let barrier = crate::host::transition(texture, State(before as i32), State(after as i32));
            // SAFETY: an open list and a live texture (the list's states hold it).
            unsafe { list.list.barriers(&[barrier]) };
        }
        return;
    }
    let (texture, before, legal) =
        list.transition_both_planes(&copy, [state, state], [false, false]);
    let mut barriers = Vec::new();
    crate::host::push_two_plane_barriers(
        &mut barriers,
        texture,
        copy.plane_stride(),
        before,
        legal,
    );
    if !barriers.is_empty() {
        // SAFETY: an open list and a live texture.
        unsafe { list.list.barriers(&barriers) };
    }
}

/// Moves a single plane (`0` depth, `1` stencil) of a two-plane depth/stencil
/// texture to `state` without disturbing the other plane. Falls back to
/// [`ensure_state`] for one-plane textures or when `VICTORY_DEPTH_PLANES=0`.
#[cfg(windows)]
pub(crate) fn ensure_plane_state(
    list: &crate::host::HostList,
    resource: This,
    plane: u8,
    state: u32,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    if !copy.two_planes() || !crate::host::depth_planes() {
        if let Some((texture, before, after)) = list.transition_one_plane(&copy, state, false) {
            let barrier = crate::host::transition(texture, State(before as i32), State(after as i32));
            // SAFETY: an open list and a live texture.
            unsafe { list.list.barriers(&[barrier]) };
        }
        return;
    }
    if let Some((texture, before, after)) = list.transition_plane(&copy, plane, state, false) {
        let mut barriers = Vec::new();
        crate::host::push_plane_barriers(
            &mut barriers,
            texture,
            copy.plane_stride(),
            plane,
            before,
            after,
        );
        if !barriers.is_empty() {
            // SAFETY: an open list and a live texture.
            unsafe { list.list.barriers(&barriers) };
        }
    }
}

/// Moves an SRV-read texture to `SHADER_RESOURCE` (hot path from `readable`):
/// zero extra work for colour and one-plane textures; for two-plane depth/stencil
/// textures when `VICTORY_DEPTH_PLANES` is on, transitions only the plane the
/// SRV format views (`22 | 47 | 120` -> plane 1, else plane 0).
#[cfg(windows)]
pub(crate) fn ensure_srv_state(
    list: &crate::host::HostList,
    resource: This,
    desc: Option<&[u32; 10]>,
    state: u32,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let Some(copy) = crate::resource::host_copy(resource) else {
        return;
    };
    if !copy.two_planes() || !crate::host::depth_planes() {
        if let Some((texture, before, after)) = list.transition_one_plane(&copy, state, false) {
            let barrier = crate::host::transition(texture, State(before as i32), State(after as i32));
            // SAFETY: an open list and a live texture.
            unsafe { list.list.barriers(&[barrier]) };
        }
        return;
    }
    let plane = crate::draw::srv_plane(desc);
    if let Some((texture, before, after)) = list.transition_plane(&copy, plane, state, false) {
        let mut barriers = Vec::new();
        crate::host::push_plane_barriers(
            &mut barriers,
            texture,
            copy.plane_stride(),
            plane,
            before,
            after,
        );
        if !barriers.is_empty() {
            // SAFETY: an open list and a live texture.
            unsafe { list.list.barriers(&barriers) };
        }
    }
}

/// Transitions a bound depth target right before a draw (`draw::State::prepare_draw`).
/// Returns `None` when `resource` has no host copy; else, for the planes of
/// `sampled_mask` (asked for shader reads by `VICTORY_DEPTH_READ_SAMPLED`):
/// whether one was moved into the shader-read state for this draw (by a
/// barrier now, or by the list's prelude at submission: the list's first
/// touch of a plane whose real state lacks those bits), and whether the
/// list holds one in that state now. Callers may cache the transition
/// against `list.epoch()`.
/// When `VICTORY_DEPTH_PLANES` is on:
/// - For one-plane depth textures (`D32_FLOAT`, `D16_UNORM`): avoids downgrading
///   a tracked `DEPTH_READ | <read-only bits>` superset (Mode 1B) with no
///   per-plane tracking.
/// - For two-plane depth/stencil textures (`D24S8`, `D32S8`): transitions each
///   plane to its own wanted state while honouring `keep_superset` per plane.
#[cfg(windows)]
pub(crate) fn ensure_depth_draw_states(
    list: &crate::host::HostList,
    resource: This,
    wanted: [u32; 2],
    keep_superset: [bool; 2],
    sampled_mask: u8,
) -> Option<(bool, bool)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    const SHADER: u32 = 0x40 | 0x80;
    let copy = crate::resource::host_copy(resource)?;
    let planes: u8 = if copy.two_planes() { 2 } else { 1 };
    // (Sampled planes only: whether the list had touched each, before.)
    let mut fresh = [false; 2];
    for p in 0..planes {
        if sampled_mask & (1 << p) != 0 {
            fresh[p as usize] = list.tracked_plane(&copy, p).is_none();
        }
    }
    // A fresh plane the list now holds with a shader bit its real state
    // lacks: the prelude moves it (counted there).
    let pending = |p: usize| {
        let real = if p == 1 { copy.stencil_state() } else { &copy.state };
        let real = real.load(std::sync::atomic::Ordering::Relaxed);
        fresh[p] && list.tracked_plane(&copy, p as u8).is_some_and(|s| s & SHADER & !real != 0)
    };
    // The list holds a sampled plane with every shader bit asked for.
    let held = || {
        (0..planes).any(|p| {
            let need = wanted[p as usize] & SHADER;
            sampled_mask & (1 << p) != 0 && list.tracked_plane(&copy, p).is_some_and(|s| s & need == need)
        })
    };
    if !copy.two_planes() {
        let stepped = list.transition_one_plane(&copy, wanted[0], keep_superset[0]);
        let mut moved = false;
        if sampled_mask & 1 != 0 {
            let now = stepped.is_some_and(|(_, before, after)| after & SHADER & !before != 0);
            moved = now || pending(0);
            crate::host::note_depth_read_sampled(u64::from(now), false);
        }
        let held = sampled_mask != 0 && held();
        if let Some((texture, before, after)) = stepped {
            #[cfg(feature = "diagnostics")]
            if keep_superset[0] && before == crate::host::DEPTH_WRITE_STATE {
                crate::host::DEPTH_READ_MODES[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let barrier = crate::host::transition(texture, State(before as i32), State(after as i32));
            // SAFETY: an open list and a live texture.
            unsafe { list.list.barriers(&[barrier]) };
        }
        return Some((moved, held));
    }
    let (texture, before, legal) = list.transition_both_planes(&copy, wanted, keep_superset);
    let mut moved = false;
    if sampled_mask != 0 {
        // (Planes, one by one: two moved together count two.)
        let now = (0..2)
            .filter(|&p| sampled_mask & (1u8 << p) != 0 && before[p].is_some_and(|b| legal[p] & SHADER & !b != 0))
            .count() as u64;
        moved = now != 0 || (0..2).any(|p| sampled_mask & (1u8 << p) != 0 && pending(p));
        crate::host::note_depth_read_sampled(now, false);
    }
    let held = sampled_mask != 0 && held();
    let mut barriers = Vec::new();
    crate::host::push_two_plane_barriers(
        &mut barriers,
        texture,
        copy.plane_stride(),
        before,
        legal,
    );
    if !barriers.is_empty() {
        #[cfg(feature = "diagnostics")]
        for p in 0..2 {
            if keep_superset[p] && before[p] == Some(crate::host::DEPTH_WRITE_STATE) {
                crate::host::DEPTH_READ_MODES[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        // SAFETY: an open list and a live texture.
        unsafe { list.list.barriers(&barriers) };
    }
    Some((moved, held))
}

/// Old depth target state path (`VICTORY_DEPTH_PLANES=0`): identical to
/// `d8d6f50`'s `ensure_state`, plus counting Mode 1B strips and Case 10
/// `DEPTH_WRITE -> DEPTH_READ` transitions under `diagnostics`.
#[cfg(windows)]
pub(crate) fn ensure_state_old_depth(
    list: &crate::host::HostList,
    resource: This,
    state: u32,
    checking_1b: bool,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let mut moved = false;
    if let Some((texture, before)) = list.transition(resource, state) {
        #[cfg(feature = "diagnostics")]
        if checking_1b {
            if crate::host::keeps_depth_read_superset(before, state) && before & (0x40 | 0x80) != 0 {
                crate::host::DEPTH_READ_MODES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else if before == crate::host::DEPTH_WRITE_STATE {
                crate::host::DEPTH_READ_MODES[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = checking_1b;
        let state = crate::host::legal_state(texture, state);
        moved = state & (0x40 | 0x80) & !before != 0;
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.barriers(&[barrier]) };
    }
    moved
}

/// Transitions the source of a placed-texture alias copy (`texture::alias`) to
/// `COPY_SOURCE` and returns the prior state(s) if any plane changed.
#[cfg(windows)]
pub(crate) fn ensure_alias_source(
    list: &crate::host::HostList,
    resource: This,
) -> Option<[Option<u32>; 2]> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let copy = crate::resource::host_copy(resource)?;
    if !copy.two_planes() || !crate::host::depth_planes() {
        let (texture, before, after) = list.transition_one_plane(&copy, COPY_SOURCE, false)?;
        let barrier = crate::host::transition(texture, State(before as i32), State(after as i32));
        // SAFETY: an open list and a live texture.
        unsafe { list.list.barriers(&[barrier]) };
        return Some([Some(before), None]);
    }
    let (texture, before, legal) =
        list.transition_both_planes(&copy, [COPY_SOURCE, COPY_SOURCE], [false, false]);
    if before[0].is_none() && before[1].is_none() {
        return None;
    }
    let mut barriers = Vec::new();
    crate::host::push_two_plane_barriers(
        &mut barriers,
        texture,
        copy.plane_stride(),
        before,
        legal,
    );
    if !barriers.is_empty() {
        // SAFETY: an open list and a live texture.
        unsafe { list.list.barriers(&barriers) };
    }
    Some(before)
}

/// Tests: runs production `clear_dsv`'s per-plane transition + `ClearDepthStencilView`
/// directly on a `HostList` (flags: `1` depth only, `2` stencil only, `3` both).
#[cfg(all(test, windows))]
pub(crate) fn test_clear_dsv(
    list: &crate::host::HostList,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
) {
    use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
    let Some(record) = crate::descriptor::dsv_record(handle) else {
        return;
    };
    let (Some(texture), Some(host)) = (
        crate::resource::host_resource_for(list, record.resource),
        crate::host::host(),
    ) else {
        return;
    };
    const DEPTH_WRITE: u32 = 0x10;
    list.twin_use(record.resource, false, true);
    let clear_flags = flags & 3;
    if crate::host::depth_planes() {
        match clear_flags {
            1 => ensure_plane_state(list, record.resource, 0, DEPTH_WRITE),
            2 => ensure_plane_state(list, record.resource, 1, DEPTH_WRITE),
            _ => ensure_state(list, record.resource, DEPTH_WRITE),
        }
    } else {
        ensure_state(list, record.resource, DEPTH_WRITE);
    }
    let dsv = host.dsv(texture, record.depth_desc().as_ref());
    crate::host::audit::named(list, texture);
    // SAFETY: an open list and live texture.
    unsafe {
        list.list
            .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear_flags as i32), depth, stencil, None)
    };
}

/// Tests: translates a whole-resource title transition barrier through
/// [`push_host_barrier`] and records it onto `list`, exactly as
/// `ID3D12GraphicsCommandList::ResourceBarrier` does.
#[cfg(all(test, windows))]
pub(crate) fn test_transition_barrier(
    list: &crate::host::HostList,
    resource: This,
    before: u32,
    after: u32,
) {
    test_subresource_barrier(list, resource, 0xffff_ffff, before, after);
}

/// Tests: translates a title transition barrier for `subresource` (`0xffff_ffff`
/// for `ALL_SUBRESOURCES`, or a specific subresource index) through
/// [`push_host_barrier`] and records it onto `list`.
#[cfg(all(test, windows))]
pub(crate) fn test_subresource_barrier(
    list: &crate::host::HostList,
    resource: This,
    subresource: u32,
    before: u32,
    after: u32,
) {
    let b = Barrier {
        kind: 0,
        flags: 0,
        first: resource,
        second: u64::from(subresource) | (u64::from(before) << 32),
        last: u64::from(after),
    };
    let mut host = Vec::new();
    push_host_barrier(list, &b, &mut host);
    if !host.is_empty() {
        // SAFETY: open list and live host texture.
        unsafe { list.list.barriers(&host) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    let placed = list.place_copy(to as usize, from as usize, len);
    let late = !placed && copy_late(list, to as usize, from as usize, len);
    #[cfg(feature = "diagnostics")]
    crate::memory::trace_title_copy(list, to as usize, from as usize, len, placed, late);
    if placed {
        with_state(this, |_, state| state.copied());
    } else if late {
        list.defer_write(to, Written::Copy(from as usize), len);
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Whether a copy of `len` bytes from `from` to `to` not done on the card
/// waits until its list has run ([`crate::memory::size_copy_late`]): its
/// source is a result of the card's that lands later, and nothing of ours
/// holds its destination on the card (a later step that read it there would
/// be filled from title memory at submission, before the copy). Its
/// destination is then a result too: a copy out of it waits as well.
#[cfg(windows)]
fn copy_late(list: &crate::host::HostList, to: usize, from: usize, len: usize) -> bool {
    let late = crate::memory::size_copy_late()
        && crate::memory::recent_result(from, len)
        && crate::shadow::peek(to as u64, len as u64).is_none();
    if late {
        crate::memory::result_written(to as u64, len as u64, list, crate::frame::current());
    }
    late
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        buffer_copy(this, list, to, from, len as usize);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
#[cfg(windows)]
fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copy between a stand-in target and title-format texels skipped")
        });
    }
    unlike
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource_for(list, dst),
            crate::resource::host_resource_for(list, src),
        ) {
            if unlike(dst, src) {
                return;
            }
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(to) == windows::core::Interface::as_raw(from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(from) {
                crate::texture::upload(list, src, from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, to, None);
            crate::texture::card_copied(list, dst, None);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            crate::host::audit::named(list, to);
            crate::host::audit::named(list, from);
            // SAFETY: an open list and live textures.
            unsafe { list.list.CopyResource(to, from) };
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            buffer_copy(this, list, to, from, a.min(b) as usize);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource_for(list, dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(list, dst, x, y, z, src, source_box);
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        if unlike(dst.resource, src.resource) {
            return;
        }
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let _upload; // keeps the source alive while this call records it
        // (The source, if it is a texture: for the retirement audit.)
        let mut source_texture = None;
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let buffer = match list.place_source(data as usize, bytes as usize) {
                // What shaders wrote to it, at this place of the list.
                Some(buffer) => buffer,
                None => {
                    let Some((buffer, staging)) = list.upload(host, bytes) else {
                        return;
                    };
                    // The list owns this mapped D3D12 upload buffer. Wine can
                    // report its address as MEM_FREE, so use the host-upload
                    // path.
                    list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                    buffer
                }
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = 0;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource_for(list, src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            source_texture = Some(texture);
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(texture) {
                crate::texture::upload(list, src.resource, texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VICTORY_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VICTORY_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, to);
                }
            } else {
                crate::texture::upload(list, dst.resource, to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, to, Some(dst.footprint.offset as u32));
        // (A destination given by a footprint is not a subresource: all.)
        crate::texture::card_copied(list, dst.resource, (dst.kind != FOOTPRINT).then_some(dst.footprint.offset as u32));
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        crate::host::audit::named(list, to);
        if let Some(texture) = source_texture {
            crate::host::audit::named(list, texture);
        }
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        // SAFETY: an open list; both locations in the host's layout, naming
        // live resources; the box is the title's (same layout).
        unsafe {
            list.list.CopyTextureRegion(
                (&raw const to_location).cast(),
                x,
                y,
                z,
                (&raw const from).cast(),
                host_box,
            )
        };
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource_for(list, src.resource).ok_or("no host texture")?;
    let buffer = host.read_back_pooled(size).ok_or("no read-back buffer")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(texture) {
        crate::texture::upload(list, src.resource, texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    crate::host::audit::named(list, texture);
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource_for(list, dst),
            crate::resource::host_resource_for(list, src),
        )
    {
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        use windows::core::Interface;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, to, Some(dst_sub));
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::card_copied(list, dst, Some(dst_sub));
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        crate::host::audit::named(list, to);
        crate::host::audit::named(list, from);
        // SAFETY: an open list and live textures; the region is inside both.
        unsafe {
            let (a, b) = (to.GetDesc(), from.GetDesc());
            let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
            if (a.Width, a.Height) == (b.Width, b.Height) {
                list.list
                    .ResolveSubresource(to, dst_sub, from, src_sub, format);
            } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                list1.ResolveSubresourceRegion(
                    to,
                    dst_sub,
                    0,
                    0,
                    from,
                    src_sub,
                    Some(&rect),
                    format,
                    D3D12_RESOLVE_MODE_AVERAGE,
                );
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource_for(list, record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(texture), record.desc().as_ref());
        crate::host::audit::named(list, texture);
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
                use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
                list.list.ResourceBarrier(&[crate::host::transition(
                    texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource_for(list, record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        let clear_flags = flags & 3;
        if crate::host::depth_planes() {
            match clear_flags {
                1 => ensure_plane_state(list, record.resource, 0, DEPTH_WRITE),
                2 => ensure_plane_state(list, record.resource, 1, DEPTH_WRITE),
                _ => ensure_state(list, record.resource, DEPTH_WRITE),
            }
        } else {
            ensure_state(list, record.resource, DEPTH_WRITE);
        }
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        crate::host::audit::named(list, texture);
        // SAFETY: an open list, a fresh view of a live texture.
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// Whether `CopyMemoryToMemoryX` is recorded as a copy of known ranges
/// (`VICTORY_COPY_MEMORY_AS_COPY=1`; off by default), as a buffer copy is,
/// instead of a step of ours that may write anywhere. Such a step ends the
/// submission's one write-watch asking (`watch::ask_once_end`): what is
/// refreshed after it asks the kernel again. The run of 2026-11-29 00:35 had
/// some 90 of them a frame. A source page not mapped is read as zeros
/// (`copy_mapped`) where the step left the whole copy undone.
#[cfg(windows)]
pub(crate) fn copy_memory_as_copy() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_COPY_MEMORY_AS_COPY") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPY_MEMORY_AS_COPY").is_some_and(|v| v == "1"))
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
    {
        let len = len as usize;
        let placed = list.place_copy(dst as usize, src as usize, len);
        let late = !placed
            && (dst as usize + len <= src as usize || src as usize + len <= dst as usize)
            && copy_late(list, dst as usize, src as usize, len);
        #[cfg(feature = "diagnostics")]
        crate::memory::trace_title_copy(list, dst as usize, src as usize, len, placed, late);
        if placed {
            with_state(this, |_, state| state.copied());
            return;
        }
        if late {
            list.defer_write(dst as *mut u8, Written::Copy(src as usize), len);
            return;
        }
        // A copy of known ranges, as a buffer copy's (`VICTORY_COPY_MEMORY_AS_COPY`):
        // the journal learns what it wrote, and the submission's one asking
        // stands. (Ranges that overlap keep the step of their own, a move; so
        // does a copy into a heap of descriptors, which the card's steps
        // (`VICTORY_CARD_STEPS`) could make in the card's memory without the
        // heaps' records learning of it.)
        let (d, s) = (dst as usize, src as usize);
        if copy_memory_as_copy() && (d + len <= s || s + len <= d) && !crate::descriptor::in_shader_heap(d, len) {
            list.defer_copy(dst as *mut u8, src as *const u8, len);
            return;
        }
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // (`VICTORY_TAKE_ONCE`: the one step whose writes nothing
                // else notes says where it writes; marked before, stamped
                // after.)
                let _writing = crate::take_once::writing(crate::writes::Writer::Other, dst as usize, len);
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            // SAFETY: the same layout; no resource named.
            let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
            // SAFETY: an open list.
            unsafe { list.list.barriers(&[barrier]) };
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth order and shading rate hints): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        with_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        with_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            // (Counted for a stub of a creation method that is not written,
            // as an indirect mesh dispatch of `ExecuteIndirect` is.)
            super::indirect_dropped(this, Some(10));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    count_draw();
    let Some((stride, args)) = crate::signature::layout(signature) else {
        #[cfg(windows)]
        indirect_dropped(this, None);
        return;
    };
    let address = crate::resource::buffer_bytes(arguments).map(|(p, _)| p as u64 + offset);
    let counter = crate::resource::buffer_bytes(count).map(|(p, _)| p as u64 + count_offset);
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state(this, |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: arguments in a buffer {}, count in a buffer {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    // (With a stub of a creation method that is not written bound, counted
    // for its description: `State::indirect_dropped`.)
    #[cfg(windows)]
    indirect_dropped(this, args.first().map(|a| a[0]));
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// An indirect execution of list `this` was not run (`kind`: PC's number
/// of its one argument, if known): with a stub of a creation method that is
/// not written bound it is counted (`State::indirect_dropped`). Whether the
/// list has a host list or not: the count is of what the title recorded.
#[cfg(windows)]
fn indirect_dropped(this: This, kind: Option<u32>) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    state.lock().unwrap_or_else(|e| e.into_inner()).indirect_dropped(kind);
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A GPU wait for a memory value: the list's commands after it run when
/// the 32 or 64 bits at `address` compare as asked with `reference`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    comparison: u32,
    reference: u64,
    wide: bool,
}

impl ValueWait {
    /// Whether the memory holds what is waited for now.
    /// shortcut: the comparison codes are taken to be the comparison
    /// functions' (1 never .. 8 always, value against reference); one not
    /// known counts as met, and so does memory that is not mapped.
    ///
    /// The value is read through the kernel, which reports memory that is
    /// not there instead of faulting (as the copies of title memory are
    /// read, `crate::host::copy_mapped`). Asking Windows first whether the
    /// memory is committed (`VirtualQuery`) walks the page tables to the
    /// end of the region: the title keeps these values in a 1.1 GB
    /// allocation (0xd00000000), where one question took about 8 ms, and a
    /// queue asks at every submission and every signal, for each queue that
    /// stands at a wait (the title has five queues). That was
    /// 1.0-2.2 s of every cutscene frame on the thread that submits (runs
    /// 36-49: "between its submissions ... kernel"; 47 of 110 looks at
    /// that thread in run 49 found it in this question).
    /// `VICTORY_WAIT_ASK=1` asks first, as before.
    pub(crate) fn met(&self) -> bool {
        #[cfg(all(windows, feature = "diagnostics"))]
        let started = std::time::Instant::now();
        let met = self.holds();
        #[cfg(all(windows, feature = "diagnostics"))]
        {
            use crate::copystat::{C, add};
            add(C::WaitChecks, 1);
            add(C::WaitCheckNs, started.elapsed().as_nanos() as u64);
        }
        met
    }

    fn holds(&self) -> bool {
        let bytes = if self.wide { 8 } else { 4 };
        if self.address == 0 {
            return true;
        }
        static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ASK.get_or_init(|| std::env::var_os("VICTORY_WAIT_ASK").is_some_and(|v| v == "1"))
            && !crate::texture::committed(self.address as *const u8, bytes)
        {
            return true;
        }
        // The low `bytes` bytes; the rest stays zero.
        let mut raw = [0u8; 8];
        if !crate::host::read_into(self.address as *const u8, &mut raw[..bytes]) {
            return true;
        }
        self.holds_for(u64::from_le_bytes(raw))
    }

    /// Where the value waited for is: address and bytes.
    #[cfg(windows)]
    pub(crate) fn place(&self) -> (usize, usize) {
        (self.address as usize, if self.wide { 8 } else { 4 })
    }

    /// Whether the wait is met with `value` at its address (its low half
    /// for a 32-bit wait).
    pub(crate) fn holds_for(&self, value: u64) -> bool {
        let (value, reference) = if self.wide {
            (value, self.reference)
        } else {
            (value & 0xFFFF_FFFF, self.reference & 0xFFFF_FFFF)
        };
        match self.comparison {
            1 => false,
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            7 => value >= reference,
            _ => true,
        }
    }
}

/// The waits lists recorded since their last reset, by list.
static VALUE_WAITS: std::sync::Mutex<Vec<(usize, ValueWait)>> = std::sync::Mutex::new(Vec::new());

/// The waits of the submitted `lists` that are not met yet: what the
/// console's GPU would stop at. The title orders work
/// between its queues this way (the title: the compute queue's
/// lighting passes wait for a value the graphics queue's depth pass writes
/// at the bottom of the pipe; run at once, they read a cleared depth
/// buffer and nothing was lit).
/// shortcut: a wait holds its whole list (and submission) back, not only
/// the commands after it.
pub(crate) fn unmet_waits(lists: &[This]) -> Vec<ValueWait> {
    let waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    waits.iter().filter_map(|&(list, wait)| {
        (lists.iter().any(|&l| l as usize == list) && !wait.met()).then_some(wait)
    }).collect()
}

/// The recorded waits at every execution of each list, met or not.
#[cfg(windows)]
pub(crate) fn waits_by_list(lists: &[This]) -> Vec<Vec<ValueWait>> {
    let waits = VALUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    lists.iter().map(|&this| waits.iter().filter_map(|&(list, wait)| {
        (this as usize == list).then_some(wait)
    }).collect()).collect()
}

fn wait_for(this: This, address: u64, comparison: u32, reference: u64, wide: bool) {
    let wait = ValueWait {
        address,
        comparison,
        reference,
        wide,
    };
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
        tracing::info!(
            address = format_args!("{address:#x}"),
            comparison,
            reference,
            wide,
            met = wait.met(),
            "a list waits for a memory value"
        );
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(host) = host_list(this) {
        crate::capture::op(std::ptr::from_ref(host) as usize, || {
            format!(
                "WAIT VALUE at {address:#x} comparison {comparison} reference {reference:#x} wide {wide} met {}",
                wait.met()
            )
        });
    }
    // The list is cut here, and the wait stands before what follows.
    #[cfg(windows)]
    if crate::queue::cuts() {
        cut(this, wait);
        return;
    }
    VALUE_WAITS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((this as usize, wait));
}
extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, false);
}
extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    wait_for(this, address, comparison, reference, true);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    // Diagnostics: counted, and left out under `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
        with_state(this, |_, state| state.synced());
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { list.list.barriers(&[barrier]) };
    }
    #[cfg(not(windows))]
    let _ = (this, count);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    defer_write(this, address, Written::Value(u64::from(value)), 4);
    value_written(this, address, u64::from(value));
}
extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
    if let Written::Value(value) = what {
        value_written(this, address, value);
    }
}

/// The title wrote a value at the bottom of the pipe (not a timestamp, not
/// a query result): listed (diagnostics), and with `VICTORY_CUT_WRITES=1`
/// the host list is cut right behind it, so that the value is stored when
/// the card has run the list up to there, as on the console, and not when
/// the whole list has run. Lists of other queues wait for these values
/// (the title: the compute list that builds the depth pyramid
/// waits for one, and the meshlet culling of the same frame reads that
/// pyramid). Off by default: every such write then ends a host list, and
/// each part is a submission of its own.
fn value_written(this: This, address: u64, value: u64) {
    #[cfg(windows)]
    {
        if address == 0 || this.is_null() {
            return;
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = value;
        #[cfg(feature = "diagnostics")]
        if let Some(host) = host_list(this) {
            crate::capture::op(std::ptr::from_ref(host) as usize, || {
                format!("WRITE VALUE at {address:#x} value {value:#x}")
            });
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WRITES").is_some_and(|v| v == "1"))
            || !crate::queue::cuts()
        {
            return;
        }
        // SAFETY: the title passes one of our lists; a list is recorded by
        // one thread at a time and is not submitted while it records.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        if list.host.is_some() && split_recording(list, fresh_list()).is_none() {
            crate::host::fail(format_args!(
                "could not allocate the command-list part after a write to memory at {address:#x}"
            ));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, query_mark as *const ()),             // 0xe0 BeginQuery
    (29, query_mark as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// The title's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from the title's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
/// Of lists whose calls are written down.
#[cfg(windows)]
static THIN_FUNCTIONS: Table<160> = Table(thin::table(false));
#[cfg(windows)]
static NEWER_THIN_FUNCTIONS: Table<160> = Table(thin::table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Every indirect execution the list does not run is counted for a stub
    /// of a creation method that is not written, if one is bound: a
    /// signature that is not read, one whose arguments are in no buffer,
    /// and a mesh dispatch with indirect arguments. An indexed draw of
    /// rectangles with a stub is counted for it too, not as rectangles.
    #[cfg(windows)]
    #[test]
    fn what_is_not_run_with_a_stub_bound_is_counted_for_it() {
        use crate::drops::{Dropped, counted};
        let stub = crate::pipeline::test_unwritten_stub(0x1c8, 0x5eed_01c8_0000_0011);
        let drawn = || crate::pipeline::test_unwritten_drawn(stub);
        assert!(drawn().0.ends_with(" of 0x1c8"));
        let mut list = boxed(0, std::ptr::null(), false);
        let this = std::ptr::from_mut(list.as_mut()) as This;
        // SAFETY: the list above.
        let of = || unsafe { &(*this.cast::<List>()).state }.lock().unwrap();
        let null: This = std::ptr::null();
        let draw = crate::signature::test_signature(16, &[[0, 0, 0, 0]]);
        let before = counted(Dropped::Unwritten);

        // No stub bound: nothing is counted for one.
        execute_indirect(this, draw, 1, null, 0, null, 0);
        state::dispatch_mesh_x(this, 1, 0, 0x1000, 0);
        assert_eq!(drawn().1, 0);

        of().set_pipeline(stub);
        execute_indirect(this, null, 1, null, 0, null, 0);
        assert_eq!(drawn().1, 1, "a signature that is not read");
        execute_indirect(this, draw, 1, null, 0, null, 0);
        assert_eq!(drawn().1, 2, "arguments in no buffer");
        state::dispatch_mesh_x(this, 1, 0, 0x1000, 0);
        assert_eq!(drawn().1, 3, "a mesh dispatch with indirect arguments");

        // Indexed rectangles: for the stub; with no pipeline, rectangles;
        // triangles are not lost here at all.
        assert_eq!(of().test_indexed_rectangles_lost(true), Some(Dropped::Unwritten));
        assert_eq!(drawn().1, 4);
        assert_eq!(of().test_indexed_rectangles_lost(false), None);
        of().set_pipeline(null);
        assert_eq!(of().test_indexed_rectangles_lost(true), Some(Dropped::Rectangles));
        assert_eq!(drawn().1, 4);
        // (At least: other tests count drops of this reason too. The
        // rectangle's reason is only noted here; `draw_indexed` counts it.)
        assert!(counted(Dropped::Unwritten) >= before + 3);

        drop(list);
        for object in [draw, stub] {
            slot::<extern "system" fn(This) -> u32>(object, 0x10)(object);
        }
    }
    /// The idle pool keeps what its busiest moment needed and a margin.
    #[test]
    fn idle_lists_nobody_took_are_let_go() {
        assert_eq!(idle_excess(0, 24), 0);
        assert_eq!(idle_excess(24, 24), 0);
        assert_eq!(idle_excess(512, 24), 488);
    }

    /// A title's unordered access barrier on a depth texture with a stencil
    /// plane is put on the twin of its depth plane too, unchanged otherwise.
    #[cfg(windows)]
    #[test]
    fn a_uav_barrier_reaches_the_depth_planes_twin() {
        let (depth, plane) = (0x10 as This, 0x20 as This);
        let b = Barrier {
            kind: 2,
            flags: 0,
            first: depth,
            second: 0,
            last: 0,
        };
        let on = uav_on_plane(&b, Some(plane)).expect("a barrier on the plane's twin");
        assert_eq!(
            (on.kind, on.flags, on.first, on.second, on.last),
            (2, 0, plane, 0, 0)
        );
        assert!(
            uav_on_plane(&b, None).is_none(),
            "no plane twin, no second barrier"
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_list_boundary_keeps_previous_waits_with_the_producer() {
        let mut list = boxed(0, std::ptr::null(), false);
        if list.host.is_none() {
            return;
        }
        let mut value = 0u32;
        let address = std::ptr::from_mut(&mut value) as u64;
        let before = ValueWait { address, reference: 0, comparison: 3, wide: false };
        let after = ValueWait { reference: 1, ..before };
        let this = std::ptr::from_mut(list.as_mut()) as This;
        cut(this, before);
        defer_write(this, address, Written::Value(1), 4);

        assert!(split_recording(&mut list, None).is_none());
        assert!(list.earlier.is_empty());
        assert_eq!(list.gate.len(), 1);
        assert_eq!(list.gate[0].reference, 0);
        assert!(!list.host.as_ref().unwrap().untouched());

        cut(std::ptr::from_mut(list.as_mut()) as This, after);
        assert_eq!(list.earlier.len(), 1);
        assert_eq!(list.earlier[0].waits.len(), 1);
        assert_eq!(list.earlier[0].waits[0].reference, 0);
        assert!(!list.earlier[0].host.untouched());
        assert_eq!(list.gate.len(), 1);
        assert_eq!(list.gate[0].reference, 1);
        assert!(list.host.as_ref().unwrap().untouched());
    }

    /// The lists begun and not executed (`VICTORY_NUMBERS_WAIT_LISTS`): a
    /// list has a number from its reset until it is executed, reset again
    /// or released, and the oldest number out is what a directory number
    /// taken back waits for.
    #[test]
    fn lists_begun_are_numbered_until_they_are_executed() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let mut begun = (0u64, std::collections::BTreeSet::new());
        let (a, b) = (AtomicU64::new(0), AtomicU64::new(0));
        assert_eq!(list_begins_in(&mut begun, &a, false), u64::MAX, "executed without a reset: nothing");
        assert_eq!(list_begins_in(&mut begun, &a, true), 1);
        assert_eq!(list_begins_in(&mut begun, &b, true), 1);
        assert_eq!((a.load(Relaxed), b.load(Relaxed)), (1, 2));
        // The first is executed: the oldest left is the second.
        assert_eq!(list_begins_in(&mut begun, &a, false), 2);
        assert_eq!(a.load(Relaxed), 0);
        // Executed twice: nothing more.
        assert_eq!(list_begins_in(&mut begun, &a, false), 2);
        // Reset again, and the second reset without having been executed:
        // each has a new number, the old one is out.
        assert_eq!(list_begins_in(&mut begun, &a, true), 2);
        assert_eq!(list_begins_in(&mut begun, &b, true), 3);
        assert_eq!((a.load(Relaxed), b.load(Relaxed)), (3, 4));
        assert_eq!(list_begins_in(&mut begun, &a, false), 4);
        assert_eq!(list_begins_in(&mut begun, &b, false), u64::MAX);
        assert!(begun.1.is_empty());
    }

    /// A list the title closes is counted closed and not executed until it is
    /// executed, reset or released; a bundle never; the runtime's own close
    /// (the thin lists' backs) never. (The process-wide count is moved by
    /// other tests' lists too: the flags are checked here, the count's rule
    /// in `host::reaper_tests`.)
    #[cfg(windows)]
    #[test]
    fn closed_lists_count_until_executed_reset_or_released() {
        use std::sync::atomic::Ordering::Relaxed;
        let unsent = |list: &List| list.unsent.load(Relaxed);
        let mut direct = boxed(0, std::ptr::null(), false);
        let this = std::ptr::from_mut(direct.as_mut()) as This;
        assert!(!unsent(&direct));
        // (Closed once: a host list closed twice without a reset is invalid;
        // the later steps move the flag as `close` and `reset` do.)
        assert_eq!(close(this), S_OK);
        assert!(unsent(&direct), "closed: counted");
        executed(&[this, this]);
        assert!(!unsent(&direct), "executed: no longer");
        set_unsent(this, true);
        executed(&[]);
        assert!(unsent(&direct), "closed again, not executed");
        set_unsent(this, false);
        assert!(!unsent(&direct), "reset (as `reset` calls it)");
        set_unsent(this, true);
        drop(direct);

        let mut bundle = boxed(1, std::ptr::null(), false);
        let this = std::ptr::from_mut(bundle.as_mut()) as This;
        assert_eq!(close(this), S_OK);
        assert!(!unsent(&bundle), "a bundle is never counted");

        let mut back = boxed(0, std::ptr::null(), false);
        let this = std::ptr::from_mut(back.as_mut()) as This;
        close_list(this);
        assert!(!unsent(&back), "the runtime's own close is not counted");
    }

    /// A recording sent and not reset keeps its root views' copies, sent
    /// once, twice or three times: nothing is let go at the fence. What it
    /// keeps is counted once, when the last of its submissions in flight
    /// has landed, and a later sending is counted as one.
    /// `VICTORY_WINDOW_HOLDS=1 <test exe> list::tests::a_sent_recording_keeps_its_root_views_and_is_counted_when_its_last_submission_landed --exact --ignored --nocapture`.
    #[cfg(windows)]
    #[test]
    #[ignore = "native D3D12: a list and a window on the host GPU; a process of its own (--exact --ignored --test-threads=1)"]
    fn a_sent_recording_keeps_its_root_views_and_is_counted_when_its_last_submission_landed() {
        if crate::host::host().is_none() {
            println!("SKIPPED: no host GPU");
            return;
        }
        assert!(crate::window_holds::on(), "run with VICTORY_WINDOW_HOLDS=1: nothing is counted without it");
        let keeps = || -> [u64; 4] { std::array::from_fn(|i| SENT_KEEPS[i].load(Ordering::Relaxed)) };
        let at = 0xe_4000_0000u64;
        let copy = crate::shadow::find(at, 1).expect("a root view's window");
        let bytes = copy.window_bytes().expect("a window");
        let mut list = boxed(0, std::ptr::null(), false);
        assert!(list.host.is_some());
        let this = std::ptr::from_mut(list.as_mut()) as This;
        with_state(this, |_, state| state.test_root_view(at, copy.clone()));
        assert_eq!(copy.root_holds(), [1, 0, 0], "an open list's");
        assert_eq!(close(this), S_OK);
        assert_eq!(copy.root_holds(), [0, 1, 0], "closed, not sent");
        // Two submissions of it on the card at once.
        let (mut first, _) = detach(&[this]);
        let (mut second, _) = detach(&[this]);
        assert_eq!(copy.root_holds(), [0, 0, 1], "sent");
        let before = keeps();
        first[0].release_tables();
        assert_eq!(keeps(), before, "one of its submissions is still in flight");
        second[0].release_tables();
        second[0].release_tables();
        let landed = keeps();
        assert_eq!([landed[0], landed[1], landed[2]], [before[0] + 1, before[1] + 1, before[2] + bytes], "the last one landed: counted once");
        // The table of windows, this test and the list: nothing was let go.
        assert_eq!((std::sync::Arc::strong_count(&copy), copy.root_holds()), (3, [0, 0, 1]));
        // Sent a third time as it is: it reads the same copy.
        let (mut third, _) = detach(&[this]);
        third[0].release_tables();
        let again = keeps();
        assert_eq!(again, [landed[0], landed[1], landed[2], landed[3] + 1], "sent again after it landed; counted once all the same");
        assert_eq!((std::sync::Arc::strong_count(&copy), copy.root_holds()), (3, [0, 0, 1]));
        // The list goes (as its reset drops the recording): the holds with it.
        drop((first, second, third));
        drop(list);
        assert_eq!((std::sync::Arc::strong_count(&copy), copy.root_holds()), (2, [0; 3]), "given up with the list");
    }

    /// Serializes tests that sweep global `EVICTABLE_RECORDINGS` with synthetic
    /// future frame offsets so parallel tests never evict each other's resident
    /// recordings mid-assertion.
    #[cfg(windows)]
    static TEST_EVICTION_SWEEP_LOCK: Mutex<()> = Mutex::new(());

    /// Under `VICTORY_PREBUILD_V2=1`, a closed recording with a compact stream
    /// stays resident across real frame advances (`crate::frame::test_advance()`)
    /// without thrashing (`F-10`, `N-02`), cannot be evicted while a
    /// `PendingSubmitLease` is held even under hard pressure (`N-01`), evicts
    /// its `Materialized` payload cleanly once idle past TTL, and rematerializes
    /// cleanly via the off-lane prewarm path.
    #[cfg(windows)]
    #[test]
    fn prebuild_v2_adaptive_eviction_no_thrash_and_off_lane_rematerialize_f10() {
        let _sweep_guard = TEST_EVICTION_SWEEP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::host().is_none() {
            return;
        }
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let at = 0xe_4400_0000u64;
        let copy = crate::shadow::find(at, 1).expect("a root view's window");
        let base_strong = std::sync::Arc::strong_count(&copy);
        let mut list = boxed(0, std::ptr::null(), false);
        assert!(list.host.is_some());
        let this = std::ptr::from_mut(list.as_mut()) as This;
        with_state(this, |_, state| state.test_root_view(at, copy.clone()));
        set_compact_recording(this, thin::CompactRecording::test_empty_compact(0));
        assert_eq!(close(this), S_OK);

        // 1. Overlapping submissions keep Materialized alive; landing MUST NOT
        //    evict eagerly (fixing F-10 immediate active_flights: 1 -> 0 thrash).
        let (mut first, _) = detach(&[this]);
        let (mut second, _) = detach(&[this]);
        assert!(std::sync::Arc::strong_count(&copy) > base_strong);
        first[0].release_tables();
        second[0].release_tables();
        drop((first, second));
        {
            let saved = list.submitted.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                !saved.as_ref().unwrap().is_evicted(),
                "landing MUST NOT eagerly evict a closed recording (F-10)"
            );
        }

        // 2. Re-executing across 20 REAL frame advances (`crate::frame::test_advance()`)
        //    with periodic sweeps stays resident with ZERO premature rematerializations
        //    (directly exposes the old `host::moment()` 2^32 unit mismatch, N-02).
        let remats_before = crate::prebuild_v2::counts_snapshot()[12];
        for _ in 0..20 {
            crate::frame::test_advance();
            let (mut run, _) = detach(&[this]);
            run[0].release_tables();
            drop(run);
            let _ = sweep_idle_recordings(crate::frame::current(), false, false);
        }
        assert_eq!(
            crate::prebuild_v2::counts_snapshot()[12],
            remats_before,
            "20 consecutive real-frame replays must incur 0 rematerializations (F-10, N-02)"
        );

        // 3. Advancing 1, 4, and 15 real idle frames (< reused TTL 16) MUST keep
        //    the recording resident (regression guard against N-02 unit mismatch!).
        for step in [1usize, 3, 11] {
            for _ in 0..step {
                crate::frame::test_advance();
            }
            let _ = sweep_idle_recordings(crate::frame::current(), false, false);
            let saved = list.submitted.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                !saved.as_ref().unwrap().is_evicted(),
                "reused list must stay resident before 16 real idle frames elapse (N-02)"
            );
        }

        // 4. Advancing past 16 real idle frames evicts Materialized and releases
        //    the strong RootSlots window reference!
        let evicts_before = crate::prebuild_v2::counts_snapshot()[9];
        for _ in 0..4 {
            crate::frame::test_advance();
        }
        let _ = sweep_idle_recordings(crate::frame::current(), false, false);
        assert_eq!(
            std::sync::Arc::strong_count(&copy),
            base_strong,
            "idle sweep past real-frame TTL must release strong RootSlots window hold"
        );
        {
            let saved = list.submitted.lock().unwrap_or_else(|e| e.into_inner());
            assert!(saved.as_ref().unwrap().is_evicted());
        }
        assert!(crate::prebuild_v2::counts_snapshot()[9] > evicts_before);
        assert!(needs_rematerialization(this));

        // 5. Pending-submission vs eviction race (N-01): acquiring `PendingSubmitLease`
        //    (as `thin::submitted()` does) + `prewarm_rematerialized()` MUST block
        //    eviction even under hard-pressure sweeps before `detach()` runs!
        let pending = acquire_pending_submit(this)
            .expect("evictable recording must grant PendingSubmitLease (N-01)");
        prewarm_rematerialized(this);
        assert!(!needs_rematerialization(this));
        assert!(crate::prebuild_v2::counts_snapshot()[12] > remats_before);
        let _ = sweep_idle_recordings(crate::frame::current().saturating_add(1000), true, true);
        assert!(
            !needs_rematerialization(this),
            "PendingSubmitLease must block even hard-pressure eviction between prewarm and detach (N-01)"
        );
        let (mut third, _) = detach(&[this]);
        drop(pending);
        third[0].release_tables();
        drop(third);
        drop(list);
    }

    /// N-01: Concurrent guest `Release()` during `CompactRecording::rematerialize()`
    /// must NOT free watched COM objects while `translate()` runs (`UNTRANSLATED`
    /// `RematerializeBarrier`), must reject publishing the invalidated translation,
    /// and must drain deferred releases cleanly when the barrier drops.
    #[cfg(windows)]
    #[test]
    fn concurrent_guest_release_during_rematerialize_is_uaf_safe_and_rejects_publication_n01() {
        if crate::host::host().is_none() {
            return;
        }
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let b_dst = crate::resource::test_buffer(64);
        let b_src = crate::resource::test_buffer(64);
        assert!(
            crate::resource::is_live_resource(b_dst),
            "live buffer must be present in authoritative registry (N-01)"
        );
        let compact = thin::CompactRecording::test_build_copy_buffer_compact(b_dst, b_src)
            .expect("valid compact recording must build");
        assert!(!compact.is_invalidated());

        // Fire a concurrent thread calling guest `Release()` on `b_dst` RIGHT IN
        // THE MIDDLE of `CompactRecording::rematerialize()` while `RematerializeBarrier`
        // is held!
        let dst_addr = b_dst as usize;
        let saw_deferred = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_deferred_hook = std::sync::Arc::clone(&saw_deferred);
        thin::set_test_mid_remat_hook(move || {
            let handle = std::thread::spawn(move || {
                let ptr = dst_addr as This;
                let release = slot::<extern "system" fn(This) -> u32>(ptr, 0x10);
                let left = release(ptr);
                assert_eq!(left, 0, "guest Release() must still return 0 immediately");
            });
            handle.join().expect("concurrent release thread");
            // While `RematerializeBarrier` is held inside `rematerialize()`,
            // `b_dst` MUST stay deferred (never freed mid-translate) AND
            // immediately absent from authoritative live registries!
            if crate::object::deferred_now() > 0 {
                saw_deferred_hook.store(true, Ordering::Release);
            }
            assert!(
                !crate::resource::is_live_resource(dst_addr as This),
                "released buffer must leave authoritative live registry immediately (N-01)"
            );
        });

        let res = compact.rematerialize();
        assert_eq!(
            res.err(),
            Some(thin::RematerializeError::Invalidated),
            "mid-flight guest Release() must reject rematerialization publication instead of caching stale commands (N-01)"
        );
        assert!(
            saw_deferred.load(Ordering::Acquire),
            "RematerializeBarrier must hold released COM object in DEFERRED until translate exits (N-01)"
        );
        let release = slot::<extern "system" fn(This) -> u32>(b_src, 0x10);
        assert_eq!(release(b_src), 0);
    }

    /// F-04: `CompactRecording` NEVER increments guest COM refcounts, allows
    /// guest `Release()` to return `0` and unregister from `shadow::BUFFERS`
    /// immediately, invalidates the compact watcher so evicted/live recordings
    /// never UAF, clears `List::submitted` in `clear_back_recording`, and
    /// rejects malformed `BARRIER`/stream framing.
    #[cfg(windows)]
    #[test]
    fn compact_recording_preserves_guest_com_release_and_clears_back_recording_f04() {
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        // Malformed stream/BARRIER checks (no UB/OOB/UAF).
        thin::CompactRecording::test_rejects_malformed_streams();

        let b1 = crate::resource::test_buffer(64);
        let b_src = crate::resource::test_buffer(64);
        assert_eq!(crate::object::references(b1), 1);
        let compact = thin::CompactRecording::test_build_copy_buffer_compact(b1, b_src)
            .expect("valid compact recording must build");
        assert_eq!(
            crate::object::references(b1),
            1,
            "CompactRecording MUST NOT AddRef guest COM objects (F-04)"
        );
        assert!(!compact.is_invalidated());

        // Guest Release() returns 0 immediately and flips watcher `invalidated`.
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(
            release(b1),
            0,
            "guest Release() must return 0 even while CompactRecording exists (F-04)"
        );
        assert!(
            compact.is_invalidated(),
            "releasing a watched guest COM object must invalidate CompactRecording immediately (F-04)"
        );
        assert_eq!(
            compact.rematerialize().err(),
            Some(thin::RematerializeError::Invalidated),
            "invalidated CompactRecording must refuse rematerialization instead of UAF (F-04)"
        );
        assert_eq!(release(b_src), 0);

        // `clear_back_recording` (called by `Recording::drop` before pushing to
        // `BACKS`) must drop `submitted`, `compact`, and `uploads` (F-04).
        if crate::host::host().is_some() {
            let mut back = boxed(0, std::ptr::null(), false);
            let this = std::ptr::from_mut(back.as_mut()) as This;
            set_compact_recording(this, thin::CompactRecording::test_empty_compact(0));
            assert_eq!(close(this), S_OK);
            let (mut run, _) = detach(&[this]);
            run[0].release_tables();
            drop(run);
            assert!(back.submitted.lock().unwrap().is_some());
            clear_back_recording(this);
            assert!(
                back.submitted.lock().unwrap().is_none(),
                "clear_back_recording must drop List::submitted before returning to BACKS (F-04)"
            );
            assert!(back.compact.lock().unwrap().is_none());
            drop(back);
        }
    }

    /// F-05: Rematerialization failures return explicit `Err(RematerializeError)`
    /// (which `detach`/`detach_parts` escalate via `host::fail`) instead of
    /// silently returning `None` and dropping entire command lists.
    #[cfg(windows)]
    #[test]
    fn evicted_recording_rematerialize_failure_surfaces_error_not_silent_drop_f05() {
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let bad_compact = thin::CompactRecording::test_malformed_compact(0);
        let evicted = SubmittedRecording {
            _uploads: Arc::new(Vec::new()),
            body: RecordingBody::Evictable {
                compact: bad_compact,
                materialized: Mutex::new(None),
                active_flights: std::sync::atomic::AtomicUsize::new(0),
                pending: PendingSubmitState::new(),
                exec_count: std::sync::atomic::AtomicU64::new(1),
                remat_count: std::sync::atomic::AtomicU32::new(0),
                root_bytes_hint: std::sync::atomic::AtomicU64::new(0),
            },
            is_cut: false,
            landed: AtomicBool::new(true),
        };
        let err = evicted
            .acquire_materialized(|m| m.parts.len())
            .err()
            .expect("malformed evicted recording must return Err, never silent None (F-05)");
        assert_eq!(err, thin::RematerializeError::EmptyOrInvalidStream);
    }

    /// R3-3 (part 1): Concurrent D3D12 capability probes (`out == NULL` -> `S_FALSE`)
    /// and invalid-IID requests (`E_NOINTERFACE` + zeroed `out`) on buffers,
    /// Texture2Ds, and descriptor heaps MUST NEVER allocate/publish transient
    /// pointers into `LIVE_RESOURCES` (closing the `hand_out_resource`
    /// lookup-to-dereference UAF window).
    #[cfg(windows)]
    #[test]
    fn hand_out_resource_null_probe_and_bad_iid_never_publish_live_resources_r3_3() {
        let mut threads = Vec::new();
        for _ in 0..4 {
            threads.push(std::thread::spawn(|| {
                let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
                let before = crate::resource::test_live_register_calls();
                for _ in 0..250 {
                    let (hr, _) = crate::resource::test_probe_committed_resource(false, false, true);
                    assert_eq!(hr, crate::object::S_FALSE, "buffer null-out probe must return S_FALSE");
                    let (hr, out) = crate::resource::test_probe_committed_resource(false, true, false);
                    assert_eq!(hr, crate::object::E_NOINTERFACE, "buffer bad IID must return E_NOINTERFACE");
                    assert!(out.is_null(), "bad IID must clear out pointer");

                    let (hr, _) = crate::resource::test_probe_committed_resource(true, false, true);
                    assert_eq!(hr, crate::object::S_FALSE, "texture null-out probe must return S_FALSE");
                    let (hr, out) = crate::resource::test_probe_committed_resource(true, true, false);
                    assert_eq!(hr, crate::object::E_NOINTERFACE, "texture bad IID must return E_NOINTERFACE");
                    assert!(out.is_null(), "bad IID must clear out pointer");

                    let (hr, _) = crate::descriptor::test_probe_create_heap(false, true);
                    assert_eq!(hr, crate::object::S_FALSE, "heap null-out probe must return S_FALSE");
                    let (hr, out) = crate::descriptor::test_probe_create_heap(true, false);
                    assert_eq!(hr, crate::object::E_NOINTERFACE, "heap bad IID must return E_NOINTERFACE");
                    assert!(out.is_null(), "bad IID must clear out pointer");
                }
                assert_eq!(
                    crate::resource::test_live_register_calls(),
                    before,
                    "null-output probes and invalid IIDs MUST NEVER publish into LIVE_RESOURCES (R3-3)"
                );
            }));
        }
        // Concurrent creator/releaser thread verifying real resources still
        // register and unregister cleanly while probe threads hammer creation.
        let creator = std::thread::spawn(|| {
            let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
            let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
            for _ in 0..200 {
                let before = crate::resource::test_live_register_calls();
                let b = crate::resource::test_buffer(64);
                assert_eq!(crate::resource::test_live_register_calls(), before + 1);
                assert!(crate::resource::is_live_resource(b));
                assert_eq!(release(b), 0);
                assert!(!crate::resource::is_live_resource(b));
            }
        });
        for t in threads {
            t.join().expect("probe thread panicked");
        }
        creator.join().expect("creator thread panicked");
    }

    /// R3-3 (part 2): An active `RematerializeBarrier` MUST unconditionally
    /// force `object::release_with` to defer `drop_boxed::<T>` until
    /// `rematerialize()` exits EVEN IF `VICTORY_RETIRE_BY_OWNER` is toggled
    /// OFF (e.g., via `VICTORY_AB`), AND `CompactRecording::build` refuses to
    /// capture when `retire_by_owner()` is already off.
    #[cfg(windows)]
    #[test]
    fn rematerialize_barrier_defers_release_even_when_retire_by_owner_is_off_r3_3() {
        if crate::host::host().is_none() {
            return;
        }
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let b_dst = crate::resource::test_buffer(64);
        let b_src = crate::resource::test_buffer(64);
        let compact = thin::CompactRecording::test_build_copy_buffer_compact(b_dst, b_src)
            .expect("valid compact recording must build while retire_by_owner is on");

        // Switch `retire_by_owner()` OFF (simulating `VICTORY_AB` phase flip).
        let _off = crate::host::ScopedRetireByOwnerOff::disable();
        assert!(!crate::host::retire_by_owner());
        // Building a new compact recording while `retire_by_owner()` is already
        // off must refuse cleanly instead of capturing unprotected pointers.
        assert!(
            thin::CompactRecording::test_build_copy_buffer_compact(b_dst, b_src).is_none(),
            "CompactRecording::build must refuse capture when retire_by_owner is off (R3-3)"
        );

        let dst_addr = b_dst as usize;
        let saw_waiting = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let saw_waiting_hook = std::sync::Arc::clone(&saw_waiting);
        thin::set_test_mid_remat_hook(move || {
            let handle = std::thread::spawn(move || {
                // Concurrent releasing thread ALSO observes `retire_by_owner() == false`!
                let _off_thread = crate::host::ScopedRetireByOwnerOff::disable();
                assert!(!crate::host::retire_by_owner());
                let ptr = dst_addr as This;
                let release = slot::<extern "system" fn(This) -> u32>(ptr, 0x10);
                let left = release(ptr);
                assert_eq!(left, 0, "guest Release() must still return 0 immediately");
            });
            handle.join().expect("concurrent release thread");
            // Even with `retire_by_owner() == false`, the active
            // `RematerializeBarrier` MUST keep `dst_addr` in `DEFERRED` until
            // `rematerialize()` exits AND immediately remove it from `LIVE_RESOURCES`!
            if crate::object::is_waiting(dst_addr) {
                saw_waiting_hook.store(true, Ordering::Release);
            }
            assert!(
                !crate::resource::is_live_resource(dst_addr as This),
                "released buffer must leave LIVE_RESOURCES before deferral check (R3-3)"
            );
        });

        let res = compact.rematerialize();
        assert_eq!(
            res.err(),
            Some(thin::RematerializeError::Invalidated),
            "mid-flight guest Release() must invalidate rematerialize even when retire_by_owner is off (R3-3)"
        );
        assert!(
            saw_waiting.load(Ordering::Acquire),
            "RematerializeBarrier MUST defer drop_boxed even when VICTORY_RETIRE_BY_OWNER is off (R3-3)"
        );
        // Wait briefly for any concurrent test's barrier to drain, then confirm
        // `dst_addr` was freed cleanly once `RematerializeBarrier` dropped.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(500);
        while crate::object::is_waiting(dst_addr) && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert!(
            !crate::object::is_waiting(dst_addr),
            "deferred release must drain cleanly after RematerializeBarrier drops (R3-3)"
        );
        let release = slot::<extern "system" fn(This) -> u32>(b_src, 0x10);
        assert_eq!(release(b_src), 0);
    }

    /// R3-4: Pending submission ownership MUST protect every queued submission
    /// against hard-pressure eviction across:
    ///   (A) multiple `thin::submitted()` calls arriving BEFORE the first
    ///       `SubmittedRecording` is created, including cancellation drop and
    ///       ownership transfer into `detach()` (`active_flights`), AND
    ///   (B) repeated `thin::submitted()` calls arriving while an evicted list
    ///       is actively rematerializing (`rematerializing == true`, `done == false`).
    #[cfg(windows)]
    #[test]
    fn pending_submit_lease_protects_multiple_early_and_rematerializing_submits_r3_4() {
        let _sweep_guard = TEST_EVICTION_SWEEP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if crate::host::host().is_none() {
            return;
        }
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let mut front = boxed(0, std::ptr::null(), false);
        let mut back = boxed(0, std::ptr::null(), false);
        let front_this = std::ptr::from_mut(front.as_mut()) as This;
        let back_this = std::ptr::from_mut(back.as_mut()) as This;

        // --- Case A: 3 submissions BEFORE first `SubmittedRecording` exists ---
        // Simulate initial translation still in flight (`done == false`) and
        // `back.submitted == None`.
        let (rec, pending) = thin::test_attach_closed_front(&mut front.thin, back_this, false);
        let (_, leases1) = thin::submitted(&[front_this]);
        let (_, leases2) = thin::submitted(&[front_this]);
        let (_, leases3) = thin::submitted(&[front_this]);
        assert_eq!(leases1.len(), 1);
        assert_eq!(leases2.len(), 1);
        assert_eq!(leases3.len(), 1);
        assert_eq!(
            pending.count(),
            3,
            "every early thin::submitted must increment shared PendingSubmitState before SubmittedRecording exists (R3-4)"
        );

        // Cancel Submission #3 without unfolding -> count drops 3 -> 2 cleanly.
        drop(leases3);
        assert_eq!(pending.count(), 2, "cancelled queued submission must release its lease (R3-4)");

        // Initial translation completes onto `back`, attaching `(compact, pending)`.
        set_compact_recording_with_pending(
            back_this,
            thin::CompactRecording::test_empty_compact(0),
            Arc::clone(&pending),
        );
        assert_eq!(close(back_this), S_OK);
        thin::test_set_recording_done(&rec, true);

        // Submission #1 unfolds (`SubmittedRecording` adopts `pending` with count == 2),
        // transfers ownership to `active_flights`, drops Lease #1, executes, and lands.
        let (mut run1, _) = detach(&[back_this]);
        drop(leases1);
        assert_eq!(pending.count(), 1);
        run1[0].release_tables();
        drop(run1);

        // Hard-pressure eviction sweep while Submission #2 is still queued MUST BE BLOCKED!
        let _ = sweep_idle_recordings(crate::frame::current().saturating_add(1000), true, true);
        assert!(
            !needs_rematerialization(back_this),
            "hard-pressure eviction must NOT evict while early Submission #2 lease is still held (R3-4)"
        );

        // Submission #2 unfolds, drops Lease #2, executes, and lands -> now evicts cleanly!
        let (mut run2, _) = detach(&[back_this]);
        drop(leases2);
        assert_eq!(pending.count(), 0);
        run2[0].release_tables();
        drop(run2);
        let _ = sweep_idle_recordings(crate::frame::current().saturating_add(2000), true, true);
        assert!(
            needs_rematerialization(back_this),
            "recording must evict once all pending leases and active flights drop to 0 (R3-4)"
        );

        // --- Case B: Repeated `thin::submitted()` while `rematerializing == true` ---
        // Submission #1 on the evicted closed list acquires Lease #1 and schedules
        // async prewarm (`rematerializing = true`, `done = false`).
        let (_, remat_leases1) = thin::submitted(&[front_this]);
        assert_eq!(remat_leases1.len(), 1);
        assert!(
            thin::test_recording_rematerializing(&rec) && !rec.done(),
            "first submit of evicted list must enter rematerializing == true, done == false"
        );
        assert_eq!(pending.count(), 1);

        // Submission #2 arrives WHILE `rematerializing == true` (`done == false`)!
        // Previously skipped `PendingSubmitLease` (R3-4); MUST now acquire Lease #2!
        let (_, remat_leases2) = thin::submitted(&[front_this]);
        assert_eq!(
            remat_leases2.len(),
            1,
            "re-submission during active rematerialization MUST still acquire PendingSubmitLease (R3-4)"
        );
        assert_eq!(pending.count(), 2);

        // Run the scheduled worker `Recording::run()` prewarm synchronously so
        // `READY` and `UNTRANSLATED` drain cleanly.
        assert!(thin::test_run_ready(&rec), "prewarm job must be queued on READY");
        assert!(rec.done() && !thin::test_recording_rematerializing(&rec));
        assert!(!needs_rematerialization(back_this));

        // Submission #1 unfolds, drops Lease #1, executes, and lands (`active_flights == 0`).
        let (mut run3, _) = detach(&[back_this]);
        drop(remat_leases1);
        assert_eq!(pending.count(), 1);
        run3[0].release_tables();
        drop(run3);

        // Hard-pressure sweep while Submission #2 is still queued MUST BE BLOCKED!
        let _ = sweep_idle_recordings(crate::frame::current().saturating_add(3000), true, true);
        assert!(
            !needs_rematerialization(back_this),
            "hard-pressure sweep must NOT evict while repeated rematerializing-phase Submission #2 lease is held (R3-4)"
        );

        // Submission #2 unfolds, drops Lease #2, executes, and lands -> evicts cleanly!
        let (mut run4, _) = detach(&[back_this]);
        drop(remat_leases2);
        assert_eq!(pending.count(), 0);
        run4[0].release_tables();
        drop(run4);
        let _ = sweep_idle_recordings(crate::frame::current().saturating_add(4000), true, true);
        assert!(needs_rematerialization(back_this));

        // Detach `back` from `Recording` before drop so `back` is freed cleanly
        // by `Box<List>` rather than pushed into global `BACKS`.
        thin::test_detach_back(&rec);
        drop(front);
        clear_back_recording(back_this);
        drop(back);
    }

    #[cfg(windows)]
    #[test]
    fn detached_parts_keep_shared_descriptor_tables() {
        let Some(heap) = crate::descriptor::host::HostHeap::new(false, 1) else {
            return;
        };
        let heap = std::sync::Arc::new(heap);
        let mut list = boxed(0, std::ptr::null(), false);
        assert!(list.host.is_some());
        let this = std::ptr::from_mut(list.as_mut()) as This;
        with_state(this, |_, state| {
            assert!(state.reserve_descriptors(&heap, 1).is_some());
        });
        let mut value = 0u32;
        let address = std::ptr::from_mut(&mut value) as u64;
        defer_write(this, address, Written::Value(1), 4);
        cut(this, ValueWait { address, reference: 1, comparison: 3, wide: false });
        assert_eq!(list.earlier.len(), 1);
        assert_eq!(close(this), S_OK);

        let mut parts = detach_parts(&[this]);
        assert_eq!(parts.len(), 2);
        let earlier = parts[0].1[0].memory.as_ref().unwrap();
        let later = parts[1].1[0].memory.as_ref().unwrap();
        assert!(std::sync::Arc::ptr_eq(earlier, later));
        let still_reserved = std::sync::Arc::downgrade(earlier);
        // A later held part can be canceled while the earlier part owns
        // its submission. Its destruction cannot return the shared slots.
        drop(list);
        drop(parts.pop());
        assert!(still_reserved.upgrade().is_some());
        parts[0].1[0].release_tables();
        assert!(still_reserved.upgrade().is_none());
    }

    /// A trim lets go of the oldest idle lists past the low water, only once
    /// its while has passed.
    #[cfg(windows)]
    #[test]
    fn the_idle_trim_waits_its_while_and_takes_the_oldest() {
        let Some(host) = crate::host::host() else { return };
        let mut idle: (Vec<Idle>, u64) = (Vec::new(), 0);
        for _ in 0..40 {
            idle.0.push(Idle(host.new_list().unwrap(), 0));
        }
        let mut low = (usize::MAX, 0);
        assert!(idle_trim(&mut idle, &mut low, 1000).is_empty());
        assert_eq!(idle.0.len(), 40);
        let gone = idle_trim(&mut idle, &mut low, 1000 + TRIM_MS);
        assert_eq!(gone.len(), 40 - TRIM_MARGIN);
        assert_eq!(idle.0.len(), TRIM_MARGIN);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }
}
