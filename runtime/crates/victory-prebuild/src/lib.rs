//! VictoryX Prebuilding Architecture v2 core primitives (`victory-prebuild`).
//!
//! Every module in this crate is directly executed by `victory-gpu`'s live
//! Windows D3D12 command recording, shadow-backing, coherence, idle eviction,
//! and write-watch preparation paths (zero disconnected standalone model code,
//! `F-12`):
//!
//! * [`backing`]: Canonical 4 MiB loose segment / multi-cell cross-span keying
//!   ([`canonical_loose_span`]), monotonic ABA-free [`BackingId`] wrapping
//!   `Shadow::id()`, and unbounded [`SpanOverlapIndex`] for overlap coherence
//!   across loose windows and named buffers (`F-07`, `F-08`).
//! * [`coherence`]: Submission-ordered [`CoherenceTracker`] supporting
//!   multi-copy per-list tracking, explicit [`InputResolution::RequiresSync`]
//!   handling, conservative shader UAV coverage, real multi-queue sync edges,
//!   in-flight reader WAR hazards, and unconditional fence retirement (`F-01`,
//!   `F-02`, `F-03`).
//! * [`transient_zero`]: Shared page- and range-validity invalidation helpers
//!   ensuring transient unmapped/remap zero-reads never clobber authoritative
//!   GPU bytes or stay permanently cached (`F-06`).
//! * [`eviction`]: Reuse-aware and memory-pressure-aware
//!   [`AdaptiveEvictionPolicy`] preventing frame-by-frame rematerialization
//!   thrashing while reclaiming idle closed recordings (`F-10`).
//! * [`watch_plan`]: Reservation-safe reusable [`WatchRangePlanner`] merging
//!   only strictly overlapping ranges (`a < last.1`) so `GetWriteWatch` never
//!   crosses distinct Windows `VirtualAlloc` reservation boundaries (`F-11`,
//!   `F-13`).

pub mod backing;
pub mod coherence;
pub mod eviction;
pub mod transient_zero;
pub mod watch_plan;

pub use backing::{
    BackingId, FULL_SUBPAGE_MASK, PAGE_SIZE, SEGMENT_BYTES, SEGMENT_PAGES, SUBPAGE_SIZE, SpanEntry,
    SpanOverlapIndex, canonical_loose_span,
};
pub use coherence::{
    AuthoritativeWrite, CoherenceTracker, InFlightReader, InputResolution, QueueId, WriteKind,
};
pub use eviction::{AdaptiveEvictionPolicy, EvictionPolicyConfig, RecordingEvictionState};
pub use watch_plan::WatchRangePlanner;
