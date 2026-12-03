//! Production primitive regression suite for `victory-prebuild`.
//!
//! Every test here exercises the exact data structures and algorithms executed
//! by `victory-gpu` in production (`backing`, `coherence`, `transient_zero`,
//! `eviction`, `watch_plan`) — zero disconnected standalone model mocks (`F-12`).

use std::sync::Arc;
use std::thread;

use victory_prebuild::{
    AdaptiveEvictionPolicy, BackingId, CoherenceTracker, EvictionPolicyConfig, InputResolution,
    PAGE_SIZE, QueueId, RecordingEvictionState, SEGMENT_BYTES, SpanOverlapIndex, WatchRangePlanner,
    WriteKind, canonical_loose_span, transient_zero,
};

/// Regression 1 (`F-07`, `F-08`): Canonical loose segment & cross-segment
/// keying collapses overlapping sized and lengthless views in one cell, keeps
/// cross-cell views contiguous without truncation, and tracks unbounded
/// overlapping siblings (both loose windows and named buffers) cleanly.
#[test]
fn canonical_backing_and_unbounded_overlap_index_f07_f08() {
    let base = 0x0000_2000_0000u64;
    assert_eq!(
        canonical_loose_span(base + 0x100, base + 0x200),
        (base, SEGMENT_BYTES)
    );
    assert_eq!(
        canonical_loose_span(base + 0x3F_FF00, base + 0x3F_FFFF),
        (base, SEGMENT_BYTES)
    );
    assert_eq!(
        canonical_loose_span(base + SEGMENT_BYTES - 4096, base + SEGMENT_BYTES + 8192),
        (base, SEGMENT_BYTES * 2)
    );

    let mut idx = SpanOverlapIndex::new();
    // Insert 30 staggered cross-spans + a named buffer overlapping cell 25.
    for k in 0..30u64 {
        idx.insert(
            BackingId(k + 1),
            base + k * SEGMENT_BYTES,
            SEGMENT_BYTES * 3,
            true,
        );
    }
    let named = BackingId(999);
    idx.insert(named, base + 25 * SEGMENT_BYTES + 0x1000, 0x4000, false);

    let mut out = Vec::new();
    idx.overlapping_siblings(
        base + 25 * SEGMENT_BYTES + 0x2000,
        base + 25 * SEGMENT_BYTES + 0x3000,
        Some(BackingId(26)),
        &mut out,
    );
    assert!(out.contains(&BackingId(24)), "cell 23..26 span must match");
    assert!(out.contains(&BackingId(25)), "cell 24..27 span must match");
    assert!(
        !out.contains(&BackingId(26)),
        "excluded self must not match"
    );
    assert!(out.contains(&named), "overlapping named buffer must match");

    // Retirement prunes both counts and bytes to zero with no leaks (F-07).
    for k in 0..30u64 {
        assert!(idx.remove(BackingId(k + 1)).is_some());
    }
    assert!(idx.remove(named).is_some());
    assert_eq!(idx.len(), 0);
    assert_eq!(idx.loose_count(), 0);
    assert_eq!(idx.named_count(), 0);
    assert_eq!(idx.loose_bytes(), 0);
}

/// Regression 2 (`F-01`, `F-02`, `F-03`): Submission-ordered coherence handles
/// multiple disjoint exact GPU copies, conservative shader UAV coverage
/// (`RequiresSync`), partial overlap (`RequiresSync`), CPU overwrite interval
/// splitting, guest remaps, backing retirement, and unconditional fence
/// retirement.
#[test]
fn coherence_multi_copy_conservative_uav_cpu_split_and_retirement_f01_f02_f03() {
    let coh = CoherenceTracker::new();
    let base = 0x0000_3000_0000u64;
    let default_id = BackingId(10);
    let writer_a = BackingId(11);
    let writer_b = BackingId(12);
    let writer_c = BackingId(13);

    // Two disjoint exact GPU copies (`writer_a`, `writer_c`) + coarse UAV (`writer_b`).
    coh.record_gpu_write(
        base + 0x1000,
        0x1000,
        writer_a,
        base + 0x1000,
        0xAAAA_0000,
        1,
        1,
        WriteKind::ExactGpuCopy,
    );
    coh.record_gpu_write(
        base + 0x4000,
        0x1000,
        writer_b,
        base + 0x4000,
        0xBBBB_0000,
        1,
        1,
        WriteKind::GpuShaderUav,
    );
    coh.record_gpu_write(
        base + 0x8000,
        0x1000,
        writer_c,
        base + 0x8000,
        0xCCCC_0000,
        1,
        1,
        WriteKind::ExactGpuCopy,
    );

    assert!(matches!(
        coh.resolve_draw_input(base + 0x1000, 0x800, default_id),
        InputResolution::AliasToWriter(w) if w.backing_id == writer_a
    ));
    assert!(matches!(
        coh.resolve_draw_input(base + 0x8200, 0x400, default_id),
        InputResolution::AliasToWriter(w) if w.backing_id == writer_c
    ));
    // Coarse shader UAV MUST conservatively require sync (F-03).
    assert!(matches!(
        coh.resolve_draw_input(base + 0x4200, 0x400, default_id),
        InputResolution::RequiresSync { ref overlapping }
            if overlapping.len() == 1 && overlapping[0].backing_id == writer_b
    ));
    // Partial overlap extending past writer_a MUST require sync (F-01).
    assert!(matches!(
        coh.resolve_draw_input(base + 0x1800, 0x1000, default_id),
        InputResolution::RequiresSync { .. }
    ));

    // CPU overwrite splits writer_a into [0x1000..0x1400) and [0x1800..0x2000).
    coh.record_cpu_overwrite(base + 0x1400, 0x400);
    assert!(matches!(
        coh.resolve_draw_input(base + 0x1000, 0x400, default_id),
        InputResolution::AliasToWriter(w) if w.backing_id == writer_a
    ));
    assert_eq!(
        coh.resolve_draw_input(base + 0x1400, 0x400, default_id),
        InputResolution::UseDefault
    );
    assert!(matches!(
        coh.resolve_draw_input(base + 0x1800, 0x800, default_id),
        InputResolution::AliasToWriter(w) if w.backing_id == writer_a
    ));

    // Remap invalidates writer_b; backing retirement invalidates writer_c.
    coh.invalidate_remap(base + 0x4000, 0x1000);
    assert_eq!(
        coh.resolve_draw_input(base + 0x4200, 0x400, default_id),
        InputResolution::UseDefault
    );
    assert_eq!(coh.invalidate_backing(writer_c), 1);
    assert_eq!(
        coh.resolve_draw_input(base + 0x8200, 0x400, default_id),
        InputResolution::UseDefault
    );

    // Unconditional fence retirement clears remaining intervals (F-02).
    assert_eq!(coh.retire_through(1), 2);
    assert_eq!(coh.active_interval_count(), 0);
}

/// Regression 3 (`F-06`): Transient zero invalidation clears both `copied.pages`
/// and overlapping `copied.ranges` across partial and unaligned sub-page spans,
/// while preserving disjoint ranges.
#[test]
fn transient_zero_invalidation_clears_pages_and_overlapping_ranges_f06() {
    let base = 0x1_0000_0000usize;
    let page = PAGE_SIZE as usize;
    let mut pages = vec![12u64; 8];
    let mut ranges = [
        (base, base + 4 * page, 12u64),
        (base + 5 * page, base + 7 * page, 12u64),
    ];

    // Partial hit inside page 2 (unaligned sub-range) must clear page 2 AND range[0],
    // while leaving range[1] intact.
    transient_zero::invalidate_copied_state(
        &mut pages,
        &mut ranges,
        base / page,
        page,
        base + 2 * page + 512,
        base + 2 * page + 2048,
    );
    assert_eq!(pages[2], 0);
    assert_eq!(pages[0], 12);
    assert_eq!(pages[5], 12);
    assert_eq!(ranges[0], (0, 0, 0));
    assert_eq!(ranges[1], (base + 5 * page, base + 7 * page, 12));
}

/// Regression 4 (`F-10`): Adaptive eviction prevents frame-by-frame
/// rematerialization thrashing on reused lists while promptly evicting idle
/// single-use lists and hard-pressure victims.
#[test]
fn adaptive_eviction_policy_reuse_ttl_and_pressure_f10() {
    let policy = AdaptiveEvictionPolicy::new(EvictionPolicyConfig::default());
    let mut reused = RecordingEvictionState {
        last_used_frame: 0,
        exec_count: 0,
        remat_count: 0,
        word_count: 512,
        root_bytes: 24 << 20,
    };

    for frame in 1..=30 {
        reused.exec_count += 1;
        reused.last_used_frame = frame;
        assert!(
            !policy.should_evict(&reused, frame, false, false),
            "reused list must not evict on frame {frame}"
        );
    }
    // Stays resident for 15 idle frames after last use, evicts at +16.
    assert!(!policy.should_evict(&reused, 45, false, false));
    assert!(policy.should_evict(&reused, 46, false, false));

    // After rematerializing once, TTL doubles to 32 frames.
    reused.remat_count = 1;
    reused.last_used_frame = 50;
    assert!(!policy.should_evict(&reused, 81, false, false));
    assert!(policy.should_evict(&reused, 82, false, false));

    // Soft memory pressure tightens TTL by 4x (32 / 4 = 8 frames); hard pressure evicts immediately.
    assert!(!policy.should_evict(&reused, 57, true, false));
    assert!(policy.should_evict(&reused, 58, true, false));
    assert!(policy.should_evict(&reused, 50, true, true));
}

/// Regression 5 (`F-11`, `F-13`): `WatchRangePlanner` coalesces strictly
/// overlapping ranges in-place with reusable scratch capacity and NEVER merges
/// merely touching ranges across distinct 64 KiB `VirtualAlloc` reservations.
#[test]
fn watch_range_planner_strict_overlap_and_zero_reallocation_f11_f13() {
    let mut planner = WatchRangePlanner::new();
    let p = PAGE_SIZE as usize;

    // 100 touching reservations [k*p, (k+1)*p) must stay 100 distinct ranges!
    planner.begin();
    for k in (0..100).rev() {
        planner.push(0x1_0000_0000 + k * p, 0x1_0000_0000 + (k + 1) * p);
    }
    assert_eq!(planner.finish().len(), 100);
    let cap = planner.capacity();

    // 100 overlapping sub-ranges inside ONE reservation collapse to 1 range
    // without allocating fresh capacity.
    planner.begin();
    for k in 0..100 {
        planner.push(0x2_0000_0000 + k * 4096, 0x2_0000_0000 + k * 4096 + p);
    }
    assert_eq!(
        planner.finish(),
        &[(0x2_0000_0000, 0x2_0000_0000 + 99 * 4096 + p)]
    );
    assert_eq!(planner.capacity(), cap);
}

/// Regression 6 (`F-02`, `F-03`): Concurrent multi-threaded stress over
/// `CoherenceTracker` (concurrent writers, readers, remappers, and fence
/// retirement across DIRECT/COMPUTE/COPY queues).
#[test]
fn concurrent_coherence_readers_writers_remaps_and_retirement_stress() {
    let coh = Arc::new(CoherenceTracker::new());
    let base = 0x0000_8000_0000u64;

    let mut handles = Vec::new();
    for t in 0..6u64 {
        let coh = Arc::clone(&coh);
        handles.push(thread::spawn(move || {
            let queue = match t % 3 {
                0 => QueueId::DIRECT,
                1 => QueueId::COMPUTE,
                _ => QueueId::COPY,
            };
            for i in 0..250u64 {
                let addr = base + ((i + t * 13) % 32) * 0x1000;
                let fence = t * 1000 + i + 1;
                coh.record_gpu_write_on_queue(
                    queue,
                    addr,
                    0x1000,
                    BackingId(100 + t),
                    addr,
                    0x5000_0000 + t * 0x10_0000,
                    fence,
                    fence,
                    if i % 2 == 0 {
                        WriteKind::ExactGpuCopy
                    } else {
                        WriteKind::GpuShaderUav
                    },
                );
                coh.register_in_flight_reader(queue, fence, addr, 0x1000);
                let _ =
                    coh.resolve_draw_input_on_queue(addr, 0x1000, BackingId(1), QueueId::DIRECT);
                let _ = coh.overlapping_in_flight_readers(addr, 0x1000, Some(QueueId::DIRECT));
                if i % 17 == 0 {
                    coh.record_cpu_overwrite(addr, 0x800);
                }
                if i % 29 == 0 {
                    coh.invalidate_remap(addr, 0x1000);
                }
                if i % 25 == 0 {
                    coh.record_queue_sync(queue, fence, QueueId::DIRECT);
                    coh.retire_queue_through(queue, fence);
                }
            }
        }));
    }
    for h in handles {
        h.join().expect("worker panicked");
    }
    let _ = coh.retire_through(u64::MAX);
    assert_eq!(coh.active_interval_count(), 0);
    assert!(
        coh.overlapping_in_flight_readers(base, 32 * 0x1000, None)
            .is_empty()
    );
}
