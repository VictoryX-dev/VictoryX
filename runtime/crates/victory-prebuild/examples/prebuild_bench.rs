//! CPU-only primitive microbenchmarks for `victory-prebuild`.
//!
//! IMPORTANT DISCLAIMER (`F-12`):
//! These microbenchmarks measure **Linux/CPU data-structure throughput** of the
//! 5 production primitives actively called by `victory-gpu` (`canonical_loose_span`
//! and `SpanOverlapIndex`, `CoherenceTracker`, `WatchRangePlanner`,
//! `AdaptiveEvictionPolicy`, and `transient_zero`). They do **NOT** measure
//! Windows D3D12 submission latency, `GetWriteWatch` syscall cost, PCIe copy
//! bandwidth, WDDM commit savings, or real gameplay frame times.

use std::hint::black_box;
use std::time::Instant;

use victory_prebuild::{
    AdaptiveEvictionPolicy, BackingId, CoherenceTracker, PAGE_SIZE, QueueId,
    RecordingEvictionState, SEGMENT_BYTES, SpanOverlapIndex, WatchRangePlanner, WriteKind,
    canonical_loose_span, transient_zero,
};

fn median_us(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn main() {
    println!("=========================================================================");
    println!("VictoryX `victory-prebuild` — CPU-Only Primitive Microbenchmarks");
    println!("NOTE: Measures ONLY CPU data-structure primitives on this host.");
    println!("      NOT Windows D3D12 runtime, WARP, physical GPU, or gameplay perf.");
    println!("=========================================================================\n");

    // 1. Canonical loose keying + SpanOverlapIndex fan-out lookup (shadow.rs / prebuild_v2.rs)
    {
        let mut idx = SpanOverlapIndex::new();
        let base = 0x1_0000_0000u64;
        for k in 0..64u64 {
            idx.insert(
                BackingId(k + 1),
                base + k * SEGMENT_BYTES,
                SEGMENT_BYTES * 2,
                true,
            );
        }
        for k in 0..64u64 {
            idx.insert(
                BackingId(1000 + k),
                base + k * SEGMENT_BYTES + 0x1000,
                0x20000,
                false,
            );
        }
        let mut out = Vec::with_capacity(16);
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let t0 = Instant::now();
            for i in 0..10_000u64 {
                let addr = base + (i % 64) * SEGMENT_BYTES + 0x1800;
                let span = canonical_loose_span(addr, addr + 0x1000);
                black_box(span);
                out.clear();
                idx.overlapping_siblings(
                    addr,
                    addr + 0x1000,
                    Some(BackingId((i % 64) + 1)),
                    &mut out,
                );
                black_box(out.len());
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "[1] canonical_loose_span + SpanOverlapIndex (10,000 lookups over 128 backings): median {:.1} us ({:.1} ns/op)",
            median_us(samples.clone()),
            median_us(samples) * 1000.0 / 10_000.0
        );
    }

    // 2. WatchRangePlanner reservation-safe merge (Host::submit Pass 1)
    {
        let mut planner = WatchRangePlanner::new();
        let p = PAGE_SIZE as usize;
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let t0 = Instant::now();
            for _ in 0..200 {
                planner.begin();
                for k in 0..256usize {
                    // Mix of strictly overlapping windows and touching 64 KiB reservations.
                    let base = 0x2_0000_0000 + (k / 4) * (4 * p);
                    let off = (k % 4) * 16384;
                    planner.push(base + off, base + off + p);
                }
                let merged = planner.finish();
                black_box(merged.len());
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "[2] WatchRangePlanner (200 submits x 256 spans, reused scratch): median {:.1} us ({:.2} us/submit)",
            median_us(samples.clone()),
            median_us(samples) / 200.0
        );
    }

    // 3. CoherenceTracker submission-ordered write/resolve/retire (Host::submit + draw_inputs)
    {
        let coh = CoherenceTracker::new();
        let base = 0x3_0000_0000u64;
        let mut samples = Vec::with_capacity(50);
        for round in 1..=50u64 {
            let t0 = Instant::now();
            for i in 0..1_000u64 {
                let addr = base + i * 0x1000;
                coh.record_gpu_write_on_queue(
                    QueueId::DIRECT,
                    addr,
                    0x1000,
                    BackingId(10 + (i % 8)),
                    addr,
                    0x5000_0000,
                    round,
                    round,
                    WriteKind::ExactGpuCopy,
                );
            }
            for i in 0..1_000u64 {
                let addr = base + i * 0x1000;
                let res =
                    coh.resolve_draw_input_on_queue(addr, 0x800, BackingId(1), QueueId::DIRECT);
                black_box(res);
            }
            let retired = coh.retire_through(round);
            black_box(retired);
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "[3] CoherenceTracker (1,000 writes + 1,000 resolves + fence retire): median {:.1} us",
            median_us(samples)
        );
    }

    // 4. AdaptiveEvictionPolicy sweep over 500 closed recordings (list::sweep_idle_recordings)
    {
        let policy = AdaptiveEvictionPolicy::default();
        let states: Vec<RecordingEvictionState> = (0..500u64)
            .map(|i| RecordingEvictionState {
                last_used_frame: 100 - (i % 40),
                exec_count: 1 + (i % 5),
                remat_count: (i % 3) as u32,
                word_count: 64 + (i as usize * 17) % 2048,
                root_bytes: (4 + (i % 16)) << 20,
            })
            .collect();
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let t0 = Instant::now();
            let mut evictable = 0u64;
            for s in &states {
                if policy.should_evict(s, 110, false, false) {
                    evictable += policy.victim_score(s);
                }
            }
            black_box(evictable);
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "[4] AdaptiveEvictionPolicy sweep (500 closed recordings): median {:.2} us",
            median_us(samples)
        );
    }

    // 5. transient_zero page & range invalidation (Shadow::copy_stale / mark_pages_stale)
    {
        let base = 0x4_0000_0000usize;
        let page = PAGE_SIZE as usize;
        let mut pages = vec![10u64; 64];
        let mut samples = Vec::with_capacity(50);
        for _ in 0..50 {
            let t0 = Instant::now();
            for i in 0..1_000usize {
                pages.fill(10);
                let mut ranges = [(base, base + 64 * page, 10u64); 2];
                let off = (i % 64) * page;
                transient_zero::invalidate_copied_state(
                    &mut pages,
                    &mut ranges,
                    base / page,
                    page,
                    base + off,
                    base + off + page,
                );
                black_box(pages[i % 64]);
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        println!(
            "[5] transient_zero::invalidate_copied_state (1,000 invalidations): median {:.1} us",
            median_us(samples)
        );
    }
}
