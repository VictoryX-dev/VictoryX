# VictoryX Prebuilding Architecture Overhaul (Prebuild v2 — Frozen Architecture)

> **Status:** Experimental, startup-only, reversible via `VICTORY_PREBUILD_V2=1` (off by default; `VICTORY_PREBUILD_V2=0` preserves identical legacy behavior with zero added hot-path locking or raw queue dereferences). Standalone transient-zero correctness fix is independently reversible and A/B-capable via `VICTORY_NO_CACHE_ZEROS=1` (`VICTORY_AB=20,VICTORY_NO_CACHE_ZEROS` in diagnostics builds). Architecture, resource lifetime protection, pending submission ownership, and core fence provenance logic were independently verified in Focused Review 4 (`9f43937`; 972/972 native Windows diagnostics tests green). Round 4 resolves only the two remaining closure items (`R4-1` and `R4-2`).
>
> **Verification scope:** All 20 `victory-prebuild` unit, regression, adversarial, and CPU-only primitive microbenchmark suites ran and passed on Linux (`x86_64-unknown-linux-gnu`). All Windows D3D12 integration code and **27 non-`#[ignore]` production-path tests** in `victory-gpu` cross-compiled cleanly with `x86_64-pc-windows-gnu` (default and `--features diagnostics`, `--tests`, `0` errors, `0` warnings in modified files). **Native Windows CI execution of Round 4 commits (`b98566a`..HEAD), physical GPU diagnostics runs, and gameplay A/B runs have NOT yet been executed on this Linux VM** and are strictly required alongside brief independent delta verification before controlled hardware validation (see [prebuild-v2-remediation-ledger.md](prebuild-v2-remediation-ledger.md)).

---

## 1. Crate Boundary & Production Utilization

Following Stage 5 (`F-12`), Round 2 (`N-01`–`N-08`), and Round 3 (`R3-1`), `victory-prebuild/src/` contains **1,527 LOC across 5 focused production modules**, **every one of which is directly wired into and exercised by `victory-gpu`**:

| Module (`victory-prebuild/src/`) | LOC | Production Responsibility | Active `victory-gpu` Call Sites |
| :--- | :---: | :--- | :--- |
| `backing.rs` | 304 | `BackingId`, `canonical_loose_span`, unbounded `SpanOverlapIndex` with dynamic max-span tracking | `prebuild_v2.rs` (`BackingRegistry`), `shadow.rs` (`loose`, `exact`, `served_within`, `note_landing`, `on_shadow_retired`) |
| `coherence.rs` | 637 | Submission-ordered `CoherenceTracker`, per-queue `QueueId` sync edges, `has_unsynchronized_cross_queue_write`, multi-interval `UseDefault`, conservative `GpuShaderUav -> RequiresSync`, CPU overwrite splitting, in-flight WAR reader hazards, unconditional fence retirement | `host/draw_inputs.rs` (`Inputs::v2_tracker`), `prebuild_v2.rs`, `host.rs` (`Host::submit`, `run_deferred`, `bury`), `queue.rs`, `queue/behind.rs`, `fence.rs`, `shadow.rs::copy_stale` |
| `eviction.rs` | 247 | `AdaptiveEvictionPolicy`, reuse- and reconstruction-cost-aware (`word_count`) TTL backoff (`8` -> `240` frames), soft/hard pressure tightening, victim ranking, bounded per-sweep `sweep_budget()` | `list.rs` (`SubmittedRecording`, `sweep_idle_recordings`, `shed_idle`), `shadow.rs::let_go_idle` |
| `transient_zero.rs` | 109 | `ranges_overlap`, `invalidate_overlapping_ranges`, `invalidate_copied_state` (clears both `copied.pages` and overlapping `copied.ranges`) | `shadow.rs` (`mark_pages_stale`, `copy_stale`), `host/send.rs::take` |
| `watch_plan.rs` | 188 | Reusable `WatchRangePlanner` with Win32 `AllocationBase` region tagging (`push_in_region`), strict-overlap coalescing (`region != 0 && a < last.1`), canonical ascending `(from, to)` output sorting (`R3-1`), and `copy_into` lock-free handoff | `prebuild_v2.rs::plan_watch_ranges_into`, `host.rs::Host::submit` Pass 1 |
| `lib.rs` | 42 | Crate exports and shared constants (`PAGE_SIZE`, `SEGMENT_BYTES`) | All of the above |
| **Total `src/`** | **1,527** | **5/5 modules actively wired into `victory-gpu`** | **Direct production integration** |

---

## 2. Standalone Transient-Zero Guard (`VICTORY_NO_CACHE_ZEROS=1`)

Independently testable without enabling Prebuild v2 (`VICTORY_NO_CACHE_ZEROS=1`, registered in `ab::READ` for `VICTORY_AB` in diagnostics builds, and also implied when `VICTORY_PREBUILD_V2=1`):

1. **Preserving GPU / prior bytes & avoiding VRAM zero overwrites (`F-06`):**
   - `host::copy_mapped_preserving_from(dst, src, fallback, len)` preserves `fallback` bytes (authoritative GPU VRAM / prior shadow bytes) across both `read_sparse` and `read_pieces` unmapped guest holes.
   - `host::copy_mapped_valid_runs(dst, src, fallback, len)` returns `None` on the clean whole-read fast path and `Some(coalesced_mapped_runs)` when any unmapped hole occurred so:
     - `Shadow::copy` marks `changed` / `card_changed` **only** for mapped subranges (never uploading zeroed holes to VRAM even when `!keeps_card_stores()`).
     - `host/send.rs::take` trims hole subranges out of `copies[shadow_idx].runs` before direct upload (`VICTORY_CARD_READONLY_DIRECT=1`) and calls `shadow.mark_pages_stale(from, to)` so holes never overwrite live VRAM on that submission.
2. **Exact per-worker isolation & page + range invalidation (`F-06`):**
   - Thread-local `THREAD_SOURCE_ZEROS` + call-local `AtomicBool` in `Shadow::take_all` isolate transient-zero detection across `VICTORY_PREP_PIPELINE=1` worker threads.
   - On any hole under `no_cache_zeros()`, `transient_zero::invalidate_copied_state` clears **both** `copied.pages` and every overlapping cached whole-range entry in `copied.ranges`.

---

## 3. Atomic Unified Backing Identity & Overlap Coherence (`F-07`, `F-08`, `N-07`)

1. **Single-lock atomic `BackingRegistry` (`F-07`, `N-07`):**
   - `BackingId(shadow.id())` wraps `Shadow::id()` (strictly monotonic `u64`, zero ABA).
   - `prebuild_v2.rs` stores both `shadows: HashMap<BackingId, Weak<Shadow>>` and `spans: SpanOverlapIndex` inside a **single** `RwLock<BackingRegistry>`, eliminating lock-drop TOCTOU orphans between registration and retirement.
   - All live shadow creation paths (`shadow::loose`, `shadow::find` named buffers, and `shadow::exact` unaligned buffer views) register in `BackingRegistry`, and every retirement path (`Drop for Shadow`, `let_go_idle`, `unregister`, `in_place_let_go_marked`, loose replacement) atomically removes from both maps and invalidates `CoherenceTracker`.
2. **Canonical 4 MiB loose spans & unbounded cross-cell reuse (`F-08`):**
   - Single-cell asks collapse onto `(K * 4 MiB, 4 MiB)`; cross-cell views map via `canonical_loose_span` onto `(K * 4 MiB, (m + 1) * 4 MiB)`.
   - Under `VICTORY_PREBUILD_V2=1`, `shadow::served_within` scans back by `MAX_LOOSE_LEN` without `.take(16)` truncation, accepts `unsized_ask == true`, gates `within_came`/`within_counts` on `within() || prebuild_v2::on()`, and fans out staleness to overlapping live siblings via `note_landing` and `on_guest_remap`.

---

## 4. Submission-Ordered GPU Coherence & Pre-Deallocation Provenance Sync (`F-01`, `F-02`, `F-03`, `F-09`, `N-03`, `N-05`, `N-06`, `R3-2`, `R4-2`)

1. **Per-list recording isolation & preserved tracking across known copies (`F-03`, `N-03`):**
   - Recording-time `HostList::draw_input` never mutates global `CoherenceTracker`; each `HostList` owns a private `Inputs::v2_tracker` honoring `can_alias_inputs(p)` via `DrawInputScope`.
   - `Deferred::title_written_caches()` clears refresh/fill caches and legacy single-writer state while preserving `v2_tracker` / `v2_writers` across known `place_copy` (`exact`) and `defer_copy` steps (`N-03`), whereas opaque `Step::Run` / unknown writers still call full `Deferred::title_written()`.
2. **Bounded, state-safe `RequiresSync` subrange merges (`F-01`, `N-06`):**
   - `HostList::merge_draw_input_subrange` validates `[guest_addr, guest_addr + len)` strictly inside both `dst.span()` and `src.span()`, requires Enhanced Barriers (`targeted(host, &self.list)`), and defensively retains both `dst.buffer` and `src.buffer` via `self.keep(...)`, returning `false` (falling back to `emit_coherence_barrier()`) rather than issuing out-of-bounds copies or leaking legacy `COPY_DEST`.
   - After merging subranges into `default`, `LocalResolution::MergeSubranges` marks `note_gpu_uav_write()` and updates `Inputs::v2_tracker` to point merged subranges at `default_id` without pushing redundant `Step::GpuWrite` write-backs; `CoherenceTracker::resolve_draw_input_in_context` resolves multiple visible intervals targeting `default_backing` directly to `InputResolution::UseDefault`.
3. **Per-queue identity, unified provenance & pre-deallocation `Drop` cleanup (`F-02`, `N-05`, `R3-2`, `R4-2`):**
   - `queue::create` and `fence::create` pre-validate `object::is(iid, ...)` and `!out.is_null()` before allocating monotonic identities (`Queue::v2_id: u32 >= 16`, `Fence::v2_id: u64 >= 1`; `0` with zero locks when `VICTORY_PREBUILD_V2=0`) or registering in `QUEUE_IDENTITIES` / `PROVENANCE` (`on_queue_created`, `on_fence_created`).
   - Unified `PROVENANCE` (`RwLock<QueueFenceProvenance>`) combines per-queue `last_submissions` (`Map<QueueId, u64>`) and fence histories (`Map<u64, FenceHistory>` keyed by monotonic `fence_id: u64`, not raw addresses). Dynamic-queue submission updates, queue signals/waits, and CPU `ID3D12Fence::Signal` (`fence::signal`) mutate only live entries — queued jobs carrying captured `(qid, fid)` in `queue/behind.rs` can never republish metadata for destroyed objects, and `Job::matches_queue_id` prevents `Job::take_along` from coalescing distinct queue IDs across recycled heap addresses (`R4-2`).
   - `Drop for Queue` executes strictly **before** `Box` deallocation: removes `addr` from `WAITING` under `RELEASING` (matching `release_held`'s lock order, gated by `Queue::in_waiting`), removes matching `(addr, v2_id)` from `QUEUE_IDENTITIES`, and calls `on_queue_released(v2_id)` to remove `last_submissions` and retire live signals produced by `v2_id`. `Drop for Fence` calls `on_fence_released(v2_id)` strictly **before** `Box` deallocation. Neither runs any locks when `v2_id == 0`.
   - `note_queue_wait(consumer_q, fence_id, fence_val)` grants synchronization authority **only** when both fence and consumer queue are live and all four conditions hold: (1) `fence_val > external_or_retired_max`, (2) every live signal with `v >= fence_val` originates from one unambiguous `sole_producer` queue, (3) an exact `v == fence_val` signal from `sole_producer` is present, and (4) `min(host_sub)` over `v == fence_val` is `> 0`.
   - `queue/behind.rs::Job::take_along` splits `Job::Joined` on `Job::Wait` only when `has_cross_queue_signal` is true; `submission_has_coherence_hazard(..., own.as_ref())` preserves `VICTORY_RELAY=2` overlap where hazards are demonstrably cleared; `Shadow::copy_stale` records CPU overwrites across all copied runs; `host.rs::bury` unconditionally retires completed fences via `on_fence_landed`.
4. **Hardened concurrent replay classification (`F-09`, `F-14`):**
   - `HostList::note_gpu_uav_write()` runs at the top of `Shadow::gpu_writes_inner` before `self.place.is_some()` and `self.card_keeps()` early returns; `HostList::is_concurrent_replay_safe()` reads an `AtomicBool` with zero mutex locks.

---

## 5. Sound Compact Lifetime, Unconditional Barrier & Shared Pending Ownership (`F-04`, `F-05`, `F-10`, `N-01`, `N-02`, `R3-3`, `R3-4`)

1. **Zero COM pinning & lookup-to-dereference soundness (`F-04`, `N-01`, `R3-3`):**
   - `resource::hand_out_resource` and `descriptor::create_heap` validate `object::is(iid, ...)` and `!out.is_null()` **before** allocating or inserting into `textures()`, `TARGETS_AT`, `shadow::BUFFERS`, `LIVE_RESOURCES`, or `SHADER_HEAPS` so `S_FALSE` capability probes and bad IIDs never publish transient pointers outside `UNTRANSLATED`.
   - `resource::is_live_resource(this)` checks **exclusively** `LIVE_RESOURCES`.
   - `CompactRecording` holds zero guest COM references (`add_ref_alive` deleted); `object::release_with` executes `live_resources_remove(address)` and `on_guest_object_released(address)` (`compact.invalidated.store(true, SeqCst)`) strictly **before** checking `retire_by_owner() || rematerialize_barrier_active()` and `untranslated()`.
   - Both `CompactRecording::build()` and `CompactRecording::rematerialize()` hold an RAII `RematerializeBarrier` (`OLDEST <= N` then `ACTIVE_BARRIERS += 1`, `SeqCst`; `translated(N)` then `ACTIVE_BARRIERS -= 1` on drop), unconditionally deferring `drop_boxed::<T>` even if `VICTORY_AB` toggles `VICTORY_RETIRE_BY_OWNER=0`, and re-checking `is_invalidated()` (`SeqCst`) mid-translate, post-translate, post-extract, and under `materialized.lock()` before publishing.
2. **Unconditional pending-submission ownership (`N-01`, `R3-4`):**
   - `PendingSubmitState` (`count: AtomicUsize`, `last_used_frame: AtomicU64`) is owned via `OnceLock<Arc<PendingSubmitState>>` on `thin::Recording` (zero allocation when V2=0) and shared with `List::compact` -> `SubmittedRecording` and every RAII `PendingSubmitLease`.
   - `thin::submitted()` unconditionally acquires a `PendingSubmitLease` for every recording whenever `VICTORY_PREBUILD_V2=1` — protecting repeated submissions arriving while `rematerializing == true` (`done == false`) and multiple early submissions arriving before the first `Job::unfold()` creates `SubmittedRecording` — while `Job::Lists` carries the leases until `detach()` acquires `active_flights` (or releases them automatically on cancellation/drop).
3. **Fail-loud rematerialization (`F-05`):**
   - `RematerializeError` (`Invalidated`, `NoHost`, `HostListAllocFailed`, `EmptyOrInvalidStream`) propagates explicitly; `acquire_materialized()` retries once after bounded `shed_idle_host_lists()` on `HostListAllocFailed`; unrecoverable errors invoke `crate::host::fail(...)`.
4. **Real `frame::current()` bounded cost-aware eviction (`F-10`, `N-02`):**
   - `SubmittedRecording` uses zero-overhead `RecordingBody::Pinned` when V2=0.
   - Under V2=1, all eviction timestamps use `crate::frame::current()`; `AdaptiveEvictionPolicy` scales TTL (`8` -> `240` frames) by `word_count` (`cost_scale_words`) and bounds each sweep via `sweep_budget()`.

---

## 6. Unified Close-Time Prep & Sorted Win32 `AllocationBase` Watch Planning (`F-11`, `F-13`, `N-08`, `R3-1`, `R4-1`)

- **Single close-time summary (`F-11`):** `host/fold.rs::on()` includes `prebuild_v2::on()` so one close-time `Fold` accelerates all 4 `Host::submit` passes.
- **Sorted Win32 `AllocationBase`-aware non-blocking watch planning (`F-13`, `N-08`, `R3-1`, `R4-1`):** `Host::submit` Pass 1 calls `prebuild_v2::plan_watch_ranges_into(spans.into_values(), &mut ranges)`, which:
  1. Uses a zero-syscall fast path when sorted spans do not strictly overlap.
  2. When spans strictly overlap, splits each overlapping span along actual Win32 `VirtualQuery` (`AllocationBase` + `RegionSize` + `MEM_COMMIT`) boundaries and tags each piece with its `AllocationBase` (`region_id`) in `WatchRangePlanner::push_in_region`, ensuring a cross-reservation loose span (`S_cross`) never merges with and poisons a valid write-watched neighbor (`S_valid`).
  3. Sorts `self.output` in `WatchRangePlanner::finish()` (`self.output.sort_unstable()`) to guarantee canonical ascending `(from, to)` address order even when mixing `region_id == 0` and `region_id > 0` (`R3-1`).
  4. Copies planned ranges into the caller's stack-owned `Vec<(usize, usize)>` and drops the scratch mutex immediately before `watch::ask_once` or GPU `settle()` waits.

---

## 7. CPU-Only Primitive Microbenchmarks (NOT Windows D3D12 Runtime Performance)

> **Explicit Scope Disclaimer (`F-12`):** Measured by `cargo run --release -p victory-prebuild --example prebuild_bench` on Linux (`x86_64-unknown-linux-gnu`). These numbers measure **only** pure-Rust CPU primitive overhead and do **NOT** represent Win32 `GetWriteWatch`, D3D12 submission latency, WDDM commit, or gameplay frame times.

| Primitive Benchmarked (`victory-prebuild`) | Workload | Linux CPU Median (Release) | Corresponding `victory-gpu` Call Site |
| :--- | :--- | :---: | :--- |
| `canonical_loose_span` + `SpanOverlapIndex` | 10,000 lookups over 128 backings | `647.6 us` (`64.8 ns/op`) | `shadow.rs::loose` / `served_within` / `note_landing` |
| `WatchRangePlanner` (reused scratch) | 200 submissions x 256 spans | `341.1 us` (`1.71 us/submit`) | `host.rs::Host::submit` Pass 1 (`plan_watch_ranges_into`) |
| `CoherenceTracker` | 1,000 writes + 1,000 resolves + fence retire | `483.0 us` | `host/draw_inputs.rs`, `host.rs::run_deferred` / `bury` |
| `AdaptiveEvictionPolicy` sweep | 500 closed recordings | `2.36 us` | `list.rs::sweep_idle_recordings` |
| `transient_zero::invalidate_copied_state` | 1,000 page + range invalidations | `12.6 us` | `shadow.rs::mark_pages_stale` / `copy_stale` |

---

## 8. Validation Roadmap (Required Before Hardware Sign-Off)

1. **Tier 3 — Push Round 4 & Achieve 8/8 Green Native Windows CI:** Push Round 4 commits (`b98566a`, `220be49`, docs) and run all commands in [prebuild-v2-remediation-ledger.md Section 6](prebuild-v2-remediation-ledger.md#6-exact-native-windows-ci--warp-verification-commands) until all **8 CI jobs** (`Format`, `Clippy`, `Launcher`, `Restricted content`, `Package (dry run)`, `Tests`, `Tests (diagnostics)`, `CI result`) are 100% green with zero new exemptions.
2. **Delta Verification:** Complete brief independent delta verification of `R4-1` (`b98566a`) and `R4-2` (`220be49`) once the 8/8 green CI run completes.
3. **Tier 4 — Controlled Physical GPU Diagnostics Build:** Prepare a diagnostics build for controlled physical GPU validation; the next development phase is empirical runtime optimization based on actual measurements (standalone `VICTORY_AB=20,VICTORY_NO_CACHE_ZEROS`, then startup-only `VICTORY_PREBUILD_V2=0` vs `=1`).
