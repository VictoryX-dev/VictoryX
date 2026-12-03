<div align="center">

# Runtime Switches Reference

![Switches](https://img.shields.io/badge/Documented%20Switches-580%20Runtime%20%2B%205%20Build-6552FE?style=for-the-badge)
![Status](https://img.shields.io/badge/Categories-Stable%20%7C%20Experimental%20%7C%20Diagnostic-F59E0B?style=for-the-badge)

</div>

VictoryX exposes environment variables prefixed with `VICTORY_` to configure paths, display and upscaling options, memory budgets, experimental architecture switches and diagnostic instrumentation.

## Inventory summary

- **Runtime & launcher switches documented below:** **580** unique `VICTORY_*` environment variables found in non-test source files across `runtime/crates`, `runtime/apps` and `launcher/src` (581 total exist in source; 1 keyboard/mouse input-layout switch in `runtime/crates/victory-hle/src/modules/gameinput.rs` is not listed here: it belongs to title-specific compatibility code and its name is title-specific; it selects that title's keyboard and mouse layout and is read only there).
- **Compile-time build variables (`env!`):** **5** (`VICTORY_BUILD_PROFILE`, `VICTORY_RUSTC`, `VICTORY_SHADER_SOURCE_HASH`, `VICTORY_SHADER_SWITCHES`, `VICTORY_TRANSLATOR`), set by build scripts rather than users.
- **Boolean convention (`victory-gpu/src/switch.rs`):** Setting a switch to `0` reliably disables it; `1` enables it. Switches marked **A/B** can be toggled live in diagnostics builds via `VICTORY_AB=<seconds>,<SWITCH>[,...]`.

### Status definitions

| Status | Meaning |
| :--- | :--- |
| `stable` | User-facing configuration, launcher-managed baseline or default-on behavior validated in gameplay runs. |
| `experimental` | Off-by-default optimization, correctness hypothesis, hardware feature or internal tuning knob; may only have synthetic fixture validation or remain unmeasured in gameplay. |
| `diagnostic` | Logging, profiling, auditing, validation layers or A/B instrumentation (several require `--features diagnostics`). |

---

## Highlighted switches by area

### Core paths, adapter & presentation

| Switch | Default | Status | A/B | What it does |
| :--- | :--- | :---: | :---: | :--- |
| `VICTORY_CONFIG` | unset (`victory.toml`) | `stable` | No | Path to the runtime configuration TOML file. |
| `VICTORY_GAME_DIR` | unset | `stable` | No | Path to the user-supplied title directory (outside the repository). |
| `VICTORY_CACHE_DIR` | `%LOCALAPPDATA%\VictoryX\cache` | `stable` | No | Directory for content-addressed translated shaders and pipeline caches. |
| `VICTORY_DATA_DIR` | unset | `stable` | No | Host directory backing console persistent local storage and saves. |
| `VICTORY_FIDELITYFX_DIR` | unset | `stable` | No | Directory containing locally supplied AMD FidelityFX DX12 DLLs. |
| `VICTORY_D3D12_ADAPTER` | auto (best discrete) | `stable` | No | Selects the DXGI adapter by index or name substring. |
| `VICTORY_FSR` | off | `stable` | No | Enables AMD FidelityFX Super Resolution upscaling (`quality`, `balanced`, `performance`, `native`). |
| `VICTORY_FSR_OUTPUT` | unset | `stable` | No | Sets FSR output dimensions (e.g. `3840x2160` for Series X; not used on Series S). |
| `VICTORY_FSR_FG` | off | `experimental` | No | Enables AMD FidelityFX Frame Generation when FSR and the FG DLL are present. |
| `VICTORY_DLSS` | off | `experimental` | No | Routes upscaling through NVIDIA Streamline / DLSS when Streamline binaries are supplied. |
| `VICTORY_FRAMEGEN` | off | `experimental` | No | Enables NVIDIA DLSS Frame Generation in place of FSR FG on supported GPUs. |
| `VICTORY_VSYNC` | off | `stable` | No | Presents at swap-chain sync interval 1 when set to `1`. |
| `VICTORY_VRR` | off | `stable` | No | Presents with DXGI tearing flag (`interval 0`) where supported (without VSync). |
| `VICTORY_FRAME_INTERVAL_MS` | unset | `stable` | No | Overrides console frame pacing interval in milliseconds (e.g. `16.667` to allow above 30 FPS). |
| `VICTORY_PANEL` | off (launcher enables `1`) | `stable` | No | Shows the in-game status overlay (toggled with F3). |
| `VICTORY_COMPILE_BANNER` | on (`1`) | `stable` | Yes | Displays an on-screen progress banner while host pipelines are compiling. |
| `VICTORY_PREBUILT_ONLY` | off (launcher enables `1`) | `stable` | No | Prevents runtime shader translation/compilation during gameplay; relies on pre-built store. |
| `VICTORY_PIPELINE_BOOK` | off (launcher enables `1`) | `stable` | No | Records newly observed pipeline states so subsequent pre-builds can compile them. |

### Submission, pacing & memory baseline

| Switch | Default | Status | A/B | What it does |
| :--- | :--- | :---: | :---: | :--- |
| `VICTORY_ASYNC_SUBMIT` | on (`1`) | `stable` | Yes | Moves command preparation and queue submission onto a dedicated ordered submitting lane. |
| `VICTORY_THIN` | off (launcher enables `1`) | `stable` | No | Records lightweight command lists on title threads and translates them on worker threads. |
| `VICTORY_RELAY` | off (launcher sets `2`) | `stable` | No | Configures background relay readback / fence-completion threads. |
| `VICTORY_INDIRECT_BATCH` | off (launcher sets `2`) | `stable` | Yes | Batches indirect draw/dispatch preparation across consecutive commands. |
| `VICTORY_INDIRECT_WINDOW` | off (launcher sets `1`) | `stable` | Yes | Reuses clamped indirect argument windows across draws. |
| `VICTORY_SWEEP_SLICES` | on (`1`) | `stable` | Yes | Spreads texture sweep scans across per-frame slices (1,024-8,192 textures) instead of 1 s whole-table walks. |
| `VICTORY_RELEASE_LEAVE_ONCE` | on (`1`) | `stable` | Yes | Removes deferred-release resources from lookup tables once at release rather than repeating table write-locks at free. |
| `VICTORY_RETIRE_BY_OWNER` | on (`1`) | `stable` | Yes | Retires host GPU resources by command-list and recording ownership rather than fixed delay alone. |
| `VICTORY_CARD_LEVELS` | on (`1`) | `stable` | No | Tracks GPU-written texture subresources at submission order (`1` default; `2`/`3` experimental/diagnostic). |
| `VICTORY_SWEEP_WATCH` | on (`1`) | `stable` | No | Runs periodic quiet-pause sweeps when submissions stop for 2 seconds. |
| `VICTORY_UPLOAD_AHEAD` | off (launcher sets `1`) | `stable` | Yes | Uploads detiled textures asynchronously on a dedicated D3D12 copy queue. |
| `VICTORY_MEM_BUDGET` | `off` (launcher sets `auto`) | `stable` | No | Dynamic RAM, commit and VRAM residency budgets (`auto`, `off`, or `<GiB>`). |
| `VICTORY_RESIDENCY` | off | `stable` | No | Enables fixed 32 GiB residency budget profile when `VICTORY_MEM_BUDGET` is off. |
| `VICTORY_RESIDENCY_LIMITED` | off | `stable` | No | Forces limited-RAM residency thresholds alongside `VICTORY_RESIDENCY=1`. |
| `VICTORY_SHARED_LINE_PCT` | `90` | `stable` | No | Triggers idle window shedding when DXGI shared memory exceeds this percentage of budget (`0` disables). |
| `VICTORY_WINDOW_REUSE_MB` | `64` (`16` limited RAM) | `stable` | No | Pool cap in MiB for reusing recently freed zeroed title-memory windows (`0` disables). |
| `VICTORY_TITLE_TRIM` | off | `experimental` | No | Unlocks uploaded title texture pages from the working set (`1` always, `pressure` under memory pressure). |
| `VICTORY_CPU_PLACEMENT` | `off` | `stable` | No | Applies CPU sets on asymmetric L3 / dual-CCD processors (`auto`, `vcache`, `apart`, `off`). |
| `VICTORY_TITLE_AFFINITY` | `keep` | `experimental` | Yes | Controls how title thread-affinity calls are handled (`keep`, `free`, `spread`). |

### Experimental architecture switches (off by default, unmeasured in gameplay)

| Switch | Default | Status | A/B | What it does |
| :--- | :--- | :---: | :---: | :--- |
| `VICTORY_DEPTH_READ_SAMPLED` | off (`0`) | `experimental` | Yes | Transitions read-only depth planes sampled by shaders to `DEPTH_READ + SHADER_RESOURCE` so HTILE decompresses (candidate shoreline fix; synthetic fixture verified, unmeasured in gameplay). |
| `VICTORY_DRAW_INPUT_ALIAS` | off (`0`) | `experimental` | Yes | Routes indirect draw/dispatch inputs to the GPU writer backing after an exact same-list full GPU overwrite (candidate stretched-geometry fix; synthetic fixture verified, unmeasured in gameplay). |
| `VICTORY_SUBMIT_TAKE` | off (`0`) | `diagnostic` | No | Mode `2` (audit-only) counts vertex/index pages written by the title after submission. Mode `1` is unreviewed and unsafe — do not enable. |
| `VICTORY_NO_CACHE_ZEROS` | off (`0`) | `experimental` | Yes | Prevents transient remap/unmap zero-reads in `copy_mapped` from being stamped fresh in shadow page tables using exact per-worker tracking (narrowly scoped standalone correctness fix; also implied by `VICTORY_PREBUILD_V2=1`; unmeasured on Windows GPU hardware). |
| `VICTORY_PREBUILD_V2` | off (`0`) | `experimental` | No | Startup-only Prebuilding Architecture v2 (`victory-prebuild`): canonical 4 MiB loose segments & cross-segment spans, compact persistent recording retention with adaptive eviction & rematerialization, submission-ordered coherence, transient-zero read protection, and stall-free concurrent replay for immutable lists (unmeasured on Windows GPU hardware). |
| `VICTORY_PREP_PIPELINE` | off (`0`) | `experimental` | Yes | Parallelizes large refresh fronts (textures + buffers) on helper threads and folds close-time plans (synthetic probe verified, unmeasured in gameplay). |
| `VICTORY_ASK_BETWEEN` | off (`0`) | `experimental` | Yes | Moves write-watch query resets onto a helper thread between submissions (synthetic cost test verified, unmeasured in gameplay). |
| `VICTORY_TEXTURE_HOST_WRITTEN_UNQUEUED` | off (`0`) | `experimental` | Yes | Skips queueing host-written textures (RTV/DSV/UAV) into the index-picked title-texture pass (synthetic fixture verified, unmeasured in gameplay). |
| `VICTORY_WINDOW_WITHIN` | off (`0`) | `experimental` | No | Reuses a longer live buffer window inside the same 4 MiB cell instead of allocating an overlapping copy (unmeasured standalone). |
| `VICTORY_HOLD_NAMED` | off (`0`) | `experimental` | Yes | Holds the exact host texture pointer recorded by copy/resolve/clear/readback commands until list reset. |
| `VICTORY_TILES_BY_RESOURCE` | off (`0`) | `experimental` | Yes | Ties tiled-texture pool returns to the host texture final reference (with `VICTORY_LEVELS_ON_DEMAND=1`). |
| `VICTORY_INPLACE_HEAP_HELD` | off (`0`) | `experimental` | Yes | Keeps in-place title-memory heaps alive until the placed buffer final reference drops. |
| `VICTORY_NUMBERS_WAIT_LISTS` | off (`0`) | `experimental` | No | Holds address-directory slots until earlier-reset title command lists execute, reset or release. |
| `VICTORY_BVH_BUILDER` | off (`0`) | `experimental` | No | Enables experimental native ray-tracing acceleration-structure building. |
| `VICTORY_ARENA_ONE_SIDE` | off (`0`) | `experimental` | No | Eliminates duplicate CPU backing for 64 MiB ray-tracing arenas (used with `VICTORY_BVH_BUILDER=1`). |
| `VICTORY_SIZE_COPY_LATE` | off | `experimental` | Yes | Defers CPU copies out of BVH compacted-size slots until GPU completion to prevent early reads. |
| `VICTORY_FSR_RR` | off | `experimental` | No | Requests AMD FidelityFX Ray Regeneration (`unverified` runs denoiser on traced indirect light). |

### Benchmarking & diagnostics

| Switch | Default | Status | A/B | What it does |
| :--- | :--- | :---: | :---: | :--- |
| `VICTORY_FRAME_METRICS` | off (`0`) | `diagnostic` | No | Logs native application Present cadence (mean, P50/P95/P99/P99.9, 1%/0.1% lows, tail breakdown) every 1,200 frames. |
| `VICTORY_FRAME_SAMPLES` | off | `diagnostic` | No | Writes every native Present interval to the specified CSV path plus a `.status.json` summary. |
| `VICTORY_MEM_LINE_S` | `10` s | `diagnostic` | No | Interval in seconds for `memory breakdown` and `memory split` log lines (`0` disables). |
| `VICTORY_MEM_CENSUS_S` | `0` (off) | `diagnostic` | No | Interval in seconds for full `QueryWorkingSetEx` address-space census walks (off by default: stalls 450-600 ms per walk). |
| `VICTORY_XFER` | `1` | `diagnostic` | No | Logs transfer and submitting-lane work per frame every 5 s (`1` summary, `2` detailed per-path, `0` off). |
| `VICTORY_AB` | off | `diagnostic` | Yes | Diagnostics builds only: alternates up to 8 live-readable switches every `<seconds>` (`<sec>,<SW1>[,<SW2>...]`) with per-phase stats. |
| `VICTORY_WINDOW_HOLDS` | off (`0`) | `diagnostic` | No | Counts idle windows and root-view holders by command-list state on the memory line. |
| `VICTORY_RETIRE_AUDIT` | off (`0`) | `diagnostic` | No | Diagnostics builds only: verifies command lists hold references to every raw texture pointer they record. |
| `VICTORY_GEOMETRY_TRACE` | off (`0`) | `diagnostic` | No | Diagnostics builds only: samples and logs draw-input geometry diagnostics. |
| `VICTORY_STALE_DRAWS` | off (`0`) | `diagnostic` | No | Diagnostics builds only: detects draws whose GPU-visible vertex/index data differs from title memory. |
| `VICTORY_SPIKES` | off (`0`) | `diagnostic` | No | Enables frame-spike recording and attribution. |
| `VICTORY_SPIKE_MS` | auto | `diagnostic` | No | Fixed millisecond threshold for spike recording instead of the rolling median. |
| `VICTORY_TIMELINE` | off | `diagnostic` | No | Records submission and synchronization timeline events. |
| `VICTORY_GUARD_TRACE` | off | `diagnostic` | No | Traces guard-lock acquisitions (`<delay-s>,<duration-s>,<csv-path>`). |
| `VICTORY_LOG` | unset (`info`/`warn`) | `diagnostic` | No | Tracing log filter directive (same syntax as `RUST_LOG`). |
| `VICTORY_DETAIL_LOG` | off | `diagnostic` | No | Enables verbose per-object info logs (pipeline creation, first binds, buffer placement). |
| `VICTORY_D3D12_DEBUG` | off | `diagnostic` | No | Enables the Direct3D 12 debug validation layer. |
| `VICTORY_D3D12_DRED` | off | `diagnostic` | No | Enables D3D12 Device Removed Extended Data (`light` or full) for crash diagnostics. |
| `VICTORY_D3D12_GBV` | off | `diagnostic` | No | Enables D3D12 GPU-Based Validation (heavy overhead; debugging only). |
| `VICTORY_D3D12_WARP` | off | `diagnostic` | No | Forces the Microsoft WARP software D3D12 adapter (used in synthetic fixtures). |

---

## Complete alphabetical reference (all 580 runtime switches)

Every `VICTORY_*` environment variable read in non-test code across `runtime/crates`, `runtime/apps` and `launcher/src` (excluding the 1 omitted input-layout switch noted above and the 5 compile-time `env!` build variables):

| Switch | Default | Status | A/B | Source | Description |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `VICTORY_AB` | off | `diagnostic` | Yes | `runtime/crates/victory-gpu/src/resource.rs:8088` | Diagnostics builds only: alternates up to 8 live-readable switches every `<seconds>` (`<sec>,<SW1>[,<SW2>...]`) with per-phase stats. |
| `VICTORY_ALIAS_COPY` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:1790` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_ALLOCATOR_CALLS` | `24_576` | `experimental` | No | `runtime/crates/victory-gpu/src/host/cmdalloc.rs:59` | Internal command submission & preparation knob read in `host/cmdalloc` (`victory-gpu`). |
| `VICTORY_ALLOCATOR_LISTS` | `16` | `experimental` | No | `runtime/crates/victory-gpu/src/host/cmdalloc.rs:53` | Internal command submission & preparation knob read in `host/cmdalloc` (`victory-gpu`). |
| `VICTORY_ALLOCATOR_SPARES` | unset | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/cmdalloc.rs:72` | Internal command submission & preparation knob read in `host/cmdalloc` (`victory-gpu`). |
| `VICTORY_AMBIENT` | unset | `stable` | No | `runtime/crates/victory-gpu/src/ambient.rs:145` | Internal ambient lighting knob read in `ambient` (`victory-gpu`). |
| `VICTORY_AMBIENT_AIR` | `0.0` | `stable` | No | `runtime/crates/victory-gpu/src/ambient.rs:235` | Internal ambient lighting knob read in `ambient` (`victory-gpu`). |
| `VICTORY_AMBIENT_DEPTH_PLANE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/ambient.rs:117` | Internal ambient lighting knob read in `ambient` (`victory-gpu`). |
| `VICTORY_AMBIENT_SETTLE` | unset | `stable` | No | `runtime/crates/victory-gpu/src/ambient.rs:261` | Internal ambient lighting knob read in `ambient` (`victory-gpu`). |
| `VICTORY_AMBIENT_SHADE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/ambient.rs:316` | Internal ambient lighting knob read in `ambient` (`victory-gpu`). |
| `VICTORY_AMBIENT_TILED` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/ambient.rs:725` | Uses tiled group-shared compute passes for ambient lighting estimation. |
| `VICTORY_AMBIENT_WITH_RAYS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/ambient.rs:192` | Internal ambient lighting knob read in `ambient` (`victory-gpu`). |
| `VICTORY_ARENA_ONE_SIDE` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/memory.rs:171` | Eliminates duplicate CPU backing for 64 MiB ray-tracing arenas (used with `VICTORY_BVH_BUILDER=1`). |
| `VICTORY_ASK_BETWEEN` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch/between.rs:45` | Moves write-watch query resets onto a helper thread between submissions (synthetic cost test verified, unmeasured in gameplay). |
| `VICTORY_ASK_EARLY` | `2.0` | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:1018` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_ASK_NORESET` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:748` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_ASK_ONCE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:1154` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_ASK_SPREAD` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:777` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_ASYNC_SUBMIT` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/queue.rs:1156` | Moves command preparation and queue submission onto a dedicated ordered submitting lane. |
| `VICTORY_AUDIO_CAPTURE` | unset | `diagnostic` | No | `runtime/crates/victory-hle/src/modules/audio/capture.rs:69` | Internal audio HLE knob read in `modules/audio/capture` (`victory-hle`). |
| `VICTORY_AUDIO_CAPTURE_OF` | unset / off | `diagnostic` | No | `runtime/crates/victory-hle/src/modules/audio/capture.rs:49` | Internal audio HLE knob read in `modules/audio/capture` (`victory-hle`). |
| `VICTORY_BACK_RENEW` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:11215` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_BAKE_EXACT` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:204` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_BAKE_TEXTURES_MS` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:188` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_BARRIER_TEST` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/copystat.rs:321` | Internal diagnostics & capture knob read in `copystat` (`victory-gpu`). |
| `VICTORY_BCPACK_CHUNK` | unset / off | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:828` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_BCPACK_PATH` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:818` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_BCPACK_SPLIT` | unset / off | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:829` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_BIND_CACHE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:2342` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_BLOCKS_BY_PLAN` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/pool.rs:289` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_BOOK` | on (`1`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/book.rs:77` | Internal diagnostics & capture knob read in `book` (`victory-gpu`). |
| `VICTORY_BURY_LAG` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:1430` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_BVH_BOUNDS` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:273` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_BVH_BUILDER` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline.rs:504` | Enables experimental native ray-tracing acceleration-structure building. |
| `VICTORY_BVH_CALL_CAPTURE` | unset | `diagnostic` | No | `runtime/crates/victory-hle/src/bvh_capture.rs:78` | Internal console OS HLE knob read in `bvh_capture` (`victory-hle`). |
| `VICTORY_BVH_FENCES` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:264` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_BVH_QUARANTINE` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline.rs:477` | Internal pipeline & shader cache knob read in `pipeline` (`victory-gpu`). |
| `VICTORY_BVH_SIZES_WAIT` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/memory.rs:1390` | Internal GPU memory & shadow copies knob read in `memory` (`victory-gpu`). |
| `VICTORY_BVH_TRACE` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/memory.rs:2015` | Internal GPU memory & shadow copies knob read in `memory` (`victory-gpu`). |
| `VICTORY_BVH_WAIT_MS` | `10000` | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline.rs:442` | Max ms the first BVH builder dispatch waits for prebuilt pipelines before deferring. |
| `VICTORY_CACHE_CORES` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/cores.rs:106` | Internal D3D12 translation knob read in `cores` (`victory-gpu`). |
| `VICTORY_CACHE_DIR` | `%LOCALAPPDATA%\VictoryX\cache` | `stable` | No | `runtime/crates/victory-core/src/config.rs:91` | Directory for content-addressed translated shaders and pipeline caches. |
| `VICTORY_CAPTURE` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/capture.rs:18` | Internal diagnostics & capture knob read in `capture` (`victory-gpu`). |
| `VICTORY_CAPTURE_DIR` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/texture/refresh_trace.rs:291` | Internal texture streaming knob read in `texture/refresh_trace` (`victory-gpu`). |
| `VICTORY_CAPTURE_FRAMES` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/capture.rs:28` | Internal diagnostics & capture knob read in `capture` (`victory-gpu`). |
| `VICTORY_CAPTURE_WORLD` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/capture.rs:123` | Internal diagnostics & capture knob read in `capture` (`victory-gpu`). |
| `VICTORY_CAPTURE_WORLD_ALSO` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/capture.rs:46` | Internal diagnostics & capture knob read in `capture` (`victory-gpu`). |
| `VICTORY_CARD_ACCOUNTING` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/draw.rs:3482` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_CARD_ALL` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:580` | Places all shadow buffers in card memory (redundant with `VICTORY_CARD_BUFFERS_MIN_KB=64`). |
| `VICTORY_CARD_AWAKE` | unset | `stable` | No | `runtime/crates/victory-gpu/src/host/awake.rs:66` | Internal D3D12 translation knob read in `host/awake` (`victory-gpu`). |
| `VICTORY_CARD_BUFFER_BLOCKS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pool.rs:1157` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_CARD_BUFFERS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:247` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_BUFFERS_MB` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:369` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_BUFFERS_MIN_KB` | unset | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:376` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_BUFFERS_MIN_MB` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:368` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_COMPARE_EVERY` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/lean.rs:88` | Internal D3D12 translation knob read in `host/lean` (`victory-gpu`). |
| `VICTORY_CARD_COMPARE_EVERY_AHEAD` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/lean.rs:115` | Internal D3D12 translation knob read in `host/lean` (`victory-gpu`). |
| `VICTORY_CARD_COMPARE_HOT_SPAN` | `40` | `experimental` | No | `runtime/crates/victory-gpu/src/host/lean.rs:78` | Internal D3D12 translation knob read in `host/lean` (`victory-gpu`). |
| `VICTORY_CARD_DIRTY_QUEUE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:478` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_HASH_LEN` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:6767` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_LEVELS` | on (`1`) | `stable` | No | `runtime/crates/victory-gpu/src/texture/levels.rs:56` | Tracks GPU-written texture subresources at submission order (`1` default; `2`/`3` experimental/diagnostic). |
| `VICTORY_CARD_LIMITS_FOLLOW` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:353` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_READONLY_DIRECT` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:561` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_REHASH_RUNS` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:4073` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_CARD_ROOM_FOR_BUFFERS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:436` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CARD_ROOM_FOR_TARGETS_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2283` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_CARD_SPANS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/spans.rs:69` | Internal D3D12 translation knob read in `host/spans` (`victory-gpu`). |
| `VICTORY_CARD_STEPS` | unset | `stable` | No | `runtime/crates/victory-gpu/src/host/card_steps.rs:79` | Internal D3D12 translation knob read in `host/card_steps` (`victory-gpu`). |
| `VICTORY_CARD_STEPS_BETWEEN_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host/card_steps.rs:116` | Internal D3D12 translation knob read in `host/card_steps` (`victory-gpu`). |
| `VICTORY_CARD_STEPS_MOST` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host/card_steps.rs:131` | Internal D3D12 translation knob read in `host/card_steps` (`victory-gpu`). |
| `VICTORY_CARD_USERS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/cardusers.rs:59` | Internal D3D12 translation knob read in `cardusers` (`victory-gpu`). |
| `VICTORY_CARD_WINDOWS_MB` | `0` | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:664` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_CLZERO_ASK` | unset | `experimental` | No | `runtime/crates/victory-loader/src/console_insn.rs:28` | Internal native loader knob read in `console_insn` (`victory-loader`). |
| `VICTORY_COMMIT_CARD_POINTS` | `10` | `experimental` | No | `runtime/crates/victory-gpu/src/commit.rs:97` | Internal D3D12 translation knob read in `commit` (`victory-gpu`). |
| `VICTORY_COMMIT_FLOOR_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/commit.rs:87` | Internal D3D12 translation knob read in `commit` (`victory-gpu`). |
| `VICTORY_COMMITTED_QUERY` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:2283` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_COMPACT_MB` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:3161` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_COMPACT_URGENT_MB` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:3161` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_COMPILE_BANNER` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/host/panel.rs:93` | Displays an on-screen progress banner while host pipelines are compiling. |
| `VICTORY_COMPILER_GUARD` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:396` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_CONFIG` | unset (`victory.toml`) | `stable` | No | `runtime/crates/victory-core/src/config.rs:129` | Path to the runtime configuration TOML file. |
| `VICTORY_COPIES_IN_PLACE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/place.rs:43` | Internal D3D12 translation knob read in `host/place` (`victory-gpu`). |
| `VICTORY_COPY_ASK` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:13723` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_COPY_BESIDE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/titlewrite.rs:70` | Internal D3D12 translation knob read in `titlewrite` (`victory-gpu`). |
| `VICTORY_COPY_MEMORY_AS_COPY` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/list.rs:2488` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_COPY_MODE` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/copystat.rs:181` | Internal diagnostics & capture knob read in `copystat` (`victory-gpu`). |
| `VICTORY_COPY_OVER_TITLE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:2135` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_CPU_PLACEMENT` | `off` | `stable` | No | `runtime/crates/victory-gpu/src/placement.rs:347` | Applies CPU sets on asymmetric L3 / dual-CCD processors (`auto`, `vcache`, `apart`, `off`). |
| `VICTORY_CRASH_SAVE` | unset | `diagnostic` | No | `runtime/apps/victory/src/run.rs:506` | Internal CLI / launch knob read in `run` (`apps/victory`). |
| `VICTORY_CUT_WAITS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/queue.rs:113` | Internal command submission & preparation knob read in `queue` (`victory-gpu`). |
| `VICTORY_CUT_WRITES` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:3296` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_D3D12_ADAPTER` | auto (best discrete) | `stable` | No | `runtime/crates/victory-shader/src/emit/host.rs:108` | Selects the DXGI adapter by index or name substring. |
| `VICTORY_D3D12_BACKGROUND` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:2180` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_D3D12_DEBUG` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/host.rs:2110` | Enables the Direct3D 12 debug validation layer. |
| `VICTORY_D3D12_DRED` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/host.rs:3053` | Enables D3D12 Device Removed Extended Data (`light` or full) for crash diagnostics. |
| `VICTORY_D3D12_GBV` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/host.rs:2121` | Enables D3D12 GPU-Based Validation (heavy overhead; debugging only). |
| `VICTORY_D3D12_WARP` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/host.rs:2159` | Forces the Microsoft WARP software D3D12 adapter (used in synthetic fixtures). |
| `VICTORY_DATA_DIR` | unset | `stable` | No | `runtime/crates/victory-core/src/config.rs:94` | Host directory backing console persistent local storage and saves. |
| `VICTORY_DECLARE_ONCE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:6980` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_DEPTH_PLANES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:10278` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_DEPTH_READ_SAMPLED` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:10301` | Transitions read-only depth planes sampled by shaders to `DEPTH_READ + SHADER_RESOURCE` so HTILE decompresses (candidate shoreline fix; synthetic fixture verified, unmeasured in gameplay). |
| `VICTORY_DEPTH_TWINS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:504` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_DESC_WHY` | unset | `diagnostic` | No | `runtime/crates/victory-shader/src/emit/lower.rs:7272` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_DESCRIPTOR_QUEUE_CLAIM` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/queue/behind.rs:1093` | Internal command submission & preparation knob read in `queue/behind` (`victory-gpu`). |
| `VICTORY_DESCRIPTOR_QUEUE_ROUNDS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/queue/behind.rs:1101` | Internal command submission & preparation knob read in `queue/behind` (`victory-gpu`). |
| `VICTORY_DETAIL_LOG` | off | `diagnostic` | No | `runtime/crates/victory-core/src/logging.rs:18` | Enables verbose per-object info logs (pipeline creation, first binds, buffer placement). |
| `VICTORY_DIRECT_WRITES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:14028` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_DISPLAY_MODE` | unset | `stable` | No | `runtime/crates/victory-gpu/src/dxgi.rs:238` | Internal presentation & upscaling knob read in `dxgi` (`victory-gpu`). |
| `VICTORY_DLSS` | off | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:120` | Routes upscaling through NVIDIA Streamline / DLSS when Streamline binaries are supplied. |
| `VICTORY_DLSS_JITTER` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:125` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_DLSS_MODE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:105` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_DLSS_MV` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:126` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_DLSS_PRESET` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:111` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_DLSS_REACTIVE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:127` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_DRAW_INPUT_ALIAS` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/draw_inputs.rs:13` | Routes indirect draw/dispatch inputs to the GPU writer backing after an exact same-list full GPU overwrite (candidate stretched-geometry fix; synthetic fixture verified, unmeasured in gameplay). |
| `VICTORY_DRAW_INPUT_SAMPLE_EVERY` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/draw_inputs/trace.rs:16` | Internal D3D12 translation knob read in `host/draw_inputs/trace` (`victory-gpu`). |
| `VICTORY_DSTORAGE_HALF` | off (`0`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:1416` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DSTORAGE_IO` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:300` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DSTORAGE_LOG` | unset | `diagnostic` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:727` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DSTORAGE_RETRIES` | `12` | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:1802` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DSTORAGE_STAGING_MB` | `0` | `stable` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:238` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DSTORAGE_TRACE` | `0` | `diagnostic` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:1169` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DSTORAGE_WORKERS` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/dstorage.rs:796` | Internal DirectStorage / BCPack knob read in `modules/dstorage` (`victory-hle`). |
| `VICTORY_DUMP_MATCH` | unset | `diagnostic` | No | `runtime/apps/victory/src/translate.rs:547` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_DUMP_TARGETS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/capture.rs:364` | Internal diagnostics & capture knob read in `capture` (`victory-gpu`). |
| `VICTORY_DXIL` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/validator.rs:122` | Internal shader translation knob read in `emit/validator` (`victory-shader`). |
| `VICTORY_DYNAMIC_SLOTS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:2325` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_EARLY_ALL` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/library.rs:932` | Internal pipeline & shader cache knob read in `pipeline/library` (`victory-gpu`). |
| `VICTORY_EARLY_TEXTURES_MS` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:188` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_EFFICIENCY_MODE` | off (`0`) | `experimental` | No | `runtime/crates/victory-hle/src/runtime.rs:251` | Internal console OS HLE knob read in `runtime` (`victory-hle`). |
| `VICTORY_EMIT_BRCUT` | unset / off | `experimental` | No | `runtime/crates/victory-shader/src/emit/shader.rs:988` | Internal shader translation knob read in `emit/shader` (`victory-shader`). |
| `VICTORY_EMIT_BRCUT_FALSE` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/bitcode.rs:381` | Internal shader translation knob read in `emit/bitcode` (`victory-shader`). |
| `VICTORY_EMIT_CUT` | unset / off | `experimental` | No | `runtime/crates/victory-shader/src/emit/shader.rs:991` | Internal shader translation knob read in `emit/shader` (`victory-shader`). |
| `VICTORY_EMIT_DUMP` | unset | `diagnostic` | No | `runtime/apps/victory/src/translate.rs:254` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_EMIT_ZAP` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/shader.rs:235` | Internal shader translation knob read in `emit/shader` (`victory-shader`). |
| `VICTORY_EXACT_BACK` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:2670` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_F16_NEAREST` | off (`0`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:1552` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_FAIL_DUMP` | unset | `diagnostic` | No | `runtime/apps/victory/src/translate.rs:576` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_FALLBACK_HEAPS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:640` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_FALLBACKS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/fallback.rs:99` | Internal D3D12 translation knob read in `fallback` (`victory-gpu`). |
| `VICTORY_FAST_CORES` | `2` | `experimental` | No | `runtime/crates/victory-gpu/src/cores.rs:236` | Internal D3D12 translation knob read in `cores` (`victory-gpu`). |
| `VICTORY_FAULT_BOOK` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/faultbook.rs:87` | Internal diagnostics & capture knob read in `faultbook` (`victory-gpu`). |
| `VICTORY_FAULT_BOOK_AT` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/faultbook.rs:88` | Internal diagnostics & capture knob read in `faultbook` (`victory-gpu`). |
| `VICTORY_FENCE_CHECK` | on (`1`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/host.rs:6292` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_FENCE_UNLOCKED` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/fence.rs:152` | Internal D3D12 translation knob read in `fence` (`victory-gpu`). |
| `VICTORY_FETCH_CHECK` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/torn.rs:35` | Internal D3D12 translation knob read in `host/torn` (`victory-gpu`). |
| `VICTORY_FFX_SCALE` | unset | `experimental` | No | `runtime/crates/victory-loader/src/resolution.rs:84` | Internal native loader knob read in `resolution` (`victory-loader`). |
| `VICTORY_FG_BARS` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/letterbox.rs:40` | Internal presentation & upscaling knob read in `letterbox` (`victory-gpu`). |
| `VICTORY_FG_HUDLESS` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/framegen.rs:1373` | Internal presentation & upscaling knob read in `framegen` (`victory-gpu`). |
| `VICTORY_FIDELITYFX_DIR` | unset | `stable` | No | `runtime/crates/victory-core/src/config.rs:99` | Directory containing locally supplied AMD FidelityFX DX12 DLLs. |
| `VICTORY_FILL_TITLE` | unset | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:5684` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_FIRST_HALF` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:2220` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_FIRSTLANE_OWN` | off (`0`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:9805` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_FLIP_REQUEUE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:724` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_FRAME_INTERVAL_MS` | unset | `stable` | No | `runtime/crates/victory-gpu/src/frame.rs:39` | Overrides console frame pacing interval in milliseconds (e.g. `16.667` to allow above 30 FPS). |
| `VICTORY_FRAME_METRICS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/frame_metrics.rs:44` | Logs native application Present cadence (mean, P50/P95/P99/P99.9, 1%/0.1% lows, tail breakdown) every 1,200 frames. |
| `VICTORY_FRAME_SAMPLES` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/frame_metrics/sample.rs:146` | Writes every native Present interval to the specified CSV path plus a `.status.json` summary. |
| `VICTORY_FRAMEGEN` | off | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:121` | Enables NVIDIA DLSS Frame Generation in place of FSR FG on supported GPUs. |
| `VICTORY_FRAMEGEN_HUDLESS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:129` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_FRAMEGEN_X` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:116` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_FSR` | off | `stable` | No | `runtime/apps/victory/src/fsr_4k.rs:163` | Enables AMD FidelityFX Super Resolution upscaling (`quality`, `balanced`, `performance`, `native`). |
| `VICTORY_FSR_4K` | unset / off | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:164` | Internal upscaling / FSR knob read in `fsr_4k` (`apps/victory`). |
| `VICTORY_FSR_COLOR_CAPTURE` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/capture/fsr_color.rs:31` | Internal diagnostics & capture knob read in `capture/fsr_color` (`victory-gpu`). |
| `VICTORY_FSR_FG` | off | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:260` | Enables AMD FidelityFX Frame Generation when FSR and the FG DLL are present. |
| `VICTORY_FSR_FG_PAIR` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/framegen.rs:669` | Internal presentation & upscaling knob read in `framegen` (`victory-gpu`). |
| `VICTORY_FSR_FG_PROBE_ORDER` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/framegen.rs:1942` | Internal presentation & upscaling knob read in `framegen` (`victory-gpu`). |
| `VICTORY_FSR_FG_SERIAL` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/framegen.rs:370` | Internal presentation & upscaling knob read in `framegen` (`victory-gpu`). |
| `VICTORY_FSR_JITTER` | unset / off | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:330` | Internal upscaling / FSR knob read in `fsr_4k` (`apps/victory`). |
| `VICTORY_FSR_MV` | unset / off | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:335` | Internal upscaling / FSR knob read in `fsr_4k` (`apps/victory`). |
| `VICTORY_FSR_OUTPUT` | unset | `stable` | No | `runtime/apps/victory/src/fsr_4k.rs:165` | Sets FSR output dimensions (e.g. `3840x2160` for Series X; not used on Series S). |
| `VICTORY_FSR_PATCH_4K` | unset | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:574` | Internal upscaling / FSR knob read in `fsr_4k` (`apps/victory`). |
| `VICTORY_FSR_PRE_EXPOSURE` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/fidelityfx.rs:444` | Internal console OS HLE knob read in `modules/fidelityfx` (`victory-hle`). |
| `VICTORY_FSR_PROVIDER` | unset / off | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:340` | Internal upscaling / FSR knob read in `fsr_4k` (`apps/victory`). |
| `VICTORY_FSR_RR` | off | `experimental` | No | `runtime/apps/victory/src/fsr_4k.rs:273` | Requests AMD FidelityFX Ray Regeneration (`unverified` runs denoiser on traced indirect light). |
| `VICTORY_FSR_SETTLE` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/fidelityfx.rs:454` | Internal console OS HLE knob read in `modules/fidelityfx` (`victory-hle`). |
| `VICTORY_FSR_SHARPEN` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/fidelityfx.rs:453` | Internal console OS HLE knob read in `modules/fidelityfx` (`victory-hle`). |
| `VICTORY_FULL_CARD_PASS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:1707` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_GAME_DIR` | unset | `stable` | No | `runtime/crates/victory-core/src/config.rs:98` | Path to the user-supplied title directory (outside the repository). |
| `VICTORY_GEOMETRY_TRACE` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/geomtrace.rs:103` | Diagnostics builds only: samples and logs draw-input geometry diagnostics. |
| `VICTORY_GEOMETRY_TRACE_DRAWS` | `1000` | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/geomtrace.rs:137` | Internal diagnostics & capture knob read in `host/geomtrace` (`victory-gpu`). |
| `VICTORY_GEOMETRY_TRACE_FRAMES` | `8` | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/geomtrace.rs:144` | Internal diagnostics & capture knob read in `host/geomtrace` (`victory-gpu`). |
| `VICTORY_GPU_LOAD_MS` | `0` | `experimental` | No | `runtime/crates/victory-gpu/src/queue.rs:942` | Internal command submission & preparation knob read in `queue` (`victory-gpu`). |
| `VICTORY_GPU_TIMING` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:3243` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_GROUP_SYNC` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:252` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_GUARD_ASK` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:3045` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_GUARD_DIFF` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:3407` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_GUARD_HOLES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:3270` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_GUARD_HOT` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:2616` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_GUARD_REST` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:2547` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_GUARD_TRACE` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/watch/guard_trace.rs:191` | Traces guard-lock acquisitions (`<delay-s>,<duration-s>,<csv-path>`). |
| `VICTORY_HEAP_PASS_ASIDE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/aside.rs:47` | Internal D3D12 translation knob read in `host/aside` (`victory-gpu`). |
| `VICTORY_HEAP_RECHECK` | on (`1`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/draw.rs:1739` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_HEAP_SPREAD` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:979` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_HEAP_SUMMARY_S` | `60` | `diagnostic` | No | `runtime/crates/victory-gpu/src/membreak.rs:764` | Internal GPU memory & shadow copies knob read in `membreak` (`victory-gpu`). |
| `VICTORY_HEAP_SYNC` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor.rs:230` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_HEAP_SYNC_ASIDE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor.rs:245` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_HEAP_SYNC_EARLY` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor.rs:257` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_HEAP_TEXTURES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:3563` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_HELD_LEVELS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:1396` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_HELPER_OWN` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:161` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_HELPERS_CARD_MARGIN` | `5` | `experimental` | No | `runtime/crates/victory-gpu/src/vram.rs:341` | Internal D3D12 translation knob read in `vram` (`victory-gpu`). |
| `VICTORY_HOLD_NAMED` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/pool.rs:181` | Holds the exact host texture pointer recorded by copy/resolve/clear/readback commands until list reset. |
| `VICTORY_HOLD_PRIORITY` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/watch.rs:4294` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_HOST_MAX_WAVE` | unset | `experimental` | No | `runtime/apps/victory/src/main.rs:337` | Internal CLI / launch knob read in `main` (`apps/victory`). |
| `VICTORY_HOST_RDNA` | unset | `experimental` | No | `runtime/apps/victory/src/translate.rs:275` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_HOST_WAVE` | unset | `experimental` | No | `runtime/apps/victory/src/main.rs:336` | Internal CLI / launch knob read in `main` (`apps/victory`). |
| `VICTORY_IMAGE_WATCH` | unset | `diagnostic` | No | `runtime/crates/victory-hle/src/image_watch.rs:51` | Internal console OS HLE knob read in `image_watch` (`victory-hle`). |
| `VICTORY_INDIRECT_BATCH` | off (launcher sets `2`) | `stable` | Yes | `runtime/crates/victory-gpu/src/draw.rs:387` | Batches indirect draw/dispatch preparation across consecutive commands. |
| `VICTORY_INDIRECT_BATCH_LATE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/draw.rs:393` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_INDIRECT_BATCH_SAFE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/draw.rs:340` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_INDIRECT_CARD_BUDGET` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:3234` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_INDIRECT_REST` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/indirect.rs:310` | Internal command submission & preparation knob read in `indirect` (`victory-gpu`). |
| `VICTORY_INDIRECT_WIDE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/indirect.rs:287` | Internal command submission & preparation knob read in `indirect` (`victory-gpu`). |
| `VICTORY_INDIRECT_WINDOW` | off (launcher sets `1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/draw.rs:320` | Reuses clamped indirect argument windows across draws. |
| `VICTORY_INPLACE` | `0` | `experimental` | No | `runtime/crates/victory-gpu/src/inplace.rs:89` | Internal GPU memory & shadow copies knob read in `inplace` (`victory-gpu`). |
| `VICTORY_INPLACE_HEAP_HELD` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/inplace.rs:143` | Keeps in-place title-memory heaps alive until the placed buffer final reference drops. |
| `VICTORY_INPLACE_MB` | `4096` | `experimental` | No | `runtime/crates/victory-gpu/src/inplace.rs:97` | Internal GPU memory & shadow copies knob read in `inplace` (`victory-gpu`). |
| `VICTORY_INPLACE_PROBE` | `0` | `experimental` | No | `runtime/crates/victory-gpu/src/inplace.rs:62` | Internal GPU memory & shadow copies knob read in `inplace` (`victory-gpu`). |
| `VICTORY_INPLACE_PROBE_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/inplace.rs:1324` | Internal GPU memory & shadow copies knob read in `inplace` (`victory-gpu`). |
| `VICTORY_JOIN_BARRIERS` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/rec.rs:24` | Internal D3D12 translation knob read in `host/rec` (`victory-gpu`). |
| `VICTORY_JOIN_COMPARES` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:4129` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_JOIN_COPIES` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:6956` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_JOIN_LISTS` | `1` | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:6026` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_JOIN_PARTS` | `1` | `stable` | Yes | `runtime/crates/victory-gpu/src/host.rs:6026` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_KEEP_CHECKED` | unset / off | `diagnostic` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:6285` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_KEEP_FREED` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:645` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_KEEP_SHOWN` | `false` | `diagnostic` | Yes | `runtime/crates/victory-gpu/src/popwatch.rs:202` | Internal write-watch / page guards knob read in `popwatch` (`victory-gpu`). |
| `VICTORY_KEEP_SNAPSHOTS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:3298` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_KEEP_SNAPSHOTS_MB` | `256` | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:3309` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_KEEP_VIEWS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:6181` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_KEYS` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/gameinput.rs:1598` | Internal input HLE knob read in `modules/gameinput` (`victory-hle`). |
| `VICTORY_KNOWN_FAST` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:129` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_KNOWN_HOLES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:2251` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_LAND` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:46` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_ANYTIME` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:1265` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_BESIDE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:62` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_CHECK` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/land.rs:871` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_ECHO` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:2572` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_LAND_MASK` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:162` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_ON_SUBMIT` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:6265` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_LAND_SKIP` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:69` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_TAKEN` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:1308` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LAND_THREADS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:54` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_LANE_CORE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/cores.rs:169` | Internal D3D12 translation knob read in `cores` (`victory-gpu`). |
| `VICTORY_LATE_REFRESH_TRACE` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/late_refresh.rs:66` | Internal D3D12 translation knob read in `late_refresh` (`victory-gpu`). |
| `VICTORY_LATE_WAIT` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:4686` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_LATE_WAIT_LISTS` | `256` | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:5421` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_LATE_WAIT_WRITES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:5431` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_LATE_WAITS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/frame.rs:178` | Internal presentation & upscaling knob read in `frame` (`victory-gpu`). |
| `VICTORY_LAZY_PRELUDE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:2632` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_LAZY_TEXTURES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:1919` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_LDS_FLAGS` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:1186` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_LENT_HEAP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor.rs:902` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_LEVELS_MIN_KB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/tiles.rs:120` | Internal GPU memory & shadow copies knob read in `tiles` (`victory-gpu`). |
| `VICTORY_LEVELS_ON_DEMAND` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/tiles.rs:81` | Internal GPU memory & shadow copies knob read in `tiles` (`victory-gpu`). |
| `VICTORY_LIBRARY_CALM` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/library.rs:695` | Internal pipeline & shader cache knob read in `pipeline/library` (`victory-gpu`). |
| `VICTORY_LIBRARY_HANDLE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/library.rs:97` | Internal pipeline & shader cache knob read in `pipeline/library` (`victory-gpu`). |
| `VICTORY_LIBRARY_LOCK` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/library.rs:478` | Internal pipeline & shader cache knob read in `pipeline/library` (`victory-gpu`). |
| `VICTORY_LIBRARY_MAP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/library.rs:88` | Internal pipeline & shader cache knob read in `pipeline/library` (`victory-gpu`). |
| `VICTORY_LIBRARY_TRIM` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/library.rs:421` | Internal pipeline & shader cache knob read in `pipeline/library` (`victory-gpu`). |
| `VICTORY_LIGHT_PROBE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/lightprobe.rs:74` | Internal ambient lighting knob read in `lightprobe` (`victory-gpu`). |
| `VICTORY_LIGHT_PROBE_LUX` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/lightprobe.rs:49` | Internal ambient lighting knob read in `lightprobe` (`victory-gpu`). |
| `VICTORY_LIGHT_REFRESH` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:1675` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_LIST_BUDGET_POOL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:2405` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_LIST_FOLD` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/fold.rs:34` | Folds per-copy refresh steps at command-list close (standalone gameplay A/B showed no net frame-time gain). |
| `VICTORY_LIST_IDLE_MOST` | `192` | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:342` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_LIST_LAZY_HOST` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:418` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_LIST_POOL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:440` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_LIST_SLOTS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:6580` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_LIST_VIEWS` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:8771` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_LOCK_SECTIONS` | off (`0`) | `stable` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:2463` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_LOG` | unset (`info`/`warn`) | `diagnostic` | No | `runtime/crates/victory-core/src/logging.rs:29` | Tracing log filter directive (same syntax as `RUST_LOG`). |
| `VICTORY_LOOPS_WAVE` | unset | `stable` | No | `runtime/crates/victory-shader/src/emit/mod.rs:809` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_MAP_LEAN` | on (`1`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:1621` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_MAP_RANGES` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/watch.rs:4000` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_MAP_THREADS` | unset / off | `stable` | Yes | `runtime/crates/victory-hle/src/modules/xmem.rs:2080` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_MAPPED_BY_PAGE` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:2378` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_MAPPED_BY_VIEWS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:2368` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_MEM_BUDGET` | `off` (launcher sets `auto`) | `stable` | No | `runtime/crates/victory-gpu/src/residency.rs:283` | Dynamic RAM, commit and VRAM residency budgets (`auto`, `off`, or `<GiB>`). |
| `VICTORY_MEM_CENSUS_S` | `0` (off) | `diagnostic` | No | `runtime/crates/victory-gpu/src/membreak.rs:1258` | Interval in seconds for full `QueryWorkingSetEx` address-space census walks (off by default: stalls 450-600 ms per walk). |
| `VICTORY_MEM_LINE_S` | `10` s | `diagnostic` | No | `runtime/crates/victory-gpu/src/membreak.rs:1253` | Interval in seconds for `memory breakdown` and `memory split` log lines (`0` disables). |
| `VICTORY_MEMORY_CARD_MB` | `4096` | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:8056` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_MEMORY_CATEGORIES` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/copystat.rs:624` | Internal diagnostics & capture knob read in `copystat` (`victory-gpu`). |
| `VICTORY_MEMORY_DUMP` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/memory.rs:2828` | Internal GPU memory & shadow copies knob read in `memory` (`victory-gpu`). |
| `VICTORY_MEMORY_MAP` | `60` | `diagnostic` | No | `runtime/crates/victory-gpu/src/copystat.rs:615` | Internal diagnostics & capture knob read in `copystat` (`victory-gpu`). |
| `VICTORY_MERGE_REFRESHES` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:4599` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_MESH_OUTPUT_STRICT` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:5379` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_MESH_TEST` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/draw.rs:830` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_METER_THREAD` | unset | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:14334` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_MOUSE_INVERT_Y` | unset | `stable` | No | `runtime/crates/victory-hle/src/modules/gameinput.rs:165` | Internal input HLE knob read in `modules/gameinput` (`victory-hle`). |
| `VICTORY_MOUSE_SENS` | unset | `stable` | No | `runtime/crates/victory-hle/src/modules/gameinput.rs:152` | Internal input HLE knob read in `modules/gameinput` (`victory-hle`). |
| `VICTORY_NEUTRAL_ALPHA` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:535` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_NO_CACHE_ZEROS` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/prebuild_v2.rs:68` | Prevents transient remap/unmap zero-reads in `copy_mapped` from being stamped fresh in shadow page tables using exact per-worker tracking (narrowly scoped standalone correctness fix; also implied by `VICTORY_PREBUILD_V2=1`; unmeasured on Windows GPU hardware). |
| `VICTORY_NUMBERS_WAIT_LISTS` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:1060` | Holds address-directory slots until earlier-reset title command lists execute, reset or release. |
| `VICTORY_ONE_PAD` | on (`1`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/gameinput.rs:340` | Internal input HLE knob read in `modules/gameinput` (`victory-hle`). |
| `VICTORY_OPEN_ONE_VIEW` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:2525` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_OUTPUT` | unset | `stable` | No | `runtime/crates/victory-loader/src/resolution.rs:49` | Internal native loader knob read in `resolution` (`victory-loader`). |
| `VICTORY_OWN_STORE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/own.rs:40` | Internal D3D12 translation knob read in `own` (`victory-gpu`). |
| `VICTORY_PAGE_MAP_ORDER` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/queue.rs:482` | Internal command submission & preparation knob read in `queue` (`victory-gpu`). |
| `VICTORY_PAGE_PARTS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:62` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_PAGE_WRITES` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:3677` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_PAIRS` | unset | `experimental` | No | `runtime/apps/victory/src/translate.rs:288` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_PANEL` | off (launcher enables `1`) | `stable` | No | `runtime/crates/victory-gpu/src/host/panel.rs:81` | Shows the in-game status overlay (toggled with F3). |
| `VICTORY_PARTIAL_NOTICE` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:1391` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_PARTIAL_WRITTEN` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/texture.rs:162` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_PASS_SHOWN_ONLY` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/draw.rs:1025` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_PATCH_CLZERO` | on (`1`) | `experimental` | No | `runtime/crates/victory-loader/src/console_insn.rs:76` | Internal native loader knob read in `console_insn` (`victory-loader`). |
| `VICTORY_PATCH_WAITS` | on (`1`) | `experimental` | No | `runtime/crates/victory-loader/src/console_insn.rs:57` | Internal native loader knob read in `console_insn` (`victory-loader`). |
| `VICTORY_PICKED_MB` | `32` | `experimental` | No | `runtime/crates/victory-gpu/src/picked.rs:97` | Internal D3D12 translation knob read in `picked` (`victory-gpu`). |
| `VICTORY_PICKED_WRITES` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/picked.rs:69` | Internal D3D12 translation knob read in `picked` (`victory-gpu`). |
| `VICTORY_PIPELINE_BOOK` | off (launcher enables `1`) | `stable` | No | `runtime/crates/victory-gpu/src/pipeline/known.rs:50` | Records newly observed pipeline states so subsequent pre-builds can compile them. |
| `VICTORY_PIPELINE_LOWEST` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:1059` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PIPELINE_METHODS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/unwritten.rs:78` | Internal pipeline & shader cache knob read in `pipeline/unwritten` (`victory-gpu`). |
| `VICTORY_PIPELINE_METHODS_SAVE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/unwritten.rs:182` | Internal pipeline & shader cache knob read in `pipeline/unwritten` (`victory-gpu`). |
| `VICTORY_PIPELINE_METHODS_SAVE_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/unwritten.rs:183` | Internal pipeline & shader cache knob read in `pipeline/unwritten` (`victory-gpu`). |
| `VICTORY_PIPELINE_METHODS_TRACE` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/pipeline/unwritten.rs:100` | Internal pipeline & shader cache knob read in `pipeline/unwritten` (`victory-gpu`). |
| `VICTORY_PIPELINE_PANIC_CATCH` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:261` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PIPELINE_SLOW` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:896` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PIPELINE_WAIT_MS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:641` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PIPELINE_WAIT_ONCE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:777` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PIPELINE_WAIT_SHARED` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:763` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PIPELINE_WORKERS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:1028` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_PLACE_COPY_STATES` | on (`1`) | `diagnostic` | Yes | `runtime/crates/victory-gpu/src/host/place.rs:259` | Internal D3D12 translation knob read in `host/place` (`victory-gpu`). |
| `VICTORY_PLACED_FILLER` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:5625` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_PLACED_LET_GO` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:5577` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_PLACED_ORDER` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/card_steps.rs:99` | Internal D3D12 translation knob read in `host/card_steps` (`victory-gpu`). |
| `VICTORY_PLACED_READERS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host/place.rs:119` | Internal D3D12 translation knob read in `host/place` (`victory-gpu`). |
| `VICTORY_PLANES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/compose.rs:50` | Internal presentation & upscaling knob read in `compose` (`victory-gpu`). |
| `VICTORY_POKE` | unset | `diagnostic` | No | `runtime/apps/victory/src/run.rs:597` | Internal CLI / launch knob read in `run` (`apps/victory`). |
| `VICTORY_POOL_PACK` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pool.rs:710` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_POOL_REST_FENCE` | unset | `stable` | No | `runtime/crates/victory-gpu/src/pool.rs:175` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_POOL_SMALL` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/pool.rs:1062` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_POOL_TRIM_S` | `30` | `diagnostic` | No | `runtime/crates/victory-gpu/src/membreak.rs:331` | Internal GPU memory & shadow copies knob read in `membreak` (`victory-gpu`). |
| `VICTORY_POP_ALL` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/popwatch.rs:314` | Internal write-watch / page guards knob read in `popwatch` (`victory-gpu`). |
| `VICTORY_POP_FOLDER` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/popwatch.rs:295` | Internal write-watch / page guards knob read in `popwatch` (`victory-gpu`). |
| `VICTORY_POP_WATCH` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/popwatch.rs:46` | Internal write-watch / page guards knob read in `popwatch` (`victory-gpu`). |
| `VICTORY_PORT_CBV` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/shader.rs:218` | Internal shader translation knob read in `emit/shader` (`victory-shader`). |
| `VICTORY_PORT_CBV_PLACE` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/port_cbv.rs:46` | Internal experimental renderer patch knob read in `port_cbv` (`victory-gpu`). |
| `VICTORY_PORT_CONSTANTS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/port.rs:78` | Internal experimental renderer patch knob read in `port` (`victory-gpu`). |
| `VICTORY_PORT_DESCRIPTORS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/port_descriptors.rs:44` | Internal descriptor publication knob read in `port_descriptors` (`victory-gpu`). |
| `VICTORY_PORT_DESCRIPTORS_CHECK` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/port_descriptors.rs:238` | Internal descriptor publication knob read in `port_descriptors` (`victory-gpu`). |
| `VICTORY_PORT_DESCRIPTORS_EVERY` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/port_descriptors.rs:231` | Internal descriptor publication knob read in `port_descriptors` (`victory-gpu`). |
| `VICTORY_PORT_GUARD` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:1715` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_PORT_GUARD_PLAN` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:1741` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_PORT_JOURNAL` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/port_journal.rs:131` | Internal experimental renderer patch knob read in `port_journal` (`victory-gpu`). |
| `VICTORY_PREBUILD_V2` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/prebuild_v2.rs:48` | Startup-only Prebuilding Architecture v2 (`victory-prebuild`): canonical 4 MiB loose segments & cross-segment spans, compact persistent recording retention with adaptive eviction & rematerialization, submission-ordered coherence, transient-zero read protection, and stall-free concurrent replay for immutable lists (unmeasured on Windows GPU hardware). |
| `VICTORY_PREBUILT_ONLY` | off (launcher enables `1`) | `stable` | No | `runtime/crates/victory-gpu/src/prebuilt.rs:96` | Prevents runtime shader translation/compilation during gameplay; relies on pre-built store. |
| `VICTORY_PREP_PIPELINE` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/prep_pipeline.rs:16` | Parallelizes large refresh fronts (textures + buffers) on helper threads and folds close-time plans (synthetic probe verified, unmeasured in gameplay). |
| `VICTORY_PRESENT_THREAD` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:14340` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_PROCESS_PRIORITY` | unset | `experimental` | No | `runtime/crates/victory-hle/src/runtime.rs:284` | Internal console OS HLE knob read in `runtime` (`victory-hle`). |
| `VICTORY_PROFILE` | unset | `diagnostic` | No | `runtime/crates/victory-loader/src/profile.rs:107` | Internal native loader knob read in `profile` (`victory-loader`). |
| `VICTORY_QUEUE_WAIT` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/queue.rs:75` | Internal command submission & preparation knob read in `queue` (`victory-gpu`). |
| `VICTORY_QUICK_FIND` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:7410` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_QUICK_MIRROR` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:6768` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_RAW_SIZE_HANDLE` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:1624` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_RAW_TWIN_LISTED` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:8737` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_RAW_VIEWS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:2242` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_RDNA` | unset / off | `stable` | No | `launcher/src/profile.rs:1244` | Internal launcher profile knob read in `profile` (`launcher`). |
| `VICTORY_RDNA_FLOAT` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:315` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_READ_BACK` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:2233` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_READ_BACK_POOL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:3669` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_READ_BACK_SPARE_MB` | `64` | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:3680` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_READY_ONCE` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/draw.rs:6432` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_REAPER` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:1520` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_RECHECK_ALIASED` | `0` | `diagnostic` | Yes | `runtime/crates/victory-gpu/src/draw.rs:1544` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_RECHECK_SOON` | on (`1`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/draw.rs:212` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_RECORD` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/replay/record.rs:61` | Internal diagnostics & capture knob read in `replay/record` (`victory-gpu`). |
| `VICTORY_RECORD_ALWAYS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/replay/record.rs:67` | Internal diagnostics & capture knob read in `replay/record` (`victory-gpu`). |
| `VICTORY_RECORD_AT` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/replay/record.rs:62` | Internal diagnostics & capture knob read in `replay/record` (`victory-gpu`). |
| `VICTORY_RECORD_FRAMES` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/replay/record.rs:63` | Internal diagnostics & capture knob read in `replay/record` (`victory-gpu`). |
| `VICTORY_REFRESH_AHEAD` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:12765` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_REFRESH_AVX2` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:2703` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_REFRESH_CHECK` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/shadow.rs:5870` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_REFRESH_FRONT` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:12784` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_REGRESSION_PNG` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/compose.rs:373` | Internal presentation & upscaling knob read in `compose` (`victory-gpu`). |
| `VICTORY_RELAUNCHED_FROM` | unset / off | `experimental` | No | `runtime/crates/victory-hle/src/modules/lifecycle.rs:361` | Internal console OS HLE knob read in `modules/lifecycle` (`victory-hle`). |
| `VICTORY_RELAY` | off (launcher sets `2`) | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:4786` | Configures background relay readback / fence-completion threads. |
| `VICTORY_RELAY_COALESCE` | on (`1`) | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:4812` | Coalesces adjacent relay readback copies from the same buffer into one command. |
| `VICTORY_RELAY_COPY` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:4807` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_RELAY_EARLY` | unset | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:4871` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_RELEASE_LEAVE_ONCE` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/object.rs:392` | Removes deferred-release resources from lookup tables once at release rather than repeating table write-locks at free. |
| `VICTORY_REMAP_SLOW_MS` | `0` | `diagnostic` | No | `runtime/crates/victory-gpu/src/stall.rs:291` | Internal diagnostics & capture knob read in `stall` (`victory-gpu`). |
| `VICTORY_RENDER_SCALE` | unset | `experimental` | No | `runtime/crates/victory-loader/src/resolution.rs:69` | Internal native loader knob read in `resolution` (`victory-loader`). |
| `VICTORY_REPLAY_GBV` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/replay/play.rs:3461` | Internal diagnostics & capture knob read in `replay/play` (`victory-gpu`). |
| `VICTORY_REPLAY_PEEK` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/replay/play/diverge.rs:975` | Internal diagnostics & capture knob read in `replay/play/diverge` (`victory-gpu`). |
| `VICTORY_RESIDENCY` | off | `stable` | No | `runtime/crates/victory-gpu/src/residency.rs:284` | Enables fixed 32 GiB residency budget profile when `VICTORY_MEM_BUDGET` is off. |
| `VICTORY_RESIDENCY_LIMITED` | off | `stable` | No | `runtime/crates/victory-gpu/src/residency.rs:285` | Forces limited-RAM residency thresholds alongside `VICTORY_RESIDENCY=1`. |
| `VICTORY_RESIDENT_BATCH` | unset | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:353` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_RETIRE_AUDIT` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/audit.rs:51` | Diagnostics builds only: verifies command lists hold references to every raw texture pointer they record. |
| `VICTORY_RETIRE_BY_OWNER` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/host.rs:1319` | Retires host GPU resources by command-list and recording ownership rather than fixed delay alone. |
| `VICTORY_RETIRE_ROOT_TAILS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:4004` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_REUPLOAD_WHEN_FULL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:1732` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_RIPE_BLOCKS` | `12` | `experimental` | No | `runtime/crates/victory-gpu/src/pool.rs:246` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_ROOT_SRV_DIRECT` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/host.rs:355` | Internal pipeline & shader cache knob read in `pipeline/host` (`victory-gpu`). |
| `VICTORY_ROOT_UAV_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:3135` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_ROOT_VIEW_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:1820` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_RR_TRACE` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/rr_observe.rs:266` | Internal experimental ray tracing knob read in `rr_observe` (`victory-gpu`). |
| `VICTORY_RR_TRACE_SHADERS` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/rr_observe.rs:294` | Internal experimental ray tracing knob read in `rr_observe` (`victory-gpu`). |
| `VICTORY_SAFE_COPY` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/safecopy.rs:383` | Internal D3D12 translation knob read in `safecopy` (`victory-gpu`). |
| `VICTORY_SAME_RECORDS` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/titlewrite.rs:185` | Internal D3D12 translation knob read in `titlewrite` (`victory-gpu`). |
| `VICTORY_SAME_VIEW_PUBLISH` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/draw.rs:1724` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_SCISSOR_TEST` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/draw.rs:821` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_SCRATCH_CARD` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:3421` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_SCRATCH_POOL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:3364` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_SCREEN_WAIT_MS` | `10_000` | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:655` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_SECTION_MB` | unset / off | `experimental` | Yes | `runtime/crates/victory-hle/src/modules/xmem.rs:1101` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_SECTION_SPLIT_MB` | unset / off | `experimental` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:1101` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_SECTION_WINDOW` | on (`1`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:442` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_SEND_BAR` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/send.rs:259` | Internal D3D12 translation knob read in `host/send` (`victory-gpu`). |
| `VICTORY_SEND_CHANGED` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:2615` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_SEND_OWN` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:562` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_SHADER_CENSUS` | unset | `diagnostic` | No | `runtime/crates/victory-shader/src/emit/bitcode/census.rs:63` | Internal shader translation knob read in `emit/bitcode/census` (`victory-shader`). |
| `VICTORY_SHADER_FRESH` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shader_cache.rs:58` | Internal pipeline & shader cache knob read in `shader_cache` (`victory-gpu`). |
| `VICTORY_SHADER_KEY` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/shader_cache.rs:51` | Internal pipeline & shader cache knob read in `shader_cache` (`victory-gpu`). |
| `VICTORY_SHADER_LOOP_LIMIT` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:149` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_SHADER_OPT` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:295` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_SHADER_SAVE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline.rs:210` | Internal pipeline & shader cache knob read in `pipeline` (`victory-gpu`). |
| `VICTORY_SHARED_ALLOCATORS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/cmdalloc.rs:43` | Internal command submission & preparation knob read in `host/cmdalloc` (`victory-gpu`). |
| `VICTORY_SHARED_BUDGET_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:8854` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_SHARED_DESCRIPTOR_READERS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host/descriptor_fence.rs:16` | Internal descriptor publication knob read in `host/descriptor_fence` (`victory-gpu`). |
| `VICTORY_SHARED_LINE_PCT` | `90` | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:8795` | Triggers idle window shedding when DXGI shared memory exceeds this percentage of budget (`0` disables). |
| `VICTORY_SHED_BEFORE_UNLOCK` | on (`1`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:2698` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_SHOW_AFTER` | unset | `stable` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:417` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_SHOW_NEW_LATER` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:433` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_SIZE_COPY_LATE` | off | `experimental` | Yes | `runtime/crates/victory-gpu/src/memory.rs:1600` | Defers CPU copies out of BVH compacted-size slots until GPU completion to prevent early reads. |
| `VICTORY_SKIP_CPU_CHECK` | unset / off | `diagnostic` | No | `runtime/apps/victory/src/run.rs:12` | Internal CLI / launch knob read in `run` (`apps/victory`). |
| `VICTORY_SKIP_INTRO` | off (`0`) | `stable` | No | `runtime/apps/victory/src/run.rs:66` | Internal CLI / launch knob read in `run` (`apps/victory`). |
| `VICTORY_SKIP_PIPELINES` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/drops.rs:82` | Internal D3D12 translation knob read in `drops` (`victory-gpu`). |
| `VICTORY_SLOT_CHECK` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/book.rs:86` | Internal diagnostics & capture knob read in `book` (`victory-gpu`). |
| `VICTORY_SLOT_HOLDS` | on (`1`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:4266` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_SNAPSHOT_POOL` | `1024` | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:1744` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_SNAPSHOT_POOL_MB` | `128` | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:1759` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_SOURCE_RETRY` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:13842` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_SPANS_NESTED` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:863` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_SPANS_QUICK` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:286` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_SPARES_BY_COMMIT` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/commit.rs:204` | Internal D3D12 translation knob read in `commit` (`victory-gpu`). |
| `VICTORY_SPIKE_MS` | auto | `diagnostic` | No | `runtime/crates/victory-gpu/src/spikes.rs:621` | Fixed millisecond threshold for spike recording instead of the rolling median. |
| `VICTORY_SPIKES` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/spikes.rs:300` | Enables frame-spike recording and attribution. |
| `VICTORY_SPLIT_WAITS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/queue.rs:94` | Internal command submission & preparation knob read in `queue` (`victory-gpu`). |
| `VICTORY_STACKS` | unset | `experimental` | No | `runtime/crates/victory-loader/src/stacks.rs:27` | Internal native loader knob read in `stacks` (`victory-loader`). |
| `VICTORY_STAGING_SPARES` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pool.rs:120` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_STALE_DRAWS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/staledraws.rs:447` | Diagnostics builds only: detects draws whose GPU-visible vertex/index data differs from title memory. |
| `VICTORY_STALE_TEXTURES` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:1335` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_STALL_MS` | `2000` | `diagnostic` | No | `runtime/crates/victory-gpu/src/stall.rs:112` | Internal diagnostics & capture knob read in `stall` (`victory-gpu`). |
| `VICTORY_STORE_BESIDE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/titlewrite.rs:78` | Internal D3D12 translation knob read in `titlewrite` (`victory-gpu`). |
| `VICTORY_STREAM_NOTICE` | on (`1`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:918` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_STREAM_PRIORITY` | on (`1`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/xmem.rs:1635` | Internal virtual memory HLE knob read in `modules/xmem` (`victory-hle`). |
| `VICTORY_STREAMED_SLOTS` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:3709` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_STREAMLINE_DIR` | unset | `stable` | No | `runtime/crates/victory-gpu/src/streamline.rs:124` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_STREAMLINE_LOG` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/streamline.rs:128` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_STREAMLINE_PRESENT` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/streamline.rs:130` | Internal presentation & upscaling knob read in `streamline` (`victory-gpu`). |
| `VICTORY_STRICT_JOINS` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:13601` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_SUBMIT_DEPTH` | `64` | `experimental` | No | `runtime/crates/victory-gpu/src/queue/behind.rs:951` | Internal command submission & preparation knob read in `queue/behind` (`victory-gpu`). |
| `VICTORY_SUBMIT_FRAMES` | `1` | `experimental` | No | `runtime/crates/victory-gpu/src/queue/behind.rs:959` | Internal command submission & preparation knob read in `queue/behind` (`victory-gpu`). |
| `VICTORY_SUBMIT_TAKE` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/submit_take.rs:70` | Mode `2` (audit-only) counts vertex/index pages written by the title after submission. Mode `1` is unreviewed and unsafe — do not enable. |
| `VICTORY_SWEEP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:888` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_SWEEP_LAPSE_MS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:1075` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_SWEEP_PER_HEAP` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:993` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_SWEEP_SLICES` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/resource.rs:3552` | Spreads texture sweep scans across per-frame slices (1,024-8,192 textures) instead of 1 s whole-table walks. |
| `VICTORY_SWEEP_WATCH` | on (`1`) | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:977` | Runs periodic quiet-pause sweeps when submissions stop for 2 seconds. |
| `VICTORY_SYNC_FINE` | unset | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor.rs:754` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_SYNC_IN_PLACE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor.rs:722` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_TABLED_TEXTURES` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:1573` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_TAKE_ONCE` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/take_once.rs:49` | Skips re-taking stale pages copied after submit (`2` audit; kept off after audit showed only 2% spare pages with 5% differing). |
| `VICTORY_TAKE_PARTS` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/watch.rs:1636` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_TEST_TITLES` | unset / off | `diagnostic` | No | `runtime/crates/victory-core/src/config.rs:85` | Internal core runtime config/logging knob read in `config` (`victory-core`). |
| `VICTORY_TEXBACK_BRIEF` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texback.rs:280` | Internal texture streaming knob read in `texback` (`victory-gpu`). |
| `VICTORY_TEXTURE_AWAY_MS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:3133` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_TEXTURE_BACK` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/texback.rs:35` | Internal texture streaming knob read in `texback` (`victory-gpu`). |
| `VICTORY_TEXTURE_BUDGET_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2225` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_CATCHUP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:3693` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_TEXTURE_COPY` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:511` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_FILL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:447` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_GUARD` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:1706` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_HOST_WRITTEN_UNQUEUED` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:1937` | Skips queueing host-written textures (RTV/DSV/UAV) into the index-picked title-texture pass (synthetic fixture verified, unmeasured in gameplay). |
| `VICTORY_TEXTURE_HOT` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:187` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_KEEP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:291` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_TEXTURE_LOOK_MS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:6778` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_TEXTURE_MAX` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:1426` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_MIP_TAIL` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2943` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_MIP_TAIL_IDLE_S` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2985` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_MIP_TAIL_MB` | unset / off | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2967` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_NO_WAIT` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/texture.rs:429` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_ONCE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:763` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_PASS_MS` | `0` (unbounded) | `experimental` | Yes | `runtime/crates/victory-gpu/src/draw.rs:1288` | Caps per-frame index-picked texture pass budget in ms (tested at `10`; no P99 gain and up to 435 ms texture delay). |
| `VICTORY_TEXTURE_POOL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/pool.rs:229` | Internal GPU memory & shadow copies knob read in `pool` (`victory-gpu`). |
| `VICTORY_TEXTURE_RECHECK_METRICS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/draw.rs:1523` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_TEXTURE_ROOM_PERCENT` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2322` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_SAME` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/texture.rs:2206` | Internal texture streaming knob read in `texture` (`victory-gpu`). |
| `VICTORY_TEXTURE_STAGE_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:3572` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_TEXTURE_STAGE_MS` | `250` | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:3687` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_TEXTURE_STORE` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/texstore.rs:92` | Internal texture streaming knob read in `texstore` (`victory-gpu`). |
| `VICTORY_TEXTURE_SWEEP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/resource.rs:2578` | Internal D3D12 translation knob read in `resource` (`victory-gpu`). |
| `VICTORY_TEXTURE_SWEEP_MB` | `0` | `experimental` | Yes | `runtime/crates/victory-gpu/src/descriptor/host.rs:1199` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_TEXTURE_ZERO_REUSE` | on (`1`) | `stable` | No | `runtime/crates/victory-gpu/src/texture.rs:1297` | Shares one immutable zero buffer for texture zero-fills up to 4 MiB. |
| `VICTORY_THIN` | off (launcher enables `1`) | `stable` | No | `runtime/crates/victory-gpu/src/list/thin.rs:86` | Records lightweight command lists on title threads and translates them on worker threads. |
| `VICTORY_THIN_THREADS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/list/thin.rs:533` | Internal command submission & preparation knob read in `list/thin` (`victory-gpu`). |
| `VICTORY_THREAD_DIMENSIONS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:6219` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_TILES_BY_RESOURCE` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/tiles.rs:642` | Ties tiled-texture pool returns to the host texture final reference (with `VICTORY_LEVELS_ON_DEMAND=1`). |
| `VICTORY_TIMELINE` | off | `diagnostic` | No | `runtime/crates/victory-gpu/src/timeline/record.rs:467` | Records submission and synchronization timeline events. |
| `VICTORY_TIMELINE_AT` | `60.0` | `diagnostic` | No | `runtime/crates/victory-gpu/src/timeline/record.rs:473` | Internal diagnostics & capture knob read in `timeline/record` (`victory-gpu`). |
| `VICTORY_TIMELINE_FRAMES` | unset / off | `diagnostic` | No | `runtime/crates/victory-gpu/src/timeline/record.rs:474` | Internal diagnostics & capture knob read in `timeline/record` (`victory-gpu`). |
| `VICTORY_TIMER_LOG` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/frame.rs:251` | Internal presentation & upscaling knob read in `frame` (`victory-gpu`). |
| `VICTORY_TITLE_AFFINITY` | `keep` | `experimental` | Yes | `runtime/crates/victory-gpu/src/queue.rs:1172` | Controls how title thread-affinity calls are handled (`keep`, `free`, `spread`). |
| `VICTORY_TITLE_FPS` | unset | `experimental` | No | `runtime/apps/victory/src/run.rs:417` | Internal CLI / launch knob read in `run` (`apps/victory`). |
| `VICTORY_TITLE_PRIORITIES` | unset | `stable` | No | `runtime/crates/victory-hle/src/modules/kernel.rs:434` | Internal console OS HLE knob read in `modules/kernel` (`victory-hle`). |
| `VICTORY_TITLE_TRIM` | off | `experimental` | No | `runtime/crates/victory-gpu/src/membreak.rs:271` | Unlocks uploaded title texture pages from the working set (`1` always, `pressure` under memory pressure). |
| `VICTORY_TITLE_TRIM_AFTER_S` | `20` | `diagnostic` | No | `runtime/crates/victory-gpu/src/membreak.rs:278` | Internal GPU memory & shadow copies knob read in `membreak` (`victory-gpu`). |
| `VICTORY_TRAIL` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:1669` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_TRANSLATE_ONLY` | unset | `experimental` | No | `runtime/apps/victory/src/translate.rs:522` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_UAV_KEEP` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:2635` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_UAV_TWINS` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/list.rs:1345` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_UNDER_FUSED` | on (`1`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:2781` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_UNDER_IN_ASK` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host.rs:5974` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_UNDER_PARTS` | unset | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:3504` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_UNDER_THREADS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:1126` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_UNDER_WIDE` | on (`1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:2852` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_UNDER_WORDS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host/send.rs:60` | Internal D3D12 translation knob read in `host/send` (`victory-gpu`). |
| `VICTORY_UNWATCHED_FRAMES` | `1` | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:2086` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_UNWIND_CHECKS` | unset | `diagnostic` | No | `runtime/crates/victory-loader/src/crash.rs:715` | Internal native loader knob read in `crash` (`victory-loader`). |
| `VICTORY_UP_QUEUE` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/upq.rs:37` | Internal D3D12 translation knob read in `host/upq` (`victory-gpu`). |
| `VICTORY_UPCOPY_CHECK` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/host/upcheck.rs:33` | Internal D3D12 translation knob read in `host/upcheck` (`victory-gpu`). |
| `VICTORY_UPLOAD_AHEAD` | off (launcher sets `1`) | `stable` | Yes | `runtime/crates/victory-gpu/src/popwatch.rs:203` | Uploads detiled textures asynchronously on a dedicated D3D12 copy queue. |
| `VICTORY_UPLOAD_LOW` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/upload.rs:42` | Internal D3D12 translation knob read in `upload` (`victory-gpu`). |
| `VICTORY_UPLOAD_POOL` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/host/uppool.rs:188` | Internal GPU memory & shadow copies knob read in `host/uppool` (`victory-gpu`). |
| `VICTORY_UPLOAD_POOL_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host/uppool.rs:200` | Internal GPU memory & shadow copies knob read in `host/uppool` (`victory-gpu`). |
| `VICTORY_UPSCALER` | unset | `experimental` | No | `runtime/crates/victory-loader/src/resolution.rs:94` | Internal native loader knob read in `resolution` (`victory-loader`). |
| `VICTORY_VALUE_EXACT` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:6145` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_VIEW_BYTES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:2072` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_VIEW_COPY` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:4944` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_VIEW_EXTENT` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor/host.rs:5189` | Internal descriptor publication knob read in `descriptor/host` (`victory-gpu`). |
| `VICTORY_VIEW_GUARD` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/watch.rs:3317` | Internal write-watch / page guards knob read in `watch` (`victory-gpu`). |
| `VICTORY_VIEW_INLINE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/descriptor.rs:1228` | Internal descriptor publication knob read in `descriptor` (`victory-gpu`). |
| `VICTORY_VIEW_LIMIT` | unset | `experimental` | No | `runtime/apps/victory/src/main.rs:332` | Internal CLI / launch knob read in `main` (`apps/victory`). |
| `VICTORY_VIEW_THREADS` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/land.rs:1141` | Internal D3D12 translation knob read in `land` (`victory-gpu`). |
| `VICTORY_VRAM_GROW` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/vram.rs:190` | Internal D3D12 translation knob read in `vram` (`victory-gpu`). |
| `VICTORY_VRAM_HONEST` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/vram.rs:197` | Internal D3D12 translation knob read in `vram` (`victory-gpu`). |
| `VICTORY_VRR` | off | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:15642` | Presents with DXGI tearing flag (`interval 0`) where supported (without VSync). |
| `VICTORY_VSYNC` | off | `stable` | No | `runtime/crates/victory-gpu/src/host.rs:15641` | Presents at swap-chain sync interval 1 when set to `1`. |
| `VICTORY_WAIT_ASK` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/list.rs:3110` | Internal command submission & preparation knob read in `list` (`victory-gpu`). |
| `VICTORY_WAIT_FORCE` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/queue.rs:123` | Internal command submission & preparation knob read in `queue` (`victory-gpu`). |
| `VICTORY_WAIT_RESIDENT` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:332` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_WALLS_TRACE` | unset | `diagnostic` | No | `runtime/crates/victory-gpu/src/host.rs:7020` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_WARM_BAD` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/pipeline/known.rs:271` | Internal pipeline & shader cache knob read in `pipeline/known` (`victory-gpu`). |
| `VICTORY_WARM_SECONDS` | unset | `experimental` | No | `runtime/apps/victory/src/translate.rs:185` | Internal offline shader translation knob read in `translate` (`apps/victory`). |
| `VICTORY_WARP` | unset | `diagnostic` | No | `runtime/crates/victory-shader/src/emit/host.rs:173` | Internal shader translation knob read in `emit/host` (`victory-shader`). |
| `VICTORY_WATCH` | unset | `diagnostic` | No | `runtime/apps/victory/src/run.rs:526` | Internal CLI / launch knob read in `run` (`apps/victory`). |
| `VICTORY_WATER_LIGHT` | unset | `stable` | No | `runtime/crates/victory-gpu/src/pipeline/make.rs:78` | Internal pipeline & shader cache knob read in `pipeline/make` (`victory-gpu`). |
| `VICTORY_WAVE_DEEP_SKIPS` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:627` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_WAVE_DUMP` | unset | `diagnostic` | No | `runtime/crates/victory-shader/src/emit/lower.rs:1444` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_WAVE_LOCAL` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:573` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_WAVE_OWN_BITS` | on (`1`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/lower.rs:1565` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_WAVE_SIZE` | unset | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:196` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_WAVE_WHY` | unset | `diagnostic` | No | `runtime/crates/victory-shader/src/emit/lower.rs:2041` | Internal shader translation knob read in `emit/lower` (`victory-shader`). |
| `VICTORY_WAVE_WIDE` | off (`0`) | `experimental` | No | `runtime/crates/victory-shader/src/emit/mod.rs:617` | Internal shader translation knob read in `emit/mod` (`victory-shader`). |
| `VICTORY_WC_KEEP_STORES` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/wc.rs:131` | Internal GPU memory & shadow copies knob read in `wc` (`victory-gpu`). |
| `VICTORY_WC_NO_BACK` | unset / off | `experimental` | Yes | `runtime/crates/victory-gpu/src/wc.rs:84` | Internal GPU memory & shadow copies knob read in `wc` (`victory-gpu`). |
| `VICTORY_WC_NO_BACK_MIN_KB` | `1024` | `experimental` | No | `runtime/crates/victory-gpu/src/wc.rs:119` | Internal GPU memory & shadow copies knob read in `wc` (`victory-gpu`). |
| `VICTORY_WC_STATS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/wc.rs:98` | Internal GPU memory & shadow copies knob read in `wc` (`victory-gpu`). |
| `VICTORY_WIDE_BACK` | on (`1`) | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:1927` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_WIDE_FILLS` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:13124` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_WIDE_MERGE` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:4283` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_WIDE_REFRESH` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:12672` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_WIDE_SPIN` | `0` | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:1955` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_WIDE_TEXTURES` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/host.rs:13142` | Internal D3D12 translation knob read in `host` (`victory-gpu`). |
| `VICTORY_WINDOW_BUDGET_MB` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:3965` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_WINDOW_HOLDS` | off (`0`) | `diagnostic` | No | `runtime/crates/victory-gpu/src/window_holds.rs:487` | Counts idle windows and root-view holders by command-list state on the memory line. |
| `VICTORY_WINDOW_KB` | `4096` (4 MiB) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:7865` | Configures address-window size in KiB (`256` tested; 2.5x windows and worse pacing). |
| `VICTORY_WINDOW_MAX` | unset | `experimental` | No | `runtime/crates/victory-hle/src/modules/lifecycle.rs:182` | Internal console OS HLE knob read in `modules/lifecycle` (`victory-hle`). |
| `VICTORY_WINDOW_REUSE_MB` | `64` (`16` limited RAM) | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:8689` | Pool cap in MiB for reusing recently freed zeroed title-memory windows (`0` disables). |
| `VICTORY_WINDOW_TAILS` | off (`0`) | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:7921` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_WINDOW_WITHIN` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:8323` | Reuses a longer live buffer window inside the same 4 MiB cell instead of allocating an overlapping copy (unmeasured standalone). |
| `VICTORY_WINDOWS_BAR_MB` | unset | `stable` | No | `runtime/crates/victory-gpu/src/shadow.rs:713` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_WINDOWS_ORDERED` | off (`0`) | `experimental` | Yes | `runtime/crates/victory-gpu/src/shadow.rs:1305` | Promotes rewritten one-sided windows to per-submission ordered copies (tested; did not fix stretched geometry, increased P99 and private bytes). |
| `VICTORY_WINDOWS_OWN` | off (`0`) | `experimental` | No | `runtime/crates/victory-gpu/src/shadow.rs:763` | Internal GPU memory & shadow copies knob read in `shadow` (`victory-gpu`). |
| `VICTORY_WRITE_RING` | off (`0`) | `experimental` | No | `runtime/crates/victory-core/src/writering.rs:111` | Internal core runtime config/logging knob read in `writering` (`victory-core`). |
| `VICTORY_WRITE_SITES` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/titlewrite.rs:274` | Internal D3D12 translation knob read in `titlewrite` (`victory-gpu`). |
| `VICTORY_WRITE_SKIP` | on (`1`) | `experimental` | No | `runtime/crates/victory-gpu/src/draw.rs:247` | Internal D3D12 translation knob read in `draw` (`victory-gpu`). |
| `VICTORY_WS_FLOOR` | unset | `experimental` | No | `runtime/crates/victory-gpu/src/wsfloor.rs:62` | Internal D3D12 translation knob read in `wsfloor` (`victory-gpu`). |
| `VICTORY_XFER` | `1` | `diagnostic` | No | `runtime/crates/victory-gpu/src/xfer.rs:26` | Logs transfer and submitting-lane work per frame every 5 s (`1` summary, `2` detailed per-path, `0` off). |
| `VICTORY_XMA_DUMP` | unset | `diagnostic` | No | `runtime/crates/victory-hle/src/modules/audio.rs:682` | Internal audio HLE knob read in `modules/audio` (`victory-hle`). |
| `VICTORY_XMA_REFILL` | off (`0`) | `experimental` | No | `runtime/crates/victory-hle/src/modules/audio.rs:572` | Internal audio HLE knob read in `modules/audio` (`victory-hle`). |

---

## Compile-time build variables (`env!`)

These 5 `VICTORY_*` names are read at compile time by `build.rs` / `apps/victory` and are not runtime user switches:

- `VICTORY_BUILD_PROFILE` — Cargo profile baked into `victory build-info`.
- `VICTORY_RUSTC` — `rustc` version baked into `victory build-info`.
- `VICTORY_SHADER_SOURCE_HASH` — Shader translator source fingerprint.
- `VICTORY_SHADER_SWITCHES` — Compile-time shader switch metadata.
- `VICTORY_TRANSLATOR` — Shader cache translator key.
