//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ambient;
#[cfg(windows)]
mod lightprobe;
#[cfg(windows)]
mod texlate;
#[cfg(windows)]
mod texstore;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
#[cfg(windows)]
mod letterbox;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
#[cfg(windows)]
pub mod placement;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
#[cfg(windows)]
mod drops;
pub mod dxgi;
#[cfg(windows)]
pub mod external;
pub mod fence;
pub mod frame;
#[cfg(windows)]
pub mod framegen;
#[cfg(windows)]
pub mod raygen;
#[cfg(all(windows, feature = "diagnostics"))]
mod rr_observe;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
pub mod runinfo;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod commit;
#[cfg(windows)]
mod host;
#[cfg(windows)]
pub use host::{DxrHardware, dxr_hardware_support};
#[cfg(all(windows, test))]
mod memprobe;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
mod port_cbv;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod land;
#[cfg(all(windows, feature = "diagnostics"))]
mod late_refresh;
#[cfg(windows)]
pub mod fallback;
pub mod list;
pub mod object;
pub mod pipeline;
pub mod prebuilt;
pub mod prebuild_v2;
#[cfg(windows)]
pub mod own;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod cardusers;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
pub mod membreak;
#[cfg(windows)]
mod memcensus;
pub mod heapbook;
/// Release builds count our own allocations behind `VICTORY_HEAP_BREAKDOWN`
/// (diagnostics builds count them in `copystat::Counting` instead).
#[cfg(not(feature = "diagnostics"))]
#[global_allocator]
static HEAP: heapbook::Book = heapbook::Book;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod take_once;
/// A submission's vertex and index bytes as at its submit (`VICTORY_SUBMIT_TAKE`).
#[cfg(windows)]
mod submit_take;
/// Windows of title memory nothing asks for, and what holds them.
#[cfg(windows)]
mod window_holds;
#[cfg(windows)]
mod tiles;
pub mod signature;
mod spikes;
mod frame_metrics;
pub use frame_metrics::{FrameSamples, finish_frame_samples, start_frame_samples};
mod stall;
pub use stall::on_stall;
mod wsfloor;
/// The working-set floor (`VICTORY_WS_FLOOR`), started once at the device's making.
pub use wsfloor::start as start_ws_floor;
/// The floor never under the title's locked pages (`VICTORY_LOCK_SECTIONS`).
pub use wsfloor::{floor_on as ws_floor_on, limits_lock, note_locked, note_unlocked};
pub use spikes::{remap_alive, remap_back, remap_clock, remap_noop, remap_runs, remap_step, remap_views, title_trimmed};
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
/// The title's own thread affinity (`VICTORY_TITLE_AFFINITY`), for the
/// runtime's `SetThreadAffinityMask` and its relatives.
#[cfg(windows)]
pub mod title_affinity;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
mod vram;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod wc;
mod writes;
mod xfer;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::{on_failure, ram_short_shed, world_entered};

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Diagnostics: where the memory trace (`VICTORY_BVH_TRACE`) asks for a
/// structure's history of builds and copies (the call capture's,
/// `VICTORY_BVH_CALL_CAPTURE=2`) when it finds an anomaly.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn set_bvh_history(history: fn(u64) -> String) {
    memory::set_bvh_history(history);
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use wc::title_memory_protection;
#[cfg(windows)]
pub use watch::{
    kernel_writing, title_memory_allocated, title_memory_committed, title_memory_freed, title_memory_reading, title_memory_remapped,
    title_memory_remapping, title_memory_remapping_at, title_memory_remapping_spans, title_memory_splitting, title_memory_unmapping, title_memory_written,
    writing as kernel_will_write, writing_here as kernel_will_write_here,
};
