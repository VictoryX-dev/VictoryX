//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// Shader-visible heaps of one slot, bound where a list sets no view or
    /// no sampler heap ([`fallback_heaps`]).
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
/// In parts, a thread always in the same one: the list threads and those of
/// the heaps' records retire some 10,000 views a frame, and stood 12 ms a frame
/// for one lock of them all (run city1).
/// Each entry: the submission number it waits for, and the object. Each
/// part counts what was ever put in it ([`RetiredPart::pushed`]): the quiet
/// watch notes the counts once a second and drops only what was put in
/// before its note of [`QUIET_MS`] ago ([`quiet_sweep`]), with no time taken
/// per entry.
static RETIRED: [Mutex<RetiredPart>; 16] = [const { Mutex::new(RetiredPart::new()) }; 16];

/// One part of [`RETIRED`].
struct RetiredPart {
    /// The submission number each waits for, and the object, oldest first.
    list: std::collections::VecDeque<(u64, Retired)>,
    /// Entries ever put in: the front one is number `pushed - list.len()`.
    pushed: u64,
}

impl RetiredPart {
    const fn new() -> RetiredPart {
        RetiredPart { list: std::collections::VecDeque::new(), pushed: 0 }
    }

    fn push(&mut self, at: u64, object: Retired) {
        self.list.push_back((at, object));
        self.pushed += 1;
    }
}

/// The calling thread's part of [`RETIRED`].
fn retired() -> std::sync::MutexGuard<'static, RetiredPart> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static PART: usize = NEXT.fetch_add(1, Ordering::Relaxed) % RETIRED.len();
    }
    // (A thread that ends may come here after its locals are gone.)
    let part = PART.try_with(|p| *p).unwrap_or(0);
    RETIRED[part].lock().unwrap_or_else(|e| e.into_inner())
}

/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `VICTORY_WINDOWS_ORDERED`, for the line of the title's buffer copies:
/// empty with the switch off.
fn ordered_text(frames: f64) -> String {
    if !crate::shadow::windows_ordered() {
        return String::new();
    }
    const N: usize = 11;
    static BEFORE: [std::sync::atomic::AtomicU64; N] = [const { std::sync::atomic::AtomicU64::new(0) }; N];
    let ever = crate::shadow::ordered_counts();
    let now: [u64; N] = std::array::from_fn(|i| ever[i] - BEFORE[i].swap(ever[i], Ordering::Relaxed));
    let live = crate::shadow::ordered_now();
    let sends: [u64; 3] = std::array::from_fn(|i| send::IN_FLIGHT[i].load(Ordering::Relaxed));
    format!(
        "; windows of title memory with one side (VICTORY_WINDOWS_ORDERED=1): refreshes that found pages taken before and \
         written since {:.2} a frame with a submission that had brought the window up to date still on the card (their \
         bytes go up in order) and {:.2} with none (written directly, as before), {} and {} since the start; found under \
         a reader while VICTORY_AB had the switch off (counted only) {}; windows whose bytes go up in order since the start \
         {} ({} MB of windows), alive now {} ({} MB), at most {} MB; sent in order {:.1} ranges and {:.1} KB a frame, \
         {} MB since the start; written directly all the same: for want of the sends' memory {} ranges {} KB, under \
         shaders' writes {} runs {} KB, since the start; sends' memory in flight {} ({} MB), at most {} MB",
        now[2] as f64 / frames,
        now[5] as f64 / frames,
        ever[2],
        ever[5],
        ever[8],
        ever[0],
        ever[1] >> 20,
        live[0],
        live[1] >> 20,
        live[2] >> 20,
        now[3] as f64 / frames,
        now[4] as f64 / frames / 1024.0,
        ever[4] >> 20,
        ever[6],
        ever[7] >> 10,
        ever[9],
        ever[10] >> 10,
        sends[0],
        sends[1] >> 20,
        sends[2] >> 20,
    )
}

/// Whether each submission's sends to copies in the card's memory are taken
/// into memory of its own (`VICTORY_SEND_OWN`, [`send`]).
pub(crate) fn sends_own() -> bool {
    send::own()
}

/// The host fence's value now, if the host can send to copies in the
/// card's memory (`Host::card_ready`): every submission that signalled a
/// value up to it has run on the card.
pub(crate) fn sends_completed() -> Option<u64> {
    let host = host().filter(|host| host.card_ready())?;
    // SAFETY: a live fence; a plain query.
    Some(unsafe { host.fence.GetCompletedValue() })
}

/// The submissions that have landed: all up to this number (what their
/// shaders wrote is in title memory).
pub(crate) fn landed_through() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// A copy into title memory `[dst, dst + len)` by the CPU, done out of the
/// submission's steps (a list's late copy, `queue::Written::Copy`): as a
/// step's copy is told ([`HostList::run_deferred`]).
pub(crate) fn copied_late(dst: usize, len: usize) {
    if send::own() {
        crate::shadow::send_copied(dst, len);
    }
}

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 3_000;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let share = |percent: u64| budget / 100 * percent;
    if used < share(85) {
        (KEPT_MS, u64::MAX)
    } else if used < share(93) {
        (IDLE_MS, used - share(80))
    } else {
        (SHORT_MS, used - share(84))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// Whether new memory is waited for more cheaply (`VICTORY_RESIDENT_BATCH=1`;
/// off by default until tried in game). Session run-20261127-231923 waited
/// 61 s of 6 minutes for new memory, 200 to 1,000 times a second, the
/// longest 93 ms: threads that make memory stood in `MakeResident`, and then
/// in turn behind one lock for the copy aside ([`mapped`]). With it:
/// - memory is made resident as it is made (no `MakeResident`): the copy
///   aside, which the system starts only once the mappings asked for before
///   it are done, is what kept the device (run n11 was lost with
///   `MakeResident` alone), and it waits for that residency too;
/// - memory that only lists sent from now on can name (a list's copy
///   sources: [`Host::upload_buffer_later`] and the like) is not waited for
///   at all, as those lists wait for its mapping themselves;
/// - the rest is waited for with [`mapped`] alone, also where only
///   `MakeResident` was waited for before (upload buffers, depth twins),
///   and threads wait for their copies aside together instead of one after
///   the other behind the lock.
pub(crate) fn resident_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| batch_from(std::env::var_os("VICTORY_RESIDENT_BATCH").as_deref()))
}

fn batch_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// The flag memory is made with that [`resident`] waits for (none with
/// [`resident_batch`]: it is resident as it is made).
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() && !resident_batch() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// New memory, made with [`not_resident`], may be named when this returns:
/// by lists sent from now on alone if `later` (a copy source of a list being
/// recorded), else by anything, lists in flight among them (a texture or a
/// buffer a descriptor slot may show). `with_mapped`: waited for until it is
/// mapped too, as blocks, textures and buffers in the card's memory were;
/// upload buffers and depth twins were only made resident. `site`: where
/// the memory was asked for, for the lines of [`waits`].
pub(crate) fn made(
    device: &ID3D12Device,
    object: &impl Interface,
    later: bool,
    with_mapped: bool,
    site: &'static std::panic::Location<'static>,
) -> windows::core::Result<()> {
    // (Counted by kind for the memory split line, until it is destroyed.)
    crate::memcensus::track(device, object);
    if !wait_resident() {
        return Ok(());
    }
    if resident_batch() {
        if later {
            waits::note(waits::Kind::Skipped, site, 0);
            return Ok(());
        }
        return mapped(device, site);
    }
    resident(device, object, site)?;
    if with_mapped {
        mapped(device, site)?;
    }
    Ok(())
}

/// How many lists the queue aside goes round: one may be sent again only
/// once it has run, and with [`resident_batch`] several are in the air.
const ASIDE_LISTS: usize = 8;

/// A queue of its own that new memory is waited for with ([`mapped`]).
pub(crate) struct Aside {
    queue: ID3D12CommandQueue,
    lists: Vec<ID3D12CommandList>,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

impl Aside {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: plain object creation; the objects the lists name are kept.
        unsafe {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let mut lists = Vec::with_capacity(ASIDE_LISTS);
            for _ in 0..ASIDE_LISTS {
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.CopyBufferRegion(&to, 0, &from, 0, 16);
                list.Close()?;
                lists.push(list.cast()?);
            }
            Ok(Self {
                queue,
                lists,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            })
        }
    }

    /// Sends the copy aside, behind every mapping asked for so far; the
    /// fence value it signals. The list it sends has run before (the one
    /// [`ASIDE_LISTS`] sends back is waited for, under the caller's lock).
    pub(crate) fn send(&mut self) -> windows::core::Result<u64> {
        let value = self.value + 1;
        let again = value.saturating_sub(ASIDE_LISTS as u64);
        // SAFETY: live objects; the event is this lock holder's alone.
        unsafe {
            if again > 0 && self.fence.GetCompletedValue() < again {
                self.fence.SetEventOnCompletion(again, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
            self.queue.ExecuteCommandLists(&[Some(self.lists[(value % ASIDE_LISTS as u64) as usize].clone())]);
            self.queue.Signal(&self.fence, value)?;
        }
        self.value = value;
        Ok(value)
    }

    /// Waits for `value` with the event of the lock holder (as before
    /// [`resident_batch`]).
    pub(crate) fn wait_here(&self, value: u64) -> windows::core::Result<()> {
        // SAFETY: a live fence; the event is this lock holder's alone.
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
        }
        Ok(())
    }

    pub(crate) fn fence(&self) -> &ID3D12Fence {
        &self.fence
    }
}

/// Waits on the calling thread's own event for `fence` to reach `value`,
/// with no lock held: threads that wait for copies aside wait together.
pub(crate) fn wait_own(fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
    struct Own(windows::Win32::Foundation::HANDLE);
    impl Drop for Own {
        fn drop(&mut self) {
            // SAFETY: the thread's own event, closed once as it ends.
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }
    thread_local! {
        static EVENT: std::cell::RefCell<Option<Own>> = const { std::cell::RefCell::new(None) };
    }
    // SAFETY: a live fence.
    if unsafe { fence.GetCompletedValue() } >= value {
        return Ok(());
    }
    EVENT.with(|event| {
        let mut event = event.borrow_mut();
        if event.is_none() {
            // SAFETY: plain creation.
            *event = Some(Own(unsafe { CreateEventW(None, false, false, None)? }));
        }
        let Some(Own(handle)) = event.as_ref() else { return Ok(()) };
        // SAFETY: a live fence and this thread's own event, waited for at
        // once (it is signalled each time, so none is left over).
        unsafe {
            fence.SetEventOnCompletion(value, *handle)?;
            WaitForSingleObject(*handle, INFINITE);
        }
        Ok(())
    })
}

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some. With [`resident_batch`] the lock
/// is held only to send the copy, and each thread waits for its own: any
/// copy sent after the memory was made covers it, so threads that make
/// memory at once wait at once.
pub(crate) fn mapped(device: &ID3D12Device, site: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
    static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    {
        let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
        if aside.is_none() {
            *aside = Some(Aside::new(device)?);
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        let value = a.send()?;
        if resident_batch() {
            let fence = a.fence().clone();
            drop(aside);
            wait_own(&fence, value)?;
        } else {
            a.wait_here(value)?;
        }
    }
    let us = started.elapsed().as_micros() as u64;
    waits::note(waits::Kind::Mapped, site, us);
    crate::spikes::add_with(crate::spikes::k::MEM_MAPPED, us, || (crate::spikes::site(site), 0));
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms; most by: {}",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0,
            waits::most_since_start(waits::Kind::Mapped)
        );
    }
    Ok(())
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// New memory (made with [`not_resident`]) is resident when this returns
/// (called by [`made`], which with [`resident_batch`] does not).
fn resident(device: &ID3D12Device, object: &impl Interface, site: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    waits::note(waits::Kind::Resident, site, us);
    crate::spikes::add_with(crate::spikes::k::MEM_RESIDENT, us, || (crate::spikes::site(site), 0));
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms; most by: {}",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0,
            waits::most_since_start(waits::Kind::Resident)
        );
    }
    made
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
/// Whether a list always has a view heap and a sampler heap bound, ours of
/// one slot for one the title did not set (, from
/// codec-d/cool_fox 641835a4; off by default).
pub(crate) fn fallback_heaps() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FALLBACK_HEAPS").is_some_and(|v| v == "1"))
}

pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    // (`VICTORY_RESIDENCY=1`: the smaller of free RAM and free commit.)
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(effective, keep_freed() && !crate::residency::limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// System-RAM pressure band for optional caches. Resident working set and
/// private bytes describe this process; free physical and commit headroom
/// guard the PC and other processes. Windows API queries never change the
/// pagefile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RamBand {
    Calm,
    Watch,
    High,
}

/// Band for one sample. Entering Watch or High needs a higher watermark than
/// leaving it, so a value near a threshold does not toggle the policy every
/// sample.
pub(crate) fn ram_band(
    previous: RamBand,
    working: u64,
    private: u64,
    free_physical: u64,
    commit_headroom: u64,
    total_physical: u64,
    commit_limit: u64,
) -> RamBand {
    const GIB: u64 = 1024 * 1024 * 1024;
    // Fractions of the machine, so a 64 GB host is not treated like the
    // 32 GB one. The free and headroom floors stay absolute: pressure is
    // pressure however big the machine is.
    let high = private * 5 >= commit_limit * 4
        || working * 2 >= total_physical
        || free_physical < 2 * GIB
        || commit_headroom < GIB;
    let watch = private * 10 >= commit_limit * 7
        || working * 4 >= total_physical
        || free_physical < 4 * GIB
        || commit_headroom < 2 * GIB;
    let wanted = if high {
        RamBand::High
    } else if watch {
        RamBand::Watch
    } else {
        RamBand::Calm
    };
    let safe_high = private * 20 <= commit_limit * 13
        && working * 4 <= total_physical
        && free_physical >= 4 * GIB
        && commit_headroom >= 3 * GIB;
    let safe_watch = private * 5 <= commit_limit * 3
        && working * 5 <= total_physical
        && free_physical >= 6 * GIB
        && commit_headroom >= 3 * GIB;
    match (previous, wanted) {
        (RamBand::High, RamBand::Calm) if !safe_high => RamBand::Watch,
        (RamBand::Watch, RamBand::Calm) if !safe_watch => RamBand::Watch,
        _ => wanted,
    }
}

/// The six numbers [`ram_band`] needs, from Windows. `None` if a query fails,
/// so a caller can keep its old band instead of guessing.
#[cfg(windows)]
pub(crate) fn ram_sample() -> Option<(u64, u64, u64, u64, u64, u64)> {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: plain data the call fills in.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return None;
    }
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return None;
    }
    Some((
        c.WorkingSetSize as u64,
        c.PagefileUsage as u64,
        m.ullAvailPhys,
        m.ullAvailPageFile,
        m.ullTotalPhys,
        m.ullTotalPageFile,
    ))
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// An object a host object holds as private data: `then` runs when the
/// host object's last reference goes ([`at_last_release`]).
#[repr(C)]
struct AtLast {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    then: Option<Box<dyn FnOnce() + Send>>,
}

struct AtLastMethods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for AtLastMethods {}

static AT_LAST: AtLastMethods =
    AtLastMethods([at_last_query as *const (), at_last_add_ref as *const (), at_last_release_one as *const ()]);

unsafe extern "system" fn at_last_query(
    this: *mut std::ffi::c_void,
    iid: *const windows::core::GUID,
    out: *mut *mut std::ffi::c_void,
) -> windows::core::HRESULT {
    use windows::core::{HRESULT, IUnknown};
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            at_last_add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn at_last_add_ref(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<AtLast>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn at_last_release_one(this: *mut std::ffi::c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<AtLast>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let mut gone = Box::from_raw(this.cast::<AtLast>());
            if let Some(then) = gone.then.take() {
                then();
            }
        }
        left
    }
}

/// Runs `then` when the last reference to the host object `object` goes
/// (whoever holds it: a host copy, a descriptor slot, a list), on the
/// thread that lets it go: the object keeps it as private data under
/// `key`, as `crate::pool` ties a texture's piece of a block to the
/// texture. What a resource's memory hangs on (the tiles of a texture made
/// without memory, the heap opened on title memory a buffer is placed in)
/// then lives as long as the resource does, not as long as the wrapper of
/// ours that made it. `Err` with `then` if the host refused: the caller
/// does as before.
pub(crate) fn at_last_release(
    object: &ID3D12Object,
    key: &windows::core::GUID,
    then: Box<dyn FnOnce() + Send>,
) -> Result<(), Box<dyn FnOnce() + Send>> {
    let made = Box::into_raw(Box::new(AtLast { methods: &AT_LAST.0, references: AtomicU32::new(1), then: Some(then) }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the host object takes its own.
    unsafe {
        let unknown = windows::core::IUnknown::from_raw(made.cast());
        if object.SetPrivateDataInterface(key, &unknown).is_err() {
            // (Taken out before the last reference of ours goes, which
            // would run it.)
            let then = (*made).then.take();
            drop(unknown);
            return Err(then.unwrap_or_else(|| Box::new(|| ())));
        }
    }
    Ok(())
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    // The memory breakdown line and the title memory taken out of RAM, on
    // a thread of their own (`crate::membreak`).
    crate::membreak::tick();
    // What the title asked of its threads' affinity, a line a minute.
    crate::title_affinity::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    // The sweep while nothing is submitted ([`quiet_watch`]).
    quiet_watch_start();
    // A slice of the textures' table for the look below, once a frame
    // (`VICTORY_SWEEP_SLICES`, on unless `0`).
    crate::resource::seen_step();
    let now = now_ms();
    let last = SWEPT_AT.load(Ordering::Relaxed);
    if now < last + 1000
        || SWEPT_AT
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    if crate::residency::pressured() {
        trim_spare_chunks();
        cmdalloc::trim_spares();
    }
    // Lists' upload buffers kept past the cap of now (lower under pressure;
    // all of them while the pool is off).
    uppool::sweep();
    // Send memory spares past what is kept, or idle
    // (`VICTORY_SPARES_BY_COMMIT=1`).
    send::sweep();
    // The system's commit, apart from RAM: what is ours goes while it is
    // short (`crate::commit`).
    crate::commit::tick();
    // The PC short of RAM, by the section locks' give-back
    // ([`ram_short_shed`]): what commit-short sheds goes now, once an ask,
    // and idle windows of title memory go below (`shadow::let_go_idle`).
    let asked = RAM_SHED_ASKED.load(Ordering::Relaxed);
    if asked != 0 && RAM_SHED_DONE.swap(asked, Ordering::Relaxed) != asked {
        let shed = crate::commit::shed_for_ram();
        RAM_SHED[0].fetch_add(1, Ordering::Relaxed);
        RAM_SHED[1].fetch_add(shed, Ordering::Relaxed);
        tracing::info!(
            shed_mb = shed >> 20,
            times = RAM_SHED[0].load(Ordering::Relaxed),
            shed_mb_in_all = RAM_SHED[1].load(Ordering::Relaxed) >> 20,
            "the PC short of RAM (asked by the section locks' give-back): ours shed (spares, staging, idle lists, snapshot pool, empty card blocks), idle windows of title memory let go"
        );
    }
    // The card's budget (`crate::vram`): the growth budget and a line when
    // the card's state changes; then empty blocks let go past what it
    // allows, then idle textures let go or made smaller
    // (`resource::let_go_idle`, below).
    let memory = host().and_then(|h| h.video_memory());
    crate::vram::tick(memory);
    // Idle scratch in the card's memory, when it is not to be kept there.
    if !card_chunk_kept(scratch_pool(), scratch_card(), crate::vram::last().0) || crate::commit::short() {
        trim_card_chunks();
    }
    crate::pool::room(memory);
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();
    crate::resource::let_go_idle();
}

/// When [`sweep`] last ran its once-a-second part ([`now_ms`]; 0: never).
static SWEPT_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How long nothing is submitted, and the sweep has not run, before the
/// quiet watch sweeps itself, ms.
const QUIET_MS: u64 = 2_000;
/// How often the quiet watch looks, ms.
const QUIET_TICK_MS: u64 = 1_000;

/// Since the start: sweeps the quiet watch made, their microseconds in all,
/// the longest, looks that found the submission lock taken, retired objects
/// it dropped, sweeps that dropped none as a host list had been opened in
/// the last [`QUIET_MS`], sweeps that dropped none as a title's list was
/// open for recording ([`LISTS_OPEN`]), sweeps that dropped none as a list
/// the title closed was not executed yet ([`LISTS_UNSENT`]), sweeps that
/// dropped what was due although one was, its count standing still for the
/// timed lapse (`VICTORY_SWEEP_LAPSE_MS`, off by default: [`unsent_hold`]),
/// sweeps that ran the bury, and pauses (from a submission to the next)
/// whose bury never ran as a list the title closed was not executed yet.
static QUIET: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether the quiet watch is on (`VICTORY_SWEEP_WATCH`; on unless `0`).
fn quiet_watch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_WATCH").is_none_or(|v| v != "0"))
}

/// The sweep while nothing is submitted (`VICTORY_SWEEP_WATCH`; on unless
/// `0`, which leaves the sweep to submissions alone, as before).
///
/// [`sweep`] runs before a submission starts, at most once a second, and
/// everything that gives memory back hangs off it: the RAM and commit sheds,
/// windows of title memory, staging, textures. While the title loads a world
/// it can go many seconds without submitting anything, and then none of that
/// runs, as RAM and commit run down. And what it retires waits for
/// [`bury_lag`] more submissions, which do not come either.
///
/// A thread of its own looks once a second ([`QUIET_TICK_MS`]). When no
/// submission has begun for [`QUIET_MS`], nothing is in the air and nothing
/// waits in the queue, it takes the submission lock **only if it is free**
/// (it never waits for it), sweeps as a submission would, and drops what is
/// retired behind submissions that have all finished and [`QUIET_MS`] ago or
/// more ([`bury_through`]), and only if no title's list is open for
/// recording ([`LISTS_OPEN`]) and none was taken open in the last
/// [`QUIET_MS`] ([`list_opened`]). The lag of
/// [`bury_lag`] stands for what is retired while lists are being recorded:
/// those not yet sent may name it, and not every kind retired is kept by
/// them (`HostList::keep` is asked for by its callers). Here, what was
/// retired before the pause goes at the first quiet sweep, and what is
/// retired during it at a sweep [`QUIET_MS`] later, if no list was opened
/// meanwhile. A submission that comes while it sweeps waits for the sweep,
/// once, at the end of a pause of two seconds or more.
///
/// Idle cost: one wake-up a second, three atomic loads, and a look at the
/// 16 parts' counts ([`quiet_note`]); on the frame's path, a tick count
/// stored as a host list is taken open ([`list_opened`]) and a count moved
/// as a title's list opens and closes ([`list_recording`]); per object
/// retired, one count under the lock its part takes anyway. While
/// submissions come, it never sweeps.
///
/// Not in unit-test processes, where the first sweep would start it and it
/// would sweep in every pause of two seconds between tests: the tests that
/// want it start it ([`quiet_watch_for_test`]).
fn quiet_watch_start() {
    #[cfg(not(test))]
    quiet_watch_spawn();
}

/// When a host list was last taken open for a title's recording
/// ([`coarse_ms`]): the quiet watch drops nothing retired while lists may be
/// recorded ([`quiet_sweep`]).
static LIST_OPENED_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A host list is taken open for a title's recording, or a title's list is
/// reset ([`LIST_OPENED_AT`]).
pub(crate) fn list_opened() {
    LIST_OPENED_AT.store(coarse_ms(), Ordering::Relaxed);
}

/// The title's lists open for recording: made or reset and not closed yet
/// (`list::boxed`, `reset`, `close`, and a list released open). The quiet
/// watch drops nothing retired while one is ([`quiet_sweep`]): it may be
/// recorded through the pause.
static LISTS_OPEN: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// A title's list was opened (`true`) or closed (`false`) for recording
/// ([`LISTS_OPEN`]).
pub(crate) fn list_recording(open: bool) {
    LISTS_OPEN.fetch_add(if open { 1 } else { -1 }, Ordering::Relaxed);
}

/// The title's lists open for recording now ([`LISTS_OPEN`]).
pub(crate) fn lists_open() -> i64 {
    LISTS_OPEN.load(Ordering::Relaxed)
}

/// The title's lists closed and not executed since (`list::close` and the
/// thin lists' Close; cleared at the first `ExecuteCommandLists` of the
/// list, at its Reset and at its release; bundles never). A list closed
/// ahead of its submission may name what was retired after it was recorded
/// without holding it, and `finished` does not wait for a submission not
/// made yet: the quiet watch drops nothing retired while one is
/// ([`quiet_sweep`]), unless the count has stood above zero for
/// the lapse of `VICTORY_SWEEP_LAPSE_MS`, if set ([`unsent_hold`]).
static LISTS_UNSENT: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

/// A title's list was closed (`true`), or executed, reset or released after
/// it was ([`LISTS_UNSENT`]).
pub(crate) fn list_unsent(unsent: bool) {
    LISTS_UNSENT.fetch_add(if unsent { 1 } else { -1 }, Ordering::Relaxed);
}

/// The timed lapse (`VICTORY_SWEEP_LAPSE_MS`): how long the count of lists
/// closed and not executed may stand above zero, and unchanged, before the
/// quiet watch takes them for abandoned and drops what is due regardless,
/// ms. Unset or `0`, the default: no lapse, the bury is held while any list
/// the title closed is not executed, however long (a time standing still
/// is no proof a list is abandoned: what may be dropped follows from who
/// holds it). `10000`: as ff9379d.
fn sweep_lapse_ms() -> Option<u64> {
    static LAPSE: OnceLock<Option<u64>> = OnceLock::new();
    *LAPSE.get_or_init(|| {
        std::env::var("VICTORY_SWEEP_LAPSE_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&ms| ms != 0)
    })
}

/// Since when the quiet bury has been held by a list the title closed and
/// has not executed ([`now_ms`]; 0: it is not), for the memory line.
static UNSENT_HELD_SINCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the memory line: how long the quiet bury has been held by a list the
/// title closed and has not executed, ms (0: it is not); whether the timed
/// lapse is on (`VICTORY_SWEEP_LAPSE_MS`).
pub(crate) fn unsent_held() -> (u64, Option<u64>) {
    let since = UNSENT_HELD_SINCE.load(Ordering::Relaxed);
    ((since != 0).then(|| now_ms().saturating_sub(since)).unwrap_or(0), sweep_lapse_ms())
}

/// Whether the quiet bury holds for lists closed and not executed
/// ([`LISTS_UNSENT`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnsentHold {
    /// None is.
    None,
    /// Some are: it holds.
    Held,
    /// Some are, and the count has stood unchanged for the timed lapse
    /// (`lapse`): taken for abandoned, it does not hold. Never without it.
    Lapsed,
}

/// [`UnsentHold`] for `count` lists closed and not executed at `now`
/// ([`now_ms`]); `since`: the count the quiet watch saw last, and since
/// when it has stood there; `lapse`: the timed lapse ([`sweep_lapse_ms`];
/// `None`: held however long).
fn unsent_hold(since: &mut (i64, u64), count: i64, now: u64, lapse: Option<u64>) -> UnsentHold {
    if count != since.0 {
        *since = (count, now);
    }
    if count <= 0 {
        UnsentHold::None
    } else if lapse.is_none_or(|lapse| now.saturating_sub(since.1) < lapse) {
        UnsentHold::Held
    } else {
        UnsentHold::Lapsed
    }
}

/// What each part of [`RETIRED`] has had put in it so far: the quiet watch
/// notes it once a second ([`quiet_watch_spawn`]).
fn retired_pushed() -> [u64; 16] {
    std::array::from_fn(|i| RETIRED[i].lock().unwrap_or_else(|e| e.into_inner()).pushed)
}

/// The quiet watch's notes ([`retired_pushed`]), oldest first, with when
/// they were taken ([`now_ms`]): the last few seconds' worth.
type QuietNotes = std::collections::VecDeque<(u64, [u64; 16])>;

/// Notes what [`RETIRED`] has had put in it, stamped with `now()`
/// ([`now_ms`]) read after the counts (so nothing put in after the stamp is
/// in the note), keeping the notes of the last [`QUIET_MS`] and one older.
fn quiet_note(notes: &mut QuietNotes, now: impl FnOnce() -> u64) {
    let pushed = retired_pushed();
    let now = now();
    notes.push_back((now, pushed));
    while notes.len() > 2 && notes[1].0 + QUIET_MS <= now {
        notes.pop_front();
    }
}

/// Of the notes, the newest taken [`QUIET_MS`] or more before `now`: what
/// was put in before it was retired that long ago.
fn quiet_noted(notes: &QuietNotes, now: u64) -> Option<&[u64; 16]> {
    notes.iter().rev().find(|(at, _)| at + QUIET_MS <= now).map(|(_, pushed)| pushed)
}

/// The quiet watch's thread, once ([`quiet_watch_start`]).
fn quiet_watch_spawn() {
    static STARTED_WATCH: std::sync::Once = std::sync::Once::new();
    if !quiet_watch_on() {
        return;
    }
    STARTED_WATCH.call_once(|| {
        let spawned = std::thread::Builder::new().name("victory-quiet-sweep".into()).spawn(|| {
            // (A background thread of the runtime's: `VICTORY_CPU_PLACEMENT`.)
            crate::placement::place_current(crate::placement::Role::Background, "victory-quiet-sweep");
            let mut seen = (u64::MAX, 0u64);
            let mut unsent = (0i64, 0u64);
            let mut pause = [0u64; 2];
            let mut notes = QuietNotes::new();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(QUIET_TICK_MS));
                quiet_look(&mut seen, &mut unsent, &mut pause, &notes);
                // After the look: what its sweep retired is in this note,
                // and goes at the sweep 2 s later (a note before the look
                // left it to the sweep after that).
                quiet_note(&mut notes, now_ms);
            }
        });
        match spawned {
            Ok(_) => tracing::info!(
                "the sweep runs while nothing is submitted too: after {QUIET_MS} ms without a submission (VICTORY_SWEEP_WATCH=0: not)"
            ),
            Err(error) => tracing::warn!(%error, "no thread to sweep while nothing is submitted"),
        }
    });
}

/// One look of the quiet watch. `seen`: the submission number it saw last
/// and since when ([`now_ms`]); `unsent`: the count of lists closed and not
/// executed it saw last, and since when ([`unsent_hold`]); `pause`: the
/// sweeps held for such a list and the bury runs at the start of this pause
/// ([`QUIET`] 7 and 9); `notes`: what [`RETIRED`] had had put in it at its
/// last ticks. Returns the microseconds it swept for, if it did.
fn quiet_look(seen: &mut (u64, u64), unsent: &mut (i64, u64), pause: &mut [u64; 2], notes: &QuietNotes) -> Option<u64> {
    let now = now_ms();
    let hold = unsent_hold(unsent, LISTS_UNSENT.load(Ordering::Relaxed), now, sweep_lapse_ms());
    UNSENT_HELD_SINCE.store(if hold == UnsentHold::Held { unsent.1.max(1) } else { 0 }, Ordering::Relaxed);
    let started = STARTED.load(Ordering::Acquire);
    if started != seen.0 {
        // A pause ended: counted if a closed list held its bury throughout.
        let [held, ran] = [QUIET[7].load(Ordering::Relaxed), QUIET[9].load(Ordering::Relaxed)];
        if held > pause[0] && ran == pause[1] {
            QUIET[10].fetch_add(1, Ordering::Relaxed);
        }
        *pause = [held, ran];
        *seen = (started, now);
        return None;
    }
    if now.saturating_sub(seen.1) < QUIET_MS || now.saturating_sub(SWEPT_AT.load(Ordering::Relaxed)) < QUIET_MS {
        return None;
    }
    quiet_sweep(quiet_noted(notes, now), hold)
}

/// The quiet watch's sweep: under the submission lock if it is free, with
/// nothing in the air and nothing queued. `noted`: what each part of
/// [`RETIRED`] had had put in it [`QUIET_MS`] ago or more ([`quiet_noted`]);
/// `unsent`: whether lists closed and not executed hold the bury.
fn quiet_sweep(noted: Option<&[u64; 16]>, unsent: UnsentHold) -> Option<u64> {
    let host = host()?;
    let submitted = match host.submitted.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            QUIET[3].fetch_add(1, Ordering::Relaxed);
            return None;
        }
    };
    let finished = FINISHED.load(Ordering::Acquire);
    if flying() || STARTED.load(Ordering::Acquire) != finished || crate::queue::queued() != 0 {
        return None;
    }
    let began = std::time::Instant::now();
    // As before a submission's sweep: nothing in the air, nothing sent
    // meanwhile.
    if upcheck::on() {
        upcheck::at_rest(host);
    }
    sweep();
    // What was retired before the last QUIET_MS, and none of it while a list
    // may still be being recorded (one open, or one opened in that time) or
    // sent (one closed and not executed yet, unless taken for abandoned).
    if lists_open() > 0 {
        QUIET[6].fetch_add(1, Ordering::Relaxed);
    } else if unsent == UnsentHold::Held {
        QUIET[7].fetch_add(1, Ordering::Relaxed);
    } else if coarse_ms().saturating_sub(LIST_OPENED_AT.load(Ordering::Relaxed)) < QUIET_MS {
        QUIET[5].fetch_add(1, Ordering::Relaxed);
    } else if let Some(noted) = noted {
        if unsent == UnsentHold::Lapsed {
            QUIET[8].fetch_add(1, Ordering::Relaxed);
        }
        QUIET[9].fetch_add(1, Ordering::Relaxed);
        let gone = bury_through(finished, Some(noted));
        QUIET[4].fetch_add(gone, Ordering::Relaxed);
    }
    drop(submitted);
    let us = began.elapsed().as_micros() as u64;
    QUIET[0].fetch_add(1, Ordering::Relaxed);
    QUIET[1].fetch_add(us, Ordering::Relaxed);
    QUIET[2].fetch_max(us, Ordering::Relaxed);
    Some(us)
}

/// For tests: the quiet watch started as the first sweep starts it.
#[cfg(test)]
pub(crate) fn quiet_watch_for_test() {
    quiet_watch_spawn();
}

/// The quiet watch's counts since the start: sweeps, their microseconds in
/// all, the longest, and looks that found the submission lock taken.
pub(crate) fn quiet_sweeps() -> [u64; 11] {
    QUIET.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// When the section locks' give-back last asked for ours to be shed
/// ([`ram_short_shed`], [`now_ms`]; 0: never), and the ask the sweep last
/// handled.
static RAM_SHED_ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static RAM_SHED_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Since the start: asks handled, bytes shed for them.
static RAM_SHED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The PC is short of RAM and locked title pages are about to be given
/// back (`xmem`'s give-back, `VICTORY_SHED_BEFORE_UNLOCK`): at the next
/// sweep (a second at most, on the submitting thread, where it is safe)
/// what is ours and made again when needed goes first: what commit-short
/// sheds, and windows of title memory idle for 2 s. Unlocked title pages
/// are what Windows' large-page rebuilder moves while the title's mapping
/// calls wait (the kernel trace of 2026-11-29 02:38: 93 % of their waits).
pub fn ram_short_shed() {
    RAM_SHED_ASKED.store(now_ms().max(1), Ordering::Relaxed);
}

/// Whether an ask of [`ram_short_shed`] is under 2 s old.
pub(crate) fn ram_shed_now() -> bool {
    let asked = RAM_SHED_ASKED.load(Ordering::Relaxed);
    asked != 0 && now_ms().saturating_sub(asked) < 2000
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// Whether retirement rests on ownership (`VICTORY_RETIRE_BY_OWNER`; on
/// unless `0`): what a list's commands name by raw pointer the list holds
/// until its reset ([`HostList::hold`]: barriers, targets set), the draining
/// move looks again under the copy's lock before it lets it go
/// (`crate::resource`), and a title object's last release waits for the thin
/// recordings begun before it (`crate::object::release_recorded`). `0`: none
/// of the three, as RC2. `VICTORY_AB` may turn it while the title runs
/// (diagnostics builds); each of the three is safe to turn at any moment:
///
/// - a hold only adds a reference; a list recorded half with it holds half
///   of what it names, which is RC2's exposure for the other half and no
///   new one (nothing is taken back from a list when it turns off);
/// - the second look only declines a move, per copy, under the lock;
/// - a release looks once: off, the object is freed at once, as RC2 frees
///   it; what already waits is still freed as the recordings before it are
///   translated, which does not ask the switch, and recordings are counted
///   whatever it says, so a release after it turns on finds them.
pub(crate) fn retire_by_owner() -> bool {
    #[cfg(test)]
    if TEST_RETIRE_BY_OWNER_OFF.with(std::cell::Cell::get) {
        return false;
    }
    crate::toggled!("VICTORY_RETIRE_BY_OWNER")
}

#[cfg(test)]
thread_local! {
    static TEST_RETIRE_BY_OWNER_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) struct ScopedRetireByOwnerOff(bool);

#[cfg(test)]
impl ScopedRetireByOwnerOff {
    pub(crate) fn disable() -> Self {
        let prev = TEST_RETIRE_BY_OWNER_OFF.with(|c| c.replace(true));
        Self(prev)
    }
}

#[cfg(test)]
impl Drop for ScopedRetireByOwnerOff {
    fn drop(&mut self) {
        TEST_RETIRE_BY_OWNER_OFF.with(|c| c.set(self.0));
    }
}

/// Since the start, for the memory line ([`retire_by_owner`]): objects
/// lists took to hold as their commands name them by raw pointer
/// ([`HostList::hold`], once a list and object), and copies the draining
/// move left as its second look found them taken or used meanwhile; and of
/// the holds, those taken for a copy, resolve, clear or read-back
/// (`VICTORY_HOLD_NAMED`, `crate::resource::host_resource_for`).
pub(crate) static BY_OWNER: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    let bytes = retired_size(&object);
    if bytes == 0 {
        retired().push(started, Retired::Any(Box::new(object)));
        return;
    }
    RETIRED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    retired().push(started, Retired::Any(Box::new(CountedBytes { object, bytes })));
}

/// The bytes of host memory the objects waiting in [`RETIRED`] name: host
/// copies of textures, depth textures' twins and copies of title memory
/// ([`retired_size`]), whether or not a list or a slot holds them too
/// (what retirement holds for the time or count rules at most). Not the old
/// resources of descriptor slots ([`retire_resource`]), which their new
/// contents rarely leave unheld. On the memory line.
static RETIRED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`RETIRED_BYTES`] now.
pub(crate) fn retired_bytes() -> u64 {
    RETIRED_BYTES.load(Ordering::Relaxed)
}

/// The bytes [`RETIRED_BYTES`] counts for `object`: 0 for other kinds. (The
/// type is known where [`retire`] is made for it, so the test is decided
/// when it is compiled: nothing for the kinds it does not count.)
pub(crate) fn retired_size<T: 'static>(object: &T) -> u64 {
    let any: &dyn std::any::Any = object;
    if let Some(copy) = any.downcast_ref::<std::sync::Arc<crate::resource::HostTexture>>() {
        return copy.host_bytes();
    }
    if let Some(twin) = any.downcast_ref::<std::sync::Arc<crate::resource::Twin>>() {
        return twin.host_bytes();
    }
    if let Some(window) = any.downcast_ref::<std::sync::Arc<crate::shadow::Shadow>>() {
        return window.width();
    }
    if let Some(tail) = any.downcast_ref::<crate::shadow::EarlyTail>() {
        return tail.host_bytes();
    }
    // A copy replaced by one of more levels, with its twins.
    type Made = (
        std::sync::Arc<crate::resource::HostTexture>,
        Option<std::sync::Arc<crate::resource::Twin>>,
    );
    if let Some((copy, twin)) = any.downcast_ref::<Made>() {
        return copy.host_bytes() + twin.as_ref().map_or(0, |t| t.host_bytes());
    }
    0
}

/// A retired object of [`retired_size`]'s kinds and its bytes, taken off
/// [`RETIRED_BYTES`] when it is let go of, on whichever thread does.
struct CountedBytes<T> {
    object: T,
    bytes: u64,
}

impl<T> Drop for CountedBytes<T> {
    fn drop(&mut self) {
        RETIRED_BYTES.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired().push(started, Retired::Resource(object));
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        // (64; 16 on a PC of limited RAM with the memory budgets on,
        // `crate::residency::bury_lag`.)
        let default = crate::residency::bury_lag();
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
fn bury(finished: u64) {
    crate::prebuild_v2::on_fence_landed(finished);
    bury_through(finished.saturating_sub(bury_lag()), None);
}

/// What waits to be let go of behind submissions ([`retire`]), all parts:
/// entries (for tests).
#[cfg(test)]
pub(crate) fn retired_waiting() -> usize {
    RETIRED.iter().map(|part| part.lock().unwrap_or_else(|e| e.into_inner()).list.len()).sum()
}

/// Takes out of `parts` what was retired behind submissions up to
/// `finished` and, with `before`, put in a part before its count there
/// ([`RetiredPart::pushed`]; the quiet watch's note of [`QUIET_MS`] ago).
/// Into `due` with the reaper, else let go of part by part, out of its lock.
/// Returns how many.
fn take_due(
    parts: &[Mutex<RetiredPart>],
    finished: u64,
    before: Option<&[u64; 16]>,
    mut due: Option<&mut Vec<(u64, Retired)>>,
) -> u64 {
    let mut gone = 0u64;
    for (i, part) in parts.iter().enumerate() {
        let done: Vec<(u64, Retired)> = {
            let mut part = part.lock().unwrap_or_else(|e| e.into_inner());
            // The number of the front entry, and the first not to take.
            let first = part.pushed - part.list.len() as u64;
            let until = before.map_or(u64::MAX, |b| b[i]);
            let n = part
                .list
                .iter()
                .zip(first..)
                .take_while(|((at, _), number)| *at <= finished && *number < until)
                .count();
            if n == 0 {
                continue;
            }
            gone += n as u64;
            if let Some(due) = due.as_deref_mut() {
                due.extend(part.list.drain(..n));
                continue;
            }
            part.list.drain(..n).collect()
        };
        drop(done);
    }
    gone
}

/// Drops what was retired behind submissions up to `finished` and, with
/// `before`, before the quiet watch's note of [`QUIET_MS`] ago
/// ([`take_due`]): [`bury`] gives `finished` the lag and no note; the quiet
/// watch ([`quiet_sweep`]) the submissions that have all finished and its
/// note. Returns how many it let go of.
fn bury_through(finished: u64, before: Option<&[u64; 16]>) -> u64 {
    // With the reaper ([`reaper`]) what is due is gathered and handed to it
    // in one batch: only what is due already, so nothing goes earlier.
    let reaper = reaper();
    let mut due: Vec<(u64, Retired)> = Vec::new();
    let gone = take_due(&RETIRED, finished, before, reaper.is_some().then_some(&mut due));
    // (Given back: let go of here, as without the reaper.)
    if let Some(reaper) = reaper
        && !due.is_empty()
        && let Err(back) = reaper.reap(Reaped::Objects(due))
    {
        reap(back);
    }
    gone
}

/// Whether what the host is done with (objects retired behind finished
/// submissions, [`bury`]; landed host lists, [`land`]) is let go of on a
/// thread of its own ([`reaper`]). On by default; `VICTORY_REAPER=0`: on
/// the thread that landed them, as before; `VICTORY_AB` can turn it on and
/// off while the title runs (diagnostics builds).
///
/// On by default since nothing of what it changes is where or how early
/// they go: retired objects were already dropped on whichever thread
/// finished the submission (the relay, the late helper, the submitting
/// thread), and the reaper drops only what [`bury_lag`] and [`land`]'s lag
/// let go already, a little later.
fn reaping() -> bool {
    crate::toggled!("VICTORY_REAPER")
}

/// What goes to the reaper thread ([`reaper`]): retired objects whose
/// submissions have run ([`bury`]), or landed flights' host lists
/// ([`land`]).
enum Reaped {
    Objects(Vec<(u64, Retired)>),
    Lists(Vec<(Vec<crate::list::Detached>, Vec<usize>)>),
}

// SAFETY: the lists have run and nothing else names them; D3D12 objects may
// be released and reset on any thread (as `Line`, which held the lists, and
// [`Retired`]).
unsafe impl Send for Reaped {}

/// Batches handed to the reaper and not let go of yet. Above
/// [`REAPER_BACKLOG_MOST`] the next is let go of where it is (a reaper that
/// falls behind must not hold memory without end).
static REAPER_BACKLOG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const REAPER_BACKLOG_MOST: usize = 256;

/// Since the start: batches the reaper let go of, those let go of in place
/// because it was behind ([`REAPER_BACKLOG_MOST`]), and microseconds it
/// spent.
static REAPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The reaper thread's end of the hand-off.
struct Reaper(std::sync::mpsc::Sender<Reaped>);

impl Reaper {
    /// Hands `what` to the reaper; given back when it cannot take it (its
    /// thread ended, or it is too far behind): the caller lets go of it.
    fn reap(&self, what: Reaped) -> Result<(), Reaped> {
        if !reaper_takes(REAPER_BACKLOG.load(Ordering::Relaxed)) {
            REAPED[1].fetch_add(1, Ordering::Relaxed);
            return Err(what);
        }
        REAPER_BACKLOG.fetch_add(1, Ordering::Relaxed);
        self.0.send(what).map_err(|std::sync::mpsc::SendError(what)| {
            REAPER_BACKLOG.fetch_sub(1, Ordering::Relaxed);
            what
        })
    }
}

/// Whether the reaper takes another batch with `backlog` waiting.
fn reaper_takes(backlog: usize) -> bool {
    backlog < REAPER_BACKLOG_MOST
}

/// Lets go of a batch for the reaper (on its thread, or in place when it
/// gave the batch back).
fn reap(what: Reaped) {
    match what {
        Reaped::Objects(objects) => drop(objects),
        Reaped::Lists(landed) => {
            for (lists, order) in landed {
                crate::list::recycle(lists, &order);
            }
        }
    }
}

/// The thread that lets go of what the host is done with, when [`reaping`]:
/// dropping retired objects whose submissions have run ([`bury`]) and
/// resetting landed host lists for reuse ([`land`]). Both are the driver's
/// work (allocations destroyed, command allocators reset), and dropping ran
/// on the thread that landed the flights: up to 220 ms in single frames on
/// the relay ("landing: objects let go behind the flights" in the spike
/// line), with the title's reads of its memory waiting for that landing.
/// Only what is already due is handed over ([`bury_lag`] and [`land`]'s lag
/// are unchanged); without the thread (it could not start, or ended) it is
/// let go of in place, as before.
///
/// Ported from ProjectLeonida/mandy c0ff3fe6 (there from
/// Grimkaaah/Victory-Grimkaaah f2586ef, after mgrein's VIctory-7900XTX
/// a2cf68bb), GPL-3.0.
fn reaper() -> Option<&'static Reaper> {
    if !reaping() {
        return None;
    }
    static REAPER: OnceLock<Option<Reaper>> = OnceLock::new();
    REAPER
        .get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<Reaped>();
            let spawned = std::thread::Builder::new().name("victory-reaper".into()).spawn(move || {
                for what in rx {
                    let began = std::time::Instant::now();
                    let _reaping = crate::timeline::span(match what {
                        Reaped::Objects(_) => "reaper: retired objects dropped",
                        Reaped::Lists(_) => "reaper: landed lists reset and given back",
                    });
                    reap(what);
                    REAPED[0].fetch_add(1, Ordering::Relaxed);
                    REAPED[2].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                    REAPER_BACKLOG.fetch_sub(1, Ordering::Relaxed);
                }
            });
            match spawned {
                Ok(_) => {
                    tracing::info!("objects retired behind finished submissions and landed host lists are let go of by a thread of their own (VICTORY_REAPER=0: in place)");
                    Some(Reaper(tx))
                }
                Err(e) => {
                    tracing::warn!(error = %e, "no reaper thread: what the host is done with is let go of in place");
                    None
                }
            }
        })
        .as_ref()
}

/// Lets go of `object`, which no submission names any more (nothing queued
/// or in flight can read it), on the reaper's thread ([`reaper`]) at once,
/// or here when there is none or it is behind. For what was already past
/// [`bury_lag`] when it was put aside: the spare windows of
/// `crate::shadow` (a release of a mapped buffer can take 20 ms).
pub(crate) fn let_go_aside<T: 'static>(object: T) {
    let what = Reaped::Objects(vec![(0, Retired::Any(Box::new(object)))]);
    match reaper() {
        Some(reaper) => {
            if let Err(back) = reaper.reap(what) {
                reap(back);
            }
        }
        None => reap(what),
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    if reaping() {
        let _ = write!(
            text,
            "; the reaper let go of {} batches in {} ms, {} in place for its being behind, {} waiting",
            REAPED[0].load(Ordering::Relaxed),
            REAPED[2].load(Ordering::Relaxed) / 1000,
            REAPED[1].load(Ordering::Relaxed),
            REAPER_BACKLOG.load(Ordering::Relaxed),
        );
    }
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
/// Set at the first second of the frame line with 200 draws a frame or more:
/// the title draws its world (menus, logos and startup videos draw a few).
static WORLD_ENTERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the title has begun drawing its world ([`WORLD_ENTERED`]): what
/// `VICTORY_SKIP_INTRO` asks before it hurries a video along.
pub fn world_entered() -> bool {
    WORLD_ENTERED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Read-back buffers made since the start ([`Host::read_back_buffer`]):
/// count, bytes.
pub(crate) static READ_BACKS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes of send memory submissions gave back, kept for the next
/// (`send`'s spares), for the memory line.
pub(crate) fn send_spare_bytes() -> u64 {
    send::spare_bytes()
}

/// Short of commit (`crate::commit`): the send memory spares go.
pub(crate) fn shed_send_spares() -> u64 {
    send::shed()
}

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists,
/// and at the end of a phase of `crate::ab`).
#[cfg(feature = "diagnostics")]
pub(crate) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// Why [`host`] has none, when it tried and failed.
static REFUSED: OnceLock<windows::core::HRESULT> = OnceLock::new();

/// Whether [`host`] has no device for a reason that may pass: anything but
/// no adapter that matches (`DXGI_ERROR_NOT_FOUND`, as with
/// `VICTORY_D3D12_ADAPTER` set to none) or one that cannot do D3D12
/// (`DXGI_ERROR_UNSUPPORTED`). A driver that has given out as many devices
/// as it takes refuses the next with `DXGI_ERROR_DEVICE_REMOVED`.
pub(crate) fn refused_for_now() -> bool {
    const NOT_FOUND: i32 = 0x887A_0002_u32 as i32;
    const UNSUPPORTED: i32 = 0x887A_0004_u32 as i32;
    REFUSED.get().is_some_and(|e| !matches!(e.0, NOT_FOUND | UNSUPPORTED))
}

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            let _ = REFUSED.set(e.code());
            None
        }
    })
    .as_ref()
}

/// Identifies the selected hardware adapter after verifying the interfaces
/// needed by a native inline RayQuery backend.
pub struct DxrHardware {
    pub adapter: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub raytracing_tier: i32,
    pub shader_model: i32,
}

/// Checks the runtime's actual D3D12 device without loading a title.
pub fn dxr_hardware_support() -> Result<DxrHardware, &'static str> {
    let host = host().ok_or("no host D3D12 device is available")?;
    let adapter = host.adapter.as_ref().ok_or("D3D12 adapter identity is unavailable")?;
    // SAFETY: plain DXGI query on the adapter associated with this device.
    let desc = unsafe { adapter.GetDesc1() }.map_err(|_| "D3D12 adapter identity is unavailable")?;
    if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0
        || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c)
    {
        return Err("the selected D3D12 adapter is software-rendered");
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let mut supported_model = None;
    // SAFETY: correctly sized feature-query destinations and a direct command
    // list with its allocator kept alive. The list is never submitted.
    unsafe {
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .map_err(|_| "D3D12 could not query the ray tracing tier")?;
        if options.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_1.0 {
            return Err("DXR Tier 1.1 is unavailable");
        }
        for requested in [
            D3D_SHADER_MODEL_6_9,
            D3D_SHADER_MODEL_6_8,
            D3D_SHADER_MODEL_6_7,
            D3D_SHADER_MODEL_6_6,
        ] {
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: requested };
            match host.device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            ) {
                Ok(()) => {
                    supported_model = Some(model.HighestShaderModel.0);
                    break;
                }
                Err(e) if e.code() == windows::Win32::Foundation::E_INVALIDARG => {}
                Err(_) => return Err("D3D12 could not query the shader model"),
            }
        }
        if supported_model.is_none_or(|model| model < D3D_SHADER_MODEL_6_6.0) {
            return Err("Shader Model 6.6 is unavailable");
        }
        host.device.cast::<ID3D12Device5>().map_err(|_| "ID3D12Device5 is unavailable")?;
        let allocator: ID3D12CommandAllocator = host
            .device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(|_| "D3D12 could not create the direct command allocator")?;
        let list: ID3D12GraphicsCommandList = host
            .device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .map_err(|_| "D3D12 could not create the direct command list")?;
        list.Close().map_err(|_| "D3D12 could not close the direct command list")?;
        list.cast::<ID3D12GraphicsCommandList4>()
            .map_err(|_| "ID3D12GraphicsCommandList4 is unavailable")?;
    }
    let end = desc.Description.iter().position(|&unit| unit == 0).unwrap_or(desc.Description.len());
    Ok(DxrHardware {
        adapter: String::from_utf16_lossy(&desc.Description[..end]),
        vendor_id: desc.VendorId,
        device_id: desc.DeviceId,
        raytracing_tier: options.RaytracingTier.0,
        shader_model: supported_model.ok_or("D3D12 did not report a shader model")?,
    })
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            device = Some(victory_shader::emit::host::create_preferred_device()?);
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Streamline is given the device (DLSS, `VICTORY_DLSS`); for its
        // frame generation (`VICTORY_FRAMEGEN`) the direct queue is made
        // through its device proxy. Neither asked: as before.
        let queue: ID3D12CommandQueue = match crate::streamline::device_made(&device) {
            Some(queue) => queue,
            None => device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?,
        };
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        if let Some(desc) = adapter.as_ref().and_then(|a| a.GetDesc1().ok()) {
            // Who else holds the card's memory (`crate::cardusers`): the
            // system's budget for us fell by 2.3 to 4.3 GB in every run as
            // the world loaded, and DXGI says nothing of the others.
            crate::cardusers::start(desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart);
            // RDNA 4: a raw view's size through a handle of its own (`VICTORY_RAW_SIZE_HANDLE`).
            let rdna4 = victory_shader::emit::is_rdna4(desc.VendorId, desc.DeviceId);
            victory_shader::emit::set_host_rdna4(rdna4);
            let name = String::from_utf16_lossy(&desc.Description);
            tracing::info!(
                adapter = name.trim_end_matches('\0'),
                rdna4,
                vendor = format_args!("{:#06x}", desc.VendorId),
                device = format_args!("{:#06x}", desc.DeviceId),
                vram_mb = desc.DedicatedVideoMemory >> 20,
                "host D3D12 adapter"
            );
        }
        // The memory budgets (`VICTORY_MEM_BUDGET`) by the DXGI budgets of
        // this adapter, the one in use: decided and logged once, here.
        {
            let budget = |segment| {
                let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                adapter.as_ref()?.QueryVideoMemoryInfo(0, segment, &mut info).ok()?;
                Some(info.Budget)
            };
            crate::residency::adapter_memory(
                budget(DXGI_MEMORY_SEGMENT_GROUP_LOCAL),
                budget(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL),
            );
        }
        tracing::info!("host D3D12 device ready");
        // Which D3D12 runtime the device came from: the package's Agility
        // SDK copy in `D3D12\` (what Windows 10 needs), or the in-box one.
        let shipped = crate::pipeline::host::shipped_core();
        let core = crate::pipeline::host::runtime_core();
        match &core {
            Some((path, version)) => {
                let agility = shipped.as_ref().is_some_and(|s| {
                    std::fs::canonicalize(s).ok() == std::fs::canonicalize(path).ok()
                });
                tracing::info!(
                    sdk_version = version.map_or_else(|| "unknown".into(), |v| v.to_string()),
                    path = %path.display(),
                    source = if agility { "Agility SDK (package)" } else { "in-box" },
                    "D3D12 runtime"
                );
            }
            None => tracing::info!(source = "in-box d3d12.dll", "D3D12 runtime"),
        }
        // Said once here rather than only as one refusal per pipeline
        // (#168): without these flags nothing the title draws is made.
        if let Some(why) =
            crate::pipeline::host::runtime_refuses(crate::pipeline::host::DIRECTLY_INDEXED)
        {
            let hint = match &shipped {
                Some(s) => format!(
                    "{} is there but Windows did not load it: Windows 10 needs version 1909 \
                     or later with its updates installed (build 18363.1350 or newer) for it",
                    s.display()
                ),
                None => "D3D12\\D3D12Core.dll is missing beside victory.exe: \
                         unpack the whole package again"
                    .into(),
            };
            tracing::error!(
                %why,
                %hint,
                "the D3D12 runtime refuses directly indexed descriptor heaps (shader model 6.6), \
                 so every host pipeline will be refused; Windows 10's in-box runtime does this, \
                 and only a newer D3D12 runtime (the Agility SDK) takes them"
            );
        }
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(None),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests;
mod descriptor_fence;
mod replay;
#[cfg(test)]
pub(crate) use replay::WAITING_FOR_REPLAY;
pub(crate) use descriptor_fence::{SharedReaders, shared_descriptor_readers, try_descriptor_publication};
#[cfg(test)]
pub(crate) use descriptor_fence::vacate_counts;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 32;

/// Pooled indirect-batch UAV buffer in `D3D12_RESOURCE_STATE_COMMON`, shared
/// across all `HostList`s so idle lists never retain duplicate VRAM buffers.
struct BatchBuf(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter the pool only after
// their owning list's last GPU submission has completed and transitioned them
// back to COMMON.
unsafe impl Send for BatchBuf {}

static SPARE_BATCH: Mutex<Vec<BatchBuf>> = Mutex::new(Vec::new());
const SPARE_BATCH_MAX: usize = 64;

fn take_batch_buffer(size: u64) -> Option<ID3D12Resource> {
    if let Some(BatchBuf(buf)) = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        return Some(buf);
    }
    let made = host()?.uav_buffer(size)?;
    name(&made, || format!("indirect batches {size:#x}"));
    Some(made)
}

/// Whether the indirect-work budget buffers of a host list let go are kept
/// for the next list that asks (on by default; `VICTORY_LIST_BUDGET_POOL=0`:
/// each list makes its own, as before). Host lists are pooled
/// (`list::IDLE`), but the pool sheds lists short of commit and trims what
/// nobody took: in the run of 2026-11-28 00:00, with
/// `VICTORY_RESIDENT_BATCH=1`, the two budget buffers of new lists were 178
/// of the 245 ms a 5 s line waited for new memory (614 and 613 of them),
/// each a buffer of 256 bytes that takes 64 KiB.
fn budget_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_BUDGET_POOL").is_none_or(|v| v != "0"))
}

/// The most budget buffers of each kind kept (64 KiB each).
const SPARE_BUDGET_MAX: usize = 128;

/// A budget buffer let go: the mapped one with its address, or the card's.
enum SpareBudget {
    Mapped(ID3D12Resource, usize),
    Card(ID3D12Resource),
}
// SAFETY: D3D12 resources are free-threaded; a spare is touched by nobody
// until a list takes it, and every submission that used it has finished
// (it comes back through `retire`).
unsafe impl Send for SpareBudget {}

/// Spare budget buffers: the mapped ones, the card's.
static SPARE_BUDGETS: Mutex<(Vec<SpareBudget>, Vec<SpareBudget>)> = Mutex::new((Vec::new(), Vec::new()));

/// Budget buffers taken from the spares and made new, since the start
/// (said with the 5 s line of new memory waited for, `waits::note`).
pub(crate) static BUDGETS_REUSED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A list's budget buffers on their way back to the spares: retired with
/// the list (`retire`), so they come back once every submission running
/// when the list went has finished.
struct BudgetsBack(Vec<SpareBudget>);

impl Drop for BudgetsBack {
    fn drop(&mut self) {
        let mut spare = SPARE_BUDGETS.lock().unwrap_or_else(|e| e.into_inner());
        for b in self.0.drain(..) {
            let pool = match b {
                SpareBudget::Mapped(..) => &mut spare.0,
                SpareBudget::Card(_) => &mut spare.1,
            };
            if pool.len() < SPARE_BUDGET_MAX {
                pool.push(b);
            }
        }
    }
}

/// A mapped budget buffer from the spares.
fn take_spare_mapped() -> Option<(ID3D12Resource, usize)> {
    if !budget_pool() {
        return None;
    }
    match SPARE_BUDGETS.lock().unwrap_or_else(|e| e.into_inner()).0.pop() {
        Some(SpareBudget::Mapped(b, d)) => Some((b, d)),
        _ => None,
    }
}

/// A card budget buffer from the spares (in the common state: every list
/// that used it ended it so, `HostList::card_budget_out`).
fn take_spare_card() -> Option<ID3D12Resource> {
    if !budget_pool() {
        return None;
    }
    match SPARE_BUDGETS.lock().unwrap_or_else(|e| e.into_inner()).1.pop() {
        Some(SpareBudget::Card(b)) => Some(b),
        _ => None,
    }
}

fn give_batch_buffers(buffers: Vec<ID3D12Resource>) {
    if buffers.is_empty() {
        return;
    }
    let limit = if keep_freed() { SPARE_BATCH_MAX } else { 16 };
    let mut overflow = Vec::new();
    {
        let mut spare = SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner());
        for buf in buffers {
            if spare.len() < limit {
                spare.push(BatchBuf(buf));
            } else {
                overflow.push(buf);
            }
        }
    }
    drop(overflow);
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// The list's own allocator (`VICTORY_SHARED_ALLOCATORS=0`), else none:
    /// it records on a shared one ([`cmdalloc`], `using`).
    allocator: Option<ID3D12CommandAllocator>,
    /// With barriers held and joined (`rec`).
    pub(crate) list: rec::Rec,
    title_heaps: Mutex<Vec<std::sync::Arc<crate::descriptor::host::HostHeap>>>,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Plane-1 (stencil) states for two-plane depth/stencil textures only
    /// (`HostTexture::two_planes()`). Never locked or consulted for colour or
    /// single-plane textures.
    stencil_states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// The list that runs those transitions just before this one, made
    /// when the list first has such transitions ([`lazy_prelude`]).
    prelude: OnceLock<Option<ListPrelude>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// Last asynchronous execution of this recording, including readback.
    last_late: std::sync::atomic::AtomicU64,
    /// Fast rejection for recordings that have never had an exact copy.
    has_draw_input_writer: std::sync::atomic::AtomicBool,
    /// Set whenever any GPU write (`Shadow::gpu_writes` / `place_copy` /
    /// `MergeSubranges`) touches this list, including in-place and
    /// `VICTORY_WC_NO_BACK` targets that skip `Step::GpuWrite` (F-09).
    has_gpu_uav_write: std::sync::atomic::AtomicBool,
    /// Cached result of replay immutability analysis computed once at `Close()`
    /// when `VICTORY_PREBUILD_V2=1` (always `false` when `VICTORY_PREBUILD_V2=0`).
    concurrent_replay_safe: std::sync::atomic::AtomicBool,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    #[cfg(feature = "diagnostics")]
    pub(crate) rr_trace: crate::rr_observe::ListTrace,
    /// One diagnostic color probe recorded on this list, taken on submission.
    #[cfg(feature = "diagnostics")]
    pub(crate) fsr_color: Mutex<Option<crate::capture::fsr_color::Probe>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// The shared allocator the list records on, or recorded on, until its
    /// run is over (the next reset, or the list's end). Last: it goes after
    /// the lists themselves.
    using: Mutex<Option<cmdalloc::Use>>,
    /// The same of its prelude's last recording.
    prelude_using: Mutex<Option<cmdalloc::Use>>,
}

/// Bytes of the buffers host lists keep for themselves, from recording to
/// recording: in the PC's memory (the indirect-work budget's mapped words,
/// 64 KiB each as committed buffers), on the card (its copy there and the
/// indirect arguments' scratch, grown to the largest execution).
pub(crate) static LIST_BUFFERS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What a committed buffer of `size` bytes takes (64 KiB at least).
fn committed_bytes(size: u64) -> u64 {
    size.max(1).next_multiple_of(64 << 10)
}

impl Drop for HostList {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        #[cfg(feature = "diagnostics")]
        if self.fsr_color.get_mut().unwrap_or_else(|e| e.into_inner()).take().is_some() {
            crate::capture::fsr_color::discarded();
        }
        if let Some(Some(_)) = self.budget.get() {
            LIST_BUFFERS[0].fetch_sub(committed_bytes(256), Relaxed);
        }
        let mut card = 0;
        if let Some(Some(_)) = self.card_budget.get() {
            card += committed_bytes(256);
        }
        if let Some((_, cap)) = &*self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()) {
            card += *cap;
        }
        LIST_BUFFERS[1].fetch_sub(card, Relaxed);
        if budget_pool() {
            let mut back = Vec::new();
            if let Some(Some((b, d))) = self.budget.take() {
                back.push(SpareBudget::Mapped(b, d));
            }
            if let Some(Some(b)) = self.card_budget.take() {
                back.push(SpareBudget::Card(b));
            }
            if !back.is_empty() {
                retire(BudgetsBack(back));
            }
        }
    }
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// A host list's prelude: its own allocator (none with shared ones,
/// [`cmdalloc`]) and a closed list.
type ListPrelude = (Option<ID3D12CommandAllocator>, ID3D12GraphicsCommandList);

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`): once,
/// then from the store of our own passes (`crate::own`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    crate::own::compile(source, entry, target)
}

/// The passes of ours this module and `host/` compile, as they compile them
/// (`crate::own::prebuild`).
pub(crate) fn own_passes() -> Vec<crate::own::Pass> {
    let mut all: Vec<crate::own::Pass> = vec![
        (PLANE_CORNERS.to_owned(), "corner", "vs_5_1"),
        (PLANE_STEPS.to_owned(), "plane", "ps_5_1"),
        (PLANE_FLOATS.to_owned(), "plane", "ps_5_1"),
        (CARD_COMPARE.to_owned(), "main", "cs_5_1"),
    ];
    all.extend(awake::own_passes());
    all.extend(send::own_passes());
    all.extend(upcheck::own_passes());
    all
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With `VICTORY_GEOMETRY_TRACE=1` (diagnostics builds), likewise: clamped
/// records looked at again where they ran, those that ran empty where the
/// arguments asked for work by then, those that ran other counts, and draws
/// whose counts reached past their vertex or index buffer
/// (`crate::indirect::check`).
static ARGUMENT_CHECKS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether lists' budget buffers hold those notes too.
fn argument_checks() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        geomtrace::checks()
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// The budget buffer's words after the first: the clamp's four notes, and
/// with [`argument_checks`] the four of the look after it.
fn budget_notes() -> usize {
    if argument_checks() { 8 } else { 4 }
}

/// [`stale_reads_text`]'s counts since the start, summed up where the frame
/// line takes them: up to a second behind the executions. Read by the
/// phases of `VICTORY_AB` as well (`crate::ab`, diagnostics builds).
pub(crate) static STALE_READS_EVER: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// [`indirect_reads_text`]'s counts since the start (by `crate::draw::reads`),
/// summed up where the frame line takes them and not where an execution
/// counts: up to a second behind. For the phases of `VICTORY_AB`
/// (`crate::ab`).
#[cfg(feature = "diagnostics")]
pub(crate) static INDIRECT_READS_EVER: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The frame line's part on indirect executions that read their record from
/// a batch kept open over dispatches (`VICTORY_INDIRECT_BATCH=2`) although a
/// shader write to their arguments was recorded since the batch's pass
/// (`crate::draw::take_stale_reads`): proven and possible ones, a frame and
/// since the start; and the batches `VICTORY_INDIRECT_BATCH_SAFE=1` ended
/// for one instead.
fn stale_reads_text(frames: f64) -> String {
    let now = crate::draw::take_stale_reads();
    let ever: [u64; 6] =
        std::array::from_fn(|i| STALE_READS_EVER[i].fetch_add(now[i], Ordering::Relaxed) + now[i]);
    let per = |i: usize| now[i] as f64 / frames;
    let by_address = crate::pipeline::by_address_counts();
    format!(
        "; indirect executions that read a record from a batch kept open over dispatches (VICTORY_INDIRECT_BATCH=2), clamped before \
         a write to their arguments: PROVEN (a dispatch of the same list since the batch's pass was declared to write the record's \
         bytes through a view of that extent) {:.2} dispatches and {:.2} others a frame, {} and {} since the start; POSSIBLE (a write elsewhere in the copy or by \
         another thread's list, a root view, which is declared from its address to the copy's end, or a dispatch since that picks \
         views by index or stores by address, which nobody declares) {:.2} \
         dispatches and {:.2} others a frame, {} and {} since the start; batches ended for one instead (VICTORY_INDIRECT_BATCH_SAFE \
         now {}): {:.2} for a proven and {:.2} for a possible one a frame, {} and {} since the start. Compute shaders translated that can store by address: {} of {} (and {} shaders of any stage with \
         no program known, taken so): each dispatch of one makes the rest of its batch possible. Not told at all: a write of a \
         kind none of these names",
        per(0),
        per(1),
        ever[0],
        ever[1],
        per(2),
        per(3),
        ever[2],
        ever[3],
        u8::from(crate::draw::batch_safe()),
        per(4),
        per(5),
        ever[4],
        ever[5],
        by_address[1],
        by_address[0],
        by_address[2],
    )
}

/// The frame line's part on indirect executions of one record: where they
/// read their clamped arguments (`crate::draw::reads`), and what the looks
/// at them found ([`ARGUMENT_CHECKS`]).
#[cfg(feature = "diagnostics")]
fn indirect_reads_text(frames: f64) -> String {
    use crate::draw::reads::{ALONE, BATCH, BATCHES, LATE, WINDOW, WINDOWS};
    let (n, mode, windows) = crate::draw::take_indirect_reads();
    for (ever, taken) in INDIRECT_READS_EVER.iter().zip(n) {
        ever.fetch_add(taken, Ordering::Relaxed);
    }
    let per = |v: u64| v as f64 / frames;
    let checks: [u64; 4] = std::array::from_fn(|i| ARGUMENT_CHECKS[i].swap(0, Ordering::Relaxed));
    format!(
        "; indirect executions of one record per frame (VICTORY_INDIRECT_BATCH now {mode}, VICTORY_INDIRECT_WINDOW now {}): \
         {:.0} read a batch ({:.0} batches opened), {:.0} of them a batch a dispatch was recorded after; {:.0} read a window clamped \
         before ({:.0} windows clamped ahead); {:.0} clamped alone; clamped records looked at again where they ran \
         (VICTORY_GEOMETRY_TRACE=1: now {}): {:.1}, of them {:.2} ran empty where the arguments asked for work by then (budget refusals \
         among them), {:.2} ran other counts, {:.2} draws reached past their vertex or index buffer",
        u8::from(windows),
        per(n[BATCH]),
        per(n[BATCHES]),
        per(n[LATE]),
        per(n[WINDOW]),
        per(n[WINDOWS]),
        per(n[ALONE]),
        if geomtrace::checks() { "on" } else { "off" },
        per(checks[0]),
        per(checks[1]),
        per(checks[2]),
        per(checks[3]),
    )
}

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if dred_any()
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if dred_any()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping, and whether it lies in the card's own memory the CPU maps
/// ([`scratch_card`]) rather than in the PC's.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// Scratch chunks in the card's memory no list holds ([`scratch_card`]), at
/// most [`SPARE_CARD_MOST`] bytes of them.
static SPARE_CARD: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// The most bytes of scratch chunks in the card's memory kept while no list
/// holds them.
const SPARE_CARD_MOST: u64 = 256 << 20;

/// Of scratch chunks in the card's memory ([`scratch_card`]; not in
/// [`ALIVE`], which counts those in the PC's memory): chunks alive and their
/// bytes, then of those the chunks no list holds and their bytes.
static ALIVE_CARD: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line ([`scratch_card_line`]): bytes of scratch
/// chunks lists took in the card's memory and in the PC's (kept or made),
/// and new chunks the card's budget put in the PC's memory with
/// [`scratch_card`] on ([`crate::vram::helper_fits`]).
static SCRATCH_TAKEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// `VICTORY_SCRATCH_CARD`.
const SCRATCH_CARD: &str = "VICTORY_SCRATCH_CARD";

/// Whether lists' scratch chunks (constant buffers of tables made afresh,
/// root constant buffers, rectangles' corners, the batch pass's job table)
/// lie in the card's own memory, which the CPU maps and writes through the
/// bus (`D3D12_HEAP_TYPE_GPU_UPLOAD`, a resizable BAR), instead of upload
/// memory in the PC's, whose every first read by the card crosses the bus
/// (`VICTORY_SCRATCH_CARD=1`; off by default; `VICTORY_AB` may turn it in
/// diagnostics builds).
///
/// The same bytes go to the same offsets of a chunk of the same size: only
/// where the chunk lies changes. The CPU only writes scratch (the fills of
/// `HostList::defer_fill`, the tables' constants, the job table): a read of
/// the mapping would cross the bus, but none is made. Where the system
/// offers no such memory ([`Host::mapped_card_memory`]) or making a chunk
/// there fails, the chunk is made in the PC's memory as before. The card's
/// budget comes first ([`crate::vram::helper_fits`], as windows of title
/// memory on the card): a new chunk goes there only while what is in use
/// stays `VICTORY_HELPERS_CARD_MARGIN` points under the texture line; idle
/// chunks there are kept up to [`SPARE_CARD_MOST`] while the card is under
/// the line, and let go when it is tight, short of commit, or the switch is
/// off ([`card_chunk_kept`], [`trim_card_chunks`]). Chunks larger than
/// [`SCRATCH_CHUNK`] (one-off buffers) stay in the PC's memory.
///
/// Off by default: ported from ProjectLeonida/mandy 7b907de5 (GPL-3.0),
/// where the card's busy time fell 0.9 to 1.7 ms a frame (RTX 4060 Ti
/// 16 GB, PCIe 4.0 x8), but not measured on our cards; the owner's card
/// runs at 85 to 98 % of its budget, where the budget rule mostly keeps the
/// chunks in the PC's memory anyway; and the send memory in the card's
/// (`VICTORY_SEND_BAR`) cost the submitting thread 8-9 ms a frame instead
/// of 3 for its fills here. An A/B (`VICTORY_AB=20,VICTORY_SCRATCH_CARD`)
/// decides.
fn scratch_card() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick(SCRATCH_CARD) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on(SCRATCH_CARD);
        if on {
            tracing::info!("lists' scratch chunks in the card's memory the CPU maps while the card's budget has room (VICTORY_SCRATCH_CARD)");
        }
        on
    })
}

/// Whether the per-frame scratch line is written: the switch is on, or
/// `VICTORY_AB` turns it.
fn scratch_card_named() -> bool {
    #[cfg(feature = "diagnostics")]
    if crate::ab::bit(SCRATCH_CARD).is_some() {
        return true;
    }
    scratch_card()
}

/// Where a new scratch chunk is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkHome {
    /// In the card's memory the CPU maps.
    Card,
    /// In the PC's memory: not asked for, or the system has no such memory.
    Pc,
    /// In the PC's memory, asked for the card's: the card's budget has no
    /// room for it.
    PcForBudget,
}

/// Where a new chunk goes: `asked` ([`scratch_card`]), `mapped` (the system
/// offers card memory the CPU maps), `fits` (the card's budget has room;
/// asked only when the rest would put it there).
fn chunk_home(asked: bool, mapped: bool, fits: impl FnOnce() -> bool) -> ChunkHome {
    if !(asked && mapped) {
        ChunkHome::Pc
    } else if fits() {
        ChunkHome::Card
    } else {
        ChunkHome::PcForBudget
    }
}

/// Whether a chunk in the card's memory a list gives back is kept for the
/// next: with the pool, the switch on, and the card under the texture line
/// (not tight or over, `crate::vram::State`).
fn card_chunk_kept(pool: bool, asked: bool, state: crate::vram::State) -> bool {
    pool && asked && state < crate::vram::State::Tight
}

#[cfg(test)]
mod scratch_card_tests {
    use super::{ChunkHome, card_chunk_kept, chunk_home};
    use crate::vram::State;

    /// A chunk goes to the card only when asked, offered and within the
    /// card's budget; the budget is asked only when it decides.
    #[test]
    fn a_chunk_goes_to_the_card_only_asked_offered_and_within_the_budget() {
        let never = || -> bool { panic!("the budget was asked for nothing") };
        assert_eq!(chunk_home(false, true, never), ChunkHome::Pc);
        assert_eq!(chunk_home(false, false, never), ChunkHome::Pc);
        assert_eq!(chunk_home(true, false, never), ChunkHome::Pc);
        assert_eq!(chunk_home(true, true, || true), ChunkHome::Card);
        assert_eq!(chunk_home(true, true, || false), ChunkHome::PcForBudget);
    }

    /// Idle chunks in the card's memory are kept only with the pool and the
    /// switch on, and while the card is under its texture line.
    #[test]
    fn idle_chunks_on_the_card_are_kept_only_under_the_line() {
        for state in [State::Calm, State::Roomy] {
            assert!(card_chunk_kept(true, true, state));
            assert!(!card_chunk_kept(false, true, state));
            assert!(!card_chunk_kept(true, false, state));
        }
        for state in [State::Tight, State::Over] {
            assert!(!card_chunk_kept(true, true, state));
        }
    }
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`], or [`SPARE_CARD`]
/// with [`scratch_card`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    let asked = scratch_card();
    if asked
        && scratch_pool()
        && let Some(chunk) = SPARE_CARD.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE_CARD[2].fetch_sub(1, Ordering::Relaxed);
        ALIVE_CARD[3].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        SCRATCH_TAKEN[0].fetch_add(size, Ordering::Relaxed);
        return Some(chunk);
    }
    let home = if asked {
        chunk_home(asked, host.mapped_card_memory(), || crate::vram::helper_fits(host.video_memory(), size))
    } else {
        ChunkHome::Pc
    };
    if home == ChunkHome::Card
        && let Some((buffer, data)) = host.mapped_card_buffer(size, false)
    {
        name(&buffer, || "list scratch in the card's memory".into());
        ALIVE_CARD[0].fetch_add(1, Ordering::Relaxed);
        ALIVE_CARD[1].fetch_add(size, Ordering::Relaxed);
        SCRATCH_TAKEN[0].fetch_add(size, Ordering::Relaxed);
        return Some(Chunk {
            buffer,
            data: data as usize,
            card: true,
        });
    }
    if home == ChunkHome::PcForBudget {
        SCRATCH_TAKEN[2].fetch_add(1, Ordering::Relaxed);
    }
    // (In the PC's memory, as before; also where the card's could not be had.)
    SCRATCH_TAKEN[1].fetch_add(size, Ordering::Relaxed);
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "list scratch".into());
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        card: false,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool. Those in the card's memory as [`card_chunk_kept`]
/// says, short of commit never (on the card they are charged twice,
/// `crate::commit`).
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    let card_kept = chunks.iter().any(|(c, _)| c.card)
        && card_chunk_kept(scratch_pool(), scratch_card(), crate::vram::last().0)
        && !crate::commit::short();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            if chunk.card {
                let back = if card_kept {
                    SPARE_CARD.lock().unwrap_or_else(|e| e.into_inner()).give(chunk, size, SPARE_CARD_MOST)
                } else {
                    Some(chunk)
                };
                match back {
                    None => {
                        ALIVE_CARD[2].fetch_add(1, Ordering::Relaxed);
                        ALIVE_CARD[3].fetch_add(size, Ordering::Relaxed);
                    }
                    Some(chunk) => {
                        ALIVE_CARD[0].fetch_sub(1, Ordering::Relaxed);
                        ALIVE_CARD[1].fetch_sub(size, Ordering::Relaxed);
                        freed.push(chunk);
                    }
                }
                continue;
            }
            let back = if scratch_pool() {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() { SPARE_KEPT } else { SPARE_MOST };
                // (`VICTORY_SPARES_BY_COMMIT=1`: less as commit runs short.)
                let limit = crate::commit::spares_now(limit, crate::commit::FLOOR_SCRATCH);
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Lets go of the scratch chunks kept idle, when the system is short of
/// memory (`VICTORY_RESIDENCY=1`, [`crate::residency::pressured`]).
/// Whether read-back buffers are kept for the next read back of their size
/// (`VICTORY_READ_BACK_POOL=0`: one made for each, as before).
///
/// The title's read-backs and the textures it reads on the CPU
/// (`crate::texback`) made a committed read-back buffer each: 165,200
/// (33.6 GB) in the 8.5 min of the run of 2026-11-27 20:55, some 320 a
/// second, each a driver allocation in the PC's memory and a release.
fn read_back_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK_POOL").is_none_or(|v| v != "0"))
}

/// Read-back buffers up to this size are pooled, each a power of two.
const READ_BACK_POOLED: u64 = 16 << 20;
/// The smallest size made for the pool.
const READ_BACK_LEAST: u64 = 64 << 10;
/// Spare read-back bytes kept at most (`VICTORY_READ_BACK_SPARE_MB`, 64;
/// less as commit runs short with `VICTORY_SPARES_BY_COMMIT=1`).
fn read_back_spare_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_READ_BACK_SPARE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(64) << 20)
}

/// The size a pooled read-back of `size` bytes is made at: a power of two
/// from 64 KiB, or `size` itself past [`READ_BACK_POOLED`] (not pooled).
pub(crate) fn read_back_class(size: u64) -> u64 {
    if size > READ_BACK_POOLED { size.max(1) } else { size.max(READ_BACK_LEAST).next_power_of_two() }
}

/// Whether a buffer of `width` bytes is one the pool keeps.
fn read_back_pooled_width(width: u64) -> bool {
    (READ_BACK_LEAST..=READ_BACK_POOLED).contains(&width) && width.is_power_of_two()
}

/// Read-back buffers no list holds.
static READ_BACK_SPARE: Mutex<Spare<ID3D12Resource>> = Mutex::new(Spare::new());

/// Since the start: read-backs given a kept buffer, buffers kept when given
/// back, buffers let go when given back (past the most kept).
pub(crate) static READ_BACK_POOL: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Spare read-back buffers kept now, and their bytes.
pub(crate) fn read_back_spares() -> (usize, u64) {
    let spare = READ_BACK_SPARE.lock().unwrap_or_else(|e| e.into_inner());
    (spare.kept.len(), spare.bytes)
}

/// A list is done with these read-back buffers (it was reset: its
/// submissions have run, and what they read back is in title memory):
/// kept for the next read back of their size, or let go.
pub(crate) fn give_read_backs(buffers: Vec<ID3D12Resource>) {
    if buffers.is_empty() || !read_back_pool() {
        return;
    }
    let most = crate::commit::spares_now(read_back_spare_most(), crate::commit::FLOOR_READ_BACKS);
    let mut freed = Vec::new();
    {
        let mut spare = READ_BACK_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for buffer in buffers {
            // SAFETY: a plain query of a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            if !read_back_pooled_width(width) {
                freed.push(buffer);
                continue;
            }
            match spare.give(buffer, width, most) {
                None => {
                    READ_BACK_POOL[1].fetch_add(1, Ordering::Relaxed);
                }
                Some(buffer) => {
                    READ_BACK_POOL[2].fetch_add(1, Ordering::Relaxed);
                    freed.push(buffer);
                }
            }
        }
    }
    // Let go outside the lock.
    drop(freed);
}

/// Short of commit (`crate::commit`): spare scratch chunks, command
/// allocators and indirect batch buffers go; the bytes counted.
pub(crate) fn shed_spares() -> u64 {
    let bytes = trim_spare_chunks();
    // Read-back buffers past a floor: they are made hundreds of times a
    // second, and one made again takes its commit at once all the same.
    let read_backs = {
        let mut spare = READ_BACK_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        while spare.bytes > crate::commit::FLOOR_READ_BACKS {
            let (buffer, size) = spare.kept.remove(0);
            spare.bytes -= size;
            gone.push((buffer, size));
        }
        gone
    };
    let bytes = bytes + read_backs.iter().map(|(_, s)| *s).sum::<u64>();
    drop(read_backs);
    // Lists' upload buffers past a floor, for the same reason.
    let bytes = bytes + uppool::trim(uppool::SHED_FLOOR);
    cmdalloc::trim_spares();
    let batches = std::mem::take(&mut *SPARE_BATCH.lock().unwrap_or_else(|e| e.into_inner()));
    drop(batches);
    bytes
}

fn trim_spare_chunks() -> u64 {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            return trim_card_chunks();
        }
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
    bytes + trim_card_chunks()
}

/// Lets go of the scratch chunks in the card's memory no list holds
/// ([`SPARE_CARD`]); the bytes. When ours is shed, and once a second while
/// [`card_chunk_kept`] would not keep them ([`sweep`]).
fn trim_card_chunks() -> u64 {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE_CARD.lock().unwrap_or_else(|e| e.into_inner());
        if spare.kept.is_empty() {
            return 0;
        }
        spare.bytes = 0;
        std::mem::take(&mut spare.kept)
    };
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE_CARD[0].fetch_sub(count, Ordering::Relaxed);
    ALIVE_CARD[1].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE_CARD[2].fetch_sub(count, Ordering::Relaxed);
    ALIVE_CARD[3].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
    bytes
}

/// The frame-rate line of lists' scratch in the card's memory
/// ([`scratch_card`]), while the switch is on or `VICTORY_AB` turns it: per
/// frame the MB of chunks lists took there and in the PC's memory, the new
/// chunks the card's budget kept in the PC's memory; the MB of chunks alive
/// there now, and of those idle.
fn scratch_card_line(frames: f64) {
    let [card, pc, refused] = [0, 1, 2].map(|i| SCRATCH_TAKEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if !scratch_card_named() {
        return;
    }
    let mb = |b: f64| b / f64::from(1u32 << 20);
    let [chunks, bytes, _, idle] = [0, 1, 2, 3].map(|i| ALIVE_CARD[i].load(Ordering::Relaxed));
    let mapped = host().is_some_and(Host::mapped_card_memory);
    tracing::info!(
        "lists' scratch per frame: {:.1} MB of chunks taken in the card's memory, {:.1} MB in the PC's, {refused:.2} new chunks \
         kept in the PC's memory by the card's budget; {chunks} chunks of {} MB in the card's memory now ({} MB idle) \
         (VICTORY_SCRATCH_CARD: now {}; card memory the CPU maps: {})",
        mb(card),
        mb(pc),
        bytes >> 20,
        idle >> 20,
        if scratch_card() { "on" } else { "off" },
        if mapped { "yes" } else { "no" }
    );
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
// A piece's record in `hashes` (`CARD_HASH_STRIDE`), and where the masks of
// changed 4 KiB parts begin in `differs` (`CARD_MASKS_AT`).
#define STRIDE 144u
#define MASKS_AT 1048576u
// Where each compared piece's sixteen parts' hashes (32 bits each) go:
// 64 bytes per result dword (`CARD_PARTS_AT`).
#define PARTS_AT 2097152u
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored);
                   // + 4: a hash of each 4 KiB part too, and with a compare its mask
};
ByteAddressBuffer now : register(t0);
// 144 bytes per piece of the copy: the hash of its bytes when they were last
// sent up (or hashed whole, the first time), then a 64-bit hash of each of
// its sixteen parts of 4 KiB, made with it (`compare` + 4).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
// Of each part of 4 KiB, each thread's hash of what it read there.
groupshared uint2 subs[16][64];
groupshared uint mask;
uint2 mix2(uint2 s, uint4 v) {
    s = (s ^ v.xy) * uint2(0x9E3779B1u, 0x85EBCA77u);
    s = (s ^ v.zw) * uint2(0xC2B2AE3Du, 0x27D4EB2Fu);
    return uint2(s.x ^ (s.y >> 15), s.y ^ (s.x >> 13));
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint mode = compare & 3u;
    bool masks = (compare & 4u) != 0u;
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    // The parts are those of title memory: only where the piece begins on a
    // 64 KiB boundary of it (not the first of a copy that begins inside one).
    bool aligned = lo + skew == piece * 65536u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    if (masks) {
        [unroll]
        for (uint k = 0u; k < 16u; ++k) subs[k][thread] = uint2(thread * 0x01000193u + k, k * 0x27D4EB2Fu + thread);
    }
    if (thread == 0u) mask = 0u;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        if (masks) {
            // The first four in one part, the next four in the next.
            uint q = min((at - lo) >> 12, 15u);
            uint q1 = min((at + 4096u - lo) >> 12, 15u);
            uint2 a = subs[q][thread];
            a = mix2(mix2(mix2(mix2(a, v0), v1), v2), v3);
            subs[q][thread] = a;
            uint2 b = subs[q1][thread];
            b = mix2(mix2(mix2(mix2(b, v4), v5), v6), v7);
            subs[q1][thread] = b;
        }
    }
    [loop]
    for (; at < hi; at += 1024u) {
        uint4 v = now.Load4(at);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        if (masks) {
            uint q = min((at - lo) >> 12, 15u);
            subs[q][thread] = mix2(subs[q][thread], v);
        }
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (masks && thread < 16u) {
        // Part `thread`: its threads' hashes in order.
        uint2 p = uint2(0x2545F491u + thread, 0x6C8E9CF5u ^ (thread * 0x9E3779B9u));
        [loop]
        for (uint j = 0u; j < 64u; ++j) p = mix2(p, uint4(subs[thread][j], j, thread));
        uint where = piece * STRIDE + 16u + thread * 8u;
        if (mode != 0u && any(p != hashes.Load2(where))) InterlockedOr(mask, 1u << thread);
        if (mode != 1u) hashes.Store2(where, p);
        // What the part held as compared, for the landing to tell bytes that
        // came down after it (`land::part_hash`).
        if (mode != 0u) differs.Store(PARTS_AT + (out_at / 4u + id.x) * 64u + thread * 4u, p.x ^ (p.y * 3u));
    }
    if (thread == 16u) {
        h = parts[0];
        [loop]
        for (uint i = 1u; i < 64u; ++i) {
            h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            h = h.yzwx ^ (h >> 15);
        }
        if (mode != 0u) {
            // The flag, and above it 31 bits of the hash (`torn`).
            uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
            differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * STRIDE)) ? 1u : 0u));
            // With the copy-back on its own thread: the next compare of the
            // piece finds what is written from here on.
            if (mode == 2u) hashes.Store4(piece * STRIDE, h);
        } else {
            hashes.Store4(piece * STRIDE, h);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // The parts that changed, and the top bit where they are known (`land::fold_mask`).
    if (masks && mode != 0u && thread == 0u) differs.Store(MASKS_AT + out_at + id.x * 4u, aligned ? (mask | 0x80000000u) : 0u);
}
"#;

/// Bytes of a piece's record in a copy's hashes on the card
/// ([`CARD_COMPARE`]'s `STRIDE`): the piece's hash, then a 64-bit hash of
/// each of its sixteen 4 KiB parts (`crate::land::mask`).
pub(crate) const CARD_HASH_STRIDE: u64 = 16 + 16 * 8;
/// Where the masks of changed parts begin in the compare's results
/// ([`CARD_COMPARE`]'s `MASKS_AT`): past the flags' megabyte, at the same
/// dword for the same piece.
pub(crate) const CARD_MASKS_AT: u64 = 1 << 20;
/// Where each compared piece's parts' hashes begin in the compare's results
/// ([`CARD_COMPARE`]'s `PARTS_AT`): 16 dwords per result dword.
pub(crate) const CARD_PARTS_AT: u64 = 2 << 20;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        // (The parts' hashes and masks too: `crate::land::mask`.)
        let mode = mode | if crate::land::mask() != crate::land::Mask::Off { 4 } else { 0 };
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, compare passes after the lists, and the ranges those compared
/// (a pass each without [`join_compares`]).
static CARD_PASSES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The lane's "card copies" stage cut in parts, nanoseconds since the last
/// frame line: in `Host::card_before` what changed and the plans ahead of the
/// sends (0), the bytes taken into upload memory (1), the sync list recorded
/// and sent (2), the declared ranges planned (3), the compare list recorded
/// (4); and the whole stage (5), whose rest is outside `card_before`
/// (`picked::declare`, `declared_writes`, the placed copies noted).
static CARD_SPLIT: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The lane's "heaps" stage cut in parts, nanoseconds since the last frame
/// line: waiting for the heaps' records (0), the slots that waited for a
/// texture made (1), the heaps the lists bound gathered (2).
static HEAPS_SPLIT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Times consecutive parts of [`CARD_SPLIT`].
struct CardSplit(std::time::Instant);

impl CardSplit {
    fn begin() -> CardSplit {
        CardSplit(std::time::Instant::now())
    }

    /// What came since the last part was part `i`.
    fn part(&mut self, i: usize) {
        let now = std::time::Instant::now();
        CARD_SPLIT[i].fetch_add((now - self.0).as_nanos() as u64, Ordering::Relaxed);
        self.0 = now;
    }
}

/// Whether the compares of ranges of one copy in the card's memory whose
/// pieces and result places follow each other go in one pass
/// (`VICTORY_JOIN_COMPARES=0`: a pass each, as before; `VICTORY_AB` may
/// turn it in diagnostics builds).
///
/// After the lists of every submission the compare ran a pass per declared
/// range: two root views and six constants set and one dispatch each, some
/// 395 a frame (the line `our passes over copies in the card's memory`),
/// each recorded by the submitting thread and run by the card. Joined, the
/// same pieces are hashed and flagged at the same places: [`CARD_COMPARE`]
/// takes piece `first + i` and writes its flag, mask and parts at result
/// dword `out_at / 4 + i`, and reads nothing else of a range (not its
/// offsets), so two passes are joined only where the second goes on at both,
/// with the same copy, hashes, size, mode and skew ([`joined_compares`]).
/// The pieces of a joined pass are all distinct, as they were in its parts.
/// Ported from ProjectLeonida/mandy f2037119 (after edsuuu/VI-BR-PORT
/// 2f59f1d), GPL-3.0.
fn join_compares() -> bool {
    crate::toggled!("VICTORY_JOIN_COMPARES")
}

/// A pass of [`CARD_COMPARE`]: the copy's card side and its hashes (GPU
/// addresses), the bytes hashed of a piece, the pieces, the first's dword
/// in the results, the mode ([`card_pass`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ComparePass {
    buffer: u64,
    hashes: u64,
    size: u32,
    span: crate::shadow::CardSpan,
    at: u32,
    mode: u32,
}

/// `passes` in order, with those joined that go on where the one before
/// them ends (with `join`, [`join_compares`]): the same copy, hashes, piece
/// size, mode and skew, the next piece and the next place.
fn joined_compares(passes: impl IntoIterator<Item = ComparePass>, join: bool) -> Vec<ComparePass> {
    let mut out: Vec<ComparePass> = Vec::new();
    for pass in passes {
        match out.last_mut() {
            Some(last)
                if join
                    && (last.buffer, last.hashes, last.size, last.mode, last.span.skew)
                        == (pass.buffer, pass.hashes, pass.size, pass.mode, pass.span.skew)
                    && last.span.first + last.span.pieces == pass.span.first
                    && last.at + last.span.pieces == pass.at =>
            {
                last.span.pieces += pass.span.pieces;
                last.span.to = pass.span.to;
            }
            _ => out.push(pass),
        }
    }
    out
}

/// Records `passes` ([`card_pass`] each), setting the copy's views only
/// where they change.
///
/// # Safety
/// As [`card_pass`]: the list is open with the compare's root signature,
/// pipeline and result buffer set, and the pieces lie in the buffers.
unsafe fn record_compares(list: &ID3D12GraphicsCommandList, passes: &[ComparePass]) {
    let mut views = None;
    for pass in passes {
        // SAFETY: the caller's.
        unsafe {
            if views != Some((pass.buffer, pass.hashes)) {
                list.SetComputeRootShaderResourceView(1, pass.buffer);
                list.SetComputeRootUnorderedAccessView(2, pass.hashes);
                views = Some((pass.buffer, pass.hashes));
            }
            card_pass(list, &pass.span, pass.size, pass.at, pass.mode);
        }
    }
}

#[cfg(test)]
mod compare_join_tests {
    use super::{ComparePass, joined_compares};
    use crate::shadow::CardSpan;

    /// Joined, the passes hash the same pieces into the same places, in the
    /// same order; only what goes on at both is joined.
    #[test]
    fn joined_compares_hash_the_same_pieces_into_the_same_places() {
        const PIECE: u32 = 64 << 10;
        let pass = |buffer: u64, first: u32, pieces: u32, at: u32, mode: u32| ComparePass {
            buffer,
            hashes: buffer + 1,
            size: 64 * PIECE,
            span: CardSpan { from: first * PIECE, to: (first + pieces) * PIECE, first, pieces, skew: 0 },
            at,
            mode,
        };
        let skewed = |mut p: ComparePass| {
            p.span.skew = 4096;
            p
        };
        let other_hashes = |mut p: ComparePass| {
            p.hashes += 10;
            p
        };
        let other_size = |mut p: ComparePass| {
            p.size += PIECE;
            p
        };
        let all = [
            pass(100, 0, 2, 0, 1),
            pass(100, 2, 3, 2, 1),                // goes on: joined
            pass(100, 5, 1, 5, 1),                // and again
            pass(100, 6, 1, 6, 2),                // another mode
            pass(100, 7, 1, 9, 2),                // not the next place
            pass(100, 9, 1, 10, 2),               // not the next piece
            pass(200, 10, 1, 11, 2),              // another copy
            pass(200, 11, 2, 12, 2),              // goes on
            skewed(pass(200, 13, 1, 14, 2)),      // another skew
            pass(200, 13, 1, 15, 2),              // a piece again (two ranges in it)
            other_hashes(pass(200, 14, 1, 16, 2)), // other hashes
            other_size(pass(200, 15, 1, 17, 2)),  // another size
        ];
        // Each pass as (copy, hashes, size, mode, skew, piece, place) for every piece.
        let pieces = |passes: &[ComparePass]| -> Vec<(u64, u64, u32, u32, u32, u32, u32)> {
            passes
                .iter()
                .flat_map(|p| {
                    (0..p.span.pieces).map(move |i| (p.buffer, p.hashes, p.size, p.mode, p.span.skew, p.span.first + i, p.at + i))
                })
                .collect()
        };
        let joined = joined_compares(all, true);
        assert_eq!(pieces(&joined), pieces(&all));
        assert_eq!(joined.len(), 9);
        assert_eq!(joined[0], pass(100, 0, 6, 0, 1));
        assert_eq!((joined[0].span.from, joined[0].span.to), (0, 6 * PIECE));
        assert_eq!(joined[4], pass(200, 10, 3, 11, 2));
        // Not asked for: as they came.
        assert_eq!(joined_compares(all, false), all);
        assert!(joined_compares(std::iter::empty(), true).is_empty());
    }

    /// Ranges cut from one span (as `Lean` cuts the pieces it reads) that
    /// follow each other are joined back into the span.
    #[test]
    fn parts_of_one_span_join_back_into_it() {
        let whole = CardSpan { from: 100, to: 40 * 65536 - 7, first: 0, pieces: 40, skew: 100 };
        let cut = |first: u32, pieces: u32| ComparePass {
            buffer: 7,
            hashes: 8,
            size: 40 * 65536,
            span: CardSpan { from: first * 65536, to: (first + pieces) * 65536, first, pieces, skew: 100 },
            at: 30 + first,
            mode: 2,
        };
        let joined = joined_compares([cut(0, 3), cut(3, 17), cut(20, 20)], true);
        assert_eq!(joined.len(), 1);
        assert_eq!((joined[0].span.first, joined[0].span.pieces, joined[0].at), (whole.first, whole.pieces, 30));
    }
}

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
    /// Which pass compares it ([`Pass`]).
    pass: Pass,
}

/// Which pass compares a [`CardRange`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass {
    /// Its own, in the compare after the lists.
    Own,
    /// One ahead of the submission's sends ([`lean`]).
    Ahead,
    /// Another range's, in the compare after the lists, whose result dwords
    /// it shares ([`lean`]).
    Met,
}

/// [`lean`]'s book, and the copies it has ranges of (by number), for the
/// ranges it says are due. Lock order: taken after `QUEUE_ORDER` and
/// [`CARD_WORK`] where those are held (`Host::card_before`), never the
/// other way round, and alone by the thread that reads what compares found
/// (`Host::relay_card_back`).
#[derive(Default)]
struct LeanBook {
    book: lean::Lean,
    copies: std::collections::HashMap<u64, std::sync::Weak<crate::shadow::Shadow>>,
}

static LEAN: Mutex<Option<LeanBook>> = Mutex::new(None);

/// Whether [`LEAN`] was ever used: until then, with the switch off, a plan
/// does as before without taking its lock.
static LEAN_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The pieces of a copy numbered `pieces` (in order), whole (cut to the
/// copy), as spans of pieces that follow each other.
fn whole_pieces(shadow: &crate::shadow::Shadow, pieces: &[u32]) -> Vec<crate::shadow::CardSpan> {
    let all = shadow.card_run(0, usize::MAX);
    let mut spans: Vec<crate::shadow::CardSpan> = Vec::new();
    for &piece in pieces {
        if piece < all.first || piece - all.first >= all.pieces {
            continue;
        }
        let (lo, hi) = shadow.card_piece(&all, piece - all.first);
        if lo >= hi {
            continue;
        }
        match spans.last_mut() {
            Some(last) if last.first + last.pieces == piece && last.to as usize == lo => {
                last.pieces += 1;
                last.to = hi as u32;
            }
            _ => spans.push(shadow.card_run(lo, hi)),
        }
    }
    spans
}

/// The runs of pieces of `span` (of `shadow`) whose `chosen` says they are
/// read, each as the compare takes it: its first piece, its pieces, and the
/// offsets of the span the pieces hold. (Pieces `chosen` has no word on are
/// read.)
fn chosen_parts(shadow: &crate::shadow::Shadow, span: &crate::shadow::CardSpan, chosen: &[bool]) -> Vec<crate::shadow::CardSpan> {
    let mut parts = Vec::new();
    let mut i = 0u32;
    while i < span.pieces {
        if !chosen.get(i as usize).copied().unwrap_or(true) {
            i += 1;
            continue;
        }
        let from = i;
        while i < span.pieces && chosen.get(i as usize).copied().unwrap_or(true) {
            i += 1;
        }
        parts.push(crate::shadow::CardSpan {
            from: shadow.card_piece(span, from).0 as u32,
            to: shadow.card_piece(span, i - 1).1 as u32,
            first: span.first + from,
            pieces: i - from,
            skew: span.skew,
        });
    }
    parts
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// With [`upq`]: the copy list and buffer what went up came through.
    up: Option<upq::Slot>,
    /// With [`relay`] and `VICTORY_LAND_MASK`: the pieces hashed again after
    /// ranges were sent up, compared as they were stored (copy, pieces,
    /// their first dword in the compare's results): what the card's side
    /// held there that no compare had seen is owed (`crate::land::fold_unseen`).
    rehashed: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::shadow::CardSpan, u32)>,
    /// With [`lean`]: what the plan fetches that the submission's lists did
    /// not declare (pieces compared ahead of the sends or met by another
    /// range's compare, ranges read whole when due), declared for it by the
    /// caller (title address, bytes) as `crate::picked` ranges are.
    lean_declared: Vec<crate::picked::Range>,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Reads and resets private indirect-budget words after the previous
    /// execution landed. It has no dependency on title memory or shadows.
    Budget(usize, usize),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date and uploads it on the
    /// list's prelude when changed: once per submission, whichever lists
    /// sample it, until a `Copy` or `Run` intervenes.
    Texture(crate::texture::PreludeUpload),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Latest exact GPU copy and diagnostic input comparisons, when enabled.
    draw_inputs: Option<Box<draw_inputs::Inputs>>,
    /// The refreshes among `copies` per copy, as they were when the list
    /// was closed ([`fold`], `VICTORY_LIST_FOLD`).
    fold: Option<fold::Fold>,
    /// Given to the upload pool when this goes, those it may keep
    /// ([`uppool`]).
    uploads: Vec<uppool::Held>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Host objects the list's commands name by raw pointer and nothing
    /// else of the list holds (the host copies and depth twins a title's
    /// unordered access and aliasing barriers name, `list::push_host_barrier`),
    /// kept until the list is reset ([`HostList::hold`]); and their
    /// addresses, once each.
    held: Vec<std::sync::Arc<dyn std::any::Any>>,
    held_at: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// The retirement audit's notes of this recording (`VICTORY_RETIRE_AUDIT`;
    /// empty without it).
    audit: audit::Listed,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Per host copy (by address), the place in `copies` of its refresh
    /// recorded last with nothing between that ends the merging of its
    /// refreshes: a title copy, a step of ours, a copy at its place
    /// ([`Deferred::title_written`]), or a shader write declared for that copy
    /// (`VICTORY_MERGE_REFRESHES`).
    last_refresh: std::collections::HashMap<usize, usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// Draws of the recording sampled by `VICTORY_STALE_DRAWS`
    /// ([`staledraws`]), looked at when the list is submitted.
    #[cfg(feature = "diagnostics")]
    stale: Vec<staledraws::Sample>,
    /// Subresources of title textures the recording's copies and resolves
    /// write on the card (title texture, subresource; `None`: all): the
    /// card's once the list is submitted ([`crate::texture::levels`]).
    card_levels: Vec<(usize, Option<u32>)>,
    /// Host copies the recording's copies write on the card while an upload
    /// of them on the copy queue of `crate::texture::ahead` was on its way:
    /// ordered after it at the submission.
    card_after_ahead: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What the submission waits for on the card before the list runs:
    /// those uploads' fences and values (`crate::texture::ahead::order_card_write`).
    ahead_waits: Vec<(ID3D12Fence, u64)>,
}

impl Deferred {
    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        self.hold(uppool::Held {
            buffer,
            data: 0,
            size,
            pool: None,
        });
    }

    /// [`Deferred::hold_upload`] of a buffer made at a class of the upload
    /// pool (`size` bytes, mapped at `data`), which it may keep afterwards.
    fn hold_pooled_upload(&mut self, buffer: ID3D12Resource, data: *mut u8, size: u64, kind: uppool::Kind) {
        self.hold(uppool::Held {
            buffer,
            data: data as usize,
            size,
            pool: Some(kind),
        });
    }

    fn hold(&mut self, held: uppool::Held) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(held.size, Ordering::Relaxed);
        self.upload_bytes += held.size;
        self.uploads.push(held);
    }

    /// Clears refresh/fill caches and legacy single-slot draw input without
    /// wiping `Inputs::v2_tracker`, used after known `place_copy` or
    /// `defer_copy` steps that already updated/split `v2_tracker` (N-03).
    fn title_written_caches(&mut self) {
        self.refreshed.clear();
        self.last_refresh.clear();
        self.gpu_written.clear();
        self.filled.clear();
        if let Some(inputs) = self.draw_inputs.as_mut() {
            inputs.invalidate_legacy();
        }
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.title_written_caches();
        if let Some(inputs) = self.draw_inputs.as_mut() {
            inputs.invalidate();
        }
    }
}

/// Whether a host copy's refreshes recorded with nothing between them that
/// ends their merging are one step (`VICTORY_MERGE_REFRESHES=1`; off by
/// default). The run of 2026-11-29 00:35 recorded some 23,800 refresh steps
/// a frame, of some 4,500 copies, each walked several times at submission
/// (the asking's gathering, the front, the steps); they were joined per copy
/// there in any case.
fn merge_refreshes() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_MERGE_REFRESHES") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_REFRESHES").is_some_and(|v| v == "1"))
}

/// Refreshes widened into one recorded before them, since the start.
pub(crate) static REFRESHES_MERGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        if self.uploads.iter().any(|u| u.pool.is_some()) {
            // What may hold the upload buffers goes first: the steps (a
            // fill's `FillTo::Buffer`), the objects kept, the read-backs.
            // Fields are dropped after `drop`, so the pool would find two
            // references on every buffer and keep none (crossducking/RAZDA4A-XEN
            // 6dcc320216).
            self.copies.clear();
            self.kept.clear();
            self.backs.clear();
            self.texture_backs.clear();
            uppool::give(std::mem::take(&mut self.uploads));
        }
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_some_and(|v| v == "1"))
}

fn relay_coalesce(copy_queue: bool) -> bool {
    static SETTING: OnceLock<Option<bool>> = OnceLock::new();
    let setting = SETTING.get_or_init(|| match std::env::var("VICTORY_RELAY_COALESCE").ok().as_deref() {
        Some("0") => Some(false),
        Some("1") => Some(true),
        _ => None,
    });
    // A dedicated copy queue may fetch while a later shader is writing.
    // Keep its command granularity until explicitly comparing that path.
    setting.unwrap_or(!copy_queue)
}

/// With the relay's second stage ([`relay_exact`]): whether a submission
/// that waits for the flights that may write what it reads goes on once
/// what their shaders wrote is in title memory, before the landing's
/// read-backs (`VICTORY_RELAY_EARLY=1`; off by default).
///
/// In the run of 2026-11-28 01:48, from the moment the title's water
/// textures began to be copied back (`crate::texback`, 01:50:53) the
/// landing's "read-backs and lists" went from 1-2 ms a frame to 20-43 ms in
/// the windows with the long frames, and the settles for title memory read
/// rose with it (up to 46 ms a frame): they waited until the end of the
/// landing, though what they read was in place before its read-backs began.
///
/// What changes: what the flights in the air may write (`Line::written`)
/// lets go of the landed flights' shader writes once they are merged and
/// their ranges done with, and keeps until the end of the landing what is
/// still to come there: their texture and buffer read-backs and their
/// bottom-of-pipe writes. A wait for everything in the air (a present, a
/// fence the title blocks on) still waits for the whole landing, and the
/// title is still told after the read-backs.
fn relay_early() -> bool {
    early_mode() != Early::Off
}

/// What [`relay_early`] lets go early (`VICTORY_RELAY_EARLY`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Early {
    Off,
    /// `1`: only submissions whose reads behind the landing are all fills
    /// of upload memory; one that also copies a title buffer, uploads a
    /// texture, copies at its place or reads what a copy on the card wrote
    /// waits for the whole landing, as without the switch.
    ///
    /// Run of 2026-11-28 02:33 with the earlier `1` (everything early): the
    /// player's face turned white, and not in the run beside it without the
    /// switch. What the early readers missed is not known yet (`audit`); the
    /// settles it shortened were fills (all of them in the run of 01:48).
    Fills,
    /// `all`: every reader, as `1` was in that run.
    All,
    /// `audit`: as `all`, and at the end of each landing the runtime's
    /// writes into title memory since the early release (the write ring,
    /// switched on for it) are looked through for what the early readers
    /// read: each one found is logged with what read it and who wrote it.
    Audit,
}

fn early_mode() -> Early {
    static MODE: OnceLock<Early> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("VICTORY_RELAY_EARLY").ok().as_deref() {
            _ if !relay_exact() => Early::Off,
            Some("1") => Early::Fills,
            Some("all") => Early::All,
            Some("audit") => Early::Audit,
            _ => Early::Off,
        };
        if mode == Early::Audit {
            victory_core::writering::set_on(true);
        }
        if mode != Early::Off {
            tracing::info!(?mode, "reads of title memory behind flights go on before the landing's read-backs (VICTORY_RELAY_EARLY)");
        }
        mode
    })
}

/// [`relay_early`]: of the title memory written while `items` land, what is
/// still to come once their shaders' writes are merged: the texture and
/// buffer read-backs and the bottom-of-pipe writes.
fn still_to_land(items: &[Late]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                ranges.extend(flight.texture_back_ranges.iter().copied());
                for &i in &flight.order {
                    let deferred = flight.lists[i].host().deferred();
                    ranges.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
                }
            }
            Late::Write(at, _, bytes) => ranges.push((*at, *at + *bytes)),
            Late::Signal(..) => {}
        }
    }
    ranges
}

/// With [`relay_early`] `1`: whether `runs` read, other than by fills, what
/// the landing let go early ([`Line::landing_written`]) is written by: they
/// wait for the landing's end.
fn held_for_landing(line: &Line, runs: &[&HostList]) -> bool {
    early_mode() == Early::Fills
        && !line.landing_written.is_empty()
        && (blocked_by_kinds(&line.landing_written, runs, false, false).is_some()
            || card_steps::copied_read(&card_steps::copies(line), runs))
}

/// What `runs` read of title memory in `written` (`crate::spikes::read`
/// kinds; a refresh of a host copy as 0), for the audit of [`Early::Audit`].
fn reads_in(written: &[(usize, usize)], runs: &[&HostList]) -> Vec<(u64, usize, usize)> {
    use crate::spikes::read;
    let mut found = Vec::new();
    let mut note = |what: u64, from: usize, len: usize| {
        if touches(written, from, from + len) {
            found.push((what, from, from + len));
        }
    };
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    note(read::COPY_SOURCE, src, len);
                    note(read::COPY_DESTINATION, dst, len);
                }
                &Step::Fill(_, src, len, _) => note(read::FILL, src, len),
                Step::Texture(upload) => {
                    let (at, len) = upload.staging.memory();
                    note(read::TEXTURE, at, len);
                }
                Step::Placed(p) => note(read::PLACED, p.src, p.len),
                Step::Refresh(_, at, len) => note(0, *at, *len),
                _ => {}
            }
        }
    }
    found
}

/// [`Early::Audit`], at the end of a landing: the runtime's writes into
/// title memory since its early release that met what early readers read.
fn audit_early(mark: u64, reads: &[(u64, usize, usize)]) {
    use victory_core::writering::Writer;
    static FOUND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static LANDINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let landings = LANDINGS.fetch_add(1, Ordering::Relaxed) + 1;
    if reads.is_empty() {
        return;
    }
    let targets: Vec<(usize, usize)> = reads.iter().map(|&(_, from, to)| (from, to - from)).collect();
    for (note, i) in victory_core::writering::near_any(&targets, 0, 4096) {
        // (A title copy run on the CPU is an early reader's own, or the
        // title's: not the landing's.)
        if note.number < mark || matches!(note.writer, Writer::CpuCopy | Writer::DStorage) {
            continue;
        }
        let n = FOUND.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 32 || n.is_power_of_two() {
            let (what, from, to) = reads[i];
            let read = match what {
                0 => "a refresh of a host copy",
                crate::spikes::read::COPY_SOURCE => "a title buffer copy's source",
                crate::spikes::read::COPY_DESTINATION => "a title buffer copy's destination",
                crate::spikes::read::FILL => "a fill of upload memory",
                crate::spikes::read::TEXTURE => "a texture's upload",
                crate::spikes::read::PLACED => "a buffer copy at its place",
                _ => "a read",
            };
            tracing::warn!(
                found = n,
                landings,
                read,
                read_at = format_args!("{from:#x}+{:#x}", to - from),
                written_by = note.writer.name(),
                written_at = format_args!("{:#x}+{:#x}", note.address, note.len),
                "VICTORY_RELAY_EARLY=audit: what a submission read before the end of its landing was written by the landing after it went"
            );
        }
    }
}

/// What the flights of `line` may write, with `landing`'s ranges still to
/// come ([`still_to_land`]), in order and joined.
fn written_now(line: &[Late], landing: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut ranges = landing;
    for item in line {
        if let Late::Run(flight) = item {
            ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
            ranges.extend(flight.texture_back_ranges.iter().copied());
        }
    }
    let mut written = Vec::new();
    join_ranges(&mut written, ranges);
    written
}

#[cfg(test)]
mod early_tests {
    use super::{Flight, Late, still_to_land, written_now};

    fn flight(number: u64, texture_backs: Vec<(usize, usize)>) -> Late {
        Late::Run(Flight {
            number,
            fence: number,
            lists: Vec::new(),
            order: Vec::new(),
            card: None,
            back: Vec::new(),
            own: None,
            texture_back_ranges: texture_backs,
        })
    }

    /// Of a landing whose shaders' writes are merged, its texture read-backs
    /// and bottom-of-pipe writes stay written, beside what the flights still
    /// in the air may write; a signal writes no title memory.
    #[test]
    fn what_a_landing_has_still_to_write_stays_written() {
        let landing = [flight(1, vec![(0x1000, 0x2000)]), Late::Write(0x5000, crate::queue::Written::Value(1), 8), Late::Signal(0, 1)];
        let still = still_to_land(&landing);
        assert_eq!(still, vec![(0x1000, 0x2000), (0x5000, 0x5008)]);
        let air = [flight(2, vec![(0x1800, 0x3000)]), Late::Signal(0, 2)];
        assert_eq!(written_now(&air, still), vec![(0x1000, 0x3000), (0x5000, 0x5008)]);
        assert_eq!(written_now(&[], Vec::new()), Vec::new());
    }
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

// Readback recording (VICTORY_XFER=2): regions requested, copy commands,
// bytes copied, CPU time recording, and completion wait after overlap.
static RELAY_COPY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Microseconds the thread that lands flights waited for its fetches, since
/// the start: a landing's own (for the spike line) is what it adds.
static RELAY_FETCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: impl IntoIterator<Item = Option<u64>>, completed: u64) -> (usize, Option<u64>) {
    let mut ready = 0;
    for fence in line {
        if let Some(fence) = fence.filter(|&fence| fence > completed) {
            return (ready, Some(fence));
        }
        ready += 1;
    }
    (ready, None)
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: impl IntoIterator<Item = (usize, u32, bool)>) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags
        .into_iter()
        .filter_map(|(copy, piece, wanted)| wanted.then_some((copy, piece)))
        .collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

#[cfg(test)]
mod lean_tests {
    use super::{chosen_parts, whole_pieces};

    /// The pieces a lean compare chose become runs of pieces with the
    /// span's own offsets; pieces by number become whole pieces, cut to the
    /// copy, joined where they follow each other.
    #[test]
    fn chosen_pieces_become_runs_and_numbered_pieces_whole_ones() {
        const PIECE: usize = 64 << 10;
        // A copy that begins 32 KiB into a piece of title memory: its piece 0
        // is half a piece.
        let start = 0x40_0000 + PIECE / 2;
        let len = 6 * PIECE;
        let mut bytes = vec![0u8; len];
        let copy = crate::shadow::Shadow::unbacked(start as u64, bytes.as_mut_ptr(), len as u64, true);
        let span = copy.card_span(start + 0x1000, start + 5 * PIECE).unwrap();
        assert_eq!((span.first, span.pieces), (0, 6));
        let parts = chosen_parts(&copy, &span, &[true, false, true, true, false, false]);
        assert_eq!(parts.iter().map(|p| (p.first, p.pieces)).collect::<Vec<_>>(), vec![(0, 1), (2, 2)]);
        assert_eq!((parts[0].from, parts[0].to), (span.from, copy.card_piece(&span, 0).1 as u32));
        assert_eq!((parts[1].from, parts[1].to), (copy.card_piece(&span, 2).0 as u32, copy.card_piece(&span, 3).1 as u32));
        assert!(chosen_parts(&copy, &span, &[false; 6]).is_empty());
        assert_eq!(chosen_parts(&copy, &span, &[true; 6]), vec![span]);
        let whole = whole_pieces(&copy, &[0, 1, 3, 9]);
        assert_eq!(whole.iter().map(|p| (p.first, p.pieces, p.from, p.to)).collect::<Vec<_>>(), vec![
            (0, 2, 0, (PIECE + PIECE / 2) as u32),
            (3, 1, (2 * PIECE + PIECE / 2) as u32, (3 * PIECE + PIECE / 2) as u32),
        ]);
    }
}

#[cfg(test)]
mod reaper_tests {
    use super::{REAPER_BACKLOG_MOST, Reaped, Reaper, Retired, reaper_takes};
    use std::sync::{Mutex, mpsc};

    /// Notes the thread it is dropped on.
    struct Noted(mpsc::Sender<Option<String>>);

    impl Drop for Noted {
        fn drop(&mut self) {
            let _ = self.0.send(std::thread::current().name().map(str::to_owned));
        }
    }

    /// What is handed to the reaper is dropped on its thread, not on the
    /// thread that handed it over, and only once it is handed over.
    #[test]
    fn what_is_handed_to_the_reaper_is_dropped_on_its_thread() {
        let Some(reaper) = super::reaper() else {
            // (`VICTORY_REAPER=0` in the test's environment.)
            return;
        };
        let (tx, rx) = mpsc::channel();
        let batch = Reaped::Objects(vec![(1, Retired::Any(Box::new(Noted(tx))))]);
        assert!(rx.try_recv().is_err(), "dropped before the hand-off");
        assert!(reaper.reap(batch).is_ok());
        let on = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("the reaper should drop it");
        assert_eq!(on.as_deref(), Some("victory-reaper"));
    }

    /// A reaper whose thread is gone, or one too far behind, gives the batch
    /// back whole: the caller lets go of it in place.
    #[test]
    fn a_reaper_that_cannot_take_it_gives_the_batch_back() {
        let (tx, rx) = mpsc::channel::<Reaped>();
        drop(rx);
        let gone = Reaper(tx);
        let (noted, dropped) = mpsc::channel();
        let back = gone.reap(Reaped::Objects(vec![(7, Retired::Any(Box::new(Noted(noted))))]));
        assert!(matches!(&back, Err(Reaped::Objects(objects)) if objects.len() == 1 && objects[0].0 == 7));
        assert!(dropped.try_recv().is_err(), "given back, not dropped");
        drop(back);
        assert_eq!(dropped.try_recv().ok().flatten().as_deref(), std::thread::current().name());
        assert!(reaper_takes(0));
        assert!(reaper_takes(REAPER_BACKLOG_MOST - 1));
        assert!(!reaper_takes(REAPER_BACKLOG_MOST));
    }

    /// The quiet watch's bury ([`super::quiet_sweep`]): of what waits behind
    /// finished submissions, what was retired before its note of
    /// [`super::QUIET_MS`] ago goes at its first quiet sweep, and what was
    /// retired after it at a quiet sweep whose note is that old; the
    /// submission lag ([`super::bury`]) takes them with no note. On parts of
    /// its own: the process's [`super::RETIRED`] holds other tests' objects.
    #[test]
    fn the_quiet_bury_takes_what_was_retired_before_the_pause() {
        use super::{QUIET_MS, QuietNotes, RetiredPart, quiet_noted, take_due};
        let parts: [Mutex<RetiredPart>; 16] = std::array::from_fn(|_| Mutex::new(RetiredPart::new()));
        let note = |parts: &[Mutex<RetiredPart>; 16]| -> [u64; 16] {
            std::array::from_fn(|i| parts[i].lock().unwrap().pushed)
        };
        let left = |parts: &[Mutex<RetiredPart>; 16]| -> usize {
            parts.iter().map(|p| p.lock().unwrap().list.len()).sum()
        };
        let mut notes = QuietNotes::new();
        // Before the pause: two objects behind submission 5, in parts 0 and
        // 3, and one behind submission 9, not finished.
        parts[0].lock().unwrap().push(5, Retired::Any(Box::new(1u32)));
        parts[3].lock().unwrap().push(5, Retired::Any(Box::new(2u32)));
        parts[3].lock().unwrap().push(9, Retired::Any(Box::new(3u32)));
        notes.push_back((1_000, note(&parts)));
        // During the pause, after that note: one behind submission 5.
        parts[0].lock().unwrap().push(5, Retired::Any(Box::new(4u32)));
        notes.push_back((2_000, note(&parts)));
        // A sweep 1 s after the first note: no note is old enough.
        assert!(quiet_noted(&notes, 2_000).is_none());
        // The first quiet sweep 2 s after it, submissions through 5 finished:
        // the two retired before it; not the one behind 9, nor the newer one.
        let noted = quiet_noted(&notes, 1_000 + QUIET_MS).copied();
        assert_eq!(noted.map(|n| (n[0], n[3])), Some((1, 2)));
        assert_eq!(take_due(&parts, 5, noted.as_ref(), None), 2);
        assert_eq!(left(&parts), 2);
        // A quiet sweep 2 s after the second note: the one retired during the
        // pause.
        let noted = quiet_noted(&notes, 2_000 + QUIET_MS).copied();
        assert_eq!(take_due(&parts, 5, noted.as_ref(), None), 1);
        assert_eq!(parts[0].lock().unwrap().list.len(), 0);
        // The submission lag: no note, only what its submission waits for.
        let mut due = Vec::new();
        assert_eq!(take_due(&parts, 8, None, Some(&mut due)), 0);
        assert_eq!(take_due(&parts, 9, None, Some(&mut due)), 1);
        assert_eq!(due.len(), 1);
        assert_eq!(left(&parts), 0);
        assert_eq!(parts[3].lock().unwrap().pushed, 2);
    }

    /// What a retirement costs (N1 of the re-review of 16492bf): 10,000
    /// bodies of [`super::retire_resource`] each, on parts of their own, in
    /// d8d6f50's form (an entry of the submission number and the object),
    /// 16492bf's (and a clock read, [`super::coarse_ms`]) and this one's (and
    /// the part's count, [`RetiredPart::push`]); the forms take turns, 21
    /// rounds. The resource is added to outside the timing.
    #[test]
    #[ignore = "a measurement on the host device"]
    fn retire_cost() {
        use super::{FINISHED, RETIREMENTS, RetiredPart, STARTED, bury_lag, coarse_ms, host};
        use std::collections::VecDeque;
        use std::hint::black_box;
        use std::sync::atomic::Ordering;
        const N: usize = 10_000;
        const ROUNDS: usize = 21;
        let Some(resource) = host().and_then(|h| h.read_back_buffer(65_536)) else {
            println!("RETIRE: skipped (no host device)");
            return;
        };
        let old: Mutex<VecDeque<(u64, Retired)>> = Mutex::new(VecDeque::new());
        let stamped: Mutex<VecDeque<(u64, u64, Retired)>> = Mutex::new(VecDeque::new());
        let new: Mutex<RetiredPart> = Mutex::new(RetiredPart::new());
        // The body before the push, the same in all three.
        let at = || {
            let started = STARTED.load(Ordering::Acquire) + crate::queue::queued();
            assert!(!(bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire)));
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            started
        };
        let mut ns: [Vec<f64>; 3] = Default::default();
        for round in 0..ROUNDS {
            for k in 0..3 {
                let form = (round + k) % 3;
                let objects: Vec<_> = (0..N).map(|_| resource.clone()).collect();
                let began = std::time::Instant::now();
                for object in objects {
                    let object = black_box(object);
                    match form {
                        0 => old.lock().unwrap().push_back((at(), Retired::Resource(object))),
                        1 => {
                            let started = at();
                            let when = coarse_ms();
                            stamped.lock().unwrap().push_back((started, when, Retired::Resource(object)));
                        }
                        _ => new.lock().unwrap().push(at(), Retired::Resource(object)),
                    }
                }
                ns[form].push(began.elapsed().as_nanos() as f64 / N as f64);
                old.lock().unwrap().clear();
                stamped.lock().unwrap().clear();
                new.lock().unwrap().list.clear();
            }
        }
        let stats = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            (v[0], v[v.len() / 2], v[v.len() - 1])
        };
        let names = ["d8d6f50 (no stamp)", "16492bf (clock read)", "now (push count)"];
        for (name, v) in names.iter().zip(ns.iter_mut()) {
            let (min, median, max) = stats(v);
            println!("RETIRE: {name}: {min:.1} / {median:.1} / {max:.1} ns per retirement (min / median / max of {ROUNDS} rounds of {N})");
        }
    }

    /// Without the timed lapse (the default), a list closed and never
    /// executed holds the quiet bury however long; with
    /// `VICTORY_SWEEP_LAPSE_MS=10000`, ff9379d's rule: a count standing
    /// above zero and unchanged for 10 s is taken for abandoned and holds it
    /// no more, until the count moves again.
    #[test]
    fn lists_closed_and_not_executed_hold_the_bury() {
        use super::{UnsentHold, unsent_hold};
        // Lapse off: held past 10 s, and past an hour.
        let mut since = (0i64, 0u64);
        assert_eq!(unsent_hold(&mut since, 0, 1_000, None), UnsentHold::None);
        assert_eq!(unsent_hold(&mut since, 1, 2_000, None), UnsentHold::Held);
        assert_eq!(unsent_hold(&mut since, 1, 2_000 + 10_000, None), UnsentHold::Held);
        assert_eq!(unsent_hold(&mut since, 1, 2_000 + 3_600_000, None), UnsentHold::Held);
        assert_eq!(unsent_hold(&mut since, 0, 2_000 + 3_600_001, None), UnsentHold::None);
        // Lapse 10000: as before.
        let lapse = Some(10_000);
        let mut since = (0i64, 0u64);
        assert_eq!(unsent_hold(&mut since, 0, 1_000, lapse), UnsentHold::None);
        // A list closed at 2 s: held.
        assert_eq!(unsent_hold(&mut since, 1, 2_000, lapse), UnsentHold::Held);
        assert_eq!(unsent_hold(&mut since, 1, 2_000 + 9_999, lapse), UnsentHold::Held);
        // Never executed: taken for abandoned after 10 s.
        assert_eq!(unsent_hold(&mut since, 1, 2_000 + 10_000, lapse), UnsentHold::Lapsed);
        // Another closed: held again, from then.
        let t = 30_000;
        assert_eq!(unsent_hold(&mut since, 2, t, lapse), UnsentHold::Held);
        // Executed: back to the abandoned one alone, held anew from then.
        assert_eq!(unsent_hold(&mut since, 1, t + 1_000, lapse), UnsentHold::Held);
        assert_eq!(unsent_hold(&mut since, 1, t + 11_000, lapse), UnsentHold::Lapsed);
        // Reset or released: nothing holds.
        assert_eq!(unsent_hold(&mut since, 0, t + 20_000, lapse), UnsentHold::None);
    }

    /// The bytes waiting in retirement: kinds it does not count add nothing,
    /// and a counted entry takes its bytes off when it is let go of, on
    /// whichever thread. (Other tests retire host copies meanwhile, a few
    /// megabytes at most: the entry here counts a terabyte, which stands out
    /// of whatever they add.)
    #[test]
    fn retired_bytes_come_off_when_let_go_of() {
        use super::{CountedBytes, RETIRED_BYTES, retired_bytes, retired_size};
        const MARK: u64 = 1 << 40;
        assert_eq!(retired_size(&7u32), 0);
        assert_eq!(retired_size(&vec![0u8; 4096]), 0);
        RETIRED_BYTES.fetch_add(MARK, std::sync::atomic::Ordering::Relaxed);
        let entry = Retired::Any(Box::new(CountedBytes { object: 7u32, bytes: MARK }));
        assert!(retired_bytes() >= MARK, "not counted");
        std::thread::spawn(move || drop(entry)).join().unwrap();
        assert!(retired_bytes() < MARK, "not taken off");
    }

    /// The quiet watch keeps the notes of the last [`super::QUIET_MS`] and
    /// one older.
    #[test]
    fn the_quiet_watch_keeps_a_few_seconds_of_notes() {
        use super::{QUIET_MS, QuietNotes, quiet_note, quiet_noted};
        let mut notes = QuietNotes::new();
        for tick in 1..=10u64 {
            quiet_note(&mut notes, || tick * 1_000);
        }
        assert!(notes.len() <= 4, "{} notes", notes.len());
        assert_eq!(notes.back().map(|n| n.0), Some(10_000));
        assert!(quiet_noted(&notes, 10_000).is_some_and(|_| notes.iter().any(|n| n.0 + QUIET_MS <= 10_000)));
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    /// A removed device's fence value is not a value reached.
    #[test]
    fn a_removed_devices_fence_value_is_not_reached() {
        assert!(!super::fence_reached(u64::MAX, 1));
        assert!(!super::fence_reached(6, 7));
        assert!(super::fence_reached(7, 7));
        assert!(super::fence_reached(8, 7));
    }

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(line, 4), (0, Some(5)));
        assert_eq!(landable(line, 5), (3, Some(6)));
        assert_eq!(landable(line, 6), (5, None));
        assert_eq!(landable(line, u64::MAX), (5, None));
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable([None, None], 0), (2, None));
        assert_eq!(landable([None, Some(9), None], 8), (1, Some(9)));
        assert_eq!(landable([], 3), (0, None));
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(line[3..].iter().copied(), 5), (0, Some(6)));
        assert_eq!(landable(line[3..].iter().copied(), 6), (2, None));
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(b, 9, true), (a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        assert_eq!(flagged_pieces(flags), [(a, 3), (b, 9)]);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
}

/// One thing in the line of what waits for the card, in order.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay_early`], from the early release to the landing's end:
    /// what [`Line::written`] was before it (the landed flights' writes
    /// too), the write ring's count at it, and (`audit`) what submissions
    /// prepared since read of that: (what, from, to).
    landing_written: Vec<(usize, usize)>,
    early_mark: u64,
    early_reads: Vec<(u64, usize, usize)>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    landing_written: Vec::new(),
    early_mark: 0,
    early_reads: Vec::new(),
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    crate::spikes::lock(&LINE, crate::spikes::k::LOCK_LINE)
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Tests: [`LATE_WAITED`], taken (microseconds of waiting in settles, by
/// why), and the index of a settle for title memory read.
#[cfg(test)]
pub(crate) fn test_settle_waits() -> ([u64; 11], usize) {
    (std::array::from_fn(|i| LATE_WAITED[i].swap(0, Ordering::Relaxed)), WHY_READ)
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    // With `VICTORY_COPY_MEMORY_AS_COPY` the title's memory copies are copies
    // of known ranges, which wait for flights by what their shaders write
    // alone; as a step of ours they waited for every flight. What the flights
    // still have to write outside their shaders (texture and buffer
    // read-backs, bottom-of-pipe writes, those being put in now) is waited
    // for too when a copy reads it.
    let to_land = |line: &Line| {
        let mut to_land = Vec::new();
        if crate::list::copy_memory_as_copy() {
            join_ranges(
                &mut to_land,
                still_to_land(&line.line).into_iter().chain(line.in_hand.iter().map(|&(at, _, n)| (at, at + n))),
            );
        }
        to_land
    };
    let (written, copies, to_land) = {
        let line = line();
        let to_land = to_land(&line);
        if line.written.is_empty() && to_land.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line), to_land)
    };
    blocked_by(&written, runs, true)
        .or_else(|| {
            let read = card_steps::copied_read(&copies, runs);
            if read {
                crate::spikes::reading(crate::spikes::read::CARD_COPY, 0);
            }
            read.then_some(WHY_READ)
        })
        .or_else(|| held_for_landing(&line(), runs).then_some(WHY_READ))
        .or_else(|| copies_read(&to_land, runs).then_some(WHY_READ))
}

/// Whether a title buffer copy of `runs` reads title memory in `ranges` (in
/// order, joined).
fn copies_read(ranges: &[(usize, usize)], runs: &[&HostList]) -> bool {
    !ranges.is_empty()
        && runs.iter().any(|list| {
            list.deferred()
                .copies
                .iter()
                .any(|step| matches!(step, &Step::Copy(_, src, len) if touches(ranges, src, src + len)))
        })
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`), or only for the second reason below (`=2`); off
/// by default.
///
/// Measured (`=2` against off, A/B by 10 s): with the title's threads
/// submitting (run fills-ab3, standing) mean 88.8 ms a frame against 100.5;
/// with submissions on our thread (`VICTORY_THIN=1`, run fills-ab4, walking)
/// 60-71 against 64-65: about one submission a frame then waits 8-15 ms for
/// landings, "what a copy at its place writes" ([`place::read_by`]), which
/// with the fills blocked the card's steps took instead.
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static MODE: OnceLock<u32> = OnceLock::new();
    let mode = *MODE.get_or_init(|| match std::env::var("VICTORY_FILL_TITLE").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    });
    #[cfg(feature = "diagnostics")]
    let mode = crate::ab::pick("VICTORY_FILL_TITLE").map_or(mode, |on| if on { 2 } else { 0 });
    if mode == 0 || len > SMALL {
        return false;
    }
    !crate::watch::landed_lately(src, len, 600) || mode == 1 && crate::watch::written_since_taken(src, len)
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    blocked_by_kinds(written, runs, count, true)
}

/// [`blocked_by`]; `fills`: whether fills of upload memory count.
fn blocked_by_kinds(written: &[(usize, usize)], runs: &[&HostList], count: bool, fills: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Whether a copy at its place waits for flights if a step reads it.
    let mut placed = false;
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            use crate::spikes::read;
                            match _read {
                                true => crate::spikes::reading(read::COPY_SOURCE, src),
                                false => crate::spikes::reading(read::COPY_DESTINATION, dst),
                            }
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if fills && read_blocked(written, src, len) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            crate::spikes::reading(crate::spikes::read::FILL, src);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(upload) => {
                    let (at, len) = upload.staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            crate::spikes::reading(crate::spikes::read::TEXTURE, at);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => {
                    if count {
                        crate::spikes::reading(crate::spikes::read::STEP, 0);
                    }
                    return Some(WHY_RUN);
                }
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed = true,
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            crate::spikes::reading(crate::spikes::read::PLACED, p.src);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) | Step::Budget(..) => {}
            }
        }
    }
    if placed && place::read_by(runs, written) {
        if count {
            crate::spikes::reading(crate::spikes::read::PLACED_WRITES, 0);
        }
        #[cfg(feature = "diagnostics")]
        if count {
            blame("what a copy at its place writes", &[], 0, 0);
        }
        Some(WHY_READ)
    } else {
        None
    }
}

/// Since the last frame-rate line, ns of [`stale_under_flights`] looking
/// through the lists' refreshes for copies shaders may be writing.
static UNDER_SCAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList], pipeline: bool) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    let scanning = std::time::Instant::now();
    fold::refreshes(runs, pipeline, |shadow, address, len| {
        let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
            shadow.writes_pending().then(|| {
                spans.push((shadow.clone(), address, address + len));
                spans.len() - 1
            })
        });
        if let Some(i) = *place {
            let s = &mut spans[i];
            (s.1, s.2) = (s.1.min(address), s.2.max(address + len));
        }
    });
    stale_of_spans(spans, scanning)
}

/// Under `VICTORY_PREBUILD_V2=1`, checks whether any refresh or GPU write in
/// `runs` conflicts with an active in-flight GPU write on a distinct backing,
/// an unsynchronized cross-queue producer, or an unsynchronized cross-queue
/// in-flight reader (F-01, F-02, N-05). Returns `false` immediately when V2 is
/// off. When `own` (`VICTORY_RELAY=2` / `card_steps`) is `Some`, same-queue
/// GPU ordering for `own.list()` and steps skipped via `own.takes(list, i)` is
/// already proven on the card, so only unsynchronized cross-queue hazards and
/// remaining non-taken steps are checked.
fn submission_has_coherence_hazard(
    runs: &[&HostList],
    pipeline: bool,
    own: Option<&card_steps::Taken>,
) -> bool {
    if !crate::prebuild_v2::on() {
        return false;
    }
    if let Some(taken) = own {
        for list in runs {
            let is_own = std::ptr::eq(taken.list(), *list);
            let deferred = list.deferred();
            for (i, step) in deferred.copies.iter().enumerate() {
                if !is_own && taken.takes(list, i) {
                    continue;
                }
                match step {
                    Step::Refresh(shadow, address, len) => {
                        let requires_sync = if is_own {
                            crate::prebuild_v2::submission_read_requires_cross_queue_sync(
                                *address as u64,
                                *len as u64,
                            )
                        } else {
                            crate::prebuild_v2::submission_read_requires_sync(
                                *address as u64,
                                *len as u64,
                                shadow,
                            )
                        };
                        if requires_sync {
                            return true;
                        }
                    }
                    Step::Placed(p) => {
                        if crate::prebuild_v2::submission_write_has_reader_hazard(
                            p.dst as u64,
                            p.len as u64,
                        ) {
                            return true;
                        }
                    }
                    Step::GpuWrite(_, address, len) => {
                        if crate::prebuild_v2::submission_write_has_reader_hazard(
                            *address as u64,
                            *len as u64,
                        ) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        return false;
    }
    let mut hazard = false;
    fold::refreshes(runs, pipeline, |shadow, address, len| {
        if !hazard
            && crate::prebuild_v2::submission_read_requires_sync(
                address as u64,
                len as u64,
                shadow,
            )
        {
            hazard = true;
        }
    });
    if hazard {
        return true;
    }
    for list in runs {
        let deferred = list.deferred();
        for step in &deferred.copies {
            match step {
                Step::Placed(p) => {
                    if crate::prebuild_v2::submission_write_has_reader_hazard(
                        p.dst as u64,
                        p.len as u64,
                    ) {
                        return true;
                    }
                }
                Step::GpuWrite(_, address, len) => {
                    if crate::prebuild_v2::submission_write_has_reader_hazard(
                        *address as u64,
                        *len as u64,
                    ) {
                        return true;
                    }
                }
                _ => {}
            }
        }
    }
    false
}

/// Whether the copies shaders may be writing are gathered in the walk of the
/// write-watch asking (`VICTORY_UNDER_IN_ASK=1`; off by default) instead of a
/// walk of [`stale_under_flights`]' own: the run of 2026-11-29 00:35 walked
/// some 24,000 refreshes a frame twice, 0.59 ms of the submitting thread for
/// the second. What `writes_pending` says is asked a moment earlier, before
/// the asking: writes begin on this thread alone, so it can only have ended
/// meanwhile (a copy found with writes pending finds none to merge).
fn under_in_ask() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_UNDER_IN_ASK") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UNDER_IN_ASK").is_some_and(|v| v == "1"))
}

/// [`stale_under_flights`]' second half: of `spans` (per copy shaders may be
/// writing, the span refreshed), those with the title's bytes under the
/// flights' writes, merged in where that can be done (`late_exact`).
fn stale_of_spans(
    mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    scanning: std::time::Instant,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        UNDER_SCAN.fetch_add(scanning.elapsed().as_nanos() as u64, Ordering::Relaxed);
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (parts, lists) = *MOST.get_or_init(|| (of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1), of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    (parts, lists)
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    if next.iter().any(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead).into_iter().flat_map(|(_, ranges)| ranges).collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        written.extend(deferred.backs.iter().map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row)));
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    // For the spike line: the value's place.
    crate::spikes::reading(crate::spikes::read::VALUE, wait.place().0);
    if relay_exact() && value_exact() {
        // Only until what the line still holds can no longer change the
        // value without saying how; then memory, or a bottom-of-pipe write
        // still in the line, answers.
        relay_wait(WHY_VALUE, |line| decided_in(line, wait).is_some());
        return late_met_known(wait) == Some(true) || wait.met();
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// With the relay's second stage: whether a queue's wait for a memory value
/// that the flights may write in a way not known here waits only until
/// that is no longer so, not for everything in the air
/// (`VICTORY_VALUE_EXACT=1`; off by default).
///
/// Run of 2026-11-28 03:41: settles for a memory value took 2,263 ms over the
/// long frames, one of 550 ms, each for one value (0xd0417fea8) with 16
/// flights in the air: the wait was for all 16 and the landings of each,
/// read-backs and all, though the flights that may write that value were
/// only some of them. Now it waits until no flight in the air (or being
/// landed) declares a shader write there and no bottom-of-pipe write of a
/// kind not known here is still to come; then memory says, or a write in
/// the line of a value that meets it says yes, as without the switch.
fn value_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VALUE_EXACT").is_some_and(|v| v == "1"))
}

/// [`late_met_known`] of `line` for [`value_exact`]: `None` while something
/// in the air may still write `wait`'s place in a way not known here.
/// Unlike [`late_met_known`], what is being landed counts while its shader
/// writes are not merged ([`Line::written`] holds them until then).
fn decided_in(line: &Line, wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    let mut unsure = touches(&line.written, address, address + bytes);
    let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
        Late::Write(at, what, n) => Some((at, what, n)),
        _ => None,
    }));
    for (at, what, n) in writes {
        if *at >= address + bytes || address >= *at + *n {
            continue;
        }
        match what {
            crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                if wait.holds_for(*v) {
                    return Some(true);
                }
            }
            _ => unsure = true,
        }
    }
    (!unsure).then_some(false)
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
    drop(submitted);
    crate::descriptor::host::retry_ready_flips();
}

/// Tests: every debug-layer message [`Host::log_messages`] moved out of the
/// queue (severity, text), which `Host::submit` empties after each submission.
#[cfg(test)]
pub(crate) static TEST_D3D12_MESSAGES: std::sync::Mutex<Vec<(i32, String)>> =
    std::sync::Mutex::new(Vec::new());

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Microseconds the submitting thread spent in [`Host::send_late`] after
/// the submission went to the card, since the last frame-rate line.
static AFTER_SEND_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Adds the time since it was made to [`AFTER_SEND_US`] when dropped.
struct AfterSend(std::time::Instant);

impl Drop for AfterSend {
    fn drop(&mut self) {
        AFTER_SEND_US.fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// [`AFTER_SEND_US`], taken for the frame-rate line.
pub(crate) fn take_after_send_us() -> u64 {
    AFTER_SEND_US.swap(0, Ordering::Relaxed)
}

/// Whether [`late_helper`] reached its loop: until then (or if it never
/// does) the submitting thread gives back the landed lists itself.
static HELPER_UP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `VICTORY_LAND_ON_SUBMIT=1`: the submitting thread resets the landed
/// lists after each submission even with the relay, as before.
fn land_on_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_ON_SUBMIT").is_some_and(|v| v == "1"))
}

/// Whether the fence's completed value says the card ran up to `target`:
/// `u64::MAX` is what a removed device reports, not a value reached.
///
/// Ported from ProjectLeonida/mandy 89a08ac2 (there from aki-gta6/aki-runtime
/// d9d1341, their port of fxceless/victory-fork d036cea, pull request 1366),
/// GPL-3.0.
pub(crate) fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

#[cfg(feature = "diagnostics")]
pub(crate) fn texture_refresh_completed_fence() -> Option<u64> {
    // SAFETY: the initialized host owns the fence. This query does not wait.
    host().map(|host| unsafe { host.fence.GetCompletedValue() })
}

/// Whether a background thread that waits on the host's fence (the late
/// helper, the relay) stops the run with a report when the wait fails or
/// the fence did not reach its value (a removed device): one that went on
/// landed flights the card never ran, and what their shaders "wrote" went
/// into title memory before the run ended elsewhere. On by default;
/// `VICTORY_FENCE_CHECK=0`: goes on, as before.
fn fence_checked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FENCE_CHECK").is_none_or(|v| v != "0"))
}

/// Waits on the fence for a background thread ([`fence_checked`]). Whether
/// the wait was made (without the check a failed one is not).
///
/// # Safety
/// The event is private to the waiting thread and the fence remains alive.
unsafe fn wait_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &str) -> bool {
    // SAFETY: the caller owns the event and fence for the whole wait.
    if let Err(e) = unsafe { fence.SetEventOnCompletion(target, event) } {
        if fence_checked() {
            fail(format_args!("{context}: SetEventOnCompletion({target}) failed: {e}"));
        }
        return false;
    }
    // SAFETY: as above.
    let status = unsafe { WaitForSingleObject(event, INFINITE) };
    if !fence_checked() {
        return true;
    }
    if status != windows::Win32::Foundation::WAIT_OBJECT_0 {
        fail(format_args!("{context}: fence wait failed: {status:?}"));
    }
    // SAFETY: a plain query.
    let completed = unsafe { fence.GetCompletedValue() };
    if !fence_reached(completed, target) {
        fail(format_args!("{context}: fence {completed} did not reach {target}"));
    }
    true
}

/// The relay owns this fence and event. The readback mapping may only be
/// touched after the copy reaches its completion value.
unsafe fn wait_relay_fetch(fence: &ID3D12Fence, target: u64, event: HANDLE) -> windows::core::Result<()> {
    // SAFETY: the caller owns the live fence and a private event.
    let completed = unsafe { fence.GetCompletedValue() };
    if fence_reached(completed, target) {
        return Ok(());
    }
    if completed == u64::MAX {
        fail(format_args!("relay readback: the fence reports the device removed"));
    }
    // SAFETY: the same private event remains valid through the wait.
    unsafe { fence.SetEventOnCompletion(target, event)? };
    let status = unsafe { WaitForSingleObject(event, INFINITE) };
    if status != windows::Win32::Foundation::WAIT_OBJECT_0 {
        fail(format_args!("relay readback: fence wait failed: {status:?}"));
    }
    let completed = unsafe { fence.GetCompletedValue() };
    if !fence_reached(completed, target) {
        fail(format_args!("relay readback: fence {completed} did not reach {target}"));
    }
    Ok(())
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    crate::descriptor::host::retry_ready_flips();
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    if landed.is_empty() {
        return;
    }
    // On the reaper thread ([`reaper`]): the lists have run (the lag above
    // is the same either way); nothing else holds them.
    let landed = match reaper() {
        Some(reaper) => match reaper.reap(Reaped::Lists(landed)) {
            Ok(()) => return,
            Err(Reaped::Lists(landed)) => landed,
            // (Given back as it was handed over.)
            Err(other) => return reap(other),
        },
        None => landed,
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    HELPER_UP.store(true, Ordering::Release);
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            crate::queue::release_held(false);
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        {
            #[cfg(feature = "diagnostics")]
            let _card = crate::timeline::card_wait(Some(target));
            // SAFETY: our fence and event.
            unsafe { wait_host_fence(&host.fence, target, event, "late helper") };
        }
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    // (Taken first: a wait that is not needed leaves nothing for the next.)
    let read = crate::spikes::read_said();
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    // For the spike line: what it waits for, and behind how many flights.
    let said = (read, line.line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64);
    let _stall = crate::stall::enter(crate::stall::what::SETTLE, why as u64, said.1);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    crate::spikes::add_with(settled_as(why), us, || said);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// The spike recorder's place for a settle for `why` (`WHY_SYNC`..`WHY_FENCE`).
fn settled_as(why: usize) -> usize {
    crate::spikes::k::SETTLE + why.clamp(WHY_SYNC, WHY_FENCE) - WHY_SYNC
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                // A removed device's fence reads u64::MAX: landing on it would
                // put what the card never ran into title memory.
                if completed == u64::MAX && fence_checked() {
                    drop(line);
                    fail(format_args!("relay: the fence reports the device removed"));
                }
                // Stop at the first unfinished flight instead of building a
                // fence list of the whole queue under the relay lock.
                let fences = line.line.iter().map(|item| match item {
                    Late::Run(flight) => Some(flight.fence),
                    _ => None,
                });
                let (n, pending) = landable(fences, completed);
                if let (0, Some(target)) = (n, pending) {
                    // The first thing is a flight the card has not run.
                    break Err(target);
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                // SAFETY: a plain query.
                let at = unsafe { host.fence.GetCompletedValue() };
                let _stall = crate::stall::enter(crate::stall::what::RELAY_CARD, target, at);
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                let waited = unsafe { wait_host_fence(&host.fence, target, event, "relay") };
                if !waited {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for &p in &order[jobs[j].clone()] {
                    let (i, at, n) = pieces[p];
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::BACK_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            crate::wc::back(*from, written);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if crate::xfer::level() >= 2 {
            let [regions, commands, bytes, record_us, wait_us] = RELAY_COPY_STATS
                .each_ref()
                .map(|counter| counter.swap(0, Ordering::Relaxed) as f64 / frames);
            tracing::info!(
                regions_per_frame = regions,
                commands_per_frame = commands,
                transferred_mib_per_frame = bytes / (1 << 20) as f64,
                recording_ms_per_frame = record_us / 1000.0,
                completion_wait_ms_per_frame = wait_us / 1000.0,
                "relay GPU readback copies (VICTORY_XFER=2)"
            );
        }
        if send::own() {
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out              of what shaders wrote; {:.2} copies into textures out of what shaders wrote",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
        );
    }
    card_steps::log(frames);
    crate::port::log(frames);
    crate::port_cbv::log(frames);
    crate::watch::port_guard_line(frames);
    crate::port_journal::line(frames);
    crate::picked::log(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
        let u = crate::shadow::under_stats().map(|n| n as f64 / frames);
        let ms = |i: usize| u[i] / 1e6;
        tracing::info!(
            "of those, ms a frame: {:.2} finding copies in the lists' refreshes, {:.0} calls: {:.2} asking what was written, {:.2} finding the pages, {:.2} waiting for the locks, {:.2} comparing pages (threads together: {:.2} reading title memory, {:.2} comparing and putting in), {:.2} noting the runs; {:.0} stale pages",
            UNDER_SCAN.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames,
            u[9],
            ms(0),
            ms(1),
            ms(2),
            ms(3),
            ms(5),
            ms(6),
            ms(4),
            u[8],
        );
    }
}

pub(crate) mod aside;
pub(crate) mod audit;
pub(crate) mod awake;
pub(crate) mod cmdalloc;
mod card_steps;
pub(crate) mod draw_inputs;
pub(crate) mod fold;
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) mod indirects;
mod lean;
pub(crate) mod panel;
mod place;
#[cfg(all(test, feature = "diagnostics"))]
pub(crate) use place::record_indexed_input_probe;
mod prep_pipeline;
mod readback;
pub(crate) mod rec;
mod send;
mod upq;
mod uppool;
pub(crate) mod waits;
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod upcheck;
/// `VICTORY_STALE_DRAWS` (diagnostics builds; its classification is tested
/// in every build).
#[cfg(any(feature = "diagnostics", test))]
pub(crate) mod staledraws;
/// `VICTORY_GEOMETRY_TRACE` (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(crate) mod geomtrace;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_DECLARE_ONCE").map_or(true, |v| v != "0"))
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    // Where each copy is in it, and the ranges seen: dispatches declare the
    // same ranges thousands of times a frame.
    let mut places: ByCopy<usize> = ByCopy::default();
    let mut seen = std::collections::HashSet::<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !seen.insert((key, *address, *len)) {
                    continue;
                }
                let i = *places.entry(key).or_insert_with(|| {
                    back.push((shadow.clone(), Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((*address, *address + *len));
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) -> u64 {
    #[cfg(feature = "diagnostics")]
    draw_inputs::landed(list);
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]); their time is said apart (the spike line).
    let mut textures = 0;
    for back in &list.deferred().texture_backs {
        let began = crate::spikes::now();
        crate::texback::land(back);
        if let Some(began) = began {
            let us = began.elapsed().as_micros() as u64;
            textures += us;
            crate::spikes::add_with(crate::spikes::k::TEXBACK, us, || {
                let (at, end) = back.range();
                (at as u64, (end - at) as u64)
            });
        }
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                // (Noted for the write ring, which `VICTORY_RELAY_EARLY=audit`
                // looks through: these went unnoted.)
                crate::writes::note(crate::writes::Writer::Other, *at, rows.saturating_sub(1) * pitch + row);
                let from = data.cast::<u8>().cast_const();
                // (`VICTORY_TAKE_ONCE`: marked before the rows go in, stamped after.)
                let writing = crate::take_once::writing(crate::writes::Writer::Other, *at, rows.saturating_sub(1) * pitch + row);
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                drop(writing);
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
    textures
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            crate::wc::back(*from, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            crate::wc::back(from, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => Some(prelude),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    /// An allocator and a closed list for a host list's prelude: with
    /// shared allocators ([`cmdalloc`]) the list only, made on one.
    fn make_list_prelude(&self) -> Option<ListPrelude> {
        if !cmdalloc::on() {
            return self.make_prelude().map(|(a, l)| (Some(a), l));
        }
        // SAFETY: plain object creation.
        let made: windows::core::Result<ID3D12GraphicsCommandList> = unsafe {
            (|| {
                let using = cmdalloc::begin(&self.device)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, using.allocator(), None)?;
                list.Close()?;
                // (Empty and never run: nothing of it holds the allocator.)
                using.closed(0);
                Ok(list)
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(list) => Some((None, list)),
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let (allocator, using) = if cmdalloc::on() {
                (None, Some(cmdalloc::begin(&self.device)?))
            } else {
                (Some(self.device.CreateCommandAllocator::<ID3D12CommandAllocator>(D3D12_COMMAND_LIST_TYPE_DIRECT)?), None)
            };
            let on = match (&allocator, &using) {
                (Some(a), _) => a,
                (None, Some(u)) => u.allocator(),
                (None, None) => return Err(windows::core::Error::empty()),
            };
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                on,
                None,
            )?;
            let prelude = OnceLock::new();
            if !lazy_prelude() {
                let _ = prelude.set(self.make_list_prelude());
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            Ok(HostList {
                allocator,
                using: Mutex::new(using),
                prelude_using: Mutex::new(None),
                list: rec::Rec::new(list),
                title_heaps: Mutex::default(),
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                stencil_states: Mutex::default(),
                twins: Mutex::default(),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                last_late: std::sync::atomic::AtomicU64::new(0),
                has_draw_input_writer: std::sync::atomic::AtomicBool::new(false),
                has_gpu_uav_write: std::sync::atomic::AtomicBool::new(false),
                concurrent_replay_safe: std::sync::atomic::AtomicBool::new(false),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                rr_trace: crate::rr_observe::ListTrace::default(),
                #[cfg(feature = "diagnostics")]
                fsr_color: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let code = compile(CARD_COMPARE, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission; after it as much of the parts' masks
        // ([`CARD_MASKS_AT`]).
        const RESULTS: u64 = CARD_MASKS_AT;
        let (differs, data) = self.shared_buffer(CARD_PARTS_AT + 16 * RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = &code[..];
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            Ok(CardWork {
                sync: vec![list()?],
                check: vec![list()?],
                fetch: list()?,
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                fetched: None,
                taken: 0,
                out: 0,
            })
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(&self, declared: &[Declared], picked: &crate::picked::Ranges, flown: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        let mut cut = CardSplit::begin();
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let mut dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        // With `lean` (`VICTORY_CARD_COMPARE_EVERY`, the relay's only): its
        // book, under its lock for the plan (taken after `CARD_WORK`), while
        // the switch is on or ranges are left in part from when it was.
        let every = if relay() { lean::every() } else { 0 };
        if every > 0 {
            LEAN_USED.store(true, Ordering::Relaxed);
        }
        let mut lean_guard = (relay() && LEAN_USED.load(Ordering::Relaxed)).then(|| LEAN.lock().unwrap_or_else(|e| e.into_inner()));
        let mut lean_book = lean_guard.as_mut().map(|g| g.get_or_insert_with(Default::default));
        let knobs = lean::Knobs { every, span: lean::hot_span(), least: lean::LEAST };
        let mut lean_declared: Vec<crate::picked::Range> = Vec::new();
        // The pieces the sends below hash again that lie in a declared range
        // a compare left in part since its last whole read
        // (`lean::Lean::pending`). Their stored hash may be from before a
        // shader wrote them, and the hash passes after the sends (mode 0, or
        // with `VICTORY_LAND_MASK` mode 2, whose finds are only owed) would
        // take that write in where no compare finds it again. Compared first,
        // whole, by a list of ours put on the queue now: behind the
        // submissions before, ahead of this one's sends (the queue's order is
        // held). Their results go first in the plan's dwords; flown or not,
        // the sends hash pieces again either way.
        let mut ahead: Vec<CardRange> = Vec::new();
        if let Some(lb) = lean_book.as_mut()
            && lb.book.has_cold()
            && lean::ahead_on()
        {
            for (shadow, ranges) in &dirty {
                if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) || !shadow.card_sides().is_some_and(|(_, before, _)| before.is_some()) {
                    continue;
                }
                // As the hash passes below cut them.
                let runs: Vec<(u32, u32)> = ranges
                    .iter()
                    .map(|&(a, b)| {
                        let run = shadow.card_run(a, b);
                        (run.first, run.first + run.pieces)
                    })
                    .collect();
                let pieces = lb.book.pending(shadow.id(), Some(&runs), None);
                lean::LEAN_STATS[lean::lean_stat::AHEAD].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                let base = shadow.span().0 as usize;
                for span in whole_pieces(shadow, &pieces) {
                    let room = u64::from(work.taken + span.pieces) * 4 <= work.differs.2;
                    let at = work.taken;
                    if room {
                        work.taken += span.pieces;
                        lean::COMPARED[2].fetch_add(u64::from(span.pieces), Ordering::Relaxed);
                    } else {
                        // Fetched whole when this submission lands.
                        lean::LEAN_STATS[lean::lean_stat::AHEAD_UNCOMPARED].fetch_add(u64::from(span.pieces), Ordering::Relaxed);
                    }
                    let declared = (base + span.from as usize, base + span.to as usize);
                    lean_declared.push((shadow.clone(), declared.0, declared.1 - declared.0));
                    ahead.push(CardRange { shadow: shadow.clone(), declared, span, at, compared: room, picked: false, pass: Pass::Ahead });
                }
            }
        }
        if ahead.iter().any(|r| r.compared) {
            let Some(pre) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to compare pieces of host copies in the card's memory ahead of their sends"));
            };
            let (allocator, list) = &pre;
            // SAFETY: the list's last run finished (it came back with its
            // plan, done when its submission or landing has run); live
            // buffers (the ranges hold the copies); the compare's own root
            // signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What earlier submissions' shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    let mut passes: Vec<ComparePass> = Vec::new();
                    for r in ahead.iter().filter(|r| r.compared) {
                        let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        crate::land::history_span(&r.shadow, &r.span, crate::land::Event::Compare(sent_as, 2, false));
                        passes.push(ComparePass {
                            buffer: r.shadow.buffer.GetGPUVirtualAddress(),
                            hashes: before.GetGPUVirtualAddress(),
                            size: size as u32,
                            span: r.span,
                            at: r.at,
                            mode: 2,
                        });
                    }
                    record_compares(list, &joined_compares(passes, join_compares()));
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("the compare of host copies in the card's memory ahead of their sends could not be sent ({e})"));
            }
            used.push((true, pre));
        }
        let mut looks = None;
        let mut up = None;
        // The rehash passes that also compare (`VICTORY_LAND_MASK`, with the
        // relay): their results go first in the plan's dwords.
        let mut rehashed: Vec<(Arc<crate::shadow::Shadow>, crate::shadow::CardSpan, u32)> = Vec::new();
        let mut slot = work.taken;
        let rehash_compares = flown && crate::land::mask() != crate::land::Mask::Off;
        let results = work.differs.2;
        // The bytes as they are now, whatever later submissions put there.
        cut.part(0);
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() { send::take(self, &dirty) } else { None };
        taking.end();
        cut.part(1);
        // (Windows whose bytes go up in order, `VICTORY_WINDOWS_ORDERED`,
        // have no other way up: without the sends' memory they are written
        // as they were before the switch.)
        if own.is_none() {
            for (shadow, ranges) in dirty.iter().filter(|(shadow, _)| shadow.ordered()) {
                shadow.ordered_put(ranges);
            }
        }
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = &own {
                        // With `upq`: the submission's own memory (the PC's)
                        // comes whole into a buffer of ours in the card's on
                        // the copy queue; the sends come from there.
                        if looks.is_none() && upq::on() {
                            let (memory, used) = own.source();
                            up = upq::send(self, &self.queue, &[(memory, 0, memory, used)], |_, _, _| {});
                        }
                        let from = up.as_ref().and_then(upq::Slot::bounce);
                        own.record(self, list, &dirty, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)), from);
                    }
                    // With `upq`: the PC's bytes come into a buffer of ours
                    // on the copy queue, and this list copies them from
                    // there (the card's memory), after a wait for that.
                    if own.is_none() && looks.is_none() && upq::on() {
                        // (A copy without its CPU side gets one here:
                        // `VICTORY_CARD_READONLY_DIRECT`.)
                        let sides: Vec<_> = dirty.iter().map(|(shadow, _)| shadow.card_staging()).collect();
                        let mut ranges: Vec<upq::Range<'_>> = Vec::new();
                        for ((shadow, rs), side) in dirty.iter().zip(&sides) {
                            if let Some(staging) = side {
                                ranges.extend(rs.iter().map(|&(a, b)| (&shadow.buffer, a as u64, *staging, (b - a) as u64)));
                            }
                        }
                        up = upq::send(self, &self.queue, &ranges, |i, bounce, at| {
                            let (card, offset, _, bytes) = ranges[i];
                            list.CopyBufferRegion(card, offset, bounce, at, bytes);
                        });
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((_, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none()
                            && up.is_none()
                            && let Some(staging) = shadow.card_staging()
                        {
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        // (Once for each buffer, however many copies lie in
                        // it: codec-d/cool_fox 641835a4.)
                        if own.is_none() && before.is_some() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for (shadow, ranges) in &dirty {
                        let (Some((_, Some(before), _)), size) = (shadow.card_sides(), shadow.card_hash_size()) else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        let joins = rehash_runs() || own.is_some();
                        let runs: Vec<crate::shadow::CardSpan> = if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else {
                            // (In order: the next of the same piece, of the
                            // tens of thousands there are, says nothing.)
                            let mut runs: Vec<crate::shadow::CardSpan> = Vec::new();
                            for run in ranges.iter().map(|&(a, b)| shadow.card_run(a, b)) {
                                match runs.last_mut() {
                                    Some(last) if joins && (last.first, last.pieces) == (run.first, run.pieces) => last.to = last.to.max(run.to),
                                    _ => runs.push(run),
                                }
                            }
                            runs
                        };
                        // The same pieces in fewer passes (`rehash_runs`).
                        let runs = if joins { crate::shadow::joined_piece_runs(runs) } else { runs };
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        CARD_PASSES[1].fetch_add(runs.iter().map(|r| u64::from(r.pieces)).sum::<u64>(), Ordering::Relaxed);
                        let first_time = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        for run in runs {
                            crate::land::history_span(shadow, &run, crate::land::Event::Rehash(sent_as));
                            // A rehash stores what the card's side holds now,
                            // what shaders wrote there that no compare saw as
                            // well (a view nobody declared): compared as it is
                            // stored, what changed is owed to a landing (not
                            // the first time: nothing was stored before).
                            if rehash_compares && !first_time && u64::from(slot + run.pieces) * 4 <= results {
                                card_pass(list, &run, size as u32, slot, 2);
                                rehashed.push((shadow.clone(), run, slot));
                                slot += run.pieces;
                            } else {
                                card_pass(list, &run, size as u32, 0, 0);
                            }
                        }
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        drop(order);
        cut.part(2);
        let mut plan = CardPlan {
            ranges: ahead,
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            up,
            rehashed,
            lean_declared: Vec::new(),
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go behind those of plans still in the air (and of this
        // plan's rehash passes).
        work.taken = slot;
        let mut at = work.taken;
        // The declared ranges, joined per copy: (copy, as declared, span,
        // what of it the compare reads: `None` all of it; whether the copy
        // has hashes). With `lean` the book plans each of them first (a
        // flown plan's only: other compares store no hashes, and read whole
        // they settle what was left), then adds the ranges it says are due,
        // so that what the compares below meet is known of all of them.
        let mut reads: Vec<(Arc<crate::shadow::Shadow>, (usize, usize), crate::shadow::CardSpan, Option<Vec<bool>>, bool)> = Vec::new();
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let chosen = match lean_book.as_mut() {
                    Some(lb) if twin => {
                        let knobs = if flown { knobs } else { lean::Knobs { every: 0, ..knobs } };
                        let chosen = lb.book.plan(sent_as, knobs, shadow.id(), span.first, span.pieces, (span.from, span.to));
                        if chosen.is_some() {
                            lb.copies.entry(shadow.id()).or_insert_with(|| Arc::downgrade(shadow));
                        }
                        chosen
                    }
                    _ => None,
                };
                reads.push((shadow.clone(), (from, to), span, chosen, twin));
            }
        }
        // Left in part and not read whole for `every` submissions (or the
        // switch went off): read whole now, declared here or not.
        if let Some(lb) = lean_book.as_mut()
            && lb.book.has_cold()
        {
            for (copy, first, pieces, from, to) in lb.book.overdue(sent_as, every) {
                let Some(shadow) = lb.copies.get(&copy).and_then(std::sync::Weak::upgrade) else {
                    lb.book.forget(copy);
                    lb.copies.remove(&copy);
                    continue;
                };
                let span = shadow.card_run(from as usize, to as usize);
                debug_assert_eq!((span.first, span.pieces), (first, pieces));
                let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
                let base = shadow.span().0 as usize;
                lean_declared.push((shadow.clone(), base + from as usize, (to - from) as usize));
                reads.push((shadow, (base + from as usize, base + to as usize), span, None, twin));
            }
        }
        // (Copies with nothing left in part are not looked up again.)
        if let Some(lb) = lean_book.as_mut()
            && !lb.copies.is_empty()
        {
            let book = &lb.book;
            lb.copies.retain(|&copy, _| book.holds(copy));
        }
        for (shadow, declared, span, chosen, twin) in reads {
            // The runs of pieces the compare reads: all of them, or those
            // `Lean::plan` chose (none may be). The pieces left get no range:
            // `!compared` would have them fetched.
            let parts = match &chosen {
                Some(chosen) => chosen_parts(&shadow, &span, chosen),
                None => vec![span],
            };
            if chosen.is_some() {
                let read: u32 = parts.iter().map(|p| p.pieces).sum();
                lean::COMPARED[1].fetch_add(u64::from(span.pieces - read), Ordering::Relaxed);
            }
            for part in parts {
                let compared = twin && u64::from(at + part.pieces) * 4 <= work.differs.2;
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared,
                    span: part,
                    at,
                    compared,
                    picked: false,
                    pass: Pass::Own,
                });
                if !compared {
                    continue;
                }
                lean::COMPARED[0].fetch_add(u64::from(part.pieces), Ordering::Relaxed);
                // This pass stores the hashes of the pieces it reads: those of
                // them another range of the copy left in part (two spans meet
                // in a piece; a range of an earlier submission) may hold a
                // write no compare saw, which it finds and which is not in
                // what this range takes of them. They come down whole, under
                // this pass's result dwords (`flagged_pieces` takes a piece
                // flagged under one range under all).
                if flown && let Some(lb) = lean_book.as_mut() {
                    // (Its own range's pieces read here were taken as seen by its plan.)
                    let own = Some((span.first, span.pieces));
                    let met = lb.book.pending(shadow.id(), Some(&[(part.first, part.first + part.pieces)]), own);
                    lean::LEAN_STATS[lean::lean_stat::MET].fetch_add(met.len() as u64, Ordering::Relaxed);
                    let base = shadow.span().0 as usize;
                    for run in whole_pieces(&shadow, &met) {
                        let declared = (base + run.from as usize, base + run.to as usize);
                        lean_declared.push((shadow.clone(), declared.0, declared.1 - declared.0));
                        plan.ranges.push(CardRange {
                            shadow: shadow.clone(),
                            declared,
                            span: run,
                            at: at + (run.first - part.first),
                            compared: true,
                            picked: false,
                            pass: Pass::Met,
                        });
                    }
                }
                at += part.pieces;
            }
        }
        plan.lean_declared = lean_declared;
        drop(lean_guard);
        for (shadow, from, len) in looked {
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                    pass: Pass::Own,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        cut.part(3);
        if plan.ranges.iter().any(|r| r.compared && r.pass == Pass::Own) {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    let mut passes: Vec<ComparePass> = Vec::new();
                    for r in plan.ranges.iter().filter(|r| r.compared && r.pass == Pass::Own) {
                        let (Some((_, Some(before), _)), size) = (r.shadow.card_sides(), r.shadow.card_hash_size()) else {
                            continue;
                        };
                        // (What is only looked at keeps its hashes: what
                        // changed there is the next declared range's to land.)
                        let mode = if flown && !r.picked { 2 } else { 1 };
                        crate::land::history_span(&r.shadow, &r.span, crate::land::Event::Compare(plan.sent_as, mode as u8, r.picked));
                        passes.push(ComparePass {
                            buffer: r.shadow.buffer.GetGPUVirtualAddress(),
                            hashes: before.GetGPUVirtualAddress(),
                            size: size as u32,
                            span: r.span,
                            at: r.at,
                            mode,
                        });
                    }
                    let ranges = passes.len() as u64;
                    let passes = joined_compares(passes, join_compares());
                    record_compares(list, &passes);
                    CARD_PASSES[2].fetch_add(passes.len() as u64, Ordering::Relaxed);
                    CARD_PASSES[3].fetch_add(ranges, Ordering::Relaxed);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        cut.part(4);
        work.out += 1;
        Some(plan)
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        if let Some(slot) = plan.up {
            upq::give_back(slot);
        }
        let mut work = crate::spikes::lock(&CARD_WORK, crate::spikes::k::LOCK_CARD_WORK);
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                    ..Default::default()
                })?;
                Ok(((allocator, list), queue))
            })()
        });
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let masks_of = differs.map(|(differs, dwords)| unsafe {
            std::slice::from_raw_parts((differs + CARD_MASKS_AT as usize) as *const u32, dwords)
        });
        // SAFETY: as above; sixteen dwords per result dword.
        let parts_of = differs.map(|(differs, dwords)| unsafe {
            std::slice::from_raw_parts((differs + CARD_PARTS_AT as usize) as *const u32, 16 * dwords)
        });
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        // Of each piece fetched with a mask the card made, the parts that
        // changed (`crate::land::mask`): for the audit at the merge, and with
        // `1` only those parts are fetched.
        let mask_mode = land::mask();
        let mut masks = land::Masks::default();
        let cut_by_mask = mask_mode == land::Mask::On && land::on() && !torn::on();
        // Every compare of a piece in this landing, folded (`land::fold_mask`):
        // its flights' compares each name what changed since the one before,
        // and two ranges of one flight over the same piece are compared in
        // one pass, side by side, each storing; the piece comes down once,
        // with what all of them saw changed. (Taking the first's alone left
        // out what the others saw: the misses of the audit of 2026-11-27
        // 23:19.)
        let folded: std::collections::HashMap<(usize, usize), land::Folded> = match (mask_mode, masks_of) {
            (land::Mask::Off, _) | (_, None) => Default::default(),
            (_, Some(masks_of)) => {
                let mut folded: std::collections::HashMap<(usize, usize), land::Folded> = Default::default();
                for &(plan, _) in plans {
                    for r in plan.ranges.iter().filter(|r| !r.picked) {
                        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                        for p in 0..r.span.pieces {
                            let (lo, hi) = r.shadow.card_piece(&r.span, p);
                            let at = r.shadow.span().0 as usize;
                            let block = (at + lo) / land::BLOCK;
                            let seen = r.compared.then(|| {
                                let flag = differs.and_then(|d| d.get((r.at + p) as usize)).copied().unwrap_or(1);
                                (torn::flagged(flag), masks_of.get((r.at + p) as usize).copied().unwrap_or(0))
                            });
                            if mask_mode == land::Mask::Audit {
                                land::history(copy, block, land::Event::Seen(plan.sent_as, seen.unwrap_or((true, 0))));
                            }
                            let f = folded.entry((copy, block)).or_default();
                            land::fold_mask(f, seen);
                            // (The last compare's stands: its hashes are those stored.)
                            if let Some((_, mask)) = seen
                                && mask & 0x8000_0000 != 0
                            {
                                f.slot = Some(r.at + p);
                            }
                            // What of the block this landing takes (each range's piece).
                            if lo < hi {
                                f.cover(land::parts_held(at + lo, at + hi));
                            }
                        }
                    }
                }
                // What the rehash passes of these submissions found changed
                // as they stored their hashes.
                for &(plan, _) in plans {
                    for (shadow, span, at) in &plan.rehashed {
                        let copy = std::sync::Arc::as_ptr(shadow) as usize;
                        let start = shadow.span().0 as usize;
                        for p in 0..span.pieces {
                            let block = start / land::BLOCK + (span.first + p) as usize;
                            let mask = masks_of.get((*at + p) as usize).copied().unwrap_or(0);
                            if mask_mode == land::Mask::Audit {
                                land::history(copy, block, land::Event::Rehashed(plan.sent_as, mask));
                            }
                            land::fold_unseen(folded.entry((copy, block)).or_default(), mask);
                        }
                    }
                }
                // Parts found changed by an earlier landing's compares and
                // not taken then (outside what its ranges took of the
                // piece): their hashes were stored with the change, so no
                // compare names them again (`land::owed`).
                land::owed_join(&mut folded);
                folded
            }
        };
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                // Only the selected keys need storage. The GPU result flags already describe
                // every candidate, and this landing can examine thousands of unchanged pieces.
                let fetched = flagged_pieces(plan.ranges.iter().filter(|r| !r.picked).flat_map(|r| {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    (0..r.span.pieces).map(move |p| {
                        let piece = r.span.first + p;
                        let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                        let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), piece), flagged));
                        (copy, piece, wanted)
                    })
                }));
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for p in 0..r.span.pieces {
                        if fetched.binary_search(&(copy, r.span.first + p)).is_err() {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            let title_lo = r.shadow.span().0 as usize + lo;
                            let bits = folded.get(&(copy, title_lo / land::BLOCK)).and_then(land::Folded::parts);
                            land::mask_count(bits, title_lo, hi - lo);
                            if let Some(bits) = bits {
                                masks.note(copy, title_lo, bits);
                            }
                            match bits.filter(|_| cut_by_mask) {
                                Some(bits) => {
                                    for (a, b) in land::part_runs(title_lo, title_lo + (hi - lo), bits) {
                                        let (a, b) = (a - title_lo + lo, b - title_lo + lo);
                                        pieces.push((r.shadow.clone(), a, b, total));
                                        total += (b - a) as u64;
                                    }
                                }
                                None => {
                                    pieces.push((r.shadow.clone(), lo, hi, total));
                                    total += (hi - lo) as u64;
                                }
                            }
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        // With `lean`: the pieces these plans' compares found changed, for
        // the book (`lean::Lean::found`). (`CARD_WORK` was let go above:
        // the book's lock is taken alone here.)
        if LEAN_USED.load(Ordering::Relaxed)
            && let Some(differs) = differs
        {
            let mut found: Vec<(u64, u32, u64)> = Vec::new();
            for &(plan, _) in plans {
                for r in plan.ranges.iter().filter(|r| r.compared && !r.picked) {
                    let before = found.len();
                    found.extend(
                        (0..r.span.pieces)
                            .filter(|&p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)))
                            .map(|p| (r.shadow.id(), r.span.first + p, plan.sent_as)),
                    );
                    if r.pass == Pass::Ahead {
                        lean::LEAN_STATS[lean::lean_stat::AHEAD_FOUND].fetch_add((found.len() - before) as u64, Ordering::Relaxed);
                    }
                }
            }
            if !found.is_empty() {
                let mut book = LEAN.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(book) = book.as_mut() {
                    for (copy, piece, number) in found {
                        book.book.found(copy, piece, number);
                    }
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let torn_check = torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some());
        // With the masks' audit too, the pieces come down whole and are
        // hashed: one that is not what its last compare saw was written
        // after it (a later flight, declared or not), and a part the masks
        // left out with a new byte there is no miss (`land::Audit::After`).
        let check = (torn_check || mask_mode == land::Mask::Audit)
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        // With the audit: what the flights still in the line (all run before
        // this fetch on this queue, or beside it on the copy queue) declared
        // of the copies, title addresses. Their bytes may come down now,
        // ahead of their own landing, and not be in these flights' masks.
        let later: Vec<(usize, usize, usize)> = if mask_mode == land::Mask::Audit {
            let line = line();
            line.line
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => flight.card.as_ref(),
                    _ => None,
                })
                .flat_map(|card| card.ranges.iter())
                // (`declared` is in title addresses already: adding the
                // copy's start again made every page "real", 2026-11-27 23:54.)
                .map(|r| (std::sync::Arc::as_ptr(&r.shadow) as usize, r.declared.0, r.declared.1))
                .collect()
        } else {
            Vec::new()
        };
        let _stall = crate::stall::enter(crate::stall::what::RELAY_FETCH, pieces.len() as u64, 0);
        let physical = check.as_ref().map_or(&pieces, |c| &c.copies);
        let join = relay_coalesce(copy_queue.is_some());
        let detail = crate::xfer::level() >= 2;
        let mut commands = 0;
        let mut copied = 0;
        let mut recording_us = 0;
        let mut completion_us = 0;
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                let recording = detail.then(std::time::Instant::now);
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                for (shadow, lo, hi, at) in readback::regions(physical, |a, b| join && std::sync::Arc::ptr_eq(a, b)) {
                    let bytes = (hi - lo) as u64;
                    list.CopyBufferRegion(&buffer, at, &shadow.buffer, lo as u64, bytes);
                    if detail {
                        commands += 1;
                        copied += bytes;
                    }
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                recording_us = recording.map_or(0, |start| start.elapsed().as_micros() as u64);
                let _fetching = crate::timeline::span("landing: fetching pieces");
                let after = if let Some(queue) = &copy_queue {
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    behind
                } else {
                    // Submit the copy and its completion signal in the
                    // same queue-order hold so an ordered send cannot
                    // insert work between them.
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.queue.ExecuteCommandLists(&lists);
                    self.queue.Signal(&fence, sent)?;
                    let after = *order;
                    drop(order);
                    self.card_sent();
                    after
                };
                meanwhile();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                let completion = detail.then(std::time::Instant::now);
                wait_relay_fetch(&fence, sent, event)?;
                completion_us = completion.map_or(0, |start| start.elapsed().as_micros() as u64);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        if detail {
            let values = [physical.len() as u64, commands, copied, recording_us, completion_us];
            for (counter, value) in RELAY_COPY_STATS.iter().zip(values) {
                counter.fetch_add(value, Ordering::Relaxed);
            }
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        RELAY_FETCHED.fetch_add(us, Ordering::Relaxed);
        crate::spikes::add_with(crate::spikes::k::LAND_FETCH, us, || (plans.len() as u64, pieces.len() as u64));
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            let masks = (mask_mode == land::Mask::Audit && !masks.is_empty()).then(|| {
                masks.later(later);
                std::sync::Arc::new(masks)
            });
            // Of each piece, the parts' hashes its last compare made
            // (`land::Landed`): a part that came down otherwise was written
            // after that compare, and is owed.
            let compared: std::collections::HashMap<(usize, usize), [u32; 16]> = match parts_of {
                Some(parts_of) => folded
                    .iter()
                    .filter_map(|(key, f)| {
                        let at = f.slot? as usize * 16;
                        Some((*key, parts_of.get(at..at + 16)?.try_into().ok()?))
                    })
                    .collect(),
                None => Default::default(),
            };
            let landed = std::sync::Mutex::new(land::Landed::default());
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                        if masks.is_some()
                            && let Some(same) = check.as_compared(i)
                        {
                            let (shadow, lo, ..) = &pieces[i];
                            let key = (std::sync::Arc::as_ptr(shadow) as usize, (shadow.span().0 as usize + lo) / land::BLOCK);
                            notes.as_compared.insert(key, same);
                        }
                    }
                }
                notes.masks = masks.clone();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    let landed = unsafe { run[0].0.land_card(&addressed, after, &mut notes) };
                    crate::wc::back(run[0].0.span().0 as usize + run[0].1, landed);
                    put.fetch_add(landed, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
            // Of each piece, every part that came down, from all that came
            // down of the piece (a part may come in two stretches: two
            // declared ranges cut where they meet, `land::ordered`), hashed
            // as its compare hashed it: what came down otherwise is owed,
            // and so is a part that came down only in part (it cannot be
            // told). With the audit, what was put is kept.
            if !compared.is_empty() {
                let mut by_piece: std::collections::HashMap<(usize, usize), Vec<(usize, usize, usize)>> = Default::default();
                // Of each piece: where its copy ends, and where the copy's CPU
                // side is for title address 0 (what the merge put, read back).
                let mut ends: std::collections::HashMap<(usize, usize), (usize, usize)> = Default::default();
                for (shadow, lo, hi, at) in &pieces {
                    let start = shadow.span().0 as usize;
                    let key = (std::sync::Arc::as_ptr(shadow) as usize, (start + lo) / land::BLOCK);
                    if compared.contains_key(&key) {
                        by_piece.entry(key).or_default().push((start + lo, start + hi, data + *at as usize));
                        ends.insert(key, (shadow.title_range().1, (shadow.card_data() as usize).wrapping_sub(start)));
                    }
                }
                let keys: Vec<(usize, usize)> = by_piece.keys().copied().collect();
                land::each(keys.len().div_ceil(64), &|j| {
                    let mut seen = land::Landed::default();
                    for key in keys.iter().skip(j * 64).take(64) {
                        // SAFETY: each stretch is the mapping of what came down for it.
                        unsafe { seen.look(*key, &by_piece[key], ends[key].0, ends[key].1, &compared[key]) };
                    }
                    landed.lock().unwrap_or_else(|e| e.into_inner()).join(seen);
                });
            }
            land::landed(landed.into_inner().unwrap_or_else(|e| e.into_inner()));
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                crate::wc::back(shadow.span().0 as usize + *lo, merged as u64);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check
                && torn_check
            {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay_early`]: the landed flights' shader writes are in title
    /// memory; who waits for them looks again.
    fn relay_early_written(&self, items: &[Late]) {
        let landing = still_to_land(items);
        {
            let mut line = line();
            let written = written_now(&line.line, landing);
            let before = std::mem::replace(&mut line.written, written);
            line.landing_written = before;
            line.early_mark = victory_core::writering::taken();
            line.early_reads.clear();
        }
        LINE_LANDED.notify_all();
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let fetched = RELAY_FETCHED.load(Ordering::Relaxed);
        // For the spike line: the flights landed together, and the things
        // of the line in all.
        let together = (items.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64, items.len() as u64);
        let _stall = crate::stall::enter(crate::stall::what::LANDING, together.0, together.1);
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
                let fetching = RELAY_FETCHED.load(Ordering::Relaxed).saturating_sub(fetched);
                crate::spikes::add_with(
                    crate::spikes::k::LAND_MERGE,
                    (landing.elapsed().as_micros() as u64).saturating_sub(fetching),
                    || together,
                );
            }
        }
        if relay_early() {
            self.relay_early_written(&items);
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let mut last = 0;
        let mut landed = Vec::new();
        let mut telling = std::time::Instant::now();
        let told_from = telling;
        // ([`Early::Audit`]: the release's mark and what was read since.)
        let early: (u64, Vec<(u64, usize, usize)>);
        // The time of the flights' read-backs, the textures' said apart.
        let (mut reading, mut textures) = (std::time::Duration::ZERO, 0);
        for item in items {
            telling = match item {
                Late::Run(mut flight) => {
                    let began = std::time::Instant::now();
                    last = flight.number;
                    #[cfg(feature = "diagnostics")]
                    crate::memory::trace_landed(flight.number);
                    for &i in &flight.order {
                        textures += read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    if let Some(own) = flight.own {
                        own.landed();
                    }
                    for detached in &mut flight.lists {
                        detached.release_tables();
                    }
                    landed.push((flight.lists, flight.order));
                    reading += began.elapsed();
                    crate::land::spent(crate::land::stat::READ_BACKS, telling)
                }
                Late::Write(at, what, bytes) => {
                    what.write(at as *mut u8, bytes);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
                Late::Signal(fence, value) => {
                    crate::fence::set(fence as crate::object::This, value);
                    crate::land::spent(crate::land::stat::TOLD, telling)
                }
            };
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let reading = reading.as_micros() as u64;
            crate::spikes::add_with(crate::spikes::k::LAND_READBACKS, reading.saturating_sub(textures), || together);
            crate::spikes::add_with(
                crate::spikes::k::LAND_TOLD,
                (told_from.elapsed().as_micros() as u64).saturating_sub(reading),
                || together,
            );
        }
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                landing_written,
                early_mark,
                early_reads,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            landing_written.clear();
            early = (*early_mark, std::mem::take(early_reads));
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        if early_mode() == Early::Audit {
            audit_early(early.0, &early.1);
        }
        // What waited for these submissions goes only now, once nothing waits
        // for this landing: letting go of objects is the driver freeing their
        // memory. The landing's "rest", where this was, took up to 193 ms for
        // one flight (run 2026-11-28 02:33), and everything that waits for the
        // whole line (a memory value, a present) waited with it; the spike
        // line now says this part apart. With the reaper (`VICTORY_REAPER`,
        // on by default) this is only the hand-off to its thread, and the
        // spike line's time here is that hand-off.
        if last > 0 {
            let burying = crate::spikes::now();
            bury(last);
            crate::spikes::since(crate::spikes::k::LAND_BURY, burying, || together);
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            crate::wc::back(from, written as u64);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Tests: the ticks a second of the queue's timestamps.
    #[cfg(test)]
    pub(crate) fn test_timestamp_frequency(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1)
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false);
        crate::descriptor::host::retry_ready_flips();
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        if replay::execute_repeated(self, &lists, &order, parts) {
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true)
        };
        let _after = AfterSend(std::time::Instant::now());
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        #[cfg(feature = "diagnostics")]
        crate::memory::trace_sent(&order.iter().map(|&i| lists[i].host()).collect::<Vec<_>>(), sent.number);
        let most = {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            crate::spikes::reading(crate::spikes::read::SIZES, 0);
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // With the relay its landings poke the helper thread, which resets
        // and gives back the landed lists (`late_helper`): the submitting
        // thread, the frame rate's bottleneck in the world (19 of 23 ms a
        // frame in the run of 2026-11-29 03:11), leaves it to that thread
        // (`VICTORY_LAND_ON_SUBMIT=1`: here as well, as before).
        if !relay() || land_on_submit() || !HELPER_UP.load(Ordering::Acquire) {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    pub(crate) fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let _stall = crate::stall::enter(crate::stall::what::SETTLE_CARD, why as u64, flights as u64);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                crate::spikes::add_with(settled_as(why), gpu.as_micros() as u64, || (crate::spikes::read_said(), flights as u64));
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        #[cfg(feature = "diagnostics")]
                        crate::memory::trace_landed(flight.number);
                        for &i in &flight.order {
                            read_backs(flight.lists[i].host());
                        }
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
        pipeline: bool,
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |line| {
                    stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to))
                        && (early_mode() != Early::Fills || line.landing_written.is_empty())
                });
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs, pipeline);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    /// The queue waits on the card for uploads of the copy queue of
    /// `crate::texture::ahead` that copies of the lists about to run write
    /// over (none, nearly always).
    fn wait_ahead(&self, waits: &[(ID3D12Fence, u64)]) {
        for (fence, value) in waits {
            // SAFETY: a live fence of this device; the copy queue signals the
            // value once its batch has run, or as it gives the batch up.
            if let Err(e) = unsafe { self.queue.Wait(fence, *value) } {
                tracing::warn!(%e, "the queue could not wait for an upload ahead of its lists");
            }
        }
    }

    fn submit<'a>(&'a self, runs: &[&HostList], parts: &[usize], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let _stall = crate::stall::enter(crate::stall::what::SUBMIT, runs.len() as u64, 0);
        let mut xs = crate::xfer::Stages::begin();
        let mut submitted = crate::spikes::lock(&self.submitted, crate::spikes::k::LOCK_SUBMISSION);
        // A phase change cannot switch planners partway through this submit.
        let pipeline = prep_pipeline::on();
        let was_working = working(true);
        submitting(1, runs.len());
        // `VICTORY_ASK_BETWEEN`: no asking between submissions until this
        // one is prepared and sent (dropped as it returns).
        let _preparing = crate::watch::Submission::begins();
        xs.to(crate::xfer::Stage::Lock);
        audit::executing(runs);
        replay::prepare(self, &mut submitted, runs);
        // `VICTORY_STALE_DRAWS`: what the write watch had asked before this
        // submission's refreshes.
        #[cfg(feature = "diagnostics")]
        let stale_began = staledraws::on().then(crate::watch::asking_now);
        #[cfg(feature = "diagnostics")]
        let ahead = Split::begin();
        #[cfg(feature = "diagnostics")]
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let own = if late { self.card_steps(runs) } else { None };
        xs.to(crate::xfer::Stage::CardSteps);
        #[cfg(feature = "diagnostics")]
        ahead.part(12);
        stage.next("submit: waiting for flights it reads from");
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none()
                        && !card_steps::copied_read(&card_steps::copies(line), runs)
                        && !held_for_landing(line, runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        if late && early_mode() == Early::Audit {
            let mut line = line();
            if !line.landing_written.is_empty() {
                let reads = reads_in(&line.landing_written, runs);
                line.early_reads.extend(reads);
            }
        }
        xs.to(crate::xfer::Stage::Flights);
        #[cfg(feature = "diagnostics")]
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        // Renderer port #7 (from renderer patch #4): the round asked for when
        // the title submitted it, if that is known (`crate::port_journal`).
        let heaps_on = crate::port_journal::on();
        let heaps_synced = match crate::port_journal::needed() {
            0 => crate::descriptor::begin_sync_heaps(),
            mark => crate::descriptor::begin_sync_heaps_after(mark),
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        stage.next("submit: the sweep");
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            self.settle(&mut submitted, WHY_SYNC);
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        xs.to(crate::xfer::Stage::Sweep);
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // Per-queue submission attribution for exact fence Signal/Wait tracking (N-05).
        crate::prebuild_v2::note_queue_submitted(this_submission);
        // The results of the card these lists write land with this number.
        crate::memory::results_sent(runs, this_submission);
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission, *submitted);
        // `VICTORY_TAKE_ONCE`: its refreshes go by when the title submitted
        // it, if the line said (until the preparing is over).
        let _taking_once = crate::take_once::preparing();
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        // Diagnostics: where each list of `lists` starts and what it is, for
        // a timing run to time each on its own (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let mut marks: Vec<(usize, crate::copystat::Timed)> = Vec::with_capacity(2 * runs.len() + 3);
        let mut batch = Batch { pipeline, ..Default::default() };
        #[cfg(feature = "diagnostics")]
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            let under_in_ask = behind && under_in_ask();
            let mut pending: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
            let mut spans: ByCopy<(usize, usize)> = ByCopy::default();
            let mut places: ByCopy<Option<usize>> = ByCopy::default();
            // (`VICTORY_LIST_FOLD` / `VICTORY_PREBUILD_V2`: of a list folded at
            // its close each copy comes once with the span of its refreshes,
            // dynamically checking `shadow.asked_ahead()` at submit time so
            // `GUARDED`/`NOT_WATCHED` transitions are never stale — F-11, F-13.)
            fold::refreshes(runs, pipeline, |shadow, address, len| {
                if shadow.asked_ahead() {
                    let span = spans
                        .entry(std::sync::Arc::as_ptr(shadow) as usize)
                        .or_insert((address, address + len));
                    *span = (span.0.min(address), span.1.max(address + len));
                }
                if under_in_ask {
                    let place = places
                        .entry(std::sync::Arc::as_ptr(shadow) as usize)
                        .or_insert_with(|| {
                            shadow.writes_pending().then(|| {
                                pending.push((shadow.clone(), address, address + len));
                                pending.len() - 1
                            })
                        });
                    if let Some(i) = *place {
                        let s = &mut pending[i];
                        (s.1, s.2) = (s.1.min(address), s.2.max(address + len));
                    }
                }
            });
            // Never hold the planner lock across `watch::ask_once` or GPU
            // `settle()` waits; materialize into a stack-owned `Vec` (N-08).
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            if crate::prebuild_v2::on() {
                crate::prebuild_v2::plan_watch_ranges_into(spans.into_values(), &mut ranges);
            } else {
                ranges.extend(spans.into_values());
            }
            #[cfg(feature = "diagnostics")]
            SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
            stage.next("submit: asking the write watch");
            crate::watch::ask_once(&ranges);
            xs.to(crate::xfer::Stage::Ask);
            #[cfg(feature = "diagnostics")]
            split.part(0);
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = match (behind, under_in_ask) {
                (true, true) => stale_of_spans(pending, std::time::Instant::now()),
                (true, false) => stale_under_flights(runs, pipeline),
                (false, _) => Vec::new(),
            };
            if !stale.is_empty() {
                xs.to(crate::xfer::Stage::Late);
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &ranges, pipeline);
                settled += settling.elapsed();
                xs.skip();
            } else if behind && submission_has_coherence_hazard(runs, pipeline, own.as_ref()) {
                // Explicit cross-backing / cross-queue coherence settle (F-01, F-02, N-05):
                // an in-flight submission holds authoritative GPU bytes in a
                // distinct backing or unsynchronized queue, or reads bytes this
                // submission writes across queues.
                xs.to(crate::xfer::Stage::Late);
                let settling = std::time::Instant::now();
                self.settle(&mut submitted, WHY_STALE);
                crate::watch::ask_once(&ranges);
                crate::prebuild_v2::note_sync_merge();
                settled += settling.elapsed();
                xs.skip();
            }
        } else if behind
            && (!stale_under_flights(runs, pipeline).is_empty()
                || submission_has_coherence_hazard(runs, pipeline, own.as_ref()))
        {
            xs.to(crate::xfer::Stage::Late);
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            if crate::prebuild_v2::on() {
                crate::prebuild_v2::note_sync_merge();
            }
            settled += settling.elapsed();
            xs.skip();
        }
        xs.to(crate::xfer::Stage::Late);
        #[cfg(feature = "diagnostics")]
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        stage.next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        xs.to(crate::xfer::Stage::Front);
        stage.next("submit: the lists' steps");
        #[cfg(feature = "diagnostics")]
        let mut texture_refreshes = Vec::new();
        #[cfg_attr(not(feature = "diagnostics"), allow(clippy::unused_enumerate_index))]
        // Uploads on the copy queue ahead of the lists that copies of these
        // lists write over: the queue waits for them before the lists run.
        let mut ahead_waits: Vec<(ID3D12Fence, u64)> = Vec::new();
        for (_run, list) in runs.iter().enumerate() {
            let uploads = list.run_deferred(
                &mut batch,
                &air,
                this_submission,
                |i| own.as_ref().is_some_and(|own| own.takes(list, i)),
            );
            ahead_waits.append(&mut list.deferred().ahead_waits);
            firsts.push(lists.len());
            if let Some(prelude) = list.prelude(&uploads) {
                #[cfg(feature = "diagnostics")]
                for (upload, _) in &uploads {
                    if let Some(copy) = upload.selected_copy() {
                        crate::texture::refresh_trace::recorded(&copy);
                        texture_refreshes.push(copy);
                    }
                }
                #[cfg(feature = "diagnostics")]
                marks.push((lists.len(), crate::copystat::Timed::Prelude));
                lists.push(Some(prelude));
            }
            #[cfg(feature = "diagnostics")]
            marks.push((
                lists.len(),
                match &own {
                    Some(own) if std::ptr::eq(own.list(), *list) => crate::copystat::Timed::Steps,
                    _ => crate::copystat::Timed::Title(_run),
                },
            ));
            lists.push(list.list.cast().ok());
        }
        batch.fill();
        xs.to(crate::xfer::Stage::Steps);
        stage.next("submit: the last refreshes");
        batch.flush();
        if crate::prebuild_v2::on() {
            fold::refreshes(runs, pipeline, |_, address, len| {
                crate::prebuild_v2::register_in_flight_reader(
                    address as u64,
                    len as u64,
                    this_submission,
                );
            });
        }
        crate::watch::ask_once_end();
        xs.to(crate::xfer::Stage::Last);
        #[cfg(feature = "diagnostics")]
        split.part(2);
        stage.next("submit: snapshots");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        xs.to(crate::xfer::Stage::Snapshots);
        #[cfg(feature = "diagnostics")]
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
            xs.skip();
        }
        let card_stage = std::time::Instant::now();
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let mut picked = crate::picked::declare(runs);
        // Into write-combined title memory: the card keeps it, as for
        // `Shadow::gpu_writes` (`VICTORY_WC_NO_BACK`).
        if crate::wc::no_back() {
            picked.written.retain(|(shadow, at, len)| !shadow.card_keeps(*at, *len));
        }
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = declared_writes(runs);
        let card = self.card_before(&declared, &picked, flown);
        // With `lean`: what the plan fetches beyond the declared ranges is
        // declared for this submission, as what shaders write through picked
        // views is (counted, closed to refreshes, in what the flight writes,
        // done with when it has landed).
        if let Some(card) = &card
            && !card.lean_declared.is_empty()
        {
            for (shadow, at, len) in &card.lean_declared {
                shadow.writing(*at, *len);
            }
            picked.written.extend(card.lean_declared.iter().cloned());
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            #[cfg(feature = "diagnostics")]
            marks.push((lists.len(), crate::copystat::Timed::Compare));
            lists.push(Some(check));
        }
        CARD_SPLIT[5].fetch_add(card_stage.elapsed().as_nanos() as u64, Ordering::Relaxed);
        xs.to(crate::xfer::Stage::Card);
        #[cfg(feature = "diagnostics")]
        split.part(4);
        // `VICTORY_STALE_DRAWS`: the refreshes have run and the sends are
        // taken; the sampled draws' vertex and index data is compared with
        // title memory, and what the card holds is read back behind the lists.
        #[cfg(feature = "diagnostics")]
        let stale_looks = stale_began.and_then(|began| staledraws::prepared(self, runs, began));
        stage.next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        crate::port_journal::heaps_waited(heaps_began.elapsed().as_nanos() as u64, heaps_on);
        let heaps_waited = std::time::Instant::now();
        HEAPS_SPLIT[0].fetch_add((heaps_waited - heaps_began).as_nanos() as u64, Ordering::Relaxed);
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        let made = std::time::Instant::now();
        HEAPS_SPLIT[1].fetch_add((made - heaps_waited).as_nanos() as u64, Ordering::Relaxed);
        let title_heaps = descriptor_fence::bound_heaps(runs);
        HEAPS_SPLIT[2].fetch_add(made.elapsed().as_nanos() as u64, Ordering::Relaxed);
        xs.to(crate::xfer::Stage::Heaps);
        #[cfg(feature = "diagnostics")]
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            marks.iter_mut().for_each(|m| m.0 += 1);
            marks.insert(0, (0, crate::copystat::Timed::Other));
            marks.push((lists.len(), crate::copystat::Timed::Other));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        crate::rr_observe::submitting(runs, submitted.wrapping_add(1));
        #[cfg(feature = "diagnostics")]
        let fsr_color = if crate::capture::fsr_color::has_recorded() {
            let selected = runs.iter().enumerate().find_map(|(index, &list)| {
                let probe = list.fsr_color.lock().unwrap_or_else(|e| e.into_inner()).take()?;
                Some((index, list, probe))
            });
            selected.and_then(|(index, list, probe)| {
                if runs[index + 1..].iter().any(|&later| std::ptr::eq(list, later)) {
                    // The second execution would overwrite the first pair before readback.
                    tracing::warn!("FSR colour capture list occurs more than once in its submission");
                    crate::capture::fsr_color::discarded();
                    return None;
                }
                Some(probe)
            })
        } else {
            None
        };
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists() {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let cuts: Vec<usize> = parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
            // A present handed to its own thread goes to the card first.
            wait_present();
            self.wait_ahead(&ahead_waits);
            if !ahead_waits.is_empty() {
                crate::prebuild_v2::note_copy_queue_sync();
            }
            let title_readers = descriptor_fence::lock_readers(&title_heaps);
            descriptor_fence::stamp_readers(&title_heaps, *submitted);
            // SAFETY: closed lists; the fence is ours.
            let signalled = unsafe {
                let mut from = 0;
                for to in cuts.into_iter().chain([lists.len()]) {
                    self.queue.ExecuteCommandLists(&lists[from..to]);
                    from = to;
                }
                #[cfg(feature = "diagnostics")]
                if let Some(looks) = stale_looks {
                    staledraws::send(self, looks);
                }
                self.queue.Signal(&self.fence, *submitted)
            };
            descriptor_fence::record_signal_failure(&title_heaps, &signalled);
            drop(title_readers);
            #[cfg(feature = "diagnostics")]
            if !texture_refreshes.is_empty() {
                crate::texture::refresh_trace::submitted(&texture_refreshes, signalled.as_ref().ok().map(|_| *submitted));
            }
            awake::sent(&self.device);
            #[cfg(feature = "diagnostics")]
            crate::timeline::sent(sending, *submitted, stamp);
            self.card_sent();
            #[cfg(feature = "diagnostics")]
            if let Some(probe) = fsr_color {
                crate::capture::fsr_color::finish(probe, &self.fence, signalled.as_ref().ok().map(|_| *submitted));
            }
            xs.to(crate::xfer::Stage::Send);
            stage.next("submit: noting what is in the air");
            if let Err(e) = signalled {
                fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
            }
            replay::submitted(runs, this_submission);
            #[cfg(feature = "diagnostics")]
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().texture_backs.iter().map(crate::texback::Back::range));
            }
            let writes = runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
            };
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        // (Each list on its own: a run's prelude, which brings its copies up
        // to date, apart from the run's commands; the compare apart from the
        // last run.)
        let groups: Vec<(&[Option<ID3D12CommandList>], crate::copystat::Timed)> = if timing() {
            marks
                .iter()
                .zip(marks.iter().skip(1).map(|m| m.0).chain([lists.len()]))
                .filter(|&(&(a, _), b)| a < b)
                .map(|(&(a, kind), b)| (&lists[a..b], kind))
                .collect()
        } else {
            vec![(&lists[..], crate::copystat::Timed::Other)]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [(&lists[..], ())];
        #[cfg(feature = "diagnostics")]
        let mut fsr_color_signalled = !groups.is_empty();
        submitting(2, runs.len());
        self.wait_ahead(&ahead_waits);
        if !ahead_waits.is_empty() {
            crate::prebuild_v2::note_copy_queue_sync();
        }
        let mut title_readers = Some(descriptor_fence::lock_readers(&title_heaps));
        for (_i, &(group, _kind)) in groups.iter().enumerate() {
            *submitted += 1;
            descriptor_fence::stamp_readers(&title_heaps, *submitted);
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                self.card_sent();
                let signalled = self.queue.Signal(&self.fence, *submitted);
                descriptor_fence::record_signal_failure(&title_heaps, &signalled);
                if _i + 1 == groups.len() {
                    drop(title_readers.take());
                }
                #[cfg(feature = "diagnostics")]
                if fsr_color.is_some() {
                    fsr_color_signalled &= signalled.is_ok();
                }
                #[cfg(feature = "diagnostics")]
                if _i + 1 == groups.len() && !texture_refreshes.is_empty() {
                    crate::texture::refresh_trace::submitted(&texture_refreshes, signalled.as_ref().ok().map(|_| *submitted));
                }
                let waited = signalled.and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp);
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            // The list's time from its sending to the card's signal, by what
            // it is, and of a run's the part its noted commands account for.
            #[cfg(feature = "diagnostics")]
            if timing() {
                let wall = started.elapsed().as_micros() as u64;
                let mut noted = 0.0;
                if let crate::copystat::Timed::Title(run) = _kind {
                    // SAFETY: a plain query.
                    let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                    for (ms, op) in runs[run].slowest(frequency, usize::MAX) {
                        crate::copystat::command_took(&op, ms);
                        noted += ms;
                    }
                }
                crate::copystat::list_took(_kind, wall, (noted * 1e3) as u64);
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if let (true, crate::copystat::Timed::Title(i)) = (timing() && started.elapsed() > std::time::Duration::from_millis(50), _kind) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (_i, started);
        }
        drop(title_readers);
        #[cfg(feature = "diagnostics")]
        if let Some(probe) = fsr_color {
            // The final physical fence covers every list in this batch.
            crate::capture::fsr_color::finish(probe, &self.fence, fsr_color_signalled.then_some(*submitted));
        }
        #[cfg(feature = "diagnostics")]
        if let Some(looks) = stale_looks {
            staledraws::send(self, looks);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    let Some(line) = stopped_command(history, done, p.BreadcrumbCount) else {
                        plain = p.pNext;
                        continue;
                    };
                    text.push_str(&line);
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    // (Tests read what the queue said here: it is emptied below.)
                    #[cfg(test)]
                    TEST_D3D12_MESSAGES
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((m.Severity.0, text.to_owned()));
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// Tests: the host adapter, for asserting the expected GPU.
    #[cfg(test)]
    pub(crate) fn test_adapter(&self) -> Option<&IDXGIAdapter3> {
        self.adapter.as_ref()
    }

    /// Tests: whether the D3D12 debug-layer message queue is live.
    #[cfg(test)]
    pub(crate) fn test_has_debug_queue(&self) -> bool {
        self.messages.is_some()
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

/// Whether depth/stencil textures track depth (plane 0) and stencil (plane 1)
/// states separately and avoid downgrading read-only depth supersets
/// (`VICTORY_DEPTH_PLANES`; on by default, `0` restores whole-resource tracking).
///
/// Read once, and not one of those `VICTORY_AB` changes: the stencil plane's
/// state is kept apart only with it, in every texture and every list alive.
/// Turned on while running it would find those states as they were when it
/// was last on; turned off, a texture whose planes differ has no one state
/// to go on from, and lists recorded before the change are still to run.
pub(crate) fn depth_planes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DEPTH_PLANES").is_none_or(|v| v != "0"))
}

/// `VICTORY_DEPTH_READ_SAMPLED=1` (off by default; alternable under
/// `VICTORY_AB` in diagnostics builds): a depth plane a draw binds read-only
/// goes to `DEPTH_READ | PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`
/// even when none of the draw's declared views reads it, instead of plain
/// `DEPTH_READ` (`draw::State::prepare_draw`).
///
/// Why: a shader that reaches the depth through a view it picks from the
/// heap by an index (Mode 1B) is not seen by `draw::readable`, and with no
/// read barrier of the title's the plane stayed in `DEPTH_READ` alone. A
/// shader read in that state is undefined; on the RX 9070 XT it returns
/// what lay under the depth's compression (fixture case 10: the prefill
/// 0.875, not the sand's depth nor the clear's 0.0). A water pass that
/// tests depth and reads it to know how deep the water over the ground is
/// then finds it deep: dark and opaque at the shore.
///
/// The texture's flags still rule (`legal_for`: a texture that denies
/// shader resources keeps `DEPTH_READ`). What it costs is what the card
/// does at the step from `DEPTH_WRITE` (a decompress or fast-clear
/// eliminate of the plane), counted by [`note_depth_read_sampled`].
pub(crate) fn depth_read_sampled() -> bool {
    crate::asked!("VICTORY_DEPTH_READ_SAMPLED")
}

/// [`depth_read_sampled`]'s counts since the last line: depth planes moved
/// into a state with the shader-read bits by its rule, by a barrier in the
/// list ([`note_depth_read_sampled`]) and by a list's prelude at submission
/// (a fresh list, [`note_depth_read_moved`]); and draws that sampled a plane
/// so moved in the same list.
static DEPTH_SAMPLED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// A draw with a read-only depth plane asked for shader reads by
/// [`depth_read_sampled`] (a stage of it can read a view): `planes`, the
/// planes a barrier in the list moved for it, adding a shader bit they
/// lacked; `on_moved`, a plane it can read is one this rule moved in the
/// same list (now or at the list's prelude).
pub(crate) fn note_depth_read_sampled(planes: u64, on_moved: bool) {
    if planes != 0 {
        DEPTH_SAMPLED[0].fetch_add(planes, Ordering::Relaxed);
    }
    if on_moved {
        DEPTH_SAMPLED[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// A prelude moves a depth plane kept for a read-only draw from `real` to
/// `target`: counted when that adds a shader bit (only
/// [`depth_read_sampled`] asks a kept plane for them).
fn note_depth_read_moved(real: u32, target: u32) {
    if target & SHADER_RESOURCE_STATES & !real != 0 {
        DEPTH_SAMPLED[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// The line for [`depth_read_sampled`], with the frame-rate lines.
pub(crate) fn depth_read_sampled_line(frames: f64) {
    if !depth_read_sampled() && DEPTH_SAMPLED.iter().all(|c| c.load(Ordering::Relaxed) == 0) {
        return;
    }
    let frames = frames.max(1.0);
    let c = DEPTH_SAMPLED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "depth tested read-only and readable by shaders (VICTORY_DEPTH_READ_SAMPLED={}), a frame: depth planes given a shader bit they lacked {:.2} \
         (by a barrier in the list {:.2}, by a list's prelude {:.2}); draws with a stage that reads views on a plane so moved {:.1}",
        u8::from(depth_read_sampled()),
        c[0] + c[1],
        c[0],
        c[1],
        c[2],
    );
}

/// D3D12 read-only resource states (`GENERIC_READ | DEPTH_READ`).
const READ_ONLY_STATES: u32 = 0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800;
#[cfg(feature = "diagnostics")]
pub(crate) const DEPTH_WRITE_STATE: u32 = 0x10;
const DEPTH_READ_STATE: u32 = 0x20;
const SHADER_RESOURCE_STATES: u32 = 0x40 | 0x80;
/// Bit packed into the `first` field of `states` / `stencil_states` when a
/// `keep_superset` `Vacant` insert fell back to `DEPTH_READ` and no in-list
/// barrier has modified that plane yet: lets `prelude` keep a `DEPTH_READ`
/// read-only superset left by an earlier list in the same submission (N3).
const KEEP_SUPERSET_BIT: u32 = 1 << 31;

/// True when `current` already holds `DEPTH_READ` plus only read-only bits
/// (e.g. `DEPTH_READ | PIXEL_SHADER_RESOURCE`), so asking for `DEPTH_READ`
/// must not downgrade it (Mode 1B).
#[cfg(any(test, feature = "diagnostics"))]
#[inline(always)]
pub(crate) const fn keeps_depth_read_superset(current: u32, wanted: u32) -> bool {
    wanted == DEPTH_READ_STATE
        && (current & DEPTH_READ_STATE != 0)
        && (current & !READ_ONLY_STATES == 0)
}

/// Where a depth plane in `current` goes when a draw asks for `wanted` and
/// lets the plane keep a state of the title's (`keep_superset`): `None` if
/// the rule does not apply (either is not `DEPTH_READ` plus read-only
/// bits). Otherwise `current | wanted`: every read bit `current` has is
/// kept, and every bit `wanted` needs that it lacks is added. A shader bit
/// is the bit of the stage that reads (Direct3D 12): a state with only
/// `PIXEL_SHADER_RESOURCE` does not serve a vertex or mesh-stage read, so
/// `wanted` names each stage's bit and no bit stands in for another. For
/// `wanted == DEPTH_READ` this is `current`, exactly
/// [`keeps_depth_read_superset`]'s rule; `VICTORY_DEPTH_READ_SAMPLED` asks
/// with `DEPTH_READ` and the bits of the stages that can read a view.
#[inline(always)]
pub(crate) const fn depth_read_kept(current: u32, wanted: u32) -> Option<u32> {
    let wanted_ro = wanted & DEPTH_READ_STATE != 0 && wanted & !READ_ONLY_STATES == 0;
    let current_ro = current & DEPTH_READ_STATE != 0 && current & !READ_ONLY_STATES == 0;
    if !wanted_ro || !current_ro {
        return None;
    }
    Some(current | wanted)
}

/// Diagnostic counters for depth/stencil read-state modes, printed on the 5 s
/// periodic line under `diagnostics` (zero cost on the colour-texture path):
/// - `[0]`: `set_targets` passes with a DSV having exactly one read-only plane;
/// - `[1]`: `prepare_draw` on the `DEPTH_READ` branch seeing shader-read bits
///   (1B strip avoided when `VICTORY_DEPTH_PLANES=1`, or stripped when `=0`);
/// - `[2]`: `readable` rare branch where the SRV resource is the bound depth
///   target while whole-resource `depth_state` is `DEPTH_WRITE` (Mode 1A);
/// - `[3]`: `prepare_draw` on the `DEPTH_READ` branch recording a barrier
///   whose before-state was `DEPTH_WRITE` with no title read barrier (Case 10).
#[cfg(feature = "diagnostics")]
pub(crate) static DEPTH_READ_MODES: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Tests: total transition barriers recorded through [`HostList::settle`] or
/// [`rec::Rec::barriers`] (reads [`rec::TEST_BARRIERS_RECORDED`]).
#[cfg(test)]
pub(crate) fn test_barriers_recorded() -> u64 {
    rec::TEST_BARRIERS_RECORDED.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn test_reset_barriers_recorded() {
    rec::TEST_BARRIERS_RECORDED.store(0, Ordering::Relaxed);
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    pub(crate) fn close(&self) {
        let _closing = crate::timeline::span("closing a host list");
        self.twins_to_depth();
        self.textures_back();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            self.indirect_common(&scratch);
        }
        self.batches_common();
        self.card_budget_out();
        self.take_coming();
        audit::closing(self);
        // (Behind everything the close puts among the steps.)
        // Unified close-time fold (`VICTORY_LIST_FOLD` or `VICTORY_PREBUILD_V2`)
        // accelerates all 4 submission passes with zero duplicate template work (F-11).
        self.fold();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        if crate::prebuild_v2::on() {
            let safe = !self.has_mutable_replay_state();
            self.concurrent_replay_safe.store(safe, Ordering::Release);
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        // The shared allocator takes the next list that opens.
        let calls = self.list.take_calls();
        if let Some(using) = self.using.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            using.closed(calls);
        }
    }

    /// Marks that any GPU write (including in-place or `VICTORY_WC_NO_BACK`
    /// targets that return early before `Step::GpuWrite`) touched this list,
    /// disqualifying concurrent replay (F-09).
    #[inline]
    pub(crate) fn note_gpu_uav_write(&self) {
        self.has_gpu_uav_write.store(true, Ordering::Release);
    }

    /// Whether this closed host list owns per-list mutable prelude, twin,
    /// readback, budget, shader-write, diagnostic query/capture, or scratch
    /// state that prevents overlapping D3D12 replays (F-09).
    pub(super) fn has_mutable_replay_state(&self) -> bool {
        if self.has_gpu_uav_write.load(Ordering::Acquire)
            || self.has_draw_input_writer.load(Ordering::Acquire)
            || self.budget.get().is_some()
            || self.card_budget.get().is_some()
            || self.prelude.get().and_then(Option::as_ref).is_some()
        {
            return true;
        }
        #[cfg(feature = "diagnostics")]
        if self.stamps.get().and_then(Option::as_ref).is_some()
            || self.fsr_color.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        {
            return true;
        }
        let has_states = !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            || !self.stencil_states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            || !self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
        if has_states {
            return true;
        }
        let deferred = self.deferred();
        !deferred.backs.is_empty()
            || !deferred.texture_backs.is_empty()
            || !deferred.textures.is_empty()
            || !deferred.writes.is_empty()
            || !deferred.ahead_waits.is_empty()
            || deferred.budget_zeroed
            || deferred.copies.iter().any(|s| {
                matches!(
                    s,
                    Step::Fill(..)
                        | Step::Copy(..)
                        | Step::Run(..)
                        | Step::Host(..)
                        | Step::Placed(..)
                        | Step::GpuWrite(..)
                        | Step::Budget(..)
                        | Step::Texture(..)
                )
            })
    }

    /// Whether this closed host list is proven immutable and safe for
    /// overlapping / same-submission concurrent replay under `VICTORY_PREBUILD_V2=1`.
    ///
    /// Lock-free O(1): immediately returns `false` without touching any mutex
    /// when `VICTORY_PREBUILD_V2=0`.
    pub(crate) fn is_concurrent_replay_safe(&self) -> bool {
        if !crate::prebuild_v2::on() {
            return false;
        }
        self.concurrent_replay_safe.load(Ordering::Acquire)
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = {
            let mut deferred = self.deferred();
            // (What is spliced in there moves the places after it.)
            deferred.last_refresh.clear();
            deferred.copies.len()
        };
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let found = coming.wait();
        let mut deferred = self.deferred();
        deferred.last_refresh.clear();
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        self.last_late.store(0, Ordering::Relaxed);
        self.has_draw_input_writer.store(false, Ordering::Relaxed);
        self.has_gpu_uav_write.store(false, Ordering::Relaxed);
        self.concurrent_replay_safe.store(false, Ordering::Relaxed);
        self.changed_something();
        crate::memory::results_list_reset(self);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // Every submission of the list has run and was landed (the title is
        // told so after its read-backs are in title memory): their buffers
        // may read back for another list.
        let read_backs: Vec<ID3D12Resource> = {
            let mut deferred = self.deferred();
            let mut buffers: Vec<ID3D12Resource> = deferred.backs.drain(..).map(|b| b.0).collect();
            buffers.extend(deferred.texture_backs.drain(..).map(crate::texback::Back::into_buffer));
            buffers
        };
        give_read_backs(read_backs);
        self.title_heaps.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *self.deferred() = Deferred::default();
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.stencil_states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.rr_trace.reset();
        #[cfg(feature = "diagnostics")]
        if crate::capture::fsr_color::has_recorded()
            && self.fsr_color.lock().unwrap_or_else(|e| e.into_inner()).take().is_some()
        {
            crate::capture::fsr_color::discarded();
        }
        {
            let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            if scratch_pool() {
                give_chunks(std::mem::take(&mut scratch.chunks));
            }
        }
        {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            let left = std::mem::take(&mut args.1);
            let buffers = std::mem::take(&mut args.0);
            drop(args);
            if left == 0 {
                give_batch_buffers(buffers);
            }
        }
        // The prelude's last recording has run too.
        *self.prelude_using.lock().unwrap_or_else(|e| e.into_inner()) = None;
        // SAFETY: the list is not executing.
        let reset = unsafe {
            match &self.allocator {
                Some(allocator) => allocator.Reset().and_then(|()| self.list.Reset(allocator, None)),
                None => {
                    let mut using = self.using.lock().unwrap_or_else(|e| e.into_inner());
                    // What it recorded has run: its allocator may be reset
                    // once the other lists recorded on it have too.
                    *using = None;
                    let _ = self.list.take_calls();
                    match host() {
                        Some(host) => cmdalloc::begin(&host.device).and_then(|u| {
                            let reset = self.list.Reset(u.allocator(), None);
                            *using = Some(u);
                            reset
                        }),
                        None => Err(windows::core::Error::empty()),
                    }
                }
            }
        };
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// A list taken open (made, or reset by the pool of idle lists) for a
    /// title list's next recording: in use from here on, as after a reset.
    pub(crate) fn opened(&self) {
        self._alive.used();
        self.changed_something();
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let entry = o.get_mut();
                let before = std::mem::replace(&mut entry.1, wanted);
                if before != wanted {
                    entry.0 &= !KEEP_SUPERSET_BIT;
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Computes `(first_encoded, current)` for a `Vacant` entry when
    /// `keep_superset` is requested (N3: cross-list Mode 1B).
    /// - If `copy`'s current real state on `plane` is already a legal
    ///   `DEPTH_READ` read-only superset (e.g. left by a submitted earlier
    ///   list), seed `first` and `current` from it directly.
    /// - Otherwise, when `legal == DEPTH_READ_STATE`, tag `first` with
    ///   [`KEEP_SUPERSET_BIT`] so [`HostList::prelude`] preserves a superset
    ///   left by an earlier list in the same submission as long as no in-list
    ///   barrier modifies this plane.
    fn vacant_depth_seed(
        copy: &crate::resource::HostTexture,
        plane: Option<u8>,
        legal: u32,
        keep_superset: bool,
    ) -> (u32, u32) {
        if !keep_superset {
            return (legal, legal);
        }
        let real = match plane {
            Some(1) => copy.stencil_state().load(Ordering::Relaxed),
            _ => copy.state.load(Ordering::Relaxed),
        };
        let real_legal = match plane {
            Some(p) => legal_for_plane(copy.flags(), real, p),
            None => legal_for(copy.flags(), real),
        };
        if real == real_legal && depth_read_kept(real, legal) == Some(real) {
            #[cfg(feature = "diagnostics")]
            if real & SHADER_RESOURCE_STATES != 0 {
                DEPTH_READ_MODES[1].fetch_add(1, Ordering::Relaxed);
            }
            return (real, real);
        }
        // (Also a read-only state that lacks bits `legal` asks for: the
        // prelude adds them to whatever the plane holds at submission. While
        // the tag stands, no in-list barrier has moved the plane, so every
        // read the list records on it asked for a state within `legal`: the
        // prelude's `real | legal` is decided by what the list needs.)
        let first = if depth_read_kept(legal, legal).is_some() {
            legal | KEEP_SUPERSET_BIT
        } else {
            legal
        };
        (first, legal)
    }

    /// Reconciles one plane's state in [`HostList::prelude`], honouring
    /// [`KEEP_SUPERSET_BIT`] when no in-list barrier modified that plane
    /// (`last == first`). Keeps a single atomic `swap` on the non-keep path.
    /// Returns `(before_for_barrier, after_for_barrier)` (equal when no
    /// prelude barrier is needed).
    fn reconcile_plane_state(
        atomic: &std::sync::atomic::AtomicU32,
        copying_state: Option<u32>,
        first_encoded: u32,
        last: u32,
    ) -> (u32, u32) {
        let keep = first_encoded & KEEP_SUPERSET_BIT != 0;
        let first = first_encoded & !KEEP_SUPERSET_BIT;
        if keep && last == first {
            let real = copying_state.unwrap_or_else(|| atomic.load(Ordering::Relaxed));
            if let Some(target) = depth_read_kept(real, first) {
                #[cfg(feature = "diagnostics")]
                if real & SHADER_RESOURCE_STATES != 0 {
                    DEPTH_READ_MODES[1].fetch_add(1, Ordering::Relaxed);
                }
                // (`VICTORY_DEPTH_READ_SAMPLED`: the bits a sampled plane
                // lacked are added here, keeping the title's read bits.)
                if target != real {
                    note_depth_read_moved(real, target);
                }
                atomic.store(target, Ordering::Relaxed);
                return (real, target);
            }
        }
        let real = atomic.swap(last, Ordering::Relaxed);
        let real = copying_state.unwrap_or(real);
        if keep && last == first {
            note_depth_read_moved(real, first);
        }
        (real, first)
    }

    /// One-plane state transition on `self.states` alone (zero overhead for
    /// colour and single-plane textures). Returns `(texture, before, legal_wanted)`
    /// if a barrier must be recorded.
    pub(crate) fn transition_one_plane(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
        keep_superset: bool,
    ) -> Option<(&'static ID3D12Resource, u32, u32)> {
        // SAFETY: the list's states hold `copy` from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let (first, current) = Self::vacant_depth_seed(copy, None, wanted, keep_superset);
                v.insert((first, current, copy.clone()));
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let current = o.get().1;
                // A read-only state the plane holds is kept, with only what
                // `wanted` lacks added (never a read bit taken away).
                let kept = if keep_superset { depth_read_kept(current, wanted) } else { None };
                if kept == Some(current) {
                    #[cfg(feature = "diagnostics")]
                    if current & SHADER_RESOURCE_STATES != 0 {
                        DEPTH_READ_MODES[1].fetch_add(1, Ordering::Relaxed);
                    }
                    return None;
                }
                let wanted = kept.unwrap_or(wanted);
                let entry = o.get_mut();
                let before = std::mem::replace(&mut entry.1, wanted);
                if before != wanted {
                    entry.0 &= !KEEP_SUPERSET_BIT;
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before, wanted))
            }
        }
    }

    /// Transitions a single plane (`0` depth, `1` stencil) of a two-plane host
    /// texture, leaving the other plane untouched. Returns `(texture, before, legal_wanted)`
    /// if a barrier must be recorded for `plane`.
    pub(crate) fn transition_plane(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        plane: u8,
        wanted: u32,
        keep_superset: bool,
    ) -> Option<(&'static ID3D12Resource, u32, u32)> {
        // SAFETY: the list's states (or stencil_states) hold `copy` from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for_plane(copy.flags(), wanted, plane);
        let map = if plane == 0 { &self.states } else { &self.stencil_states };
        let mut states = map.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let (first, current) =
                    Self::vacant_depth_seed(copy, Some(plane), wanted, keep_superset);
                v.insert((first, current, copy.clone()));
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let current = o.get().1;
                // A read-only state the plane holds is kept, with only what
                // `wanted` lacks added (never a read bit taken away).
                let kept = if keep_superset { depth_read_kept(current, wanted) } else { None };
                if kept == Some(current) {
                    #[cfg(feature = "diagnostics")]
                    if current & SHADER_RESOURCE_STATES != 0 {
                        DEPTH_READ_MODES[1].fetch_add(1, Ordering::Relaxed);
                    }
                    return None;
                }
                let wanted = kept.unwrap_or(wanted);
                let entry = o.get_mut();
                let before = std::mem::replace(&mut entry.1, wanted);
                if before != wanted {
                    entry.0 &= !KEEP_SUPERSET_BIT;
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before, wanted))
            }
        }
    }

    /// Transitions both planes of a two-plane host texture (`copy.two_planes()`).
    /// Returns `(texture, [before0, before1], [legal0, legal1])`.
    pub(crate) fn transition_both_planes(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: [u32; 2],
        keep_superset: [bool; 2],
    ) -> (&'static ID3D12Resource, [Option<u32>; 2], [u32; 2]) {
        // SAFETY: both maps hold `copy` from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let mut legal = [
            legal_for_plane(copy.flags(), wanted[0], 0),
            legal_for_plane(copy.flags(), wanted[1], 1),
        ];
        let mut before = [None; 2];
        let key = std::sync::Arc::as_ptr(copy) as usize;
        let mut changed = false;
        for (plane, map) in [(0usize, &self.states), (1usize, &self.stencil_states)] {
            let mut states = map.lock().unwrap_or_else(|e| e.into_inner());
            match states.entry(key) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    let (first, current) = Self::vacant_depth_seed(
                        copy,
                        Some(plane as u8),
                        legal[plane],
                        keep_superset[plane],
                    );
                    v.insert((first, current, copy.clone()));
                    changed = true;
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    let current = o.get().1;
                    let kept = if keep_superset[plane] { depth_read_kept(current, legal[plane]) } else { None };
                    if let Some(target) = kept {
                        legal[plane] = target;
                    }
                    if kept == Some(current) {
                        #[cfg(feature = "diagnostics")]
                        if current & SHADER_RESOURCE_STATES != 0 {
                            DEPTH_READ_MODES[1].fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        let entry = o.get_mut();
                        let prev = std::mem::replace(&mut entry.1, legal[plane]);
                        if prev != legal[plane] {
                            entry.0 &= !KEEP_SUPERSET_BIT;
                            before[plane] = Some(prev);
                            changed = true;
                        }
                    }
                }
            }
        }
        if changed {
            self.changed_something();
        }
        (texture, before, legal)
    }

    /// The state this list tracks for `copy`'s plane `plane` (`0` depth, `1`
    /// stencil of a two-plane texture), if it has touched it.
    pub(crate) fn tracked_plane(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, plane: u8) -> Option<u32> {
        let map = if plane == 0 { &self.states } else { &self.stencil_states };
        map.lock().unwrap_or_else(|e| e.into_inner()).get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|e| e.1)
    }

    /// Tests: the current host state tracked for `resource` on this list.
    #[cfg(test)]
    pub(crate) fn test_tracked_state(&self, resource: crate::object::This) -> Option<u32> {
        let copy = crate::resource::host_copy(resource)?;
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states
            .get(&(std::sync::Arc::as_ptr(&copy) as usize))
            .map(|&(_, current, _)| current)
    }

    /// Tests: whether `resource`'s plane-0 `first` entry currently carries
    /// [`KEEP_SUPERSET_BIT`].
    #[cfg(test)]
    pub(crate) fn test_has_keep_superset_bit(&self, resource: crate::object::This) -> bool {
        let Some(copy) = crate::resource::host_copy(resource) else {
            return false;
        };
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states
            .get(&(std::sync::Arc::as_ptr(&copy) as usize))
            .is_some_and(|&(first, _, _)| first & KEEP_SUPERSET_BIT != 0)
    }

    /// Tests: the current per-plane host states `[plane0, plane1]` tracked for
    /// `resource` on this list (`None` for a plane the list has not touched).
    #[cfg(test)]
    pub(crate) fn test_tracked_plane_states(
        &self,
        resource: crate::object::This,
    ) -> Option<[Option<u32>; 2]> {
        let copy = crate::resource::host_copy(resource)?;
        let key = std::sync::Arc::as_ptr(&copy) as usize;
        let p0 = self
            .states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .map(|&(_, current, _)| current);
        let p1 = if copy.two_planes() {
            self.stencil_states
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&key)
                .map(|&(_, current, _)| current)
        } else {
            p0
        };
        Some([p0, p1])
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        if copy.two_planes() && depth_planes() {
            let (texture, before, legal) =
                self.transition_both_planes(copy, [wanted, wanted], [false, false]);
            let mut barriers = Vec::new();
            push_two_plane_barriers(&mut barriers, texture, copy.plane_stride(), before, legal);
            if !barriers.is_empty() {
                // SAFETY: an open list and a live texture.
                unsafe { self.list.barriers(&barriers) };
            }
            return;
        }
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let entry = o.get_mut();
                let before = std::mem::replace(&mut entry.1, wanted);
                if before != wanted {
                    entry.0 &= !KEEP_SUPERSET_BIT;
                    Some(before)
                } else {
                    None
                }
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that records nothing of the title's afterwards
    /// (`record_plane_pass`).
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        // One whose ticket went stale since (the title reused or remapped the
        // memory the texture tiles into) is registered anew: kept, it would be
        // dropped at the landing and the title would read what was there
        // before. `VICTORY_BACK_RENEW=0`: kept, as before. Ported from
        // ProjectLeonida/mandy 89a08ac2 (fxceless 86d446b), GPL-3.0.
        let existing = deferred.back_wanted.iter_mut().find(|target| target.owner() == resource as usize);
        let renew = crate::toggled!("VICTORY_BACK_RENEW");
        match crate::texback::again(existing.as_ref().map(|target| target.fresh()), renew) {
            crate::texback::Again::Keep => {}
            crate::texback::Again::Renew => {
                if let (Some(entry), Some(target)) = (existing, crate::texback::Target::new(resource)) {
                    *entry = target;
                }
            }
            crate::texback::Again::Add => deferred.back_wanted.extend(crate::texback::Target::new(resource)),
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. For
    /// title-written textures refreshed on this submission (`uploads`), it
    /// records `CopyTextureRegion` right before the list runs.
    fn prelude(&self, uploads: &[(crate::texture::PreludeUpload, bool)]) -> Option<ID3D12CommandList> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let per_plane = depth_planes();
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let stencil_states = per_plane.then(|| {
            self.stencil_states
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        let mut copying_stencil = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                if per_plane && texture.two_planes() {
                    let real0 = copying
                        .get(&key)
                        .copied()
                        .unwrap_or_else(|| texture.state.load(Ordering::Relaxed));
                    let real1 = copying_stencil
                        .get(&key)
                        .copied()
                        .unwrap_or_else(|| texture.stencil_state().load(Ordering::Relaxed));
                    copying.insert(key, state);
                    copying_stencil.insert(key, state);
                    push_two_plane_barriers(
                        &mut to_copy,
                        &texture.texture,
                        texture.plane_stride(),
                        [Some(real0), Some(real1)],
                        [state, state],
                    );
                    let r0 = (!states.contains_key(&key) && real0 != state).then_some(state);
                    let r1 = (!stencil_states
                        .as_ref()
                        .is_some_and(|m| m.contains_key(&key))
                        && real1 != state)
                        .then_some(state);
                    push_two_plane_barriers(
                        &mut barriers,
                        &texture.texture,
                        texture.plane_stride(),
                        [r0, r1],
                        [real0, real1],
                    );
                } else {
                    let real = texture.state.load(Ordering::Relaxed);
                    copying.insert(key, state);
                    if real != state {
                        to_copy.push(transition(
                            &texture.texture,
                            host_state(real),
                            host_state(state),
                        ));
                        if !states.contains_key(&key) {
                            barriers.push(transition(
                                &texture.texture,
                                host_state(state),
                                host_state(real),
                            ));
                        }
                    }
                }
            }
        }
        for (upload, first_upload) in uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            // A texture cut from a block may lie where another did: what the card
            // holds of that one is done with before the first upload into this one.
            // Only one cut from a block: an aliasing barrier on a committed
            // texture fails the list's `Close` with E_INVALIDARG (D3D12: "a
            // placed or reserved resource"; `crate::memprobe`), and so the
            // prelude, which ended the run of 2026-11-27 20:23 once textures
            // the pool turned down were made committed.
            if crate::pool::on() && *first_upload && crate::pool::in_block(&copy.texture) {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            if per_plane && copy.two_planes() {
                let real0 = copying
                    .get(&key)
                    .copied()
                    .unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
                let real1 = copying_stencil
                    .get(&key)
                    .copied()
                    .unwrap_or_else(|| copy.stencil_state().load(Ordering::Relaxed));
                copying.insert(key, COPY_DEST);
                copying_stencil.insert(key, COPY_DEST);
                push_two_plane_barriers(
                    &mut to_copy,
                    &copy.texture,
                    copy.plane_stride(),
                    [Some(real0), Some(real1)],
                    [COPY_DEST, COPY_DEST],
                );
                let r0 = (!states.contains_key(&key) && real0 != COPY_DEST).then_some(COPY_DEST);
                let r1 = (!stencil_states
                    .as_ref()
                    .is_some_and(|m| m.contains_key(&key))
                    && real1 != COPY_DEST)
                    .then_some(COPY_DEST);
                push_two_plane_barriers(
                    &mut barriers,
                    &copy.texture,
                    copy.plane_stride(),
                    [r0, r1],
                    [real0, real1],
                );
            } else {
                let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
                if real != COPY_DEST {
                    to_copy.push(transition(
                        &copy.texture,
                        host_state(real),
                        host_state(COPY_DEST),
                    ));
                    copying.insert(key, COPY_DEST);
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &copy.texture,
                            host_state(COPY_DEST),
                            host_state(real),
                        ));
                    }
                } else {
                    copying.insert(key, COPY_DEST);
                }
            }
        }
        for (key, (first, last, copy)) in states.iter() {
            if !per_plane || !copy.two_planes() {
                if per_plane {
                    let (real, target) = Self::reconcile_plane_state(
                        &copy.state,
                        copying.get(key).copied(),
                        *first,
                        *last,
                    );
                    if real != target {
                        barriers.push(transition(&copy.texture, host_state(real), host_state(target)));
                    }
                } else {
                    let real = copy.state.swap(*last, Ordering::Relaxed);
                    let real = copying.get(key).copied().unwrap_or(real);
                    if real != *first {
                        barriers.push(transition(&copy.texture, host_state(real), host_state(*first)));
                    }
                }
            } else {
                let (real0, target0) = Self::reconcile_plane_state(
                    &copy.state,
                    copying.get(key).copied(),
                    *first,
                    *last,
                );
                if let Some((first1, last1, _)) = stencil_states.as_ref().and_then(|m| m.get(key)) {
                    let (real1, target1) = Self::reconcile_plane_state(
                        copy.stencil_state(),
                        copying_stencil.get(key).copied(),
                        *first1,
                        *last1,
                    );
                    push_two_plane_barriers(
                        &mut barriers,
                        &copy.texture,
                        copy.plane_stride(),
                        [Some(real0), Some(real1)],
                        [target0, target1],
                    );
                } else {
                    push_plane_barriers(
                        &mut barriers,
                        &copy.texture,
                        copy.plane_stride(),
                        0,
                        real0,
                        target0,
                    );
                }
            }
        }
        if let Some(ref stencil_map) = stencil_states {
            for (key, (first1, last1, copy)) in stencil_map.iter() {
                if states.contains_key(key) {
                    continue;
                }
                let (real1, target1) = Self::reconcile_plane_state(
                    copy.stencil_state(),
                    copying_stencil.get(key).copied(),
                    *first1,
                    *last1,
                );
                push_plane_barriers(
                    &mut barriers,
                    &copy.texture,
                    copy.plane_stride(),
                    1,
                    real1,
                    target1,
                );
            }
        }
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() {
            return None;
        }
        let Some((allocator, list)) = self
            .prelude
            .get_or_init(|| host().and_then(|h| h.make_list_prelude()))
            .as_ref()
        else {
            fail(format_args!("no host list for a state prelude"));
        };
        let calls = (aliasing.len() + to_copy.len() + barriers.len() + 4 * syncs.len() + 8 * uploads.len()) as u64 + 4;
        // The allocator this recording is made on: its own, or a shared one
        // ([`cmdalloc`]), the last recording's use let go (it has run, as
        // for the reset of an allocator of its own).
        let mut prelude_using = self.prelude_using.lock().unwrap_or_else(|e| e.into_inner());
        *prelude_using = None;
        let using = match allocator {
            Some(_) => None,
            None => match host().map(|h| cmdalloc::begin(&h.device)) {
                Some(Ok(u)) => Some(u),
                _ => fail(format_args!("no command allocator for a state prelude")),
            },
        };
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live.
        let recorded = unsafe {
            let reset = match (allocator, &using) {
                (Some(allocator), _) => allocator.Reset().map(|()| allocator),
                (None, Some(u)) => Ok(u.allocator()),
                (None, None) => Err(windows::core::Error::empty()),
            };
            reset.and_then(|allocator| {
                list.Reset(allocator, None)?;
                if !aliasing.is_empty() {
                    list.ResourceBarrier(&aliasing);
                }
                if !to_copy.is_empty() {
                    list.ResourceBarrier(&to_copy);
                }
                for (depth, twin, colour) in &syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                for (upload, _) in uploads {
                    upload.record(self, list);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        if let Some(u) = using {
            u.closed(calls);
            *prelude_using = Some(u);
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.stencil_states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        self.cpu_copy_draw_input(&mut deferred, dst as u64, len as u64);
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                if let Some(inputs) = deferred.draw_inputs.as_mut() {
                    inputs.invalidate_legacy();
                }
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written_caches();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let key = (copy, address, len);
        if !deferred.refreshed.insert(key) {
            return;
        }
        // Widened into this copy's refresh recorded last, with nothing
        // between that ends the merging: the submission joins them into one
        // span anyway (`Batch::add`, the front's spans).
        // Only where the two meet or nearly (a page apart at most): ranges far
        // apart would make the gap between them count as read wherever a
        // step's own range is looked at (the card's steps, the waits for
        // flights).
        const NEAR: usize = 64 << 10;
        if merge_refreshes()
            && let Some(&at) = deferred.last_refresh.get(&copy)
            && let Some(Step::Refresh(_, from, n)) = deferred.copies.get_mut(at)
            && address <= *from + *n + NEAR
            && address + len + NEAR >= *from
        {
            let to = (*from + *n).max(address + len);
            *from = (*from).min(address);
            *n = to - *from;
            REFRESHES_MERGED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let at = deferred.copies.len();
        deferred.copies.push(Step::Refresh(shadow.clone(), address, len));
        // (The newest refresh of the copy is the one merged into next.)
        if merge_refreshes() {
            deferred.last_refresh.insert(copy, at);
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        // A refresh of the copy after this is not merged into one before it.
        deferred.last_refresh.remove(&key.0);
        if deferred.gpu_written.insert(key) || !declare_once() {
            deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.invalidate_draw_inputs();
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A mapped upload buffer of at least `size` bytes, alive until the list
    /// is reset: one the upload pool kept ([`uppool`], `VICTORY_UPLOAD_POOL`),
    /// or a new one. Its bytes are what an earlier list left: the caller
    /// writes all of what it uses.
    ///
    /// It is a copy source of this list alone, which is sent after it was
    /// made: not waited for with [`resident_batch`] (one kept was waited for
    /// when it was made).
    #[track_caller]
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it (a copy
        // in a list of ours sent ahead of this one).
        let shared = card_steps::stage() > 1;
        let kind = if shared { uppool::Kind::Shared } else { uppool::Kind::Upload };
        let class = if uppool::on() { uppool::class(size) } else { None };
        if let Some(class) = class
            && let Some((kept, got)) = uppool::take(kind, class)
        {
            let data = kept.data as *mut u8;
            self.deferred().hold_pooled_upload(kept.buffer.clone(), data, got, kind);
            return Some((kept.buffer, data));
        }
        let made = class.unwrap_or(size);
        let making = std::time::Instant::now();
        let (buffer, data) = if shared { host.shared_buffer_later(made)? } else { host.upload_buffer_later(made)? };
        uppool::made(making.elapsed().as_micros() as u64);
        name(&buffer, || format!("list upload {made:#x}"));
        match class {
            Some(_) => self.deferred().hold_pooled_upload(buffer.clone(), data, made, kind),
            None => self.deferred().hold_upload(buffer.clone(), made),
        }
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        Some((unsafe { buffer.GetGPUVirtualAddress() } + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, at, data) = self.scratch_at(len)?;
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + at;
        Some((buffer, gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, buffer) = (s.chunks[s.current].0.data, s.chunks[s.current].0.buffer.clone());
        let at = s.used;
        s.used += len;
        Some((buffer, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let made = match take_spare_mapped() {
                    Some(spare) => {
                        BUDGETS_REUSED[0].fetch_add(1, Ordering::Relaxed);
                        spare
                    }
                    None => {
                        let (b, d) = host()?.shared_buffer(256)?;
                        BUDGETS_REUSED[1].fetch_add(1, Ordering::Relaxed);
                        (b, d as usize)
                    }
                };
                LIST_BUFFERS[0].fetch_add(committed_bytes(256), Ordering::Relaxed);
                Some(made)
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            // (`VICTORY_GEOMETRY_TRACE=1`: and what the looks at clamped
            // records noted after them, `crate::indirect::check`.)
            let noted = budget_notes();
            deferred.copies.push(Step::Budget(at, noted));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// SAFETY: the budget words must be live, exclusively CPU-accessible
    /// here, and long enough for the budget and its `noted` words.
    unsafe fn reset_budget_notes(at: usize, noted: usize) {
        // SAFETY: the caller holds the budget mapping as described above.
        unsafe {
            let words = at as *mut u32;
            let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
            MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
            MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
            let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
            BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
            BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
            for (k, checks) in ARGUMENT_CHECKS.iter().enumerate().take(noted - 4) {
                checks.fetch_add(u64::from(words.add(5 + k).read_volatile()), Ordering::Relaxed);
            }
            for k in 0..=noted {
                words.add(k).write_volatile(0);
            }
        }
    }

    /// For tests: the mapped words of the list's budget buffer as its last
    /// run left them (the budget, the clamp's four notes, and the four of
    /// `crate::indirect::check`), if it has one.
    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn test_budget_words(&self) -> Option<[u32; 9]> {
        let (_, data) = self.budget.get()?.as_ref()?;
        // SAFETY: the list's own mapped words; its run was waited for.
        Some(std::array::from_fn(|k| unsafe { (*data as *const u32).add(k).read_volatile() }))
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = match take_spare_card() {
            Some(spare) => {
                BUDGETS_REUSED[0].fetch_add(1, Ordering::Relaxed);
                spare
            }
            None => {
                let made = host()?.uav_buffer(256)?;
                name(&made, || "indirect budget".to_owned());
                BUDGETS_REUSED[1].fetch_add(1, Ordering::Relaxed);
                made
            }
        };
        LIST_BUFFERS[1].fetch_add(committed_bytes(256), Ordering::Relaxed);
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        // (The budget and the clamp's notes; with `VICTORY_GEOMETRY_TRACE=1`
        // the four of the look after them too.)
        let zeros: [D3D12_WRITEBUFFERIMMEDIATE_PARAMETER; 9] =
            std::array::from_fn(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + 4 * word as u64, Value: 0 });
        let count = budget_notes() as u32 + 1;
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(count, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, 4, card, 4, 4 * budget_notes() as u64);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        // Cut from a block of card buffers where it is small (a committed one
        // of 64 KiB takes 256 KiB of the card, `crate::pool::card_buffer`):
        // its bytes are written by each clamp before they are read.
        let host = host()?;
        let buffer = crate::pool::card_buffer(&host.device, alloc).or_else(|| host.uav_buffer(alloc))?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        LIST_BUFFERS[1].fetch_add(alloc - prev, Ordering::Relaxed);
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            let size = u64::from(BATCHES * JOBS * SLOT);
            let made = take_batch_buffer(size)?;
            args.0.push(made);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// The list's commands name `object` (a host copy, a depth texture's
    /// twins) by raw pointer: the list holds it until its reset, once
    /// however often it is named. A lookup in the list's set after the
    /// first time. Not with `VICTORY_RETIRE_BY_OWNER=0` ([`retire_by_owner`]):
    /// the caller's reference goes at the end of its call, as RC2's borrow.
    /// Whether it took it now.
    pub(crate) fn hold<T: 'static>(&self, object: std::sync::Arc<T>) -> bool {
        if !retire_by_owner() {
            return false;
        }
        let mut deferred = self.deferred();
        if !deferred.held_at.insert(std::sync::Arc::as_ptr(&object) as usize) {
            return false;
        }
        audit::held(&mut deferred, &object);
        deferred.held.push(object);
        BY_OWNER[0].fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Tests and the retirement audit: whether the list holds the object at
    /// `address` ([`HostList::hold`]).
    pub(crate) fn holds(&self, address: usize) -> bool {
        self.deferred().held_at.contains(&address)
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.title_written();
        drop(deferred);
        self.changed_something();
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted and records its upload on the prelude if changed, keeping
    /// both staging and host texture alive until the list is reset.
    pub(crate) fn defer_texture(&self, upload: crate::texture::PreludeUpload) {
        self.deferred().copies.push(Step::Texture(upload));
    }

    /// A copy or resolve of this recording writes subresource `sub` (`None`:
    /// all) of title texture `resource` on the card
    /// ([`crate::texture::card_copied`]).
    pub(crate) fn card_wrote(&self, resource: usize, sub: Option<u32>) {
        self.deferred().card_levels.push((resource, sub));
    }

    /// A copy of this recording writes `copy` on the card while an upload of
    /// it on the copy queue of `crate::texture::ahead` is on its way: the
    /// submission orders the list after that upload.
    pub(crate) fn card_after_ahead(&self, copy: std::sync::Arc<crate::resource::HostTexture>) {
        self.deferred().card_after_ahead.push(copy);
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]). Returns the textures whose host copies must be
    /// uploaded on this list's prelude, paired with whether it is their first
    /// upload.
    fn run_deferred(
        &self,
        batch: &mut Batch,
        air: &[(usize, usize)],
        submission_id: u64,
        taken: impl Fn(usize) -> bool,
    ) -> Vec<(crate::texture::PreludeUpload, bool)> {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        let mut textures: Vec<crate::texture::PreludeUpload> = Vec::new();
        // Of the copies, fills and placed copies: calls, bytes, time (`crate::xfer`).
        let mut kinds = [(0u64, 0u64, std::time::Duration::ZERO); 3];
        // Refresh steps passed over as covered by the front ([`Batch::covered`]).
        let mut passed = 0u64;
        let mut deferred = self.deferred();
        let walk = fold::commit_steps(&deferred, batch, batch.pipeline);
        #[cfg(feature = "diagnostics")]
        let (skipped, skipped_bytes) = walk.skipped();
        for i in walk {
            if matches!(deferred.copies[i], Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            if let Some(dependency) = batch.prep_dependency(&deferred.copies[i]) {
                // The retained recording stays live, and its steps cannot
                // change during this submission. Helpers need no list lock.
                drop(deferred);
                batch.join_prep(dependency);
                deferred = self.deferred();
            }
            let step = &deferred.copies[i];
            // What of title memory our CPU work reads here, by kind
            // (`VICTORY_WC_STATS`), and whether the card keeps some of it
            // (`VICTORY_WC_NO_BACK`: it would read older bytes).
            if crate::wc::on() {
                match step {
                    &Step::Copy(_, src, len) | &Step::Fill(_, src, len, _) => crate::wc::cpu_read(src, len, true),
                    Step::Placed(p) => crate::wc::cpu_read(p.src, p.len, true),
                    Step::Texture(upload) => {
                        let (at, len) = upload.staging.memory();
                        crate::wc::cpu_read(at, len, false);
                    }
                    _ => {}
                }
            }
            let (started, copied, kind) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    if !batch.due.is_empty() {
                        batch.refresh_textures();
                    }
                    batch.title_written();
                    crate::port::copied(dst, src, len);
                    // Renderer port #7: into a heap's records, the rounds
                    // asked earlier did not see it.
                    if crate::descriptor::in_shader_heap(dst, len) {
                        crate::port_journal::prep_wrote();
                    }
                    copy_into_title(crate::writes::Writer::CpuCopy, dst as *mut u8, src as *const u8, len);
                    crate::prebuild_v2::record_cpu_copy(dst as u64, len as u64);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    (started, len, 0)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    crate::port::filled(src, len);
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = std::time::Instant::now();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len, 1)
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    if crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::port_journal::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    batch.fill();
                    if free {
                        if !batch.due.is_empty() {
                            batch.refresh_textures();
                        }
                        batch.title_written();
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    crate::prebuild_v2::record_submitted_gpu_write(
                        &p.shadow,
                        p.dst as u64,
                        p.len as u64,
                        submission_id,
                        victory_prebuild::WriteKind::ExactGpuCopy,
                    );
                    (started, p.len, 2)
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    // (One of no bytes is in no span: as before.)
                    if batch.covered && *len > 0 {
                        passed += 1;
                        continue;
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    batch.fill();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    if matches!(step, Step::Run(_)) {
                        if !batch.due.is_empty() {
                            batch.refresh_textures();
                        }
                        batch.title_written();
                        // (It may write anywhere, a heap's records too.)
                        crate::port_journal::prep_wrote();
                    }
                    let _step = crate::timeline::span("a step of ours");
                    if matches!(step, Step::Run(_)) {
                        // What it writes is not known: later refreshes ask anew.
                        crate::xfer::why(crate::xfer::Why::UnknownWriter, 0);
                    }
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                        // (`VICTORY_TAKE_ONCE`: counted; it noted where.)
                        crate::take_once::ran();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                &Step::Budget(at, noted) => {
                    if batch.pending.is_none() {
                        batch.fill();
                    } else {
                        prep_pipeline::budget();
                    }
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    // SAFETY: this recording owns the mapped budget through
                    // execution. Replay preparation settled its previous use.
                    unsafe { Self::reset_budget_notes(at, noted) };
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    batch.flush_one(shadow);
                    #[cfg(feature = "diagnostics")]
                    let snapshot = std::time::Instant::now();
                    shadow.writing(*address, *len);
                    crate::prebuild_v2::record_submitted_gpu_write(
                        shadow,
                        *address as u64,
                        *len as u64,
                        submission_id,
                        victory_prebuild::WriteKind::GpuShaderUav,
                    );
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(upload) => {
                    // (One the card's writes leave out is not read from
                    // title memory for nothing: `crate::texture::levels`.)
                    if !upload.left_out() && batch.texture_due(&upload.staging) {
                        batch.due.push(upload.staging.clone());
                    }
                    textures.push(upload.clone());
                    continue;
                }
            };
            let took = started.elapsed();
            us += took;
            bytes += copied as u64;
            let k = &mut kinds[kind];
            (k.0, k.1, k.2) = (k.0 + 1, k.1 + copied as u64, k.2 + took);
        }
        drop(deferred);
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        fold::passed(passed);
        for (path, (calls, bytes, took)) in [crate::xfer::Path::TitleCopy, crate::xfer::Path::Fill, crate::xfer::Path::Placed].into_iter().zip(kinds) {
            if calls > 0 {
                crate::xfer::record(
                    path,
                    crate::xfer::Work { calls, ranges: calls, considered: bytes, copied: bytes, ns: took.as_nanos() as u64, ..Default::default() },
                );
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes + skipped);
            add(C::RefreshBytes, refreshed + skipped_bytes);
            SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        }
        // Finish refreshing any textures not already refreshed in `refresh_front`
        // (or invalidated by a title write), then claim the ones whose staging
        // buffer changed so `self.prelude` uploads them on this exact submission.
        batch.refresh_textures();
        let mut uploads = Vec::new();
        for mut upload in textures {
            if let Some(first_upload) = upload.finish_refresh() {
                uploads.push((upload, first_upload));
            }
        }
        // What this list's copies write on the card is the card's for the
        // uploads decided from here on: those of the lists after it (its own
        // run before it, on its prelude).
        let card = std::mem::take(&mut self.deferred().card_levels);
        crate::texture::levels::publish(&card);
        // Uploads on the copy queue on their way when this list's copies were
        // recorded: called off, or waited for on the card ([`Host::submit`]).
        let after = std::mem::take(&mut self.deferred().card_after_ahead);
        let waits: Vec<(ID3D12Fence, u64)> = after.iter().filter_map(|copy| crate::texture::ahead::order_card_write(copy)).collect();
        self.deferred().ahead_waits.extend(waits);
        uploads
    }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records.
#[cfg(feature = "diagnostics")]
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
#[cfg(feature = "diagnostics")]
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Counts into [`SPLIT`].
#[cfg(feature = "diagnostics")]
struct Split(std::cell::Cell<std::time::Instant>);

#[cfg(feature = "diagnostics")]
impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the preparing, per frame, for the frame-rate line.
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let ms: Vec<f64> = SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let f: Vec<f64> = FLUSHES.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    tracing::info!(
        "preparing per frame, the submitting thread: {:.1} ms asking the write watch ({:.1} of them finding what to ask), {:.1} putting the title's bytes under flights' \
         writes, {:.1} in the lists' steps (refreshes {:.1} in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on \
         several threads, {:.1} one at a time in {:.0} before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies in the \
         card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the submission lock, {:.1} \
         planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is swept; at the end {:.1} waiting \
         for the heaps' records; asked early by a thread of its own {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
        e[0],
        e[1] / 1e3,
    );
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    pipeline: bool,
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    textures: std::collections::HashSet<usize>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<AheadRefresh>,
    /// Started from the same spans as a synchronous front or refresh-ahead
    /// batch. Only pure recording and independent copies may overlap it.
    pending: Option<prep_pipeline::Pending>,
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// `VICTORY_LIST_FOLD`: the front is done and since then no step wrote
    /// title memory and none gave a copy to shaders. Every refresh among
    /// the steps then lies in its copy's span of `ahead` (`fold::tests`),
    /// and [`Batch::add`] would look that up and leave: the step is passed
    /// over without the look.
    covered: bool,
}

struct AheadRefresh {
    from: usize,
    to: usize,
    job: usize,
}

enum PrepDependency {
    Copy(usize),
    All,
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
const WIDE_PLAN_STEPS: usize = 4096;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
struct ListFront {
    /// The copies it touches, in the order of their first touch, each with
    /// the span its refreshes cover before the list's first write of it by
    /// shaders (`usize::MAX, 0`: none) and whether it writes it: what
    /// [`join_fronts`] takes.
    copies: Vec<(usize, usize, usize, bool)>,
    /// A copy the list refreshes, by address.
    shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The textures to bring up to date, in order.
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
fn list_front(steps: &[Step], textures: bool) -> ListFront {
    let mut shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let mut refreshed: ByCopy<()> = ByCopy::default();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if refreshed.insert(key, ()).is_none() {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        Step::Texture(upload) if textures && !upload.left_out() => {
            staged.push(upload.staging.clone());
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront { copies, shadows, textures: staged }
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same spans,
/// in the same order (`front_tests`).
fn join_keys<'a>(lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>, parts: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            // What the list refreshes before it writes the copy counts unless
            // an earlier list of this part gave the copy to shaders.
            if given[i] != part && from < to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// [`join_keys`] of the lists' parts, with their copies.
fn join_fronts(fronts: &[ListFront], parts: &[usize]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    let mut shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
    for front in fronts {
        for (key, shadow) in &front.shadows {
            shadows.entry(*key).or_insert_with(|| shadow.clone());
        }
    }
    join_keys(fronts.iter().map(|f| f.copies.as_slice()), parts)
        .into_iter()
        .filter_map(|(key, from, to)| Some((shadows.remove(&key)?, from, to)))
        .collect()
}

#[cfg(test)]
mod front_tests {
    use super::{Touch, fold_touches, front_spans, join_keys};

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order (renderer port #6's planning).
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written.
    #[allow(dead_code)]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

impl Batch {
    /// Resolve dependencies before taking a step reference. The list lock
    /// can then be released before any wait or synchronous help.
    fn prep_dependency(&self, step: &Step) -> Option<PrepDependency> {
        let pending = self.pending.as_ref()?;
        match step {
            Step::Copy(..) | Step::Placed(_) | Step::Run(_) | Step::Host(..) => Some(PrepDependency::All),
            Step::GpuWrite(shadow, ..) => {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if self.index.contains_key(&key) {
                    return Some(PrepDependency::All);
                }
                self.ahead.get(&key).filter(|span| !pending.ready(span.job)).map(|span| PrepDependency::Copy(span.job))
            }
            _ => None,
        }
    }

    fn join_prep(&mut self, dependency: PrepDependency) {
        match dependency {
            PrepDependency::All => self.finish_prep(),
            PrepDependency::Copy(i) => self.pending.as_mut().expect("pending refresh group").at(i),
        }
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.covers(key, address, end) {
            return;
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    fn covers(&self, key: usize, from: usize, to: usize) -> bool {
        self.ahead.get(&key).is_some_and(|span| span.from <= from && to <= span.to)
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        self.covered = false;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            self.ahead.remove(&key);
        }
        let Some(at) = self.index.remove(&key) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        #[cfg(feature = "diagnostics")]
        {
            let ns = started.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
            SPLIT[10].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Brings `[from, to)` of a copy up to date, timed.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        let us = Self::update_copy(shadow, from, to);
        PREPARING[0].fetch_add(us, Ordering::Relaxed);
    }

    /// The work done by each helper. The pipeline accounts for the time
    /// exposed at the joins on the submission worker separately.
    fn update_copy(shadow: &crate::shadow::Shadow, from: usize, to: usize) -> u64 {
        let started = std::time::Instant::now();
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        crate::wc::up(from, copied as u64);
        let took = started.elapsed();
        if let Some(path) = crate::xfer::take_class() {
            crate::xfer::add(path, crate::xfer::f::NS, took.as_nanos() as u64);
        }
        let us = took.as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::range(from, to - from, us, 0);
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        us
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.covered = false;
        self.flush();
        self.ahead.clear();
        self.textures.clear();
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        let mut front = crate::xfer::Front::begin();
        let mut due = Vec::new();
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        // `VICTORY_LIST_FOLD`: each list's part as it was folded at its
        // close, joined as below; nothing is gathered here.
        if let Some(fronts) = fold::fronts(runs, wide_textures(), self.pipeline) {
            front.to(crate::xfer::FrontPart::Plan);
            planning.next("refreshes in front: the spans");
            for front in &fronts {
                for staging in &front.textures {
                    if self.texture_due(staging) {
                        due.push(staging.clone());
                    }
                }
            }
            let spans = join_fronts(&fronts, parts);
            self.refresh_spans(spans, due, planning, front);
            return;
        }
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        if crate::watch::port_guard_plan() && runs.len() >= 2 && steps >= WIDE_PLAN_STEPS {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: std::sync::Arc<Vec<std::sync::Mutex<Option<ListFront>>>> =
                std::sync::Arc::new((0..runs.len()).map(|_| std::sync::Mutex::new(None)).collect());
            let out = fronts.clone();
            let textures = wide_textures();
            crate::shadow::wide_each(runs.len(), move |n| {
                let at = at;
                // SAFETY: as above; a list's deferred steps are behind its lock.
                let list = unsafe { &**at.0.add(n) };
                debug_assert!(n < at.1);
                let front = list_front(&list.deferred().copies, textures);
                *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
            });
            drop(lists);
            front.to(crate::xfer::FrontPart::Plan);
            planning.next("refreshes in front: the spans");
            let fronts: Vec<ListFront> = fronts.iter().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()).collect();
            for front in &fronts {
                for staging in &front.textures {
                    if self.texture_due(staging) {
                        due.push(staging.clone());
                    }
                }
            }
            let spans = join_fronts(&fronts, parts);
            self.refresh_spans(spans, due, planning, front);
            return;
        }
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                touches.push(Touch::Part);
            }
            let mut last = 0;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if key != last {
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            last = key;
                        }
                        touches.push(Touch::Refresh(key, *at, *at + *len));
                    }
                    Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                    Step::Texture(upload) if wide_textures() => {
                        if !upload.left_out() && self.texture_due(&upload.staging) {
                            due.push(upload.staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        front.to(crate::xfer::FrontPart::Plan);
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = front_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.remove(&key)?, from, to)))
            .collect();
        self.refresh_spans(spans, due, planning, front);
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    fn refresh_spans(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
        mut front: crate::xfer::Front,
    ) {
        planning.end();
        front.to(crate::xfer::FrontPart::Spans);
        crate::xfer::front_count(crate::xfer::front::FRONTS, 1);
        crate::xfer::front_count(crate::xfer::front::SPANS, spans.len() as u64);
        crate::xfer::front_count(crate::xfer::front::TEXTURES, due.len() as u64);
        self.front = true;
        for (job, (shadow, from, to)) in spans.iter().enumerate() {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, AheadRefresh { from: *from, to: *to, job });
        }
        #[cfg(feature = "diagnostics")]
        {
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        }
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others.
        const FEW: usize = 256;
        let mut spans = spans;
        // (Renderer port #6: on the threads beside, whatever their number.)
        let many = spans.len() > FEW || crate::watch::port_guard_plan() && spans.len() + due.len() >= 4;
        if !many {
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            #[cfg(feature = "diagnostics")]
            let all = spans.len();
            spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        } else {
            crate::xfer::front_count(crate::xfer::front::MANY, 1);
        }
        crate::xfer::front_count(crate::xfer::front::LEFT, spans.len() as u64);
        front.to(crate::xfer::FrontPart::Known);
        let ahead = spans.len() > 1;
        if ahead {
            let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
            crate::watch::ask_ahead(&ranges);
        }
        front.to(crate::xfer::FrontPart::Ask);
        #[cfg(feature = "diagnostics")]
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        if many && spans.len() >= prep_pipeline::MIN_COPIES && self.pipeline && !crate::watch::has_temporary_ask() {
            // The submission-wide asking stands through the steps anyway.
            // Keep a batch with a shorter-lived asking on the old path.
            if ahead {
                crate::watch::ask_ahead_done();
            }
            let pending = prep_pipeline::Pending::start(spans, due, true);
            pending.finish_textures();
            self.pending = Some(pending);
            front.to(crate::xfer::FrontPart::Refresh);
            front.to(crate::xfer::FrontPart::Done);
            self.covered = fold::on();
            // Like the synchronous front, charge exposed wall time once
            // and remove aggregated texture-worker time from the frame.
            let texture_work = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before[1]);
            PREPARING[2].fetch_sub(texture_work, Ordering::Relaxed);
            let exposed = started.elapsed();
            PREPARING[0].fetch_add(exposed.as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            SPLIT[6].fetch_add(exposed.as_nanos() as u64, Ordering::Relaxed);
            return;
        }
        crate::shadow::wide_each(spans.len() + due.len(), move |i| {
            // The textures first: they are the longer pieces.
            let Some(i) = i.checked_sub(due.len()) else {
                due[i].refresh();
                return;
            };
            let (shadow, from, to) = &spans[i];
            if many && shadow.nothing_new(*from, *to - *from) {
                #[cfg(feature = "diagnostics")]
                FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                return;
            }
            Self::update(shadow, *from, *to);
        });
        front.to(crate::xfer::FrontPart::Refresh);
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed)).iter().zip(before).map(|(now, was)| now.saturating_sub(was)).collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        // (In one step: a present between a taking away and an adding
        // would read the frame's cost short, and the next frame's long,
        // `crate::frame_metrics::costs`.)
        if took >= summed[0] {
            PREPARING[0].fetch_add(took - summed[0], Ordering::Relaxed);
        } else {
            PREPARING[0].fetch_sub(summed[0] - took, Ordering::Relaxed);
        }
        front.to(crate::xfer::FrontPart::Done);
        // From here until a step writes title memory or gives a copy to
        // shaders, the steps' refreshes are these spans' ([`Batch::covered`]).
        self.covered = fold::on();
        #[cfg(feature = "diagnostics")]
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        for (job, (shadow, from, to)) in due.iter().enumerate() {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, AheadRefresh { from: *from, to: *to, job });
        }
        if due.len() >= prep_pipeline::MIN_COPIES && self.pipeline {
            let began = std::time::Instant::now();
            self.pending = Some(prep_pipeline::Pending::start(due, Vec::new(), false));
            let exposed = began.elapsed();
            PREPARING[0].fetch_add(exposed.as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            SPLIT[6].fetch_add(exposed.as_nanos() as u64, Ordering::Relaxed);
            return;
        }
        #[cfg(feature = "diagnostics")]
        let began = std::time::Instant::now();
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            let ns = began.elapsed().as_nanos() as u64;
            SPLIT[6].fetch_add(ns, Ordering::Relaxed);
            SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        }
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let (calls, bytes) = (self.fills.len() as u64, self.fills.iter().map(|f| f.2 as u64).sum::<u64>());
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        crate::xfer::record(
            crate::xfer::Path::Fill,
            crate::xfer::Work { calls, ranges: calls, considered: bytes, copied: bytes, ns: took.as_nanos() as u64, ..Default::default() },
        );
        #[cfg(feature = "diagnostics")]
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.is_empty() {
            return;
        }
        self.finish_prep();
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    fn flush(&mut self) {
        self.finish_prep();
        self.refresh_textures();
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        #[cfg(feature = "diagnostics")]
        {
            SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            FLUSHES[0].fetch_add(1, Ordering::Relaxed);
            FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
        }
    }

    /// No refresh job may outlive the submission's retained recording,
    /// write-watch context, or publication of its card transfer plan.
    fn finish_prep(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.finish();
        }
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        // Renderer port #6: looked at on the threads beside, below.
        let beside = light && crate::watch::port_guard_plan() && wide_refresh() && self.refreshes.len() >= 4;
        if light && self.refreshes.len() <= FEW && !beside {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let all = self.refreshes.len();
            self.refreshes.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1;
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                crate::shadow::wide_each(refreshes.len(), move |i| {
                    let (shadow, from, to) = &refreshes[i];
                    if (refreshes.len() > FEW || beside) && shadow.nothing_new(*from, *to - *from) {
                        #[cfg(feature = "diagnostics")]
                        FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                    Self::update(shadow, *from, *to);
                });
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// [`copy_mapped`] into title memory, noted as `writer`'s
/// (`VICTORY_WRITE_RING`).
pub(crate) fn copy_into_title(writer: crate::writes::Writer, dst: *mut u8, src: *const u8, len: usize) {
    crate::writes::note(writer, dst as usize, len);
    // (`VICTORY_TAKE_ONCE`: marked before, stamped after.)
    let _writing = crate::take_once::writing(writer, dst as usize, len);
    copy_mapped(dst, src, len, true);
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _ = copy_mapped_impl(dst, src, len, title_dst, None, None);
}

/// Like [`copy_mapped`] for host destinations (`!title_dst`), except when a
/// whole bulk read fails because some guest pages are unmapped or concurrently
/// remapped, unmapped regions/4 KiB holes preserve bytes from `fallback` (or
/// leave `dst` untouched in place when `fallback == dst`) instead of writing
/// zeros over authoritative GPU or prior CPU data.
///
/// On the happy path (whole bulk read succeeds), performs zero extra copies.
/// Returns `true` if the bulk read failed and fell back to sparse/piece reads.
pub(crate) fn copy_mapped_preserving_from(
    dst: *mut u8,
    src: *const u8,
    fallback: *const u8,
    len: usize,
) -> bool {
    copy_mapped_impl(dst, src, len, false, Some(fallback), None)
}

/// Like [`copy_mapped_preserving_from`], returning `None` on the fast path when
/// the whole bulk read succeeds (zero allocation), or `Some(mapped_runs)`
/// containing the coalesced relative byte subranges `[a, b)` inside `0..len`
/// that were actually mapped and read cleanly when a sparse/piece fallback ran.
pub(crate) fn copy_mapped_valid_runs(
    dst: *mut u8,
    src: *const u8,
    fallback: Option<*const u8>,
    len: usize,
) -> Option<Vec<(usize, usize)>> {
    let mut valid = Vec::new();
    let had_fallback = copy_mapped_impl(dst, src, len, false, fallback, Some(&mut valid));
    had_fallback.then_some(valid)
}

fn copy_mapped_impl(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    title_dst: bool,
    fallback: Option<*const u8>,
    mapped_runs: Option<&mut Vec<(usize, usize)>>,
) -> bool {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return false;
        }
        2 => return false,
        _ => {}
    }
    if len == 0 {
        return false;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return false;
    }
    // The kernel writes the destination: it must not be guarded. With
    // `VICTORY_COPY_MEMORY_AS_COPY` it stays unguarded until the copy is done
    // (`watch::kernel_writing`, as a file read): a refresh on another thread
    // that guarded it again in between made the kernel's write fail, and the
    // destination was filled with zeros.
    let _kernel = if title_dst && crate::list::copy_memory_as_copy() {
        Some(crate::watch::kernel_writing(dst as usize, len))
    } else {
        if title_dst {
            crate::watch::writing(dst as usize, len);
        }
        None
    };
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let mut whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    if !whole && !title_dst {
        // A source (a refresh, a send to the card) read while the title's
        // mapping changed: its pages away for that moment were read as
        // zeros below - stretched triangles while an area loads, a
        // candidate (runs of 2026-11-29: up to 11 MB a frame zeroed in
        // loading bursts, 0.02 MB when calm). `VICTORY_SOURCE_RETRY=1` reads
        // it again once the change is done, as title destinations are.
        whole = source_read_again(len, since, crate::watch::changes(), source_retry, || {
            crate::watch::change_over();
            crate::watch::again_after_change(since, || read(src, dst, len))
        });
        // A bracketed refresh read across this is not whole
        // (`VICTORY_LATE_REFRESH_TRACE`).
        #[cfg(feature = "diagnostics")]
        if !whole {
            crate::late_refresh::not_whole();
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return false;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return false;
    }
    if !title_dst {
        SOURCE_ZEROS.fetch_add(1, Ordering::Relaxed);
        THREAD_SOURCE_ZEROS.with(|c| c.set(c.get().wrapping_add(1)));
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    read_unread_with_fallback(src, dst, len, title_dst, fallback, mapped_runs);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
    !title_dst
}

/// Monotonic counter incremented whenever a source read (`!title_dst`) in
/// [`copy_mapped`] falls back to [`read_unread`] and may substitute zeros for
/// unmapped or concurrently remapped pages.
static SOURCE_ZEROS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// Per-thread transient-zero counter so concurrent `wide_each` /
    /// `VICTORY_PREP_PIPELINE` refresh workers on unrelated shadows never
    /// produce false positives for each other.
    static THREAD_SOURCE_ZEROS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Current [`SOURCE_ZEROS`] count across all threads (diagnostics).
#[inline]
#[allow(dead_code)]
pub(crate) fn source_zero_count() -> u64 {
    SOURCE_ZEROS.load(Ordering::Relaxed)
}

/// Current thread's transient-zero fallback count, used by `Shadow::take_all`
/// under `VICTORY_NO_CACHE_ZEROS=1` / `VICTORY_PREBUILD_V2=1` for exact
/// per-operation isolation without cross-shadow contention or false positives.
#[inline]
pub(crate) fn thread_source_zero_count() -> u64 {
    THREAD_SOURCE_ZEROS.with(std::cell::Cell::get)
}

/// [`copy_mapped`] of a source (not a title destination) whose first read
/// failed: whether it is read whole after all. `since` and `now` are
/// [`crate::watch::changes`] before and after that read; `retry` is
/// [`source_retry`]; `again` reads it again once the change is over.
///
/// The read met a change of mapping if one began or ended meanwhile, or if
/// one was under way when it began (`since` odd: the count is odd while a
/// change is under way, and stays the same until it ends). Only then does
/// `again` run, and only with `retry`.
fn source_read_again(
    len: usize,
    since: u64,
    now: u64,
    retry: impl FnOnce() -> bool,
    again: impl FnOnce() -> bool,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let changed = now != since || !since.is_multiple_of(2);
    SOURCE_READS[0].fetch_add(1, Relaxed);
    SOURCE_READS[1].fetch_add(len as u64, Relaxed);
    if !changed {
        return false;
    }
    SOURCE_READS[2].fetch_add(len as u64, Relaxed);
    if !retry() {
        return false;
    }
    let whole = again();
    if whole {
        SOURCE_READS[3].fetch_add(len as u64, Relaxed);
    }
    whole
}

/// What [`copy_mapped`] reads when it could not read `len` bytes whole:
/// what is there, zeros for the rest (a big source skips the holes Windows
/// reports; others go piece by piece).
#[cfg_attr(not(test), allow(dead_code))]
fn read_unread(src: *const u8, dst: *mut u8, len: usize, title_dst: bool) {
    read_unread_with_fallback(src, dst, len, title_dst, None, None);
}

#[inline]
fn push_mapped_run(out: &mut Option<&mut Vec<(usize, usize)>>, start: usize, end: usize) {
    if start >= end {
        return;
    }
    if let Some(runs) = out.as_deref_mut() {
        if let Some(last) = runs.last_mut()
            && last.1 == start
        {
            last.1 = end;
        } else {
            runs.push((start, end));
        }
    }
}

fn read_unread_with_fallback(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    title_dst: bool,
    fallback: Option<*const u8>,
    mut mapped_runs: Option<&mut Vec<(usize, usize)>>,
) {
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len, fallback, &mut mapped_runs);
    } else {
        read_pieces(src, dst, len, fallback, 0, &mut mapped_runs);
    }
}

/// Since the last line ([`copy_mapped`]): sources that did not read whole,
/// their bytes, the bytes of those read while a change of mapping was under
/// way or done meanwhile, the bytes read whole again after it
/// ([`source_retry`]).
static SOURCE_READS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Whether a source read while the title's mapping changed is read again
/// once the change is done (`VICTORY_SOURCE_RETRY=1`; off by default until
/// an A/B run, `VICTORY_AB=20,VICTORY_SOURCE_RETRY`), instead of its pages
/// away for that moment being read as zeros. Also enabled by `VICTORY_PREBUILD_V2=1`.
fn source_retry() -> bool {
    if crate::prebuild_v2::on() {
        return true;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_SOURCE_RETRY") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SOURCE_RETRY").is_some_and(|v| v == "1"))
}

/// The frame-rate line's part for [`SOURCE_READS`].
fn source_reads_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let s: Vec<u64> = SOURCE_READS.iter().map(|a| a.swap(0, Relaxed)).collect();
    if s[0] == 0 {
        return;
    }
    let (frames, mb) = (frames.max(1.0), |b: u64| b as f64 / f64::from(1u32 << 20));
    tracing::info!(
        "reads of title memory for our copies that found pages away, per frame: {:.2} ({:.2} MB), of them read \
         while the title's mapping changed {:.2} MB; read whole again after the change (VICTORY_SOURCE_RETRY: {}) \
         {:.2} MB; the rest read as zeros where away",
        s[0] as f64 / frames,
        mb(s[1]) / frames,
        mb(s[2]) / frames,
        if source_retry() { "on" } else { "off" },
        mb(s[3]) / frames
    );
}

/// Fills an unmapped hole `[to, to + n)` either from `fallback` at `offset`
/// (leaving `to` untouched when `fallback == dst`) or with zeros.
#[inline]
fn fill_hole(to: *mut u8, offset: usize, n: usize, fallback: Option<*const u8>, dst: *mut u8) {
    if let Some(fb) = fallback {
        if fb != dst.cast_const() {
            // SAFETY: caller guarantees `fallback` spans at least `len` readable
            // bytes and `to` spans `n` writable host bytes.
            unsafe { std::ptr::copy_nonoverlapping(fb.wrapping_add(offset), to, n) };
        }
    } else {
        zero(to, n);
    }
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    fallback: Option<*const u8>,
    mapped_runs: &mut Option<&mut Vec<(usize, usize)>>,
) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        let sub_fallback = fallback.map(|fb| fb.wrapping_add(offset));
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, sub_fallback, offset, mapped_runs);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            if let Some(fb) = fallback {
                if fb != dst.cast_const() {
                    // SAFETY: `to` is a writable host destination and `fb` spans `len` bytes.
                    unsafe { std::ptr::copy_nonoverlapping(fb.wrapping_add(offset), to, n) };
                }
            } else {
                // SAFETY: this path is only used with a writable host destination.
                unsafe { to.write_bytes(0, n) };
            }
        } else if read(at, to, n) {
            push_mapped_run(mapped_runs, offset, offset + n);
        } else {
            // A mapping may change between query and read.
            read_pieces(at, to, n, sub_fallback, offset, mapped_runs);
        }
        offset += n;
    }
}

fn read_pieces(
    src: *const u8,
    dst: *mut u8,
    len: usize,
    fallback: Option<*const u8>,
    base_offset: usize,
    mapped_runs: &mut Option<&mut Vec<(usize, usize)>>,
) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros (or `fallback` bytes) for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let off = at - src as usize;
        let to = dst.wrapping_add(off);
        if read(at as *const u8, to, n) {
            push_mapped_run(mapped_runs, base_offset + off, base_offset + off + n);
        } else {
            for_pieces(at, n, 4 << 10, |at, n| {
                let off = at - src as usize;
                let to = dst.wrapping_add(off);
                if read(at as *const u8, to, n) {
                    push_mapped_run(mapped_runs, base_offset + off, base_offset + off + n);
                } else {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    fill_hole(to, off, n, fallback, dst);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    dst.fill(0);
    let (start, len) = (src as usize, dst.len());
    let mut got = 0;
    let mut runs = crate::inplace::shown_runs(start, len);
    if runs.is_empty() {
        runs.push((start, len));
    }
    for (at, n) in runs {
        let piece = &mut dst[at - start..at - start + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        piece.fill(0);
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            piece.fill(0);
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    got
}

/// One kernel read of `len` bytes of the process's memory at `src` into
/// `dst`: whether it was read whole (false if a page of the source is not
/// there). Nothing asked first, nothing read again.
pub(crate) fn read_whole(src: *const u8, dst: *mut u8, len: usize) -> bool {
    len == 0 || read(src, dst, len)
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A read-back buffer of at least `size` bytes ([`read_back_class`]), one
    /// kept ([`read_back_pool`]) or a new one. Give it back with
    /// [`give_read_backs`] once what it read back is taken.
    pub(crate) fn read_back_pooled(&self, size: u64) -> Option<ID3D12Resource> {
        if !read_back_pool() {
            return self.read_back_buffer(size);
        }
        let class = read_back_class(size);
        if read_back_pooled_width(class)
            && let Some(buffer) = READ_BACK_SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(class)
        {
            READ_BACK_POOL[0].fetch_add(1, Ordering::Relaxed);
            return Some(buffer);
        }
        self.read_back_buffer(class)
    }

    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        READ_BACKS[0].fetch_add(1, Ordering::Relaxed);
        READ_BACKS[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => {
                if let Some(b) = &buffer {
                    crate::memcensus::track(&self.device, b);
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    #[track_caller]
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.upload_buffer_as(size, false, std::panic::Location::caller())
    }

    /// [`Host::upload_buffer`] that only lists sent from now on name: a copy
    /// source of a list being recorded, never shown by a descriptor slot
    /// ([`made`]: with [`resident_batch`] not waited for).
    #[track_caller]
    pub(crate) fn upload_buffer_later(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.upload_buffer_as(size, true, std::panic::Location::caller())
    }

    /// Upload and shared heaps use system memory. Reclaim completed sends
    /// after an allocation failure and retry the whole operation once.
    fn mapped_system_buffer(
        &self,
        heap: &D3D12_HEAP_PROPERTIES,
        desc: &D3D12_RESOURCE_DESC,
        state: D3D12_RESOURCE_STATES,
        later: bool,
        with_mapped: bool,
        site: &'static std::panic::Location<'static>,
    ) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let allocate = || {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: valid buffer descriptions and space for the returned COM object.
            unsafe { self.device.CreateCommittedResource(heap, not_resident(), desc, state, None, &mut buffer) }?;
            let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
            made(&self.device, &buffer, later, with_mapped, site)?;
            let mut data = std::ptr::null_mut();
            // SAFETY: a live CPU-visible resource and space for its mapping.
            unsafe { buffer.Map(0, None, Some(&mut data)) }?;
            Ok((buffer, data.cast()))
        };
        retry_system_allocation(desc.Width, allocate, send::reclaim_completed_host_buffers)
    }

    fn upload_buffer_as(&self, size: u64, later: bool, site: &'static std::panic::Location<'static>) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        match self.mapped_system_buffer(&heap, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, later, false, site) {
            Ok(mapped) => {
                #[cfg(feature = "diagnostics")]
                crate::book::made(&mapped.0, || "an upload buffer".into());
                Some(mapped)
            }
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

fn retry_system_allocation<T>(
    requested: u64,
    mut allocate: impl FnMut() -> windows::core::Result<T>,
    reclaim: impl FnOnce() -> u64,
) -> windows::core::Result<T> {
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    let error = match allocate() {
        Ok(resource) => return Ok(resource),
        Err(error) if error.code() == E_OUTOFMEMORY => error,
        Err(error) => return Err(error),
    };
    let reclaimed = reclaim();
    if reclaimed == 0 {
        return Err(error);
    }
    let result = allocate();
    tracing::info!(
        requested,
        reclaimed,
        success = result.is_ok(),
        "retried a system buffer after reclaiming completed uploads"
    );
    result
}

#[cfg(test)]
#[test]
fn retries_system_allocation_only_after_reclaiming_completed_buffers() {
    use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
    let mut attempts = 0;
    let recovered = retry_system_allocation(4096, || {
        attempts += 1;
        if attempts == 1 { Err(E_OUTOFMEMORY.into()) } else { Ok(7) }
    }, || 8192);
    assert_eq!(recovered.unwrap(), 7);
    assert_eq!(attempts, 2);
    let unavailable = retry_system_allocation::<()>(4096, || Err(E_OUTOFMEMORY.into()), || 0);
    assert_eq!(unavailable.unwrap_err().code(), E_OUTOFMEMORY);
    let invalid = retry_system_allocation::<()>(4096, || Err(E_INVALIDARG.into()), || {
        panic!("invalid arguments cannot be fixed by releasing memory")
    });
    assert_eq!(invalid.unwrap_err().code(), E_INVALIDARG);
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

pub(crate) const BUFFERS: u32 = 2;

/// The card's memory the swap chain took when it was made (the system's
/// count before and after): with frame generation the provider's chain,
/// its buffers and its own at the presented size (97 MB at 3840x2160 in the
/// owner's run of 2026-11-27, two buffers of ours, the fewest a flip-model
/// chain has).
pub(crate) static SWAP_CHAIN_CARD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes of host textures the host renders to or writes (targets, depth,
/// unordered access): all host textures less those the title fills.
pub(crate) fn host_written_texture_bytes() -> u64 {
    crate::resource::host_texture_bytes().saturating_sub(crate::resource::KINDS[1].load(Ordering::Relaxed))
}

/// Whether the host's Present runs on a thread of its own
/// (`VICTORY_PRESENT_THREAD=1`; off by default).
///
/// In the world the submitting thread is the frame rate's bottleneck (19 of
/// 23 ms a frame worked in the run of 2026-11-29 03:11), and the present was
/// one of its jobs: the swap chain's Present, with frame generation's pacing
/// in it, held it 11-39 ms in long frames, the card idle behind it. With the
/// switch the present's copy is sent as before, then the Present (and the
/// frame meter after it) is handed to the thread "victory-present", and the
/// submitting thread goes on preparing the submissions that follow. Before
/// it sends any of them, and before the next present takes a back buffer,
/// it waits for that Present to be made: what the card is given stays in
/// the same order (the copy, the Present, the next frame's lists).
///
/// Only with the line of submissions (`VICTORY_ASYNC_SUBMIT`: else the
/// title's own thread, which may own the window, would wait for it) and the
/// meter's lines on their own thread (`VICTORY_METER_THREAD`: else they
/// would be made under the presenter by the present's thread).
pub(crate) fn present_thread() -> bool {
    // DLSS Frame Generation's markers and tags go with the Present they are
    // for, on the thread that sends the frame's copy (`crate::streamline`).
    if crate::streamline::framegen_running() {
        return false;
    }
    static CAN: OnceLock<bool> = OnceLock::new();
    let can = *CAN.get_or_init(|| {
        crate::queue::line_on() && std::env::var("VICTORY_METER_THREAD").as_deref() != Ok("0")
    });
    if !can {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PRESENT_THREAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRESENT_THREAD").is_some_and(|v| v == "1"))
}

/// A present handed to [`present_worker`] and not made yet.
static PRESENT_PENDING: Mutex<bool> = Mutex::new(false);
static PRESENT_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Since the last frame-rate line: presents made by [`present_worker`],
/// microseconds they took, and microseconds the submitting thread waited
/// for them ([`wait_present`]).
pub(crate) static PRESENT_THREAD_STATS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Waits until no present handed to [`present_worker`] is pending.
fn wait_present() {
    let mut pending = PRESENT_PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if !*pending {
        return;
    }
    let began = std::time::Instant::now();
    let _waiting = crate::timeline::span("waiting for the present's own thread");
    while *pending {
        pending = PRESENT_MOVED.wait(pending).unwrap_or_else(|e| e.into_inner());
    }
    PRESENT_THREAD_STATS[2].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// Hands the present just prepared (its copy sent) to [`present_worker`],
/// started once. The caller still holds the presenter, which the worker
/// takes once the caller lets go of it. `false`: there is no such thread,
/// and the caller presents.
fn present_async() -> bool {
    static WORKER: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<()>(1);
        match std::thread::Builder::new().name("victory-present".into()).spawn(move || present_worker(rx)) {
            Ok(_) => {
                tracing::info!("the host's Present is made by a thread of its own (VICTORY_PRESENT_THREAD=1)");
                Some(tx)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for the host's Present: the submitting thread makes it, as before");
                None
            }
        }
    });
    let Some(tx) = worker.as_ref() else {
        return false;
    };
    *PRESENT_PENDING.lock().unwrap_or_else(|e| e.into_inner()) = true;
    if tx.send(()).is_ok() {
        return true;
    }
    *PRESENT_PENDING.lock().unwrap_or_else(|e| e.into_inner()) = false;
    PRESENT_MOVED.notify_all();
    false
}

/// The thread of [`present_thread`]: makes each present handed to it, then
/// says it is done.
fn present_worker(asked: std::sync::mpsc::Receiver<()>) {
    crate::cores::keep_on_fast_cores("victory-present");
    while asked.recv().is_ok() {
        let began = std::time::Instant::now();
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(present_one));
        PRESENT_THREAD_STATS[0].fetch_add(1, Ordering::Relaxed);
        PRESENT_THREAD_STATS[1].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        *PRESENT_PENDING.lock().unwrap_or_else(|e| e.into_inner()) = false;
        PRESENT_MOVED.notify_all();
        if made.is_err() {
            // Every later present and submission would wait for it.
            fail(format_args!("the thread that makes the host's Present panicked (VICTORY_PRESENT_THREAD=1)"));
        }
    }
}

/// One present of [`present_worker`].
fn present_one() {
    {
        if let Some(host) = host() {
            let mut presenter = host.presenter.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = presenter.as_mut() {
                let mut showing = crate::timeline::span("the host's Present (its own thread)");
                // SAFETY: our swap chain; its back buffer was given its copy,
                // and nothing of the title's is sent before this returns.
                let status = unsafe {
                    let _present = crate::spikes::timer(crate::spikes::k::HOST_PRESENT);
                    crate::framegen::presenting(|| p.swap_chain.Present(p.sync_interval, p.present_flags))
                };
                showing.next("the frame meter");
                if status == windows::Win32::Foundation::S_OK {
                    p.panel.frame(p.meter.line_due());
                }
                let _ = p.meter.record_present(p.hwnd, status);
                showing.end();
            }
        }
    }
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    /// `VICTORY_VSYNC=1`: interval 1; `VICTORY_VRR=1` (without it): interval
    /// 0 with the tearing flag where DXGI allows it; otherwise interval 0
    /// with no flag, as before.
    sync_interval: u32,
    present_flags: DXGI_PRESENT,
    swap_flags: DXGI_SWAP_CHAIN_FLAG,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
    /// Composes a second presented plane over the first ([`crate::compose`]).
    composer: Option<crate::compose::Composer>,
    panel: panel::Panel,
    /// The swap chain is AMD's frame-interpolation one ([`crate::framegen`]).
    framegen: bool,
    /// The pictures without the interface for frame generation
    /// (`VICTORY_FG_HUDLESS`): two of the swap chain's size and format, in
    /// the all-shader-resource state between presents, drawn in turn.
    hudless: Option<[ID3D12Resource; 2]>,
    /// Which of them the next present draws.
    hudless_next: usize,
    /// The letterbox bars, put back on generated pictures (`VICTORY_FG_BARS`).
    letterbox: crate::letterbox::Watch,
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// Makes the frame meter's lines of every 5 s: on a thread of ours
/// ("victory-meter"), so presenting goes on (`VICTORY_METER_THREAD`, on
/// unless `=0`: by the presenting thread, as before). Their counters are
/// taken a moment later than the frames they are divided by; they are only
/// logged. Never waits: the thread takes them in order.
fn meter_lines(lines: impl FnOnce() + Send + 'static) {
    // Read here: whether the meter's lines of every 5 s leave the presenting thread.
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("VICTORY_METER_THREAD").as_deref() != Ok("0"));
    #[cfg(feature = "diagnostics")]
    let on = crate::ab::pick("VICTORY_METER_THREAD").unwrap_or(on);
    // (The frames they take their counters in have no costs of their own,
    // `crate::frame_metrics::costs`.)
    let lines = move || {
        crate::frame_metrics::costs::taking();
        lines();
        crate::frame_metrics::costs::taking();
    };
    type Lines = Box<dyn FnOnce() + Send>;
    static TO: OnceLock<Option<Mutex<std::sync::mpsc::Sender<Lines>>>> = OnceLock::new();
    let to = on.then(|| {
        TO.get_or_init(|| {
            let (to, from) = std::sync::mpsc::channel::<Lines>();
            std::thread::Builder::new()
                .name("victory-meter".into())
                .spawn(move || {
                    for lines in from {
                        lines();
                    }
                })
                .ok()
                .map(|_| Mutex::new(to))
        })
        .as_ref()
    });
    match to.flatten() {
        Some(to) => {
            let lines: Lines = Box::new(lines);
            if let Err(back) = to.lock().unwrap_or_else(|e| e.into_inner()).send(lines) {
                (back.0)();
            }
        }
        None => lines(),
    }
}

/// For `crate::frame_metrics::costs`, microseconds since the meter's lines
/// took them: preparing submissions, of it copies and textures, and landing
/// (the frame line's "copying back").
pub(crate) fn frame_costs() -> [u64; 4] {
    [&SUBMISSION_US[0], &PREPARING[0], &PREPARING[2], &COPY_BACK[0]].map(|c| c.load(Ordering::Relaxed))
}

/// Of counters that only grow, what [`xfer_second`] saw last.
static LAST_SEEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What `counter` (which only grows) grew by since `last` saw it.
fn since_last(counter: &std::sync::atomic::AtomicU64, last: &std::sync::atomic::AtomicU64) -> u64 {
    let now = counter.load(Ordering::Relaxed);
    now.saturating_sub(last.swap(now, Ordering::Relaxed))
}

/// A second's counters for `crate::xfer`, as they are before the meter's
/// lines take them (`five`: the 5 s line is due).
fn xfer_second(frames: f64, submission: [u64; 2], preparing: [u64; 4], copy_back: [u64; 2], five: bool) {
    if crate::xfer::level() == 0 {
        return;
    }
    // Only what a line takes each second (else it is a sum since the start).
    let load = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
    let (on_late, on_relay) = (late(), late() && relay());
    let on_own = on_relay && send::own();
    let late_load = |a: &std::sync::atomic::AtomicU64| if on_late { load(a) } else { 0 };
    let relay_load = |a: &std::sync::atomic::AtomicU64| if on_relay { load(a) } else { 0 };
    let own_load = |a: &std::sync::atomic::AtomicU64| if on_own { load(a) } else { 0 };
    let land = |which: usize| if on_late { crate::land::peek(which) } else { 0 };
    let ([late_pages, _late_runs, late_bytes], late_ns) =
        if on_late && late_exact() { crate::shadow::merged_peek() } else { ([0; 3], 0) };
    crate::xfer::second(
        crate::xfer::Second {
            frames,
            preparing_us: submission[0],
            gpu_us: submission[1],
            copies_us: preparing[0],
            copies_bytes: preparing[1],
            textures_us: preparing[2],
            textures_bytes: preparing[3],
            back_us: copy_back[0],
            back_bytes: copy_back[1],
            settle_us: late_load(&LATE_STATS[12]),
            relay_idle_us: relay_load(&RELAY_STATS[2]),
            relay_fetch_us: relay_load(&RELAY_STATS[3]),
            relay_us: relay_load(&RELAY_STATS[4]),
            card_up_bytes: load(&crate::shadow::CARD_STATS[0]),
            card_up_ranges: load(&crate::shadow::CARD_STATS[1]),
            card_compared: load(&crate::shadow::CARD_STATS[2]),
            card_fetched: load(&crate::shadow::CARD_STATS[3]),
            card_fetched_bytes: load(&crate::shadow::CARD_STATS[4]),
            card_waits: load(&crate::shadow::CARD_STATS[5]),
            card_wait_us: load(&crate::shadow::CARD_STATS[6]),
            card_hashed: load(&CARD_PASSES[1]),
            own_bytes: own_load(&send::STATS[0]),
            own_runs: own_load(&send::STATS[1]),
            own_us: own_load(&send::STATS[3]),
            land_us: land(crate::land::stat::CARD),
            land_all_us: land(crate::land::stat::CARD_ALL),
            land_pieces: land(crate::land::stat::PIECES),
            land_pages: land(crate::land::stat::PAGES),
            land_new_pages: land(crate::land::stat::NEW_PAGES),
            land_dwords: land(crate::land::stat::DWORDS),
            land_rest_us: [crate::land::stat::GATHER, crate::land::stat::DONE, crate::land::stat::READ_BACKS, crate::land::stat::TOLD, crate::land::stat::REST]
                .into_iter()
                .map(land)
                .sum(),
            late_pages,
            late_bytes,
            late_ns: late_ns + if on_late && late_exact() { load(&UNDER_SCAN) } else { 0 },
            read_backs_made: since_last(&READ_BACKS[0], &LAST_SEEN[0]),
            read_backs_reused: since_last(&READ_BACK_POOL[0], &LAST_SEEN[1]),
            read_back_spares: if five { read_back_spares().0 as u64 } else { 0 },
            read_back_spare_bytes: if five { read_back_spares().1 } else { 0 },
            seconds: 1.0,
        },
        five,
    );
}

struct Meter {
    last_present: windows::core::HRESULT,
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            last_present: windows::Win32::Foundation::S_OK,
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Record a frame once the swap chain has accepted it.
    fn record_present(&mut self, hwnd: HWND, status: windows::core::HRESULT) -> bool {
        use windows::Win32::Foundation::S_OK;
        if status != S_OK && status != self.last_present {
            tracing::warn!(?status, "swap chain did not present the frame");
        }
        self.last_present = status;
        if status != S_OK {
            return false;
        }
        self.frame(hwnd);
        true
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        if draws >= 200.0 {
            WORLD_ENTERED.store(true, Ordering::Relaxed);
        }
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // The lines (every second, and more every 5 s: sorting, system
        // calls, some forty lines written) are made by a thread of ours
        // ([`meter_lines`]), not by the presenting thread, the lane: about
        // 3 ms each second there (run ask-1), and 30 ms each 5 s (lane2-0).
        // Their counters are taken there, a moment after the frames counted.
        let five = self.logged.elapsed() >= std::time::Duration::from_secs(5);
        if five {
            self.logged = std::time::Instant::now();
        }
        #[cfg(feature = "diagnostics")]
        let copy_stats_frames = if five { std::mem::take(&mut self.copy_stats_frames) as f64 } else { 0.0 };
        meter_lines(move || {
            // Of a frame, ms preparing submissions and ms waiting for the GPU.
            let submission = [0, 1].map(|i| SUBMISSION_US[i].swap(0, Ordering::Relaxed));
            let preparing = [0, 1, 2, 3].map(|i| PREPARING[i].swap(0, Ordering::Relaxed));
            let copy_back = [0, 1].map(|i| COPY_BACK[i].swap(0, Ordering::Relaxed));
            // Before the lines below take their counters.
            xfer_second(frames, submission, preparing, copy_back, five);
            let [cpu, submission_wait] = [0, 1].map(|i| submission[i] as f64 / 1000.0 / frames);
            let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
                let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
                preparing[i] as f64 / scale / frames
            });
            let [back_ms, back_mb] = [0, 1].map(|i| copy_back[i] as f64 / [1e3, 1e6][i] / frames);
            let dropped = crate::draw::take_dropped() as f64 / frames;
            // All of those by why (`crate::drops`), and of those without a
            // host pipeline, by why they had none.
            let dropped_why = crate::drops::take();
            let dropped_by = crate::prebuilt::take_dropped();
            let indirect = crate::list::take_indirect() as f64 / frames;
            let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
            let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
            let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
            let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
            // (Diagnostics builds: and where executions read their clamped
            // arguments, [`indirect_reads_text`].)
            #[cfg(feature = "diagnostics")]
            let reads = indirect_reads_text(frames);
            #[cfg(not(feature = "diagnostics"))]
            let reads = "";
            // (Every build: records read from a batch opened before a write
            // to their arguments was recorded, `crate::draw::take_stale_reads`.)
            let reads = format!("{}{reads}", stale_reads_text(frames));
            tracing::info!(
                "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22){reads}"
            );
            crate::shadow::exact_line(frames);
            #[cfg(feature = "diagnostics")]
            draw_inputs::line(frames);
            crate::prebuild_v2::line(frames);
            crate::descriptor::sync_line(frames);
            descriptor_fence::vacate_line();
            late_line(frames);
            if five {
                uppool::line();
            }
            crate::queue::behind_line(frames);
            depth_read_sampled_line(frames);
            source_reads_line(frames);
            #[cfg(feature = "diagnostics")]
            crate::late_refresh::line(frames);
            card_clock_line(frames, ms);
            upq::line(frames);
            rec::line(frames);
            #[cfg(feature = "diagnostics")]
            spans::line(frames);
            crate::shadow::back_line(frames);
            crate::wc::line(frames);
            #[cfg(feature = "diagnostics")]
            split_line(frames);
            prep_pipeline::line(frames);
            {
                let [passes, pieces, compares, compared] = [0, 1, 2, 3].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
                let [compared_mb, left_mb, ahead_mb] = lean::compared_mb(frames);
                if passes + compares > 0.0 {
                    let every = lean::every();
                    tracing::info!(
                        "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                         ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes for \
                         {compared:.0} ranges compared (VICTORY_JOIN_COMPARES joins neighbours: now {}); \
                         {compared_mb:.0} MB compared after the lists, {left_mb:.0} MB left by lean compares, {ahead_mb:.1} MB \
                         compared ahead of sends (VICTORY_CARD_COMPARE_EVERY: now {})",
                        if rehash_runs() { "on" } else { "off" },
                        if join_compares() { "on" } else { "off" },
                        if every > 0 && relay() { every.to_string() } else { "off".to_string() }
                    );
                }
                let cut = CARD_SPLIT.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
                if cut[5] > 0.0 {
                    tracing::info!(
                        "the lane's card copies per frame: {:.2} ms in all; in planning them: what changed and the plans ahead {:.2},                          taking the bytes {:.2}, the sync list recorded and sent {:.2}, the declared ranges planned {:.2}, the compare                          list recorded {:.2}; the rest (declaring picked views, the declared writes, placed copies) {:.2}",
                        cut[5],
                        cut[0],
                        cut[1],
                        cut[2],
                        cut[3],
                        cut[4],
                        (cut[5] - cut[..5].iter().sum::<f64>()).max(0.0)
                    );
                }
                let heaps = HEAPS_SPLIT.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
                if heaps.iter().sum::<f64>() > 0.0 {
                    tracing::info!(
                        "the lane's heaps per frame: {:.2} ms waiting for the heaps' records, {:.2} making the slots that waited for a                          texture, {:.2} gathering the heaps the lists bound",
                        heaps[0],
                        heaps[1],
                        heaps[2]
                    );
                }
                scratch_card_line(frames);
                if LEAN_USED.load(Ordering::Relaxed) {
                    lean::lean_line(frames);
                }
            }
            {
                let [own, asking, still, all] =
                    [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
                if all >= 1.0 {
                    tracing::info!(
                        "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                         is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                         hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                    );
                }
                let [through, left, filled, short] =
                    [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if through + left + filled > 0.0 {
                    tracing::info!(
                        "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                         {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                         {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                         with less than was mapped (looked at again)"
                    );
                }
                let [reads, sooner, next, noticed] =
                    [0, 1, 2, 3].map(|i| crate::texture::PARTIAL[i].swap(0, Ordering::Relaxed) as f64 / frames);
                if reads + next > 0.0 {
                    tracing::info!(
                        "partly mapped textures read per frame: {reads:.1}, of them {sooner:.1} sooner than every 30th frame \
                         because the guards saw a write, {noticed:.1} because its memory was remapped or committed \
                         (VICTORY_PARTIAL_NOTICE: {}); {next:.1} writes seen to one read in that frame, left for the next \
                         (VICTORY_PARTIAL_WRITTEN: now {})",
                        if crate::descriptor::host::partial_notice() { "on" } else { "off" },
                        if crate::texture::partial_written() { "on" } else { "off" }
                    );
                }
            }
            {
                let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
                let ordered = ordered_text(frames);
                if copies > 0.0 || !ordered.is_empty() {
                    tracing::info!(
                        "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                         (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {}){ordered}",
                        if join_copies() { "on" } else { "off" }
                    );
                }
            }
            // Passes over the heap's buffer views for shaders that pick them by index.
            let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
            let picked_ms =
                crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
            // Copies between depth textures and their colour twins, each way.
            let [twin_to_depth, twin_to_colour] =
                [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            // Depth planes drawn from their twins.
            let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
            // Copies in the card's memory (`crate::shadow::cards`).
            let card = crate::shadow::card_stats();
            #[cfg(feature = "diagnostics")]
            let slow = crate::watch::slow_asks();
            // Over the same frames as the counts above.
            #[cfg(feature = "diagnostics")]
            let drops = crate::pipeline::take_drops();
            if !five {
                return;
            }
                tracing::info!(
                    "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                    crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
                );
                crate::tiles::status();
                crate::vram::line();
                {
                    let [queued, due, away, partly, oldest] =
                        [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                    let [same, parts, tails] =
                        [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                    tracing::info!(
                        "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest written {oldest} frames ago), \
                         {away} waiting for their memory, {partly} uploaded in part; since the start: {} slots found uploaded already by \
                         the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                         as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                         {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                         {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                         {} made slots found unmapped and made null; {} passes behind the history that made all their placed \
                         slots due ({} slots); {} commits over memory partly mapped textures wait on noted as remapped ({:.1} MB), \
                         {} other commits in the placed textures' span not noted (VICTORY_PARTIAL_NOTICE)",
                        crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                        crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                        crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                        crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                        crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                        crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                        crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                        crate::descriptor::host::STALE[4].load(Ordering::Relaxed),
                        crate::descriptor::host::REMAP_FULL[0].load(Ordering::Relaxed),
                        crate::descriptor::host::REMAP_FULL[1].load(Ordering::Relaxed),
                        crate::descriptor::host::COMMITS_UNDER[0].load(Ordering::Relaxed),
                        crate::descriptor::host::COMMITS_UNDER[1].load(Ordering::Relaxed) as f64 / (1 << 20) as f64,
                        crate::descriptor::host::COMMITS_UNDER[2].load(Ordering::Relaxed)
                    );
                }
                {
                    let t: [u64; 7] = std::array::from_fn(|i| crate::draw::PASS_TIMES[i].swap(0, Ordering::Relaxed));
                    let e: [u64; 8] = std::array::from_fn(|i| crate::draw::PASS_EVER[i].load(Ordering::Relaxed));
                    let w: [u64; 3] = std::array::from_fn(|i| crate::draw::PUT_OFF_NOW[i].load(Ordering::Relaxed));
                    let each = |us: u64, n: u64| us as f64 / 1e3 / n.max(1) as f64;
                    tracing::info!(
                        "textures picked by index, the passes since the line before (bakes apart; on a thread recording a list): {} early in a frame, {:.2} ms each, {} with the pass over the heap's views, {:.2} ms each, the longest of either {:.1} ms; since the start {} passes, {:.2} ms each, the most in one frame {:.1} ms; a frame's time for them (VICTORY_TEXTURE_PASS_MS={}; 0: none): put off now {} slots, the oldest for {} frames and {} ms; since the line before {} passes put something off, {} were not held to the time as their list of due slots was full; since the start: {} times a slot was put off a frame, {} slots taken by the bound (4 frames or 100 ms) and not inside the time, at most {} put off at once, the longest a slot was put off {} frames and {} ms",
                        t[0],
                        each(t[1], t[0]),
                        t[2],
                        each(t[3], t[2]),
                        t[4] as f64 / 1e3,
                        e[0],
                        each(e[1], e[0]),
                        e[2] as f64 / 1e3,
                        crate::draw::pass_ms(),
                        w[0],
                        w[1],
                        w[2],
                        t[5],
                        t[6],
                        e[3],
                        e[4],
                        e[5],
                        e[6],
                        e[7]
                    );
                }
                tracing::info!(
                    "slots of textures made while lists sent before them ran, shown once those had run (VICTORY_SHOW_NEW_LATER={}), since the start: {}",
                    u8::from(crate::descriptor::host::show_new_later()),
                    crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
                );
                tracing::info!("textures shown, since the start (crate::texlate): {}", crate::texlate::line());
                if let Some(line) = crate::texstore::line() {
                    tracing::info!("{line}");
                }
                if crate::resource::held_only() {
                    let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                    let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                    let swept_lately = [0, 1, 2].map(|i| crate::resource::SWEPT_LATELY[i].swap(0, Ordering::Relaxed));
                    let sliced: [u64; 14] = std::array::from_fn(|i| crate::resource::SLICED[i].load(Ordering::Relaxed));
                    tracing::info!(
                        "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                         levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                         {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                         out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                         {} looks for textures to let go, {:.2} ms each, the longest {:.1}; since the line before {} looks,                          {:.2} ms each, the longest {:.1}; in slices (VICTORY_SWEEP_SLICES={}): {} slices since the start, {:.3} ms each,                          the longest {:.2}, {} rounds of the table ({} dropped for a gap between slices), in {} looks a round took the place of a walk of the table, {} walked it whole for want of one; \n                         {} slices with a block draining, {:.3} ms each ({:.3} ms a frame of all slices), {} copies a round noted in a draining \n                         block left as they were no longer so at the look, {} blocks passed over as a copy could no longer leave them; \
                         {} tries of a copy's lock by the slices, {} found taken and not waited for, {} slices put off as a lock of theirs was taken; \
                         textures told of a write or a mapping inside them past a smaller one that starts inside them: {} \
                         (VICTORY_SPANS_NESTED; {} lookups stopped after 128 spans)",
                        bytes >> 20,
                        whole >> 20,
                        crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                        crate::pool::texture_room() >> 20,
                        crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                        crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                            / 1e3
                            / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                        crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3,
                        swept_lately[0],
                        swept_lately[1] as f64 / 1e3 / swept_lately[0].max(1) as f64,
                        swept_lately[2] as f64 / 1e3,
                        u8::from(crate::resource::sweep_slices()),
                        sliced[0],
                        sliced[1] as f64 / 1e3 / sliced[0].max(1) as f64,
                        sliced[2] as f64 / 1e3,
                        sliced[3],
                        sliced[9],
                        sliced[4],
                        sliced[5],
                        sliced[6],
                        sliced[7] as f64 / 1e3 / sliced[6].max(1) as f64,
                        sliced[7] as f64 / 1e3 / sliced[0].max(1) as f64,
                        sliced[8],
                        sliced[12],
                        sliced[10],
                        sliced[11],
                        sliced[13],
                        crate::descriptor::host::COVERING[1].load(Ordering::Relaxed),
                        crate::descriptor::host::COVERING[0].load(Ordering::Relaxed)
                    );
                }
                {
                    let mode = crate::watch::page_writes();
                    let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                    let [kept, dropped, slots, uploaded] =
                        [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                    tracing::info!(
                        "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, streamed, all;                      VICTORY_STREAMED_SLOTS={}; all of it only with VICTORY_STREAM_NOTICE=0)",
                        bytes >> 20,
                        if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                        if mode & 4 != 0 {
                            "told as well"
                        } else if mode & 8 != 0 {
                            "their textures told"
                        } else {
                            "counted only"
                        },
                        if mode & 2 != 0 { "made due again" } else { "left as they were" },
                        u8::from(crate::watch::streamed_slots())
                    );
                }
                #[cfg(feature = "diagnostics")]
                tracing::info!(
                    "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                    slow[0] as f64 / frames,
                    slow[1] as f64 / 1e3 / frames,
                    slow[2] as f64 / 1e3
                );
                if crate::shadow::cards() {
                    let per_frame = |i: usize| card[i] as f64 / frames;
                    let uav = crate::shadow::UAV_REFRESHED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                    tracing::info!(
                        "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                         {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                         ({:.1} MB) with {:.1} more waits for the card ({:.1} ms); of copies the view heap shows unordered views of, per frame \
                         the spans refreshes took in (exposure, not bytes sent; VICTORY_UAV_KEEP={}): on the card {:.2} MB in {:.0} guarded refreshes, {:.2} MB in {:.0} watched refreshes, {:.2} MB whole, \
                         in the PC's memory {:.2} MB guarded, {:.2} MB watched, {:.2} MB whole; since the start {} made to keep their stores \
                         ({} of them given a CPU side, {} MB)",
                        card[7],
                        card[8] >> 20,
                        card[9] >> 20,
                        per_frame(0) / 1e6,
                        per_frame(1),
                        per_frame(2),
                        per_frame(3),
                        per_frame(4) / 1e6,
                        per_frame(5),
                        per_frame(6) / 1e3,
                        u8::from(crate::shadow::uav_keep()),
                        uav[0] as f64 / frames / 1e6,
                        uav[1] as f64 / frames,
                        uav[2] as f64 / frames / 1e6,
                        uav[3] as f64 / frames,
                        uav[4] as f64 / frames / 1e6,
                        uav[6] as f64 / frames / 1e6,
                        uav[8] as f64 / frames / 1e6,
                        uav[10] as f64 / frames / 1e6,
                        crate::shadow::UAV_KEEP_PROMOTED[2].load(Ordering::Relaxed),
                        crate::shadow::UAV_KEEP_PROMOTED[0].load(Ordering::Relaxed),
                        crate::shadow::UAV_KEEP_PROMOTED[1].load(Ordering::Relaxed) >> 20
                    );
                }
                tracing::info!(
                    "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                     {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {submission_wait:.1} ms in synchronous GPU submission/waits; \
                     {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                     dropped {dropped:.0} without a host pipeline ({making} being made) and \
                     {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                     textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                     {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}",
                    picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                    picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                    picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                    picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                    du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                    du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                    du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                    du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                    refused = {
                        #[cfg(feature = "diagnostics")]
                        let depth_modes = format!(
                            "; depth read modes (VICTORY_DEPTH_PLANES={}): {} one-readonly passes, {} 1B strips, {} 1A bound-depth SRVs, {} depth-write-to-read steps (upper bound for Case 10)",
                            u8::from(depth_planes()),
                            DEPTH_READ_MODES[0].load(Ordering::Relaxed),
                            DEPTH_READ_MODES[1].load(Ordering::Relaxed),
                            DEPTH_READ_MODES[2].load(Ordering::Relaxed),
                            DEPTH_READ_MODES[3].load(Ordering::Relaxed),
                        );
                        #[cfg(not(feature = "diagnostics"))]
                        let depth_modes = "";
                        format!(
                            "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass{depth_modes}",
                            crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                            crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                            crate::resource::TWINS[0].load(Ordering::Relaxed),
                            crate::resource::TWINS[1].load(Ordering::Relaxed),
                            crate::resource::PLANES[1].load(Ordering::Relaxed),
                            crate::resource::PLANES[2].load(Ordering::Relaxed)
                        )
                    },
                    making = crate::pipeline::making(),
                    placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                    objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
                );
                if let Some(line) = crate::drops::line(dropped_why, frames) {
                    let without = crate::device::pipelines_without_text(
                        crate::device::pipelines_gone_without(),
                        crate::device::pipelines_stubbed(),
                    );
                    tracing::info!(
                        "{line}; {without} (the a-publier runs went without them too and dropped nothing; a draw that binds none counts as no pipeline bound)"
                    );
                }
                if let Some(line) = crate::prebuilt::drop_line(dropped_by, frames) {
                    tracing::info!("{line}");
                }
                // (Only with `VICTORY_PIPELINE_METHODS` or its trace set.)
                if let Some(line) = crate::pipeline::unwritten_line(frames) {
                    tracing::info!("{line}");
                }
                #[cfg(feature = "diagnostics")]
                {
                    let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                    tracing::info!(
                        "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                        put[0],
                        put[1],
                        put[2] / 1e6,
                        put[3]
                    );
                    traffic::line(copy_stats_frames);
                    crate::copystat::log(copy_stats_frames);
                    for (why, n) in drops.iter().take(40) {
                        tracing::info!(
                            "dropped {:.1}/frame without a host pipeline: {why}",
                            *n as f64 / frames
                        );
                    }
                }
        });
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = format!(" | VIctory {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        let mut text: Vec<u16> = caption.iter().copied().chain(text.encode_utf16()).collect();
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

#[cfg(test)]
mod present_status_tests {
    use super::{HWND, Meter};
    use windows::Win32::Foundation::{DXGI_STATUS_OCCLUDED, E_FAIL, S_OK};

    #[test]
    fn the_meter_counts_successful_presents_across_a_failure() {
        let mut meter = Meter::new();
        let hwnd = HWND::default();
        assert!(meter.record_present(hwnd, S_OK));
        assert!(!meter.record_present(hwnd, DXGI_STATUS_OCCLUDED));
        assert!(!meter.record_present(hwnd, E_FAIL));
        assert!(!meter.record_present(hwnd, E_FAIL));
        assert!(meter.record_present(hwnd, S_OK));
        assert_eq!(meter.frames, 2);
        assert_eq!(meter.last_present, S_OK);
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their states.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
    ) -> Option<bool> {
        // The present before, if its own thread has it: its back buffer goes
        // to the screen before this one is taken.
        wait_present();
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let planes = overlay.and_then(|(over, over_state)| {
            // SAFETY: a live overlay resource.
            let over_desc = unsafe { over.GetDesc() };
            Some((
                over,
                D3D12_RESOURCE_STATES(over_state as i32),
                crate::compose::view(&desc)?,
                crate::compose::view(&over_desc)?,
            ))
        });
        let format = if planes.is_some() {
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            let Some(format) = swap_format(desc.Format) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            format
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        while *PRESENT_PENDING.lock().unwrap_or_else(|e| e.into_inner()) {
            drop(presenter);
            wait_present();
            presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        }
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    drop(presenter);
                    return self.present_planes(texture, state_u32, None, frame);
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // So do the frame-interpolation swap chain's own queued presents
            // (reference preview 092d4cd4).
            if p.framegen {
                crate::framegen::wait_for_presents();
            }
            // DLSS Frame Generation is off across it (Streamline asks so).
            crate::streamline::resizing();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, p.swap_flags)
            };
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                    }
                    // Every submission was waited for: nothing reads them.
                    p.hudless = None;
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    drop(presenter);
                    return self.present_planes(texture, state_u32, None, frame);
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.keep(texture);
            let list = &copy.list;
            // The picture without the interface for frame generation
            // (`VICTORY_FG_HUDLESS`): the scene plane alone, drawn beside the
            // composite into one of two textures in turn.
            let mut hudless: Option<ID3D12Resource> = None;
            let composed = if let Some((over, over_state, base_fmt, over_fmt)) = planes {
                copy.keep(over);
                if p.composer.is_some() && p.framegen && crate::framegen::hudless_wanted() {
                    if p.hudless.is_none() {
                        p.hudless = self.hudless_targets((width, height), format);
                    }
                    if let Some(targets) = &p.hudless {
                        let target = targets[p.hudless_next].clone();
                        p.hudless_next ^= 1;
                        copy.keep(&target);
                        hudless = Some(target);
                    }
                }
                if let Some(composer) = p.composer.as_mut() {
                    let mut pre = Vec::with_capacity(4);
                    if let Some(target) = &hudless {
                        pre.push(transition(
                            target,
                            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                        ));
                    }
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    list.ResourceBarrier(&pre);
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        [(texture, base_fmt), (over, over_fmt)],
                        &back,
                        hudless.as_ref(),
                        (width, height),
                    ) {
                        copy.close();
                        drop(back);
                        drop(presenter);
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        return self.present_planes(texture, state_u32, None, frame);
                    }
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            base_format = base_fmt.0,
                            overlay_format = over_fmt.0,
                            "display output: compositing two planes (overlay active)"
                        );
                    }
                    let mut post = Vec::with_capacity(4);
                    if let Some(target) = &hudless {
                        post.push(transition(
                            target,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                        ));
                    }
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                    }
                    post.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                    list.ResourceBarrier(&post);
                    true
                } else {
                    hudless = None;
                    false
                }
            } else {
                false
            };
            if !composed {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                pre.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                list.ResourceBarrier(&pre);
                list.CopyResource(&back, texture);
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if composed {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || composed {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                None
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            // With frame generation configured for this present, the swap
            // chain's present callback puts the panel on every picture it
            // shows, generated ones too, so it is never interpolated from
            // this buffer; otherwise it goes on the buffer as before.
            // Letterbox bars (`VICTORY_FG_BARS`): the edges read back, and
            // with bars their rows kept for the generated pictures.
            let (bars_read, bars) = if p.framegen && crate::letterbox::wanted() {
                p.letterbox.record(
                    self,
                    list,
                    &back,
                    hudless.as_ref(),
                    (width, height),
                    format,
                    FINISHED.load(Ordering::Acquire),
                    frame,
                )
            } else {
                (None, None)
            };
            if let Some(kept) = &bars {
                copy.keep(&kept.buffer);
            }
            if p.framegen && crate::framegen::before_present(frame, (width, height), format, hudless.as_ref(), bars) {
                crate::framegen::set_panel(p.panel.blit(self, (width, height), format));
            } else {
                p.panel.draw(self, copy, &back, (width, height), format);
            }
            if composed {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            } else {
                let mut post = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                post.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                list.ResourceBarrier(&post);
            }
            copy.close();
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            p.letterbox.sent(bars_read, flown);
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            if present_thread() && !read_now && present_async() {
                // Its own thread presents (and paces, with frame
                // generation); this one prepares what follows meanwhile and
                // waits for it only before it sends anything to the card.
                #[cfg(feature = "diagnostics")]
                return Some(probe.is_some_and(|b| crate::capture::black(&b)));
                #[cfg(not(feature = "diagnostics"))]
                return Some(false);
            }
            let mut showing = crate::timeline::span("the host's Present");
            // DLSS Frame Generation (`VICTORY_FRAMEGEN`): the frame's
            // markers, constants and tags; nothing without it.
            let presenting = crate::streamline::present_begins(
                frame,
                crate::streamline::Planes {
                    base: (texture, state_u32),
                    overlay: overlay.filter(|_| composed),
                    size: [width, height],
                },
            );
            // (VICTORY_FSR_FG_SERIAL=present: no call on frame generation's
            // context beside it, the interpolation it runs included.)
            let status = {
                let _present = crate::spikes::timer(crate::spikes::k::HOST_PRESENT);
                crate::framegen::presenting(|| p.swap_chain.Present(p.sync_interval, p.present_flags))
            };
            crate::streamline::present_ends(presenting);
            showing.next("the frame meter");
            if status == windows::Win32::Foundation::S_OK {
                p.panel.frame(p.meter.line_due());
            }
            let presented = p.meter.record_present(p.hwnd, status);
            showing.end();
            if !presented { return None; }
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Two render targets of the swap chain's size and format for the
    /// pictures without the interface, in the all-shader-resource state;
    /// `None`, said once, if they cannot be made (frame generation goes on
    /// without one).
    fn hudless_targets(&self, (width, height): (u32, u32), format: DXGI_FORMAT) -> Option<[ID3D12Resource; 2]> {
        if HUDLESS_UNMADE.load(Ordering::Relaxed) {
            return None;
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let one = || {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation of a texture of ours.
            unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
                    None,
                    &mut made,
                )
            }
            .and_then(|()| made.ok_or_else(windows::core::Error::empty))
        };
        match one().and_then(|a| Ok([a, one()?])) {
            Ok(targets) => {
                tracing::info!(
                    width,
                    height,
                    format = format.0,
                    "frame generation: two textures made for the picture without the interface (VICTORY_FG_HUDLESS)"
                );
                Some(targets)
            }
            Err(e) => {
                // Not tried again this run.
                if !HUDLESS_UNMADE.swap(true, Ordering::Relaxed) {
                    tracing::warn!(error = %e, width, height, "frame generation: no texture for the picture without the interface; the UI is interpolated with the scenery");
                }
                None
            }
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        let card_before = self.video_memory().map(|m| m[1]);
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // VSync and variable refresh (reference preview 092d4cd4; off
            // by default: interval 0, no tearing, as before).
            let vsync = crate::switch::on("VICTORY_VSYNC");
            let vrr_requested = crate::switch::on("VICTORY_VRR") && !vsync;
            let mut tearing = windows::core::BOOL(0);
            let vrr = vrr_requested
                && factory.cast::<IDXGIFactory5>().is_ok_and(|factory| {
                    factory
                        .CheckFeatureSupport(
                            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                            (&raw mut tearing).cast(),
                            size_of_val(&tearing) as u32,
                        )
                        .is_ok()
                        && tearing.as_bool()
                });
            if vrr_requested && !vrr {
                tracing::warn!("display output: DXGI tearing support unavailable; using ordinary presentation (VICTORY_VRR)");
            }
            let swap_flags = if vrr { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) };
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_flags.0 as u32,
                ..Default::default()
            };
            // With frame generation (VICTORY_FSR_FG): AMD's frame-interpolation
            // swap chain, the same flip-model chain on the same queue, which
            // shows a generated picture between ours; an ordinary one if the
            // provider refuses it (said once).
            let interpolating = crate::framegen::swap_chain_for_hwnd(&factory, &self.queue, hwnd, &desc);
            let framegen = interpolating.is_some();
            // DLSS Frame Generation (VICTORY_FRAMEGEN): made through
            // Streamline's factory proxy on its queue proxy, so the swap
            // chain is its proxy; `None` without it.
            let proxied = if framegen { None } else { crate::streamline::swap_chain_factory(&factory) }.map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            let swap_chain = match (interpolating, proxied) {
                (Some(chain), _) => chain,
                (None, Some(Ok(chain))) => {
                    crate::streamline::swap_chain_made(true, None);
                    // Frame generation must be off across a change between
                    // windowed and full screen (Streamline's guide): the
                    // system's own Alt+Enter is not taken for this window.
                    if let Ok(parent) = chain.GetParent::<IDXGIFactory1>() {
                        let _ = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
                    }
                    chain
                }
                (None, Some(Err(e))) => {
                    crate::streamline::swap_chain_made(false, Some(&e));
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?
                }
                // (`VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame
                // generation: Streamline's proxy of it, for its present hook;
                // the swap chain itself otherwise.)
                (None, None) => crate::streamline::present_hooked(
                    factory
                        .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                        .cast::<IDXGISwapChain3>()?,
                ),
            };
            let mut present_flags = DXGI_PRESENT(0);
            if vrr {
                // DXGI allows the tearing flag only on a windowed flip chain
                // whose Alt+Enter is not the system's.
                let association = swap_chain
                    .GetParent::<IDXGIFactory1>()
                    .and_then(|parent| parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER))
                    .or_else(|_| factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
                match association {
                    Ok(()) => present_flags = DXGI_PRESENT_ALLOW_TEARING,
                    Err(error) => tracing::warn!(%error, "display output: VRR off: the system's Alt+Enter could not be turned off for the window"),
                }
            }
            let sync_interval = u32::from(vsync);
            tracing::info!(vsync, vrr, "display output: presentation (VICTORY_VSYNC, VICTORY_VRR)");
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, buffers = BUFFERS, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            if let (Some(before), Some(after)) = (card_before, self.video_memory().map(|m| m[1])) {
                SWAP_CHAIN_CARD_BYTES.store(after.saturating_sub(before), Ordering::Relaxed);
            }
            Ok(Presenter {
                swap_chain,
                sync_interval,
                present_flags,
                swap_flags,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                composer: None,
                panel: panel::Panel::new(),
                framegen,
                hudless: None,
                hudless_next: 0,
                letterbox: crate::letterbox::Watch::new(),
            })
        }
    }
}

/// The textures for the pictures without the interface could not be made.
static HUDLESS_UNMADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

/// [`legal_for`] applied to one plane (`0` depth, `1` stencil) of a texture.
/// Both planes of a depth-stencil texture honour the resource's flags
/// (`ALLOW_DEPTH_STENCIL`, `DENY_SHADER_RESOURCE`, etc.) independently.
#[inline(always)]
pub(crate) fn legal_for_plane(flags: u32, state: u32, _plane: u8) -> u32 {
    legal_for(flags, state)
}

/// [`legal_state`] applied to one plane of `texture`.
pub(crate) fn legal_state_for_plane(texture: &ID3D12Resource, state: u32, plane: u8) -> u32 {
    // SAFETY: a plain query.
    legal_for_plane(unsafe { texture.GetDesc() }.Flags.0 as u32, state, plane)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let [own, shared] = self.sample_video_memory();
        let (own, shared) = (own?, shared?);
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Sample the local and non-local segments independently for the panel.
    fn sample_video_memory(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        let groups = self.query_video_memory_groups();
        let [Some(own), Some(shared)] = groups else { return groups };
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        groups
    }

    fn query_video_memory_groups(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        [DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL].map(|segment| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: DXGI writes the result to the live structure.
            unsafe { self.adapter.as_ref()?.QueryVideoMemoryInfo(0, segment, &mut info) }.ok()?;
            Some(info)
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let [own, shared] = self.query_video_memory_groups();
        let (own, shared) = (own?, shared?);
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        // And the card's other users, from the system's counters, a moment
        // later on their thread (`crate::cardusers`).
        crate::cardusers::ask(when);
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    #[track_caller]
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_as(size, false, std::panic::Location::caller())
    }

    /// [`Host::shared_buffer`] that only lists sent from now on name (as
    /// [`Host::upload_buffer_later`]).
    #[track_caller]
    pub(crate) fn shared_buffer_later(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.shared_buffer_as(size, true, std::panic::Location::caller())
    }

    fn shared_buffer_as(&self, size: u64, later: bool, site: &'static std::panic::Location<'static>) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        match self.mapped_system_buffer(&heap, &desc, D3D12_RESOURCE_STATE_COMMON, later, true, site) {
            Ok(mapped) => {
                #[cfg(feature = "diagnostics")]
                crate::book::made(&mapped.0, || "a shared buffer".into());
                Some(mapped)
            }
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    #[track_caller]
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        let site = std::panic::Location::caller();
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    made(&self.device, b, false, true, site)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    #[track_caller]
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        self.uav_buffer_as(size, false, std::panic::Location::caller())
    }

    /// [`Host::uav_buffer`] that only lists sent from now on name (as
    /// [`Host::upload_buffer_later`]).
    #[track_caller]
    pub(crate) fn uav_buffer_later(&self, size: u64) -> Option<ID3D12Resource> {
        self.uav_buffer_as(size, true, std::panic::Location::caller())
    }

    fn uav_buffer_as(&self, size: u64, later: bool, site: &'static std::panic::Location<'static>) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = made.and_then(|()| buffer.as_ref().map_or(Ok(()), |b| self::made(&self.device, b, later, true, site)));
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

/// The stop line for a list with `done` breadcrumbs completed. Microsoft
/// documents `pLastBreadcrumbValue` as the *number* of completed ops: the
/// last one that finished is at `done - 1`, and `history[done]` is the
/// first that had not completed. The old "stopped at command {done} of
/// {count}" read as one-based numbering and was taken to name the last
/// completed command, so say both explicitly, with zero-based indices.
/// `None` when the runtime reports no such command in `history`.
fn stopped_command(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    done: u32,
    count: u32,
) -> Option<String> {
    if done >= count || done as usize >= history.len() {
        return None;
    }
    let op = history[done as usize].0;
    Some(if done == 0 {
        format!("; no command completed of {count}; the first uncompleted is command index 0 (op {op})")
    } else {
        let last = done - 1;
        let last_op = history[last as usize].0;
        format!(
            "; {done} of {count} commands completed, last at index {last} (op {last_op}); the first uncompleted is command index {done} (op {op})"
        )
    })
}

#[cfg(test)]
mod breadcrumbs {
    use super::stopped_command;
    use windows::Win32::Graphics::Direct3D12::D3D12_AUTO_BREADCRUMB_OP;

    /// The op named is the first one that had *not* completed, at a
    /// zero-based index. This holds when none ran and when the last
    /// breadcrumb is the one that stopped the list.
    #[test]
    fn the_named_op_is_the_first_command_that_had_not_completed() {
        let op = D3D12_AUTO_BREADCRUMB_OP;
        let history = [op(46), op(3), op(15), op(6)];

        assert_eq!(
            stopped_command(&history, 0, 4).as_deref(),
            Some("; no command completed of 4; the first uncompleted is command index 0 (op 46)")
        );
        assert_eq!(
            stopped_command(&history, 1, 4).as_deref(),
            Some("; 1 of 4 commands completed, last at index 0 (op 46); the first uncompleted is command index 1 (op 3)")
        );
        assert_eq!(
            stopped_command(&history, 3, 4).as_deref(),
            Some("; 3 of 4 commands completed, last at index 2 (op 15); the first uncompleted is command index 3 (op 6)")
        );

        // A finished list has no stop command; nor does a driver that
        // reports more breadcrumbs than it handed us, or u32::MAX.
        assert_eq!(stopped_command(&history, 4, 4), None);
        assert_eq!(stopped_command(&history, 4, 8), None);
        assert_eq!(stopped_command(&history, u32::MAX, 4), None);
    }
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    transition_subresource(
        resource,
        D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        before,
        after,
    )
}

/// A transition barrier for one subresource (or `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`).
pub(crate) fn transition_subresource(
    resource: &ID3D12Resource,
    subresource: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Pushes transition barriers for every subresource of `plane` (`0` depth, `1` stencil)
/// when `before != after`.
pub(crate) fn push_plane_barriers(
    out: &mut Vec<D3D12_RESOURCE_BARRIER>,
    texture: &ID3D12Resource,
    stride: u32,
    plane: u8,
    before: u32,
    after: u32,
) {
    if before == after {
        return;
    }
    let base = u32::from(plane) * stride;
    let b = D3D12_RESOURCE_STATES(before as i32);
    let a = D3D12_RESOURCE_STATES(after as i32);
    for s in 0..stride {
        out.push(transition_subresource(texture, base + s, b, a));
    }
}

/// Pushes transition barriers for a two-plane depth/stencil texture: emits a single
/// `ALL_SUBRESOURCES` barrier when both planes share the same `before` and `after`
/// states, otherwise per-plane subresource barriers only for planes that changed.
pub(crate) fn push_two_plane_barriers(
    out: &mut Vec<D3D12_RESOURCE_BARRIER>,
    texture: &ID3D12Resource,
    stride: u32,
    before: [Option<u32>; 2],
    after: [u32; 2],
) {
    if let (Some(b0), Some(b1)) = (before[0], before[1])
        && b0 == b1
        && after[0] == after[1]
    {
        if b0 != after[0] {
            out.push(transition(
                texture,
                D3D12_RESOURCE_STATES(b0 as i32),
                D3D12_RESOURCE_STATES(after[0] as i32),
            ));
        }
        return;
    }
    if let Some(b0) = before[0] {
        push_plane_barriers(out, texture, stride, 0, b0, after[0]);
    }
    if let Some(b1) = before[1] {
        push_plane_barriers(out, texture, stride, 1, b1, after[1]);
    }
}

/// A window of the given client size, owned by its own message thread.
pub(crate) fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }
}

#[cfg(test)]
mod refresh_tests;

#[cfg(test)]
mod batch;

