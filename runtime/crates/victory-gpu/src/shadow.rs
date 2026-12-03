//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    /// The CPU side's bytes: `buffer`'s mapping, or `Card::staging`'s. A
    /// card copy no shader writes (`VICTORY_CARD_READONLY_DIRECT=1`) has
    /// none: this is title memory itself until [`Shadow::promote`].
    data: std::sync::atomic::AtomicPtr<u8>,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    copied: Mutex<Copied>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// With `VICTORY_WC_NO_BACK`: ranges shaders wrote and that are not
    /// copied back ([`Shadow::card_keeps`]), title addresses: title memory
    /// there is older than the card's side for good, so a refresh that
    /// cannot tell what the CPU wrote (the memory not watched) leaves them
    /// out ([`Shadow::update`]).
    card_kept: Mutex<crate::wc::Ranges>,
    /// Our CPU work read memory the card kept for it
    /// ([`read_by_cpu`]): what shaders write is copied back from then on.
    wc_read: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// When a window was last asked for by anything but the pass over a
    /// heap's buffer views ([`beside_pass`]): that pass looks every slot's
    /// copy up again every sixteenth pass, so `used` stays new for as long as
    /// a slot's record names the memory, read or not. For the memory line
    /// (`crate::window_holds`); nothing is let go by it.
    asked_beside: AtomicU64,
    /// The pass over a heap's buffer views kept no hold of this window for a
    /// slot that shows another buffer (`VICTORY_PASS_SHOWN_ONLY`,
    /// [`Shadow::pass_unkept`]): counted when the sweep lets it go. The
    /// phase of the switch it was marked in (`crate::draw::pass_phase`; 0:
    /// not marked), so that a mark left from an earlier phase counts nothing.
    unkept: std::sync::atomic::AtomicU32,
    /// With `VICTORY_WINDOW_HOLDS=1`: the holds of this copy by lists' root
    /// views (`crate::draw::RootSlots`), by the list's state: open, closed
    /// and not sent, sent and not reset since.
    root_holds: [std::sync::atomic::AtomicU32; 3],
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// How often a list was recorded with shaders that write it
    /// ([`Shadow::gpu_writes`], whatever becomes of the write: in place and
    /// kept on the card too), while dispatches leave indirect batches open
    /// (`VICTORY_INDIRECT_BATCH=2`).
    write_asks: AtomicU64,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// The view heap shows unordered access views of it (`crate::draw`'s
    /// pass over the heap's buffer views): shaders may write it through
    /// views picked by index, which nobody declares ([`Shadow::shown_unordered`]).
    uav_shown: std::sync::atomic::AtomicBool,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// A window with one side, made while [`windows_ordered`] is on: itself,
    /// for the queue of windows with bytes to send ([`ORDERED_DIRTY`]).
    /// Empty for every other copy, and with the switch off.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// Such a window whose bytes go up in the order of the submissions from
    /// here on ([`windows_ordered`]); never taken back.
    ordered: std::sync::atomic::AtomicBool,
    /// The submission that last brought it up to date, and the one before
    /// that ([`PREPARED`]'s numbers; kept for such windows only).
    read_by: [AtomicU64; 2],
    /// Offsets of an ordered window that go up with the next submission,
    /// and whether it is in [`ORDERED_DIRTY`] for them.
    own_dirty: Mutex<Vec<(usize, usize)>>,
    own_queued: std::sync::atomic::AtomicBool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    /// A copy in place's number, never given twice ([`PLACED`] names it by
    /// this, not by its address, which a later copy may get); 0 for others.
    serial: u64,
    /// Let go of by the sweep ([`let_go_idle`]): its bytes are in
    /// [`SWEPT_UNRELEASED`] until it is dropped.
    swept: std::sync::atomic::AtomicBool,
    /// Diagnostics, with `VICTORY_STALE_DRAWS=1`: the frame in which the
    /// copy last took bytes from title memory (0: not since the switch
    /// looked).
    #[cfg(feature = "diagnostics")]
    took_frame: AtomicU64,
}

struct Copied {
    /// Per page of title memory from the copy's start: the write-watch
    /// asking after which it was last copied (0: never).
    pages: Vec<u64>,
    /// The latest and largest whole ranges and their asking numbers.
    /// A partial page is not represented in `pages`.
    ranges: [(usize, usize, u64); 2],
    /// Only for a window that takes part in [`windows_ordered`] (empty for
    /// every other copy): per page, the asking after which a part of it was
    /// first taken while `pages` had none (0: none). With three or more
    /// ranges inside one page `ranges` forgets the earlier ones, and a
    /// rewrite of one of them would read as a first take.
    parts: Vec<u64>,
}

impl Copied {
    fn ranged(&self, from: usize, to: usize) -> u64 {
        self.ranges.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission. Not made for a copy no
    /// shader was declared to write, with `VICTORY_CARD_READONLY_DIRECT=1`,
    /// until one is ([`Shadow::promote`]).
    staging: std::sync::OnceLock<ID3D12Resource>,
    /// Held shared by a refresh of a copy without its CPU side
    /// ([`Shadow::copy`]), alone while that side is made.
    promoting: RwLock<()>,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The copy itself, for [`DIRTY_CARDS`]: set where it goes into
    /// [`CARDED`].
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, 512)
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    // (`VICTORY_CARD_LIMITS_FOLLOW=1`: made again when the budget moved by
    // 256 MB or more, looked at once a second at most.)
    static FOLLOWED: Mutex<Option<(u64, u64, (u64, u64))>> = Mutex::new(None);
    if limits_follow() {
        let now = crate::host::coarse_ms();
        let mut followed = FOLLOWED.lock().unwrap_or_else(|e| e.into_inner());
        match *followed {
            Some((at, budget, limits)) if now < at + 1000 || budget == 0 => return limits,
            Some((_, budget, limits)) => {
                let current = crate::host::host().and_then(|h| h.video_memory()).map_or(0, |[b, ..]| b);
                if !budget_moved(budget, current) {
                    *followed = Some((now, budget, limits));
                    return limits;
                }
                let made = card_limits_for(Some(current));
                tracing::info!(
                    from_mb = budget >> 20,
                    to_mb = current >> 20,
                    card_buffers_min_kb = made.0 >> 10,
                    card_buffers_max_mb = made.1 >> 20,
                    "card buffer limits follow the budget (VICTORY_CARD_LIMITS_FOLLOW); copies on the card stay"
                );
                *followed = Some((now, current, made));
                return made;
            }
            None => {
                let current = crate::host::host().and_then(|h| h.video_memory()).map_or(0, |[b, ..]| b);
                let made = card_limits_for((current > 0).then_some(current));
                *followed = Some((now, current, made));
                return made;
            }
        }
    }
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let made = card_limits_for(vram_budget);
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = made.0 >> 10,
            card_buffers_max_mb = made.1 >> 20,
            "card buffer limits"
        );
        made
    })
}

/// Whether the card buffer limits follow the budget
/// (`VICTORY_CARD_LIMITS_FOLLOW=1`; off unless set): they were read once,
/// from the first budget seen (15,419 MB at the owner's start, 12,992 MB
/// after the first world frame: 4 MiB and 2,048 MB for the run where the
/// budget it had gives 16 MiB and 512 MB).
fn limits_follow() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_LIMITS_FOLLOW").is_some_and(|v| v == "1"))
}

/// Whether a budget that was `then` and is `now` moved enough (256 MB) to
/// make the limits again.
fn budget_moved(then: u64, now: u64) -> bool {
    now > 0 && then.abs_diff(now) >= 256 << 20
}

/// The limits for a budget, with the switches.
fn card_limits_for(vram_budget: Option<u64>) -> (u64, u64) {
    {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        (min_bytes, max_bytes)
    }
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed).saturating_sub(bvh);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory put into their `dirty` since it was last
/// taken: each when its `touched` went from false to true
/// ([`Shadow::card_changed_runs`]), whatever the switch says, so that the
/// queue is whole whenever [`card_dirty_queue`] is on.
static DIRTY_CARDS: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Whether [`card_dirty`] takes the copies of [`DIRTY_CARDS`] alone instead
/// of looking at every copy of [`CARDED`] (`VICTORY_CARD_DIRTY_QUEUE=0`:
/// every one, as before). The run of 2026-11-29 00:35 had some 3,400 copies
/// in the card's memory, looked at on each of 13 submissions a frame for the
/// few hundred that changed; the A/B run of 01:27 took 3.2 ms of the
/// submitting thread down to 2.2 with the queue (some 9 copies a call).
fn card_dirty_queue() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_CARD_DIRTY_QUEUE") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_DIRTY_QUEUE").is_none_or(|v| v != "0"))
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Bytes of buffer copies in the card's memory and in windows (for the
/// memory pressure log, [`crate::residency`]).
pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: a
/// record for each 64 KiB piece, its hash and its 4 KiB parts' hashes
/// (`crate::host::CARD_HASH_STRIDE`; a copy that does not start on a piece
/// boundary has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * crate::host::CARD_HASH_STRIDE
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
/// `VICTORY_CARD_READONLY_DIRECT=1` (1B of
/// `docs/memory-and-remap-review.md`; off by default): a title buffer's
/// copy in the card's memory gets no CPU side (`Card::staging`, as many
/// bytes of the PC's memory as the copy) until a shader is declared to
/// write it. Its sends read the pages written since from title memory
/// (`host::send`, through the kernel's copy: a page not there reads as
/// zeros, as a refresh's). Needs `VICTORY_SEND_OWN` (on by default) and not
/// `VICTORY_SEND_CHANGED` (which compares with the CPU side), nor the
/// upload checks (`VICTORY_UPCHECK`).
fn readonly_direct() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_READONLY_DIRECT").is_some_and(|v| v == "1")
            && std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0")
            && !send_changed()
            && !crate::host::upcheck::on()
    })
}

/// Card copies without a CPU side (`VICTORY_CARD_READONLY_DIRECT`) alive
/// and their bytes; given one since the start and its bytes; bytes sent
/// from title memory itself since the start.
pub(crate) static DIRECT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`DIRECT`], for the memory lines.
pub(crate) fn direct_counts() -> [u64; 5] {
    std::array::from_fn(|i| DIRECT[i].load(Ordering::Relaxed))
}

fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    // Cut from a block where it is small: a committed one takes 256 KiB of
    // the card at least (`crate::pool::card_buffer_blocks`).
    let buffer = crate::pool::card_buffer(&host.device, size).or_else(|| host.uav_buffer(size));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
///
/// `auto` (VictoryX, the launcher's low-RAM tier): no number of its own; a
/// window goes there while the card's policy (`crate::vram::helper_fits`)
/// says it fits under the line with room to spare, so the card's headroom
/// is what the windows may take, and textures keep theirs. Past that, and
/// whenever the card is tight, new windows stay in the PC's memory as
/// before. Every window there is RAM the process does not hold.
fn window_mapped_most() -> u64 {
    window_mapped_mode().0
}

/// [`window_mapped_most`], and whether the card's policy decides (`auto`).
fn window_mapped_mode() -> (u64, bool) {
    static MOST: std::sync::OnceLock<(u64, bool)> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| parse_windows_bar(std::env::var("VICTORY_WINDOWS_BAR_MB").ok().as_deref()))
}

/// `VICTORY_WINDOWS_BAR_MB`: a number of MiB, or `auto`.
fn parse_windows_bar(value: Option<&str>) -> (u64, bool) {
    match value.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("auto") => (u64::MAX, true),
        Some(v) => (v.parse::<u64>().unwrap_or(0).saturating_mul(1 << 20), false),
        None => (0, false),
    }
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if window_mapped_mode().1 {
        if !host.mapped_card_memory() || !crate::vram::helper_fits(host.video_memory(), size) {
            return None;
        }
    } else if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed).saturating_add(size) > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed) % 4096 == 4095 {
        tracing::info!(
            queued = CARD_QUEUE[0].load(Ordering::Relaxed),
            queue_calls = CARD_QUEUE[1].load(Ordering::Relaxed),
            scanned = CARD_QUEUE[2].load(Ordering::Relaxed),
            refreshes_merged = crate::host::REFRESHES_MERGED.load(Ordering::Relaxed),
            known_fast = crate::watch::KNOWN_FAST[0].load(Ordering::Relaxed),
            known_fell_back = crate::watch::KNOWN_FAST[1].load(Ordering::Relaxed),
            known_disagreed = crate::watch::KNOWN_FAST[2].load(Ordering::Relaxed),
            "copies in the card's memory looked at for changes since the start (VICTORY_CARD_DIRTY_QUEUE): taken from the queue, calls with it, looked at one by one without it; refreshes recorded into one before them (VICTORY_MERGE_REFRESHES); nothing-new answers from the chunks, fallen back to the notes, disagreeing (VICTORY_KNOWN_FAST)"
        );
    }
    let mut out = Vec::new();
    // Windows whose bytes go up in order (`VICTORY_WINDOWS_ORDERED`): no
    // card side of their own, nothing a merge needs noted.
    if windows_ordered() {
        ordered_dirty(&mut out);
    }
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    // A copy whose `touched` was set: its ranges taken, under its lock.
    let take = |shadow: &Shadow| {
        shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = joined(std::mem::take(&mut *dirty));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default()
    };
    if card_dirty_queue() {
        // Those queued since the last call (a copy queued twice, or taken by
        // a look at all of them meanwhile, finds `touched` false). Each is
        // queued again when touched after this.
        let queued = std::mem::take(&mut *DIRTY_CARDS.lock().unwrap_or_else(|e| e.into_inner()));
        CARD_QUEUE[0].fetch_add(queued.len() as u64, Ordering::Relaxed);
        for shadow in queued.iter().filter_map(std::sync::Weak::upgrade) {
            let ranges = take(&shadow);
            if !ranges.is_empty() {
                out.push((shadow, ranges));
            }
        }
        // Copies gone are let go of now and then.
        if CARD_QUEUE[1].fetch_add(1, Ordering::Relaxed) % 512 == 0 {
            CARDED.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.strong_count() > 0);
        }
        return out;
    }
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    // All of them are looked at: the queue is of no use to this call.
    DIRTY_CARDS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    CARD_QUEUE[2].fetch_add(carded.len() as u64, Ordering::Relaxed);
    carded.retain(|weak| {
        let Some(shadow) = weak.upgrade() else {
            return false;
        };
        let ranges = take(&shadow);
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
        true
    });
    out
}

/// Since the start: copies taken from [`DIRTY_CARDS`], calls of
/// [`card_dirty`] with the queue, copies looked at without it.
pub(crate) static CARD_QUEUE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(loose_write().values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).pages.clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.twin().add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Our CPU work read title memory `[from, to)`, which the card keeps for a
/// copy (`VICTORY_WC_NO_BACK`, [`crate::wc::cpu_read`]): it read older bytes
/// than the card holds. Such copies copy back what shaders write from now
/// on (what the card kept before stays older in title memory), and their
/// ranges are not looked for again.
pub(crate) fn read_by_cpu(from: usize, to: usize) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    for shadow in carded_copies() {
        let (start, end) = shadow.title_range();
        if from >= end || to <= start || !shadow.card_kept_in(from, to) {
            continue;
        }
        let kept: Vec<(usize, usize)> = shadow.card_kept.lock().unwrap_or_else(|e| e.into_inner()).iter().collect();
        if !shadow.wc_read.swap(true, Ordering::Relaxed) {
            let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if said <= 16 || said.is_power_of_two() {
                tracing::warn!(
                    said,
                    copy = shadow.id,
                    copy_start = format_args!("{start:#x}"),
                    copy_bytes = shadow.len,
                    read = format_args!("{from:#x}..{to:#x}"),
                    kept_bytes = kept.iter().map(|(a, b)| b - a).sum::<usize>(),
                    "our CPU work read write-combined title memory whose shader writes the card kept: it read older bytes; \
                     the copy copies back from now on (VICTORY_WC_NO_BACK)"
                );
            }
        }
        for (a, b) in kept {
            crate::wc::unkept(a, b);
        }
    }
    // (Memory of a copy no longer kept: not looked for again.)
    crate::wc::unkept(from, to);
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64, fence: u64) {
    PREPARED.store(number, Ordering::Relaxed);
    FENCE_BEFORE[number as usize % FENCE_BEFORE.len()].store(fence, Ordering::Relaxed);
}

/// The host fence's value when each of the last submissions began to be
/// prepared, by its number: every submission before it had signalled its
/// own by then, so the one before has run on the card once the fence has
/// reached this.
static FENCE_BEFORE: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];

/// Whether submission `reader` may still be running on the card while
/// submission `now` is prepared: `completed` is the fence's value. One so
/// far back that its entry is gone has run.
fn in_flight(reader: u64, now: u64, completed: u64, before: &[AtomicU64]) -> bool {
    reader != 0
        && reader < now
        && now - reader < before.len() as u64
        && completed < before[(reader + 1) as usize % before.len()].load(Ordering::Relaxed)
}

/// Whether a window of title memory with one side goes over to sends in
/// the order of the submissions once it is found rewritten under a reader
/// (`VICTORY_WINDOWS_ORDERED=1`; off by default).
///
/// A window with one side, in the PC's memory or in card memory the CPU
/// maps, is what the card reads while our refreshes write it
/// ([`card_all`] says the same of small buffer copies): a refresh for the
/// submission being prepared puts the title's newer bytes under the draws
/// of submissions still on the card, which were recorded for the older
/// ones. On the console the card reads title memory at once; here it is up
/// to two frames behind (the relay), more when frames are slow.
///
/// With the switch, a refresh that finds pages of such a window taken
/// before and written since, while a submission that brought the window up
/// to date before may still be on the card ([`in_flight`]), makes the
/// window ordered: from then on its refreshes copy nothing; the ranges are
/// noted ([`Shadow::own_changed`]) and go up with the submission's own
/// sends (`crate::host::send`, read from title memory into the
/// submission's memory when the sends are taken, copied into the window by
/// the card ahead of the submission's lists). Submissions before it read
/// what they were prepared with. No second side is made: nothing is kept
/// beyond the sends' memory, which is the submissions' own already.
///
/// A window ordered is never taken back: direct writes would be overtaken
/// by copies still queued. Under `VICTORY_AB` (diagnostics builds) the
/// switch alternates all the same ([`ordering_now`]): in its off phases no
/// window is made ordered, and a rewrite under a reader is only counted;
/// windows made ordered in an on phase stay so. Needs the copies in the
/// card's memory ([`cards`]), `VICTORY_SEND_OWN` (on by default) and not
/// the upload checks.
pub(crate) fn windows_ordered() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_WINDOWS_ORDERED").is_some_and(|v| v == "1") || ordering_alternates())
            && cards()
            && crate::host::sends_own()
            && !crate::host::upcheck::on()
    })
}

/// Whether `VICTORY_AB` names `VICTORY_WINDOWS_ORDERED` (diagnostics builds).
fn ordering_alternates() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::ab::bit("VICTORY_WINDOWS_ORDERED").is_some()
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
    {
        false
    }
}

/// Whether a rewrite found under a reader makes its window ordered now:
/// always with [`windows_ordered`], but for the off phases of `VICTORY_AB`.
fn ordering_now() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    if let Some(on) = crate::ab::pick("VICTORY_WINDOWS_ORDERED") {
        return on;
    }
    true
}

/// Ordered windows with ranges to send ([`Shadow::own_changed`]).
static ORDERED_DIRTY: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// [`windows_ordered`], since the start:
/// 0, 1: windows made ordered and their bytes;
/// 2: refreshes of a window with one side that found pages rewritten while
///    a reader was in flight and sent them in order (each such refresh,
///    also of a window ordered already);
/// 3, 4: ranges and bytes sent in order;
/// 5: the same refreshes with no reader in flight (direct writes, as
///    before);
/// 6, 7: ranges and bytes of ordered windows written directly because a
///    submission's sends had no memory ([`Shadow::ordered_put`]);
/// 8: refreshes that found a rewrite under a reader of a window not
///    ordered while `VICTORY_AB` had the switch off (counted only);
/// 9, 10: runs and bytes the title changed under shaders' writes of an
///    ordered window, put in directly (`merge_under_writes`).
pub(crate) static ORDERED: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Ordered windows alive now and their bytes, and the most bytes there
/// have been ([`windows_ordered`]). A window is ordered at most once and
/// stays so until it is dropped: their number is bounded by the windows
/// with one side alive.
pub(crate) static ORDERED_NOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`ORDERED`], for the log.
pub(crate) fn ordered_counts() -> [u64; 11] {
    std::array::from_fn(|i| ORDERED[i].load(Ordering::Relaxed))
}

/// [`ORDERED_NOW`], for the log.
pub(crate) fn ordered_now() -> [u64; 3] {
    std::array::from_fn(|i| ORDERED_NOW[i].load(Ordering::Relaxed))
}

/// A window just made takes part in [`windows_ordered`] if it has one side
/// of ours.
fn ordered_candidate(shadow: &Arc<Shadow>) {
    if windows_ordered() && shadow.window && shadow.card.is_none() && shadow.place.is_none() {
        let _ = shadow.me.set(Arc::downgrade(shadow));
    }
}

/// The ordered windows' ranges to send, taken ([`card_dirty`]).
fn ordered_dirty(out: &mut Vec<(Arc<Shadow>, Vec<(usize, usize)>)>) {
    let queued = std::mem::take(&mut *ORDERED_DIRTY.lock().unwrap_or_else(|e| e.into_inner()));
    for shadow in queued.iter().filter_map(std::sync::Weak::upgrade) {
        // (Cleared first: a range noted after the take queues it again.)
        shadow.own_queued.store(false, Ordering::Release);
        let ranges = joined(std::mem::take(&mut *shadow.own_dirty.lock().unwrap_or_else(|e| e.into_inner())));
        if !ranges.is_empty() {
            ORDERED[3].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            ORDERED[4].fetch_add(ranges.iter().map(|r| (r.1 - r.0) as u64).sum(), Ordering::Relaxed);
            out.push((shadow, ranges));
        }
    }
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Bytes of snapshot buffers ("before" twins of copies in the PC's memory)
/// held by copies now, out of the pool.
static BEFORE_HELD: AtomicU64 = AtomicU64::new(0);

/// The bytes the pool keeps beside its largest buffer
/// (`VICTORY_SNAPSHOT_POOL_MB`, 128 unless set; it was 512, and the
/// launcher's low-RAM tier set 128: the memory savings plan, WP2). The largest is always kept: the big heap's snapshot, taken
/// every submission. What else is kept is touched memory of the process
/// that only saves page faults when a snapshot of about its size comes.
fn snapshot_pool_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_SNAPSHOT_POOL_MB").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(128) << 20
    })
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to
/// [`snapshot_pool_most`] bytes in all.
fn give_back(v: Vec<u8>) {
    let kept_most = snapshot_pool_most();
    let _ = BEFORE_HELD.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some(b.saturating_sub(v.capacity() as u64)));
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > kept_most {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept);
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

#[cfg(test)]
mod difference_tests {
    use super::{first_difference, last_difference};

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<WideJobs>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    started: std::sync::atomic::AtomicUsize,
}

#[derive(Default)]
struct WideJobs {
    foreground: std::collections::VecDeque<Job>,
    // Only the pool's top-level loops may pick these up. A refresh can call
    // wide_each itself, and that nested call must not reenter its own wave.
    background: std::collections::VecDeque<(u64, Job)>,
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`].
fn wide_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6)
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(WideJobs::default()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        started: std::sync::atomic::AtomicUsize::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let started = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let workers = WORKERS.get().expect("made above");
                loop {
                    let job = {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.foreground.pop_front().or_else(|| jobs.background.pop_front().map(|(_, job)| job)) {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break job;
                            }
                            jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                }
            });
            if started.is_ok() {
                workers.started.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.foreground.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    workers.more.notify_all();
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).foreground.pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Unstarted dispatches can be discarded once their shared work is done.
pub(crate) struct WideDispatch(u64);

impl Drop for WideDispatch {
    fn drop(&mut self) {
        let workers = workers();
        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let before = jobs.background.len();
        jobs.background.retain(|(id, _)| *id != self.0);
        workers.there.fetch_sub(before - jobs.background.len(), Ordering::AcqRel);
    }
}

/// Starts a bounded group of dispatches on the existing helpers. The
/// caller helps with the work and keeps its own completion condition.
pub(crate) fn wide_start(most: usize, work: impl Fn() + Send + Sync + 'static) -> WideDispatch {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let workers = workers();
    let n = most.min(workers.started.load(Ordering::Relaxed));
    let work = Arc::new(work);
    {
        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        workers.there.fetch_add(n, Ordering::AcqRel);
        jobs.background.extend((0..n).map(|_| {
            let work = work.clone();
            (id, Box::new(move || work()) as Job)
        }));
    }
    workers.more.notify_all();
    WideDispatch(id)
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.twin() as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the
/// stale ones, 2 waiting for the locks, 3 the pages compared (the wall
/// time), 4 noting the runs; summed over threads: 5 reading title memory,
/// 6 comparing and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`] and [`UNDER_NS`]' time (0-4), as they are (for
/// `crate::xfer`, before their line takes them).
pub(crate) fn merged_peek() -> ([u64; 3], u64) {
    (MERGED.each_ref().map(|m| m.load(Ordering::Relaxed)), UNDER_NS[..5].iter().map(|n| n.load(Ordering::Relaxed)).sum())
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Whether a copy in the card's memory that the view heap shows unordered
/// access views of keeps what shaders store in it: a refresh then sends up
/// only the dwords title memory changed ([`Shadow::keep_stores`]), not whole
/// pages, so what a shader wrote through a view picked by index (declared
/// by nobody, `crate::picked`) is not replaced by title memory's older bytes
/// when the title writes beside it (`VICTORY_UAV_KEEP=1`; off by default:
/// it narrows the mechanism of [`send_changed`], whose run tile1-0 is
/// unexplained). Copies in the PC's memory are not helped: there the CPU's
/// side is what the shaders write.
/// `VICTORY_AB` (diagnostics builds) can turn it while the title runs, for
/// copies the heap pass first finds after the turn (a copy once made to keep
/// its stores keeps them).
pub(crate) fn uav_keep() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_UAV_KEEP")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UAV_KEEP").is_some_and(|v| v == "1"))
}

/// Since the last line: of copies the view heap shows unordered views of
/// ([`Shadow::shown_unordered`]), bytes refreshes took into them and the
/// refreshes, by path (guarded blocks, watched pages, whole), for copies in
/// the card's memory (0-5) and in the PC's (6-11).
pub(crate) static UAV_REFRESHED: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// Since the start, with [`uav_keep`]: copies without a CPU side given one
/// (`VICTORY_CARD_READONLY_DIRECT`) and their bytes; copies made to keep
/// what shaders store.
pub(crate) static UAV_KEEP_PROMOTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// `VICTORY_REFRESH_AVX2=1` (off by default): the refresh compares
/// ([`Shadow::take`] and [`put_changed`]) use [`word_runs`] (AVX2 where it
/// can) instead of [`dword_runs`] with no gap. The same runs: a difference
/// of bytes is the same either way round, and `word_runs_are_the_dword_runs`
/// holds them equal. From SeggsHaver/VictorEZ 3aa76c9.
fn refresh_avx2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_REFRESH_AVX2").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_REFRESH_AVX2=1: refresh compares the fast way");
        }
        on
    })
}

/// The runs of whole dwords where `a` and `b` differ, as [`dword_runs`] with
/// no gap; with [`refresh_avx2`], by [`word_runs`].
fn refresh_runs(at: usize, a: &[u8], b: &[u8]) -> Vec<(usize, usize)> {
    if refresh_avx2() { word_runs(at, a, b) } else { dword_runs(at, a, b, 0) }
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: the runs
/// are found first and copied one by one afterwards, as before). The same
/// bytes end up there: the words of a block that do not differ are equal.
/// In session play-1125-1724 a frame had 190,000 runs in 400 pages, each
/// a copy of a few bytes of its own.
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            let at = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(at).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(at).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(at).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    // (`VICTORY_TAKE_ONCE`: marked before, stamped after.)
    let writing = crate::take_once::writing(crate::writes::Writer::Back, at, title.len());
    let put = put_changed_bytes(at, title, merged);
    drop(writing);
    // The bytes are in: told with the other addresses of their pages.
    crate::watch::landed_direct(at, title.len());
    put
}

/// [`put_changed`]'s writing.
fn put_changed_bytes(at: usize, title: &[u8], merged: &[u8]) -> usize {
    // (`VICTORY_EXACT_BACK=0` puts the whole stretch.)
    if exact_back() {
        crate::writes::note_changed(crate::writes::Writer::Back, at, title, merged);
    } else {
        crate::writes::note(crate::writes::Writer::Back, at, merged.len());
    }
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = refresh_runs(at, title, merged);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PAGE, PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs, word_runs_put};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            // Sparse words, dense stretches, single bytes of words.
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            // At most this many runs of more than 256 bytes (the page's
            // copies of their own, `merge_page_under_writes`).
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        crate::prebuild_v2::on_shadow_retired(self.id);
        if let Some((heap, _)) = &self.place {
            // The retirement audit: the heap goes with this, its last
            // holder, under a buffer something else still holds (F4b).
            if crate::host::audit::on() && crate::host::references(heap) == 1 {
                crate::host::audit::outlived(crate::host::audit::HEAP, || crate::host::references(&self.buffer));
            }
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if *self.ordered.get_mut() {
            ORDERED_NOW[0].fetch_sub(1, Ordering::Relaxed);
            ORDERED_NOW[1].fetch_sub(self.len, Ordering::Relaxed);
        }
        if *self.swept.get_mut() {
            SWEPT_UNRELEASED.fetch_sub(self.len, Ordering::Relaxed);
        }
        // What the card kept (`VICTORY_WC_NO_BACK`) goes with it: title memory
        // there is older, and the next copy is made from it.
        let kept = self.card_kept.get_mut().unwrap_or_else(|e| e.into_inner());
        if !kept.is_empty() {
            crate::wc::gone(kept.bytes() as u64);
            for (from, to) in kept.iter() {
                crate::wc::unkept(from, to);
            }
        }
        if let Some(v) = self.before.get_mut().unwrap_or_else(|e| e.into_inner()).as_ref() {
            let n = v.capacity() as u64;
            let _ = BEFORE_HELD.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |b| Some(b.saturating_sub(n)));
        }
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        // A window in the PC's memory alone, whose buffer nothing else holds
        // (no descriptor slot shows it): put aside to be made again from
        // ([`spare_put`]). Dropped when it would be released, so no list
        // that can still run names it.
        if window && reuse_most() != 0 && !self.mapped && self.card.is_none() && crate::host::references(&self.buffer) == 1 {
            let data = *self.data.get_mut();
            spare_put(&self.buffer, data, self.len);
        }
        if let Some(card) = &mut self.card {
            if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
                if card.staging.get().is_none() {
                    DIRECT[0].fetch_sub(1, Ordering::Relaxed);
                    DIRECT[1].fetch_sub(card.size, Ordering::Relaxed);
                }
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    stale_pages_of(base, copied, a, e, written)
}

/// How a refresh takes guarded view memory the copy held before
/// (`VICTORY_GUARD_DIFF`). The guards know a written 64 KiB block, not the
/// 4 KiB pages written in it: the whole block was copied, and with a copy in
/// the card's memory sent up whole (31-33 MB a frame, 13-15 ms of threads'
/// time, run 2026-11-27 19:48).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GuardDiff {
    /// `0`: copied whole, as before.
    Off,
    /// `1`: each 4 KiB part compared with the copy, and only one that
    /// differs written ([`Shadow::take_diff`]). The copy ends with the same
    /// bytes as a whole copy gives it, and a copy in the card's memory is
    /// still sent up whole: nothing the card or the title sees changes,
    /// only the CPU's writes. Only where the copy is in the PC's own cached
    /// memory ([`diff_reads_cheaply`]); windows in the card's memory the CPU
    /// maps are written whole.
    Diff,
    /// `audit`: compared and counted, copied whole as before (an A/B of the
    /// time, with the counts of `1`).
    Audit,
    /// `2`: as `1`, and of a copy in the card's memory only the parts that
    /// differ are sent up, as `VICTORY_SEND_CHANGED` sends dwords. Its
    /// caveat too: a shader that wrote the card's side through a view
    /// nobody declared keeps its bytes there where the title's did not
    /// change, where a whole send put the title's back. (A copy whose
    /// shaders are seen storing so already sends only changes.)
    Card,
}

pub(crate) fn guard_diff() -> GuardDiff {
    static MODE: std::sync::OnceLock<GuardDiff> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_guard_diff(std::env::var("VICTORY_GUARD_DIFF").ok().as_deref()))
}

fn parse_guard_diff(value: Option<&str>) -> GuardDiff {
    match value.map(str::trim) {
        Some("0" | "off") => GuardDiff::Off,
        Some("audit") => GuardDiff::Audit,
        Some("2" | "card") => GuardDiff::Card,
        Some("1" | "on") => GuardDiff::Diff,
        // Off by default: in the owner's run of 2026-11-27 20:37 the guarded
        // refresh cost 3-4 times more per MB with the diff on (81-90 ms of
        // threads' time against 9-27 before), for 5.5 of 7 MB a frame
        // found the same. On again with `1` for an A/B.
        _ => GuardDiff::Off,
    }
}

/// Of [`Shadow::take_diff`]: bytes compared, those the same, bytes written,
/// parts written; with `2`, bytes not sent up; bytes of copies in mapped
/// card memory written whole instead ([`diff_reads_cheaply`]).
static GUARD_DIFF: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether a copy's CPU side may be read for a compare: our copies are in
/// the PC's memory, cached (`D3D12_CPU_PAGE_PROPERTY_WRITE_BACK`,
/// `Host::shared_buffer`), except windows in the card's memory the CPU maps
/// through the bus (`D3D12_HEAP_TYPE_GPU_UPLOAD`, `mapped`), which it may
/// write well (write-combined) and read only slowly (uncached, over PCIe).
/// See `memprobe::copy_and_diff_by_memory_kind`.
pub(crate) fn diff_reads_cheaply(mapped: bool) -> bool {
    !mapped
}

/// For the `crate::xfer` line.
pub(crate) fn guard_diff_line(frames: f64) {
    let g: Vec<u64> = GUARD_DIFF.iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    if g[0] == 0 && g[5] == 0 {
        return;
    }
    let mb = |b: u64| b as f64 / 1e6 / frames;
    tracing::info!(
        "xfer: guarded blocks taken again, compared by 4 KiB (VICTORY_GUARD_DIFF={}): {:.2} MB a frame compared, {:.2} MB the same as the \
         copy held, {:.2} MB written in {:.0} parts; {:.2} MB of windows in mapped card memory written whole (not read){}",
        match guard_diff() {
            GuardDiff::Off => "0",
            GuardDiff::Diff => "1",
            GuardDiff::Audit => "audit",
            GuardDiff::Card => "2",
        },
        mb(g[0]),
        mb(g[1]),
        mb(g[2]),
        g[3] as f64 / frames,
        mb(g[5]),
        if guard_diff() == GuardDiff::Card { format!(", {:.2} MB not sent up to the card", mb(g[4])) } else { String::new() },
    );
}

/// The 4 KiB parts (of title memory, from `at` on) where `title` and `held`
/// differ, as offsets `[from, to)` into them, joined where they touch.
pub(crate) fn differing_parts(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    let n = title.len().min(held.len());
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut a = 0;
    while a < n {
        let b = ((((at + a) / KERNEL_PAGE) + 1) * KERNEL_PAGE - at).min(n);
        if title[a..b] != held[a..b] {
            match out.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => out.push((a, b)),
            }
        }
        a = b;
    }
    out
}

/// How [`Shadow::merge_under_writes`] compares a stale page
/// (`VICTORY_UNDER_PARTS`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum UnderParts {
    /// `0`: the whole 64 KiB page, as before.
    Off,
    /// `1`: of a page the copy took before, only the 4 KiB
    /// parts the write watch says were written since, as the refresh takes
    /// them (`Shadow::copy_stale`, `VICTORY_PAGE_PARTS`). The parts not
    /// named hold what the copy took, and the title has not written them
    /// since: the compare would find nothing there. A page never taken, and
    /// view memory (the guards know 64 KiB blocks), is compared whole.
    On,
    /// `audit` (the default, until a run shows no miss): the whole page,
    /// as before, and every changed run outside the named parts counted and
    /// said (a miss the narrowed compare would make).
    Audit,
}

pub(crate) fn under_parts() -> UnderParts {
    static MODE: std::sync::OnceLock<UnderParts> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_under_parts(std::env::var("VICTORY_UNDER_PARTS").ok().as_deref()))
}

fn parse_under_parts(value: Option<&str>) -> UnderParts {
    match value.map(str::trim) {
        Some("0" | "off") => UnderParts::Off,
        Some("1" | "on") => UnderParts::On,
        _ => UnderParts::Audit,
    }
}

/// Of the stale pages compared under flights' writes: pages, their bytes,
/// the bytes of the parts named; with `audit`, pages and bytes changed
/// outside them, times said.
static UNDER_PARTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// For the verbose `crate::xfer` lines.
pub(crate) fn under_parts_line(frames: f64) {
    let u: Vec<u64> = UNDER_PARTS[..5].iter().map(|n| n.swap(0, Ordering::Relaxed)).collect();
    if u[0] == 0 {
        return;
    }
    tracing::info!(
        "xfer: title bytes under flights' writes (VICTORY_UNDER_PARTS={}): {:.1} pages a frame, {:.2} MB of them, {:.2} MB in the parts \
         the write watch named{}",
        match under_parts() {
            UnderParts::Off => "0",
            UnderParts::On => "1",
            UnderParts::Audit => "audit",
        },
        u[0] as f64 / frames,
        u[1] as f64 / 1e6 / frames,
        u[2] as f64 / 1e6 / frames,
        if under_parts() == UnderParts::Audit {
            format!("; audit since the line before: {} pages changed outside them, {} bytes (the narrowed compare needs 0)", u[3], u[4])
        } else {
            String::new()
        },
    );
}

/// `[lo, hi)` (inside the page at `page_at`) cut to the 4 KiB parts in
/// `mask` (a bit each), joined where they touch.
fn part_spans(page_at: usize, lo: usize, hi: usize, mask: u16) -> Vec<(usize, usize)> {
    if mask == u16::MAX {
        return vec![(lo, hi)];
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    for k in (0..PAGE / KERNEL_PAGE).filter(|k| mask >> k & 1 != 0) {
        let (a, b) = ((page_at + k * KERNEL_PAGE).max(lo), (page_at + (k + 1) * KERNEL_PAGE).min(hi));
        if a >= b {
            continue;
        }
        match out.last_mut() {
            Some(last) if last.1 == a => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    out
}

/// Bytes of `runs` (`[from, to)` addresses) outside `spans` (apart).
fn runs_outside(runs: impl Iterator<Item = (usize, usize)>, spans: &[(usize, usize)]) -> usize {
    runs.map(|(a, b)| {
        let inside: usize = spans.iter().map(|&(s, e)| b.min(e).saturating_sub(a.max(s))).sum();
        (b - a).saturating_sub(inside)
    })
    .sum()
}

fn stale_pages_of(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod guard_diff_tests {
    use super::{GuardDiff, KERNEL_PAGE, PAGE, differing_parts, parse_guard_diff};

    #[test]
    fn the_switch_is_off_unless_asked() {
        assert_eq!(parse_guard_diff(None), GuardDiff::Off);
        assert_eq!(parse_guard_diff(Some("1")), GuardDiff::Diff);
        assert_eq!(parse_guard_diff(Some("0")), GuardDiff::Off);
        assert_eq!(parse_guard_diff(Some("audit")), GuardDiff::Audit);
        assert_eq!(parse_guard_diff(Some("2")), GuardDiff::Card);
    }

    #[test]
    fn mapped_card_memory_is_never_read_for_a_compare() {
        assert!(super::diff_reads_cheaply(false));
        assert!(!super::diff_reads_cheaply(true));
    }

    #[test]
    fn parts_that_differ_are_found_on_title_pages() {
        let held = vec![3u8; PAGE];
        let mut title = held.clone();
        assert!(differing_parts(0, &title, &held).is_empty());
        title[5] = 1;
        title[KERNEL_PAGE + 9] = 1;
        title[7 * KERNEL_PAGE] = 1;
        assert_eq!(differing_parts(0, &title, &held), [(0, 2 * KERNEL_PAGE), (7 * KERNEL_PAGE, 8 * KERNEL_PAGE)]);
        // A piece that begins inside a page: parts end where title pages do.
        let at = 3 * PAGE + 100;
        let (t, h) = (&title[..2 * KERNEL_PAGE], &held[..2 * KERNEL_PAGE]);
        assert_eq!(differing_parts(at, t, h), [(0, 2 * KERNEL_PAGE - 100)]);
    }

    /// Writing only the parts that differ leaves the copy as a whole copy
    /// leaves it, whatever was written where.
    #[test]
    fn the_diff_leaves_the_copy_as_a_whole_copy_does() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..64 {
            let held: Vec<u8> = (0..PAGE).map(|_| next() as u8).collect();
            let mut title = held.clone();
            for _ in 0..(round % 9) {
                let i = next() as usize % PAGE;
                title[i] = title[i].wrapping_add(1 + (next() % 255) as u8);
            }
            let at = (next() as usize % 16) * 256;
            let len = PAGE - at;
            let mut diffed = held[..len].to_vec();
            for (a, b) in differing_parts(at, &title[..len], &held[..len]) {
                diffed[a..b].copy_from_slice(&title[a..b]);
            }
            assert_eq!(diffed, title[..len]);
        }
    }
}

#[cfg(test)]
mod under_parts_tests {
    use super::{KERNEL_PAGE, PAGE, UnderParts, parse_under_parts, part_spans, runs_outside};

    #[test]
    fn the_switch_audits_unless_on_or_off() {
        assert_eq!(parse_under_parts(None), UnderParts::Audit);
        assert_eq!(parse_under_parts(Some("1")), UnderParts::On);
        assert_eq!(parse_under_parts(Some("0")), UnderParts::Off);
        assert_eq!(parse_under_parts(Some("x")), UnderParts::Audit);
    }

    #[test]
    fn a_page_is_cut_to_the_parts_named_and_its_range() {
        let page = 4 * PAGE;
        // All of it: the range as it is.
        assert_eq!(part_spans(page, page + 10, page + PAGE, u16::MAX), [(page + 10, page + PAGE)]);
        // Parts 0, 1 (joined) and 5.
        let mask = 0b10_0011;
        assert_eq!(
            part_spans(page, page, page + PAGE, mask),
            [(page, page + 2 * KERNEL_PAGE), (page + 5 * KERNEL_PAGE, page + 6 * KERNEL_PAGE)]
        );
        // Cut to the range: part 0 from byte 100, part 5 not in it.
        assert_eq!(part_spans(page, page + 100, page + 3 * KERNEL_PAGE, mask), [(page + 100, page + 2 * KERNEL_PAGE)]);
        // Nothing named, nothing compared.
        assert!(part_spans(page, page, page + PAGE, 0).is_empty());
    }

    #[test]
    fn runs_outside_the_parts_are_counted() {
        let spans = [(0, 4096), (8192, 12288)];
        assert_eq!(runs_outside([(10, 20), (8200, 8300)].into_iter(), &spans), 0);
        assert_eq!(runs_outside([(4090, 4100)].into_iter(), &spans), 4);
        assert_eq!(runs_outside([(5000, 5004)].into_iter(), &spans), 4);
    }

    /// The narrowed compare finds what the whole one finds when the title
    /// wrote only in the parts named, and the audit sees a write elsewhere.
    #[test]
    fn the_narrowed_compare_matches_the_whole_one_for_named_writes() {
        let held = vec![7u8; PAGE];
        let mut title = held.clone();
        // The title writes in parts 2 and 9.
        title[2 * KERNEL_PAGE + 5] = 1;
        title[9 * KERNEL_PAGE + 4000] = 2;
        let mask: u16 = 1 << 2 | 1 << 9;
        let whole = super::changed_runs(&title, &held);
        let mut narrowed = Vec::new();
        for (a, b) in part_spans(0, 0, PAGE, mask) {
            narrowed.extend(super::changed_runs(&title[a..b], &held[a..b]).into_iter().map(|(r, m)| (r + a, m)));
        }
        assert_eq!(whole, narrowed);
        let spans = part_spans(0, 0, PAGE, mask);
        assert_eq!(runs_outside(whole.iter().map(|&(r, m)| (r, r + m)), &spans), 0);
        // A write the watch did not name: the audit counts it.
        title[0] = 9;
        let whole = super::changed_runs(&title, &held);
        assert_eq!(runs_outside(whole.iter().map(|&(r, m)| (r, r + m)), &spans), 1);
    }
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = loose_write();
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = loose_write();
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.pages.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// For the memory line, the windows alive by where they lie: in the PC's
/// memory, of asks with a length and of asks without one (root views); in
/// card memory the CPU maps (`VICTORY_WINDOWS_BAR_MB`); in place; with a
/// side on the card. Each: windows, bytes, bytes of the pages ever copied
/// from title memory, bytes between the lowest and the highest address
/// asked for. And what the PC-memory windows of asks with a length would
/// hold on a grid of 256 and of 64 KiB: the cells their copied pages lie
/// in (a window ever only copies what was asked of it). And the windows
/// that only something outside the index keeps, a descriptor slot as a rule
/// (`HostHeap::kept`; or a list recorded and not yet reset), that nothing
/// asked for for [`SLOT_HELD_IDLE_MS`] and four frames: windows and bytes
/// that [`let_go_idle`] would let go of but for what keeps them.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_places() -> ([[u64; 4]; 5], [u64; 2], [u64; 2]) {
    const FINER: [u64; 2] = [256 << 10, 64 << 10];
    let mut out = [[0u64; 4]; 5];
    let mut finer = [0u64; 2];
    let mut slot_held = [0u64; 2];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let mut seen = std::collections::HashSet::new();
    for s in loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)) {
        let unsized_asks = s.unsized_asks.load(Ordering::Relaxed) > 0;
        let place = if s.place.is_some() {
            3
        } else if s.mapped {
            2
        } else if s.card.is_some() {
            4
        } else if unsized_asks {
            1
        } else {
            0
        };
        let first = s.start / PAGE as u64;
        let copied: Vec<u64> = {
            let c = s.copied.lock().unwrap_or_else(|e| e.into_inner());
            c.pages.iter().enumerate().filter(|&(_, &at)| at != 0).map(|(k, _)| (first + k as u64) * PAGE as u64).collect()
        };
        let (low, high) = (s.asked[0].load(Ordering::Relaxed), s.asked[1].load(Ordering::Relaxed));
        // (Its one reference ours, the index's; a second one is what keeps
        // it. Asked only of idle windows: the pair of COM calls is cheap.)
        if Arc::strong_count(s) == 1
            && crate::host::long_ago(s.used.load(Ordering::Relaxed), SLOT_HELD_IDLE_MS, 4)
            && crate::host::references(&s.buffer) > 1
        {
            slot_held[0] += 1;
            slot_held[1] += s.len;
        }
        let row = &mut out[place];
        row[0] += 1;
        row[1] += s.len;
        row[2] += (copied.len() as u64 * PAGE as u64).min(s.len);
        row[3] += high.saturating_sub(low).min(s.len);
        if place == 0 {
            for (grid, held) in FINER.iter().zip(finer.iter_mut()) {
                let mut cells: Vec<u64> = copied.iter().map(|at| at / grid).collect();
                cells.dedup();
                *held += (cells.len() as u64 * grid).min(s.len);
            }
        }
    }
    (out, finer, slot_held)
}

/// How long a window kept from outside the index ([`window_places`]) has
/// to have gone unasked to be counted as held by a slot alone, ms.
#[cfg(feature = "diagnostics")]
const SLOT_HELD_IDLE_MS: u64 = 10_000;

/// Optional byte cap for loose title-window copies, in MiB. Unset or `0`
/// keeps today's sweep. A positive value caps the copies only in the Watch
/// and High RAM bands; Calm is unchanged.
fn window_budget() -> Option<u64> {
    static MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_WINDOW_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.saturating_mul(1 << 20))
    })
}

/// Count each indexed window's bytes once, including windows held by lists
/// or descriptors that the sweep cannot remove.
fn unique_window_bytes(entries: impl Iterator<Item = (usize, u64)>) -> u64 {
    let mut seen = std::collections::HashSet::new();
    entries
        .filter_map(|(id, bytes)| seen.insert(id).then_some(bytes))
        .fold(0u64, u64::saturating_add)
}

/// Remove oldest eligible windows until total indexed bytes reach the cap
/// or there are no eligible windows left.
fn window_victim_count(total: u64, keep: u64, eligible_bytes: impl Iterator<Item = u64>) -> usize {
    let mut excess = total.saturating_sub(keep);
    eligible_bytes
        .take_while(|&bytes| {
            if excess == 0 {
                return false;
            }
            excess = excess.saturating_sub(bytes);
            true
        })
        .count()
}

/// Kept between sweeps so one sample near a watermark does not toggle the
/// policy on the next submission.
static WINDOW_BAND: std::sync::Mutex<crate::host::RamBand> =
    std::sync::Mutex::new(crate::host::RamBand::Calm);

fn root_tail_retirement() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_RETIRE_ROOT_TAILS").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

const EARLY_TAIL_LIMIT: usize = 32;
// The existing retirement queue still owns the shadow until its fence
// allows destruction. Count the committed D3D12 allocation when it drops.
static EARLY_TAIL_BACKING: Mutex<[u64; 2]> = Mutex::new([0; 2]);

pub(crate) struct EarlyTail {
    shadow: Option<Arc<Shadow>>,
    bytes: u64,
}

impl EarlyTail {
    /// The bytes of its window (`host::retired_bytes`).
    pub(crate) fn host_bytes(&self) -> u64 {
        self.shadow.as_ref().map_or(0, |s| s.width())
    }
}

impl Drop for EarlyTail {
    fn drop(&mut self) {
        let Some(shadow) = self.shadow.take() else { return };
        let exclusive = Arc::strong_count(&shadow) == 1 && crate::host::references(&shadow.buffer) == 1;
        let _ = NO_SPARE.try_with(|no| no.set(true));
        drop(shadow);
        let _ = NO_SPARE.try_with(|no| no.set(false));
        if exclusive {
            let mut backing = EARLY_TAIL_BACKING.lock().unwrap_or_else(|e| e.into_inner());
            backing[0] += 1;
            backing[1] += self.bytes;
        }
    }
}

fn retire_early_tail(shadow: Arc<Shadow>) {
    let Some(gpu) = host() else {
        crate::host::retire(shadow);
        return;
    };
    // These are single committed CPU-visible buffers from make_window,
    // with no placed heap, GPU_UPLOAD side, or device-local mirror.
    // SAFETY: the live buffer and the device supplied its description.
    let bytes = unsafe {
        let desc = shadow.buffer.GetDesc();
        gpu.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
    };
    if bytes == 0 || bytes == u64::MAX {
        crate::host::retire(shadow);
    } else {
        crate::host::retire(EarlyTail { shadow: Some(shadow), bytes });
    }
}


/// A superseded tail is never a deterministic sized window. Every root
/// or transient read that could choose it already chooses the longer
/// window with the same end. Neither window owns the title's backing.
fn covered_root_tail(
    map: &BTreeMap<(u64, u64), Arc<Shadow>>,
    (start, len): (u64, u64),
    shadow: &Shadow,
    grid: u64,
) -> bool {
    let end = start + len;
    if start.is_multiple_of(grid)
        || !start.is_multiple_of(TAIL_STEP)
        || !end.is_multiple_of(WINDOW)
        || len >= WINDOW
        || shadow.unsized_asks.load(Ordering::Relaxed) == 0
        || shadow.place.is_some()
        || shadow.card.is_some()
        || shadow.written.load(Ordering::Acquire)
        || shadow.writes_pending()
        || shadow.before.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    {
        return false;
    }
    let cell = start & !(WINDOW - 1);
    // At most the tail steps in this cell, independent of the map size.
    (cell..start).step_by(TAIL_STEP as usize).any(|lower| {
        map.get(&(lower, end - lower)).is_some_and(|cover| {
            cover.place.is_none()
                && cover.card.is_none()
                && !cover.written.load(Ordering::Acquire)
                && cover.mapped == shadow.mapped
                && Arc::strong_count(cover) > 1
        })
    })
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for the idle timeout and four frames. A
///   superseded root-only tail can use the two-second pressure timeout
///   while a longer tail of the same kind remains in use.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    const TAIL_IDLE_MS: u64 = 2_000;
    let budget = window_budget();
    let mut idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    let mut keep = u64::MAX;
    if let Some(bytes) = budget
        && let Some((working, private, free, commit, total, limit)) = crate::host::ram_sample()
    {
        let mut band = WINDOW_BAND.lock().unwrap_or_else(|e| e.into_inner());
        *band = crate::host::ram_band(*band, working, private, free, commit, total, limit);
        match *band {
            crate::host::RamBand::Calm => {}
            crate::host::RamBand::Watch => {
                idle_ms = idle_ms.min(10_000);
                keep = bytes;
            }
            crate::host::RamBand::High => {
                idle_ms = idle_ms.min(2_000);
                keep = bytes / 2;
            }
        }
    }
    // The section locks' give-back asked for ours to go first
    // (`crate::host::ram_short_shed`): windows idle for 2 s go, as in the
    // high band.
    if crate::host::ram_shed_now() {
        idle_ms = idle_ms.min(2_000);
        if let Some(bytes) = budget {
            keep = keep.min(bytes / 2);
        }
    }
    // The PC's memory shared with the card past its line
    // (`VICTORY_SHARED_LINE_PCT`): idle windows go as in the high band, as
    // many bytes of them as it is over 95 % of the line by, less what was
    // let go of and is not released yet; then not again until it was under
    // the line once ([`shared_look`]).
    let (shared_past, shared_over) = shared_look();
    if shared_over > 0 {
        idle_ms = idle_ms.min(2_000);
    }
    // Spare windows go first, all of them when RAM is short: under 2 GiB
    // free (or commit headroom), the section locks asking, the window
    // budget past calm, or the shared memory past its line.
    SWEEP_IDLE_MS.store(idle_ms, Ordering::Relaxed);
    let pressured = idle_ms <= 2_000 || keep != u64::MAX || shared_past;
    spares_tick(pressured, idle_ms);
    if crate::prebuild_v2::on() {
        // Evict eligible idle closed recordings BEFORE checking
        // `Arc::strong_count(s) == 1` below so released `RootSlots` windows can
        // be reclaimed in this same sweep (F-10, N-02).
        crate::list::sweep_idle_recordings(crate::frame::current(), pressured, false);
    }
    let gone = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = loose_write();
        if map.is_empty() {
            return;
        }
        let total = (keep != u64::MAX || shared_over > 0).then(|| {
            unique_window_bytes(map.values().map(|s| (Arc::as_ptr(s) as usize, s.len)))
        });
        let keep = match total {
            Some(total) if shared_over > 0 => keep.min(total.saturating_sub(shared_over)),
            _ => keep,
        };
        let mut gone = Vec::new();
        if total.is_none_or(|total| total > keep) {
            let grid = window();
            let retire_tails = if tails() && grid > TAIL_STEP { root_tail_retirement() } else { 0 };
            let mut early = 0;
            let mut eligible: Vec<_> = map
                .iter()
                .filter_map(|(&key, s)| {
                    if Arc::strong_count(s) != 1 {
                        return None;
                    }
                    let used = s.used.load(Ordering::Relaxed);
                    let idle = crate::host::long_ago(used, idle_ms, IDLE_FRAMES);
                    let early_candidate = !idle && retire_tails == 2 && !s.mapped && early < EARLY_TAIL_LIMIT;
                    let grace_elapsed = !idle && retire_tails != 0 && idle_ms > TAIL_IDLE_MS
                        && crate::host::long_ago(used, TAIL_IDLE_MS, IDLE_FRAMES);
                    let covered = (early_candidate || grace_elapsed) && covered_root_tail(&map, key, s, grid);
                    if !idle && !covered {
                        return None;
                    }
                    // A kept card write would be lost if the window returned
                    // from title memory. The eligible copy has no other owners.
                    if crate::host::references(&s.buffer) != 1
                        || !s.card_kept.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
                    {
                        return None;
                    }
                    let retire_early = early_candidate && covered;
                    early += usize::from(retire_early);
                    Some((used, key, s.len, retire_early))
                })
                .collect();
            eligible.sort_unstable_by_key(|&(used, _, _, _)| used);
            // Each eligible window has a single Arc, so appears only once.
            let victims = total.map_or(eligible.len(), |total| {
                window_victim_count(total, keep, eligible.iter().map(|&(_, _, bytes, _)| bytes))
            });
            gone.extend(eligible.into_iter().take(victims).filter_map(|(_, key, _, early)| {
                Some((map.remove(&key)?, early))
            }));
        }
        // The card past its budget by the system's count (`crate::vram`,
        // `Plan::helpers_back`): windows moved to the card go back to the
        // PC's memory, the longest idle first, once no list holds them and
        // no frame of the last few used them. Made again when next asked
        // for, in the PC's memory while the card has no room for them.
        let back = crate::vram::plan_lately().map_or(0, |p| p.helpers_back);
        if back > 0 {
            let mut on_card: Vec<(u64, (u64, u64), u64)> = map
                .iter()
                .filter(|(_, s)| {
                    s.mapped
                        && Arc::strong_count(s) == 1
                        && crate::host::long_ago(s.used.load(Ordering::Relaxed), 1000, IDLE_FRAMES)
                        && crate::host::references(&s.buffer) == 1
                })
                .map(|(&key, s)| (s.used.load(Ordering::Relaxed), key, s.len))
                .collect();
            on_card.sort_unstable_by_key(|&(used, _, _)| used);
            let mut freed = 0u64;
            for (_, key, len) in on_card {
                if freed >= back {
                    break;
                }
                if let Some(s) = map.remove(&key) {
                    freed += len;
                    WINDOWS_BACK[0].fetch_add(1, Ordering::Relaxed);
                    WINDOWS_BACK[1].fetch_add(len, Ordering::Relaxed);
                    gone.push((s, false));
                }
            }
        }
        gone
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|(s, _)| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    // Let go of for the shared line: it rests until what it let go of is
    // released or the shared memory is under it ([`shared_decide`]), and a
    // window made again within 10 s is counted ([`line_remade`]).
    if shared_over > 0 && !gone.is_empty() {
        shared_rest(crate::host::now_ms(), SWEPT_UNRELEASED.load(Ordering::Relaxed), &SHARED_REST);
        SHARED_ACTED.fetch_add(1, Ordering::Relaxed);
        line_let_go(gone.iter().map(|(s, _)| s.start));
    }
    for (shadow, early) in gone {
        placed_left(&shadow);
        crate::prebuild_v2::on_shadow_retired(shadow.id);
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // One the pass over a heap's views kept no hold of, and nothing
        // beside the pass asked for since (`VICTORY_PASS_SHOWN_ONLY`).
        // (Counted while the switch is on, and marked in this phase of it: one
        // let go in a phase without it (`VICTORY_AB`), or marked in an earlier
        // phase, went as any window does.)
        if shadow.unkept.load(Ordering::Relaxed) == crate::draw::pass_phase()
            && crate::draw::pass_shown_only()
            && crate::host::long_ago(shadow.asked_beside.load(Ordering::Relaxed), 1000, IDLE_FRAMES)
        {
            unkept_let_go_at(shadow.start, shadow.len, crate::host::now_ms());
        }
        if shadow.place.is_none() && !shadow.swept.swap(true, Ordering::Relaxed) {
            SWEPT_UNRELEASED.fetch_add(shadow.len, Ordering::Relaxed);
        }
        if early {
            retire_early_tail(shadow);
        } else {
            crate::host::retire(shadow);
        }
    }
    if root_tail_retirement() == 2 {
        let [retired, committed_bytes] = *EARLY_TAIL_BACKING.lock().unwrap_or_else(|e| e.into_inner());
        static REPORTED: AtomicU64 = AtomicU64::new(0);
        if REPORTED.swap(retired, Ordering::Relaxed) != retired {
            tracing::info!(retired, committed_bytes, "covered system root tails released after retirement");
        }
    }
}

/// For the memory breakdown line (`crate::membreak`, release builds too):
/// host copies alive and the bytes of title memory they copy; windows alive
/// and their bytes; of those, bytes in card memory the CPU maps
/// ([`window_mapped_for`], not in RAM) and bytes with a side on the card;
/// the CPU sides of copies on the card (buffers and windows, in RAM); the
/// card's hashes of "before" sides; "before" twins in RAM held by copies;
/// the snapshot pool's bytes.
/// For the memory line's accounts (`crate::membreak`): copies of title
/// buffers with a card side that no shader was ever declared to write
/// (count, bytes: their CPU twin is a pass-through), and windows' cells
/// against the span ever asked for in them (bytes, bytes); then the windows
/// alive, from the same walk, and the grid in force in KiB ([`window`]), so
/// that a release log shows what `VICTORY_WINDOW_KB` came to.
pub(crate) fn accounts() -> [u64; 6] {
    let mut out = [0u64; 6];
    {
        let carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
        for s in carded.iter().filter_map(std::sync::Weak::upgrade) {
            if let Some(card) = &s.card
                && !s.window
                && !s.written.load(Ordering::Relaxed)
            {
                out[0] += 1;
                out[1] += card.size;
            }
        }
    }
    // (Before the table's lock: its first use says the grid in the log.)
    out[5] = window() >> 10;
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let mut seen = std::collections::HashSet::new();
    for s in loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)) {
        out[2] += s.len;
        let (lo, hi) = (s.asked[0].load(Ordering::Relaxed), s.asked[1].load(Ordering::Relaxed));
        if hi > lo {
            out[3] += (hi - lo).min(s.len);
        }
    }
    out[4] = seen.len() as u64;
    out
}

pub(crate) fn breakdown() -> [u64; 10] {
    let (windows, window_bytes) = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)).map(|s| s.len).sum();
        (seen.len() as u64, bytes)
    };
    let pool: u64 = POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| v.capacity() as u64).sum();
    let window_card = WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
        window_card,
        CARD_BYTES[0].load(Ordering::Relaxed).saturating_sub(DIRECT[1].load(Ordering::Relaxed)) + window_card,
        CARD_BYTES[1].load(Ordering::Relaxed),
        BEFORE_HELD.load(Ordering::Relaxed),
        pool,
    ]
}

/// Bytes of windows in card memory the CPU maps: RAM the process does not
/// hold (`crate::vram`'s accounting of helpers moved to the card).
/// Short of commit (`crate::commit`): the snapshot pool goes; its bytes.
pub(crate) fn shed_snapshot_pool() -> u64 {
    let gone = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    gone.iter().map(|v| v.capacity() as u64).sum()
}

/// Bytes of the copies of title memory by address (the arenas of
/// ray-tracing structures and their directory): CPU sides, and sides
/// shaders see on the card and in the PC's memory. Since the start: the
/// arenas live for the run.
pub(crate) fn by_address_bytes() -> [u64; 3] {
    [BY_ADDRESS_BYTES[0].load(Ordering::Relaxed), BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed), BY_ADDRESS_BYTES[1].load(Ordering::Relaxed)]
}

/// [`by_address_bytes`]: CPU sides, sides in the PC's memory.
static BY_ADDRESS_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn windows_on_card_bytes() -> u64 {
    WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// Windows moved back from the card to the PC's memory (let go, made again
/// there) since the start, and their bytes.
static WINDOWS_BACK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`WINDOWS_BACK`].
pub(crate) fn windows_back() -> [u64; 2] {
    [WINDOWS_BACK[0].load(Ordering::Relaxed), WINDOWS_BACK[1].load(Ordering::Relaxed)]
}

#[cfg(test)]
mod windows_bar_tests {
    use super::parse_windows_bar;

    #[test]
    fn windows_bar_values() {
        assert_eq!(parse_windows_bar(None), (0, false));
        assert_eq!(parse_windows_bar(Some("0")), (0, false));
        assert_eq!(parse_windows_bar(Some("256")), (256 << 20, false));
        assert_eq!(parse_windows_bar(Some(" Auto ")), (u64::MAX, true));
        assert_eq!(parse_windows_bar(Some("lots")), (0, false));
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = loose_write();
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded. `data` is a persistent mapping;
// each submission's refresh batches give each copy to one worker at a time,
// coordinated with its shader-write declarations and pending copy-back.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    #[cfg(test)]
    pub(crate) fn for_prep_test(address: usize, len: usize) -> Arc<Self> {
        let (buffer, data) = host().unwrap().shared_buffer(256).unwrap();
        // SAFETY: this test owns a live, mapped buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Arc::new(Self::new(buffer, data, gpu, address as u64, len as u64))
    }

    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Diagnostics (`VICTORY_STALE_DRAWS`): the copy takes bytes from title
    /// memory now.
    #[cfg(feature = "diagnostics")]
    #[inline]
    fn took(&self) {
        if crate::host::staledraws::on() {
            self.took_frame.store(crate::frame::current().max(1), Ordering::Relaxed);
        }
    }

    /// Diagnostics (`VICTORY_STALE_DRAWS`): how the copy is kept, for the
    /// detector's example lines.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn story(&self) -> String {
        let what = if self.place.is_some() {
            if crate::port::wanted(self.start, self.len) {
                "no copy: title memory in place (renderer port 1, through a view of ours)"
            } else {
                "no copy: title memory in place (VICTORY_INPLACE)"
            }
        } else if self.window && self.mapped {
            "a window of title memory, in card memory the CPU maps"
        } else if self.window && self.card.is_some() {
            "a window of title memory, in the card's memory"
        } else if self.window {
            "a window of title memory, in the PC's memory"
        } else if self.card_direct() {
            "a copy in the card's memory without a CPU side (sent from title memory, VICTORY_CARD_READONLY_DIRECT)"
        } else if self.card.is_some() {
            "a copy in the card's memory with a CPU side"
        } else {
            "a copy in the PC's memory"
        };
        let watched = match self.watched.load(Ordering::Relaxed) {
            0 => "not asked yet",
            1 => "write-watched",
            NOT_WATCHED => "not watched (copied whole at every refresh)",
            GUARDED => "guarded (view memory)",
            _ => "?",
        };
        let took = self.took_frame.load(Ordering::Relaxed);
        format!(
            "copy {} of {:#x}+{:#x}: {what}; {watched}; shaders {} it; {}; {}",
            self.id,
            self.start,
            self.len,
            if self.written.load(Ordering::Relaxed) { "were declared to write" } else { "never wrote" },
            if self.changes_only.load(Ordering::Relaxed) { "only changed dwords go up" } else { "whole ranges go up" },
            if took == 0 {
                "took no bytes since the switch looked".to_owned()
            } else {
                format!("last took bytes {} frames ago", crate::frame::current().saturating_sub(took))
            },
        )
    }

    /// Diagnostics (`VICTORY_STALE_DRAWS`): the write-watch asking after
    /// which the page holding `address` was last taken (whole, or by a range
    /// taken whole that holds it); 0: never.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn taken_at(&self, address: usize) -> u64 {
        let base = self.start as usize / PAGE;
        let page = address / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let whole = page.checked_sub(base).and_then(|i| copied.pages.get(i)).copied().unwrap_or(0);
        let (lo, hi) = ((page * PAGE).max(self.start as usize), ((page + 1) * PAGE).min((self.start + self.len) as usize));
        whole.max(copied.ranged(lo, hi))
    }

    /// Diagnostics (`VICTORY_STALE_DRAWS`): whether the memory was found
    /// not watched (every refresh copies its range whole).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn copied_whole(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Diagnostics (`VICTORY_STALE_DRAWS`): where the CPU may read the bytes
    /// the card reads of this copy itself: a copy in the PC's cached memory
    /// (not a window in mapped card memory, nor one in the card's own).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn pc_bytes(&self) -> Option<*const u8> {
        (self.card.is_none() && !self.mapped && self.place.is_none()).then(|| self.data.load(Ordering::Acquire).cast_const())
    }

    /// The title memory this copies, `[start, end)`.
    pub(crate) fn title_range(&self) -> (usize, usize) {
        (self.start as usize, (self.start + self.len) as usize)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow.serial = PLACED_SERIAL.fetch_add(1, Ordering::Relaxed);
        shadow
    }

    #[cfg(test)]
    pub(crate) fn test_placed(placed: crate::inplace::Placed, start: u64, len: u64) -> Arc<Self> {
        Arc::new(Self::placed(placed, start, len, false))
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data: std::sync::atomic::AtomicPtr::new(data),
            gpu,
            start,
            len,
            serial: 0,
            copied: Mutex::new(Copied { pages: vec![0; pages as usize], ranges: Default::default(), parts: Vec::new() }),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            card_kept: Mutex::default(),
            wc_read: Default::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked_beside: AtomicU64::new(crate::host::moment()),
            unkept: Default::default(),
            root_holds: Default::default(),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            write_asks: AtomicU64::new(0),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            uav_shown: Default::default(),
            mapped: false,
            me: Default::default(),
            ordered: Default::default(),
            read_by: Default::default(),
            own_dirty: Mutex::default(),
            own_queued: Default::default(),
            place: None,
            swept: std::sync::atomic::AtomicBool::new(false),
            #[cfg(feature = "diagnostics")]
            took_frame: AtomicU64::new(0),
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.gpu_writes_inner(list, address, len, true);
    }

    /// Exact full-range GPU copy variant (`place_copy` / `RequiresSync` merge):
    /// records the GPU write and disables concurrent replay (F-09), while
    /// preserving earlier disjoint exact copies inside the list's V2 tracker.
    pub(crate) fn gpu_writes_exact_copy(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.gpu_writes_inner(list, address, len, false);
    }

    fn gpu_writes_inner(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        len: u64,
        invalidate_exact: bool,
    ) {
        // Record GPU write capability BEFORE `self.place.is_some()` and
        // `self.card_keeps()` early returns so concurrent replay safety (F-09)
        // never misclassifies in-place or `VICTORY_WC_NO_BACK` UAV dispatches.
        list.note_gpu_uav_write();
        if invalidate_exact {
            list.invalidate_draw_inputs();
        }
        // Counted first: an indirect batch open over dispatches asks whether
        // any shader was recorded to write its arguments since
        // ([`Shadow::write_asks`]), in place and kept on the card too.
        // Only while dispatches leave batches open (`VICTORY_INDIRECT_BATCH=2`):
        // the count is a write to the copy, which every recording thread
        // shares, and for a copy in place it is the only one here.
        if crate::draw::batches_kept_open() {
            self.write_asks.fetch_add(1, Ordering::Relaxed);
            // (And, by range, what a dispatch recorded over such a batch writes.)
            // (An address below the copy is no range of it: its count says
            // the rest.)
            if crate::draw::gathering_writes()
                && let Some(at) = address.checked_sub(self.start)
            {
                let at = at + self.place.as_ref().map_or(0, |place| place.1);
                crate::draw::gather_write(self.id, at, at.saturating_add(len.min(self.len.saturating_sub(address - self.start))));
            }
        }
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            // `VICTORY_GEOMETRY_TRACE`: its last writer is a shader all the same.
            #[cfg(feature = "diagnostics")]
            if crate::host::geomtrace::on() {
                crate::host::geomtrace::direct(self, false);
            }
            return;
        }
        if self.card_direct() {
            self.promote();
        }
        self.written.store(true, Ordering::Relaxed);
        let len = len.min(self.left(address));
        // Into write-combined title memory: the card keeps it, nothing is
        // declared (`VICTORY_WC_NO_BACK`).
        if self.card_keeps(address as usize, len as usize) {
            #[cfg(feature = "diagnostics")]
            if crate::host::geomtrace::on() {
                crate::host::geomtrace::direct(self, true);
            }
            return;
        }
        // `VICTORY_GEOMETRY_TRACE`: this list has a write of it to send.
        #[cfg(feature = "diagnostics")]
        if crate::host::geomtrace::on() {
            crate::host::geomtrace::declared(self, list);
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// `VICTORY_WC_NO_BACK` ([`crate::wc::no_back`]): whether what shaders
    /// write in `[address, address + len)` stays on the card, declared as
    /// written nowhere (no snapshot, no compare, no copy back), as
    /// [`crate::wc::decide`] says; if so it is noted as the card's
    /// ([`Shadow::card_owns`]). Also for views shaders pick (`crate::picked`).
    pub(crate) fn card_keeps(&self, address: usize, len: usize) -> bool {
        if !crate::wc::no_back() || self.place.is_some() {
            return false;
        }
        let (start, end) = self.title_range();
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to {
            return false;
        }
        let asked = crate::wc::Asked {
            len: to - from,
            write_combined: crate::wc::write_combined(from, to),
            // Two sides: not a copy in the PC's memory, nor one in card
            // memory the CPU maps, whose one side is what shaders write and
            // what a refresh writes over.
            on_card: self.card.is_some() && !self.mapped,
            // By the kernel or the guards, as of the last refresh (none
            // before the first): else a refresh cannot tell what the CPU
            // wrote, and would either put title memory's older bytes over
            // the card's or never send the CPU's up.
            watched: matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED),
            read_by_cpu: self.wc_read.load(Ordering::Relaxed),
        };
        if !crate::wc::decide_counted(asked) {
            return false;
        }
        self.card_owns(from, to);
        true
    }

    /// Shaders write title memory `[from, to)` (inside the copy) and it is
    /// not copied back: from now on the card's side holds the newest bytes
    /// there, title memory and the CPU's side older ones.
    fn card_owns(&self, from: usize, to: usize) {
        {
            let mut kept = self.card_kept.lock().unwrap_or_else(|e| e.into_inner());
            // (Dispatches ask for the same ranges thousands of times.)
            if kept.covers(from, to) {
                return;
            }
            kept.add(from, to);
        }
        crate::wc::kept(from, to);
        if crate::wc::keep_stores() {
            self.keep_stores();
        }
    }

    /// Whether the card keeps bytes of `[from, to)` that title memory does
    /// not have (`VICTORY_WC_NO_BACK`).
    pub(crate) fn card_kept_in(&self, from: usize, to: usize) -> bool {
        self.card_kept.lock().unwrap_or_else(|e| e.into_inner()).overlaps(from, to)
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        if crate::host::geomtrace::on() {
            crate::host::geomtrace::writing(self);
        }
        if self.card_direct() {
            self.promote();
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| {
            let v = pooled(total);
            BEFORE_HELD.fetch_add(v.capacity() as u64, Ordering::Relaxed);
            v
        });
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.twin().add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.twin() as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.twin().add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.twin().add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.twin().add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.twin() as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            (at - (start + at) % PIECE).max(from)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied.pages, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                crate::xfer::why(crate::xfer::Why::LateUnknown, e - a);
                note_stale(1);
                return true;
            };
            let t = under_ns(0, t);
            let parts_mode = under_parts();
            // Of each stale page, the 4 KiB parts written since the copy
            // took it ([`under_parts`]); all of a page never taken.
            let (stale, masks): (Vec<usize>, Vec<u16>) = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                let stale = stale_pages_in(base, &copied.pages, a, e, &written);
                let masks = if parts_mode == UnderParts::Off {
                    vec![u16::MAX; stale.len()]
                } else {
                    let taken: Vec<(usize, u64)> =
                        stale.iter().map(|&page| (page, copied.pages.get(page - base).copied().unwrap_or(0))).collect();
                    let parts = crate::watch::parts_written(&taken);
                    taken.iter().zip(parts).map(|(&(_, at), parts)| if at == 0 { u16::MAX } else { parts }).collect()
                };
                (stale, masks)
            };
            UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
            let t = under_ns(1, t);
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.twin() as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    let spans = part_spans(stale[i] * PAGE, lo, hi, masks[i]);
                    let narrowed = parts_mode == UnderParts::On && spans != [(lo, hi)];
                    let compared: usize = if narrowed { spans.iter().map(|s| s.1 - s.0).sum() } else { hi - lo };
                    UNDER_PARTS[0].fetch_add(1, Ordering::Relaxed);
                    UNDER_PARTS[1].fetch_add((hi - lo) as u64, Ordering::Relaxed);
                    UNDER_PARTS[2].fetch_add(spans.iter().map(|s| (s.1 - s.0) as u64).sum::<u64>(), Ordering::Relaxed);
                    crate::xfer::add(crate::xfer::Path::LatePut, crate::xfer::f::SKIPPED, (hi - lo - compared) as u64);
                    let runs = if narrowed {
                        // Part by part; the runs as offsets from `lo`.
                        let mut all: Option<Vec<(usize, usize)>> = Some(Vec::new());
                        for &(from, to) in &spans {
                            // SAFETY: as below, a part of the page.
                            match unsafe { self.merge_page_under_writes(from, to - from, held as *mut u8, &left) } {
                                Ok(Some(runs)) => {
                                    if let Some(all) = all.as_mut() {
                                        all.extend(runs.into_iter().map(|(r, m)| (r + from - lo, m)));
                                    }
                                }
                                // (Not there: the page is looked at again.)
                                Ok(None) => all = None,
                                Err(()) => {
                                    over.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                        Ok(all)
                    } else {
                        // SAFETY: the reference holds the copy's bytes at the
                        // copy's offsets, and these are in a declared range;
                        // the locks held above keep out what else writes
                        // them, and no two pages are the same.
                        unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) }
                    };
                    if parts_mode == UnderParts::Audit
                        && let Ok(Some(runs)) = &runs
                    {
                        let missed = runs_outside(runs.iter().map(|&(r, m)| (lo + r, lo + r + m)), &spans);
                        if missed > 0 {
                            UNDER_PARTS[3].fetch_add(1, Ordering::Relaxed);
                            UNDER_PARTS[4].fetch_add(missed as u64, Ordering::Relaxed);
                            let said = UNDER_PARTS[5].fetch_add(1, Ordering::Relaxed) + 1;
                            if said <= 16 || said.is_power_of_two() {
                                tracing::warn!(
                                    said,
                                    copy = self.id,
                                    page = format_args!("{:#x}", stale[i] * PAGE),
                                    parts = format_args!("{:#06x}", masks[i]),
                                    missed,
                                    "VICTORY_UNDER_PARTS=audit: title bytes under flights' writes changed outside the parts the write \
                                     watch named (the narrowed compare would have missed them)"
                                );
                            }
                        }
                    }
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            // The runs of all the pages, noted at once (`card.dirty` is
            // sorted and joined when it is taken).
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.pages.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                // Compared and put in, in one pass ([`under_fused`]), where
                // the most copies of their own the page can have are left
                // to take: they are taken first, and what is not used is
                // given back. (Whole words at word offsets of the copy: a
                // copy of its own is a run of more than 256 bytes.)
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::on()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                let runs = if fused {
                    word_runs_put(lo, title, held)
                } else if crate::host::words_under() {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                if !fused {
                    for &(r, m) in &runs {
                        held[r..r + m].copy_from_slice(&title[r..r + m]);
                    }
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            // An ordered window ([`windows_ordered`]): put in directly all
            // the same, and counted. The compare after the flights landed
            // takes what differs from the snapshot for the shaders', so the
            // window and the snapshot must take the title's bytes together;
            // a copy queued behind the flights would come after that compare.
            if self.ordered() && !runs.is_empty() {
                ORDERED[9].fetch_add(runs.len() as u64, Ordering::Relaxed);
                ORDERED[10].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
            }
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.twin().add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        self.read_now();
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            crate::xfer::class(crate::xfer::Path::RefreshInPlace);
            crate::xfer::refreshed(crate::xfer::Path::RefreshInPlace, len, 0, 0);
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        // What the card keeps (`VICTORY_WC_NO_BACK`), where the memory turned
        // out not to be watched: left out, as a whole copy would put title
        // memory's older bytes over what shaders wrote. What the CPU wrote
        // there does not go up (counted).
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            let kept = self.card_kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.is_empty() {
                let before = busy.len();
                busy.extend(kept.overlapping(from, to));
                let left: usize = busy[before..].iter().map(|&(a, e)| e.min(to) - a.max(from)).sum();
                if left != 0 {
                    crate::wc::unwatched(left as u64);
                }
            }
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            crate::xfer::why(crate::xfer::Why::AroundShaderWrites, bytes);
            return bytes;
        }
        self.update_free(from, to)
    }

    /// The submission being prepared brings the window up to date: noted
    /// for a window that takes part in [`windows_ordered`] (one load and a
    /// branch for any other copy).
    #[inline]
    fn read_now(&self) {
        if self.me.get().is_none() {
            return;
        }
        let now = PREPARED.load(Ordering::Relaxed);
        let last = self.read_by[0].load(Ordering::Relaxed);
        if last != now {
            self.read_by[1].store(last, Ordering::Relaxed);
            self.read_by[0].store(now, Ordering::Relaxed);
        }
    }

    /// A refresh found pages of the window taken before and written since
    /// ([`windows_ordered`]): ordered from here on if a submission before
    /// this one that brought it up to date may still be on the card.
    fn rewritten(&self) {
        if self.me.get().is_none() || !windows_ordered() {
            return;
        }
        let now = PREPARED.load(Ordering::Relaxed);
        let last = self.read_by[0].load(Ordering::Relaxed);
        let reader = if last == now { self.read_by[1].load(Ordering::Relaxed) } else { last };
        // (Without the host's sends nothing can go up in order.)
        let Some(completed) = crate::host::sends_completed() else {
            return;
        };
        if !in_flight(reader, now, completed, &FENCE_BEFORE) {
            ORDERED[5].fetch_add(1, Ordering::Relaxed);
            return;
        }
        // (An off phase of `VICTORY_AB`: counted, nothing changes.)
        if !self.ordered() && !ordering_now() {
            ORDERED[8].fetch_add(1, Ordering::Relaxed);
            return;
        }
        ORDERED[2].fetch_add(1, Ordering::Relaxed);
        if !self.ordered.swap(true, Ordering::AcqRel) {
            ORDERED[0].fetch_add(1, Ordering::Relaxed);
            ORDERED[1].fetch_add(self.len, Ordering::Relaxed);
            ORDERED_NOW[0].fetch_add(1, Ordering::Relaxed);
            let bytes = ORDERED_NOW[1].fetch_add(self.len, Ordering::Relaxed) + self.len;
            ORDERED_NOW[2].fetch_max(bytes, Ordering::Relaxed);
        }
    }

    /// Offsets `[from, to)` of an ordered window go up with the submission
    /// being prepared, read from title memory when its sends are taken.
    fn own_changed(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let mut dirty = self.own_dirty.lock().unwrap_or_else(|e| e.into_inner());
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
        // (Under the lock: what takes the list sees the range or finds
        // the window queued again.)
        if !self.own_queued.swap(true, Ordering::AcqRel)
            && let Some(me) = self.me.get()
        {
            ORDERED_DIRTY.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// The sends could not take an ordered window's `ranges`: written
    /// into the window now, as before the switch (counted with a warning).
    pub(crate) fn ordered_put(&self, ranges: &[(usize, usize)]) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!("VICTORY_WINDOWS_ORDERED: a submission's sends had no memory; its windows' bytes were written directly");
        });
        let data = self.data.load(Ordering::Acquire);
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        for &(a, b) in ranges.iter().filter(|r| r.0 < r.1 && r.1 <= self.len as usize) {
            ORDERED[6].fetch_add(1, Ordering::Relaxed);
            ORDERED[7].fetch_add((b - a) as u64, Ordering::Relaxed);
            // SAFETY: inside the window's mapping; title memory that is
            // not there reads as zeros (or preserves existing bytes under
            // `VICTORY_NO_CACHE_ZEROS=1`).
            let dst = unsafe { data.add(a) };
            let src = (self.start as usize + a) as *const u8;
            if no_cache_zeros {
                if crate::host::copy_mapped_preserving_from(dst, src, dst.cast_const(), b - a) {
                    crate::prebuild_v2::note_transient_zero();
                    self.mark_pages_stale(self.start as usize + a, self.start as usize + b);
                }
            } else {
                crate::host::copy_mapped(dst, src, b - a, false);
            }
        }
    }

    /// Invalidates both per-page freshness stamps and cached whole-range
    /// freshness entries covering guest byte interval `[from, to)`.
    pub(crate) fn mark_pages_stale(&self, from: usize, to: usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        let base = start / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let copied = &mut *copied;
        victory_prebuild::transient_zero::invalidate_copied_state(
            &mut copied.pages,
            &mut copied.ranges,
            base,
            PAGE,
            from,
            to,
        );
    }

    /// Returns a readable pointer to this ordered window's previous host bytes
    /// at `[offset, offset + len)` so deferred `send::take` reads can preserve
    /// prior bytes in unmapped holes under `VICTORY_NO_CACHE_ZEROS=1`.
    pub(crate) fn ordered_fallback_ptr(&self, offset: usize, len: usize) -> Option<*const u8> {
        if !self.ordered() || offset.saturating_add(len) > self.len as usize {
            return None;
        }
        let data = self.data.load(Ordering::Acquire);
        if data.is_null() {
            return None;
        }
        // SAFETY: `offset + len <= self.len` and `self.ordered()` windows own
        // a persistently mapped host buffer of `self.len` bytes.
        Some(unsafe { data.add(offset).cast_const() })
    }

    /// Whether the window's bytes go up in the order of the submissions
    /// ([`windows_ordered`]).
    #[inline]
    pub(crate) fn ordered(&self) -> bool {
        self.ordered.load(Ordering::Acquire)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        self.read_now();
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        if self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from) {
            return false;
        }
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied.pages, copied.ranged(from, to));
        if same {
            crate::xfer::refreshed(crate::xfer::Path::RefreshKnown, to - from, 0, 0);
        }
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// Made to keep what shaders store because the view heap shows unordered
    /// views of it ([`uav_keep`]). Other copies that keep their stores
    /// (`VICTORY_WC_KEEP_STORES`, the arenas by address) keep their whole
    /// first take and whole copies of unwatched memory as before.
    fn keeps_card_stores(&self) -> bool {
        self.card.is_some()
            && self.changes_only.load(Ordering::Relaxed)
            && self.uav_shown.load(Ordering::Relaxed)
            && uav_keep()
    }

    /// [`UAV_REFRESHED`]: a refresh by `path` (guarded, watched, whole) took
    /// `bytes` into this copy, if the heap shows unordered views of it.
    fn count_uav_refresh(&self, path: usize, bytes: usize) {
        if bytes == 0 || !self.uav_shown.load(Ordering::Relaxed) {
            return;
        }
        let at = if self.card.is_some() { 0 } else { 6 } + path * 2;
        UAV_REFRESHED[at].fetch_add(bytes as u64, Ordering::Relaxed);
        UAV_REFRESHED[at + 1].fetch_add(1, Ordering::Relaxed);
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            let asking = std::time::Instant::now();
            let answer = crate::watch::writes(from, to, true);
            let asked = asking.elapsed().as_nanos() as u64;
            if let Some((now, written)) = answer {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = self.watched.load(Ordering::Relaxed) == GUARDED || crate::watch::guarded(from, to);
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, now, &written);
                // `VICTORY_GEOMETRY_TRACE`: what it took, and over what.
                #[cfg(feature = "diagnostics")]
                if crate::host::geomtrace::on() {
                    crate::host::geomtrace::took(self, None);
                }
                self.count_uav_refresh(if guarded { 0 } else { 1 }, copied);
                let path = if guarded { crate::xfer::Path::RefreshGuarded } else { crate::xfer::Path::RefreshWatched };
                crate::xfer::add(path, crate::xfer::f::ASK_NS, asked);
                crate::xfer::class(path);
                crate::xfer::refreshed(path, to - from, copied, usize::from(copied > 0));
                if guarded {
                    crate::xfer::why(crate::xfer::Why::GuardBlock, copied);
                }
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        crate::xfer::class(crate::xfer::Path::RefreshWhole);
        crate::xfer::refreshed(crate::xfer::Path::RefreshWhole, to - from, to - from, 1);
        crate::xfer::why(crate::xfer::Why::NotWatched, to - from);
        self.count_uav_refresh(2, to - from);
        #[cfg(feature = "diagnostics")]
        if crate::host::geomtrace::on() {
            crate::host::geomtrace::took(self, Some((from, to)));
        }
        // Kept for its stores: compared, not copied whole (`VICTORY_UAV_KEEP`).
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        let before_zeros = if no_cache_zeros {
            crate::host::thread_source_zero_count()
        } else {
            0
        };
        if self.keeps_card_stores() {
            let n = self.take(from, to, true);
            if no_cache_zeros && crate::host::thread_source_zero_count() != before_zeros {
                crate::prebuild_v2::note_transient_zero();
            }
            return n;
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // (A card copy without a CPU side reads nothing here: unobserved.)
        #[cfg(feature = "diagnostics")]
        let traced = crate::late_refresh::before(self.read_here());
        self.copy(from, to);
        if no_cache_zeros && crate::host::thread_source_zero_count() != before_zeros {
            crate::prebuild_v2::note_transient_zero();
        }
        #[cfg(feature = "diagnostics")]
        if let Some(before) = traced {
            crate::late_refresh::after(before, &[(from, to)]);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.twin().add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let ranged = if crate::watch::light() { copied.ranged(from, to) } else { 0 };
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        // Pages taken before and written since: in the order of their runs.
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        // `VICTORY_WINDOWS_ORDERED`: a page with no record of what was taken
        // of it, but a part of which was taken before and written since.
        let tracked = self.me.get().is_some();
        let mut unknown_again = false;
        if tracked && copied.parts.len() != copied.pages.len() {
            let n = copied.pages.len();
            copied.parts.resize(n, 0);
        }
        // `VICTORY_TAKE_ONCE`: a stale page this submission cannot need is
        // left stale (`crate::take_once`); the audit's pages to compare.
        let once = crate::take_once::look();
        let mut left = false;
        let mut audit: Vec<(usize, crate::take_once::Verdict, u8)> = Vec::new();
        // `VICTORY_SUBMIT_TAKE`: of a window with one side, the pages of the
        // submission's vertex and index views go by what they were at its
        // submit (`crate::submit_take`); `1` acts on it, `2` counts only, and
        // so does an ordered window (its bytes go up from title memory with
        // the sends).
        let submit = if self.plain_window() { crate::submit_take::current() } else { None };
        let act = crate::submit_take::mode() == 1 && !self.ordered();
        let mut served: Vec<usize> = Vec::new();
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let i = page - base;
            let taken = copied.pages[i].max(ranged);
            let mut stale = taken == 0 || write > taken;
            if stale
                && taken != 0
                && let Some(once) = &once
            {
                let (verdict, by) = once.stale(page, taken);
                if once.rule() {
                    if verdict == crate::take_once::Verdict::Spare {
                        // Left as it is, and still stale: whatever is
                        // submitted after its take takes it.
                        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                        once.left(((page + 1) * PAGE).min(end).min(to).saturating_sub((page * PAGE).max(start).max(from)));
                        left = true;
                        stale = false;
                    }
                } else {
                    audit.push((page, verdict, by));
                }
            }
            // (The page's bytes at the submit: put over what the take reads,
            // below, and stamped as taken at the key.)
            let mut from_snapshot = None;
            if let Some(snap) = &submit {
                if stale {
                    match snap.verdict(page, write, taken) {
                        Some(crate::submit_take::Verdict::Serve) if act => from_snapshot = Some(snap.key()),
                        Some(crate::submit_take::Verdict::Leave) if act => {
                            // As it is, and still stale: whatever is
                            // submitted after the write takes it.
                            left = true;
                            stale = false;
                        }
                        _ => {}
                    }
                } else {
                    snap.fresh_but_later(page, write, taken);
                }
            }
            if stale && once.is_some() {
                crate::take_once::taking(page, write, self.id);
            }
            if stale {
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let whole = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
                if whole {
                    copied.pages[i] = from_snapshot.map_or(now, |key| now.min(key));
                }
                if from_snapshot.is_some() {
                    served.push(page);
                }
                // (What was taken of the page is not known: if a part of it
                // was taken before the write, a reader may hold it.)
                if tracked && taken == 0 {
                    let part = copied.parts[i];
                    if part != 0 && write > part {
                        unknown_again = true;
                    }
                    if part == 0 && !whole {
                        copied.parts[i] = now;
                    }
                }
                // Cut where pages taken before meet pages never taken.
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        // `VICTORY_WINDOWS_ORDERED`: rewritten, maybe under a reader (before
        // the take: it goes up in order already). Also where what was taken
        // is not known ([`Copied::parts`]): treated as rewritten.
        if !again_at.is_empty() || unknown_again {
            self.rewritten();
        }
        let runs = by_parts(runs, &again_at, &crate::watch::parts_written(&again_at));
        crate::xfer::why(crate::xfer::Why::FirstTake, runs.iter().filter(|r| !r.2).map(|r| r.1 - r.0).sum());
        // The audit: before the take, what the rule would have left.
        if let Some(once) = &once {
            for (page, verdict, by) in audit {
                once.audited(verdict, by, self.differs_from_title((page * PAGE).max(from), ((page + 1) * PAGE).min(to)));
            }
        }
        // `VICTORY_LATE_REFRESH_TRACE`: the runs read, bracketed (`take_all`
        // returns when every part is done).
        #[cfg(feature = "diagnostics")]
        let traced = crate::late_refresh::before(self.read_here())
            .map(|b| (b, runs.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>()));
        // `VICTORY_GEOMETRY_TRACE`: the runs taken, for `update_free` to tell
        // of once the locks here are let go.
        #[cfg(feature = "diagnostics")]
        if crate::host::geomtrace::on() {
            crate::host::geomtrace::taking(runs.iter().copied());
        }
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        let run_spans: Vec<(usize, usize, bool)> = if no_cache_zeros {
            runs.to_vec()
        } else {
            Vec::new()
        };
        let (bytes, had_transient_zero) = self.take_all(runs);
        let transient_zero = no_cache_zeros && had_transient_zero;
        if transient_zero {
            crate::prebuild_v2::note_transient_zero();
            let copied = &mut *copied;
            for &(run_from, run_to, _) in &run_spans {
                victory_prebuild::transient_zero::invalidate_copied_state(
                    &mut copied.pages,
                    &mut copied.ranges,
                    base,
                    PAGE,
                    run_from,
                    run_to,
                );
            }
            victory_prebuild::transient_zero::invalidate_overlapping_ranges(
                &mut copied.ranges,
                from,
                to,
            );
        } else if crate::prebuild_v2::on() {
            // Direct guest CPU stores (both write-watched and unwatched/view
            // refreshes) supersede older GPU write intervals in CoherenceTracker (F-02).
            for &(run_from, run_to, _) in &run_spans {
                if run_from < run_to {
                    crate::prebuild_v2::record_cpu_copy(run_from as u64, (run_to - run_from) as u64);
                }
            }
        }
        // `VICTORY_SUBMIT_TAKE`: the pages captured at the submit, over what
        // was just read (after every part of the take is done).
        if let Some(snap) = submit.as_ref().filter(|_| !served.is_empty()) {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            for &page in &served {
                let (lo, hi) = ((page * PAGE).max(start).max(from), ((page + 1) * PAGE).min(end).min(to));
                if lo >= hi {
                    continue;
                }
                if let Some(bytes) = snap.bytes_of(page) {
                    // SAFETY: inside the window's mapping (`[lo, hi)` lies in
                    // the copy), which nothing else writes here: the parts of
                    // a refresh lie apart and the take is done.
                    unsafe { std::ptr::copy_nonoverlapping(bytes[lo - page * PAGE..].as_ptr(), self.twin().add(lo - start), hi - lo) };
                    crate::submit_take::put(hi - lo);
                    self.changed(lo - start, hi - start);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        if let Some((before, spans)) = traced {
            crate::late_refresh::after(before, &spans);
        }
        // (Not with a page left stale: the range is not all in the copy. Nor
        // with one taken from a snapshot: it holds the bytes of an earlier
        // asking. Nor when a transient remap/unmapped read substituted zeros.)
        if crate::watch::light() && !left && served.is_empty() && !transient_zero {
            // All of the range is in the copy as of this asking.
            copied.ranges[0] = (from, to, now);
            if to - from >= copied.ranges[1].1 - copied.ranges[1].0 {
                copied.ranges[1] = (from, to, now);
            }
        }
        bytes
    }

    /// The audit of `VICTORY_TAKE_ONCE=2`: whether title memory `[from, to)`
    /// differs from the copy's bytes now. `None` for a copy with no side
    /// here to compare with, or title memory that is not there.
    fn differs_from_title(&self, from: usize, to: usize) -> Option<bool> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        if from >= to || from < start || to > end || !self.audit_compares() {
            return None;
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(to - from, 0);
            if !crate::host::read_into(from as *const u8, title) {
                return None;
            }
            // SAFETY: inside the copy's mapping (checked above); the card
            // may be writing beside these bytes, which only makes a
            // difference seen.
            let copy = unsafe { std::slice::from_raw_parts(self.twin().add(from - start).cast_const(), to - from) };
            Some(copy != &title[..])
        })
    }

    /// Whether the audit of `VICTORY_TAKE_ONCE=2` may compare this copy's
    /// CPU side with title memory (review of 85c5f99, (d)). Not a placed
    /// copy or one the card holds alone (no CPU side), and not a window in
    /// card memory the CPU maps (`mapped`: a read there is slow, and the
    /// card's queued copies may not have run). With the geometry changes merged,
    /// not an ordered window either (`Shadow::ordered`): its bytes go up
    /// with each submission's own sends, and the CPU side may be ahead of
    /// or behind what the queued copies put.
    fn audit_compares(&self) -> bool {
        !(self.place.is_some() || self.card_direct() || self.mapped || self.ordered())
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    ///
    /// Returns `(bytes_copied, had_transient_zero)` with exact per-call /
    /// per-worker isolation so concurrent refreshes on unrelated shadows never
    /// produce false positives.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> (usize, bool) {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            let before = crate::host::thread_source_zero_count();
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return (bytes, crate::host::thread_source_zero_count() != before);
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        let had_zero = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let had_zero_worker = Arc::clone(&had_zero);
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            let before = crate::host::thread_source_zero_count();
            this.take(from, to, known);
            if crate::host::thread_source_zero_count() != before {
                had_zero_worker.store(true, Ordering::Relaxed);
            }
        });
        (bytes, had_zero.load(Ordering::Relaxed))
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        if crate::host::geomtrace::on() {
            crate::host::geomtrace::landed(self);
        }
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
        crate::prebuild_v2::notify_overlapping_shadows_stale(
            Some(self.id),
            self.start as usize + from,
            self.start as usize + to,
        );
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros, or preserve `held`
                // bytes under `VICTORY_NO_CACHE_ZEROS=1` so VRAM is not clobbered.)
                if no_cache_zeros {
                    // SAFETY: `[from, to)` lies inside the copy's CPU side.
                    let held_base = unsafe { self.twin().add(from - start).cast_const() };
                    crate::host::copy_mapped_preserving_from(
                        title.as_mut_ptr(),
                        from as *const u8,
                        held_base,
                        to - from,
                    );
                } else {
                    crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                }
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.twin().add(at - start), next - at) };
                    let same = title == held;
                    crate::xfer::record(
                        crate::xfer::Path::RefreshEcho,
                        crate::xfer::Work {
                            scanned: (next - at) as u64,
                            copied: if same { 0 } else { (next - at) as u64 },
                            skipped: if same { (next - at) as u64 } else { 0 },
                            ..Default::default()
                        },
                    );
                    if same {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        #[cfg(feature = "diagnostics")]
        self.took();
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        // No CPU side to compare with (`VICTORY_CARD_READONLY_DIRECT`), or
        // none that may be written now ([`windows_ordered`]).
        if self.ordered() || self.card_direct() && !self.changes_only.load(Ordering::Relaxed) {
            return self.copy(from, to);
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                return self.take_landed(from, to);
            }
            let diff = guard_diff();
            if known && diff != GuardDiff::Off && self.watched.load(Ordering::Relaxed) == GUARDED && !crate::host::upcheck::on() {
                // Never a compare against the card's memory the CPU maps
                // (`mapped`, write-combined through the bus): the CPU reads
                // it at a fraction of its own memory's speed, and that was
                // the diff's cost in the run of 2026-11-27 20:37. Those
                // blocks are written whole, as before.
                if !diff_reads_cheaply(self.mapped) {
                    GUARD_DIFF[5].fetch_add((to - from) as u64, Ordering::Relaxed);
                    return self.copy(from, to);
                }
                return self.take_diff(from, to, diff);
            }
            return self.copy(from, to);
        };
        // (A copy kept for its stores compares a page never taken too: the
        // CPU's side and the card's began as zeros both, and a shader may have
        // written the card's since.)
        let whole = !known && !self.keeps_card_stores() && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        let start = self.start as usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.twin().add(at - start), n) };
                // (Pages that are not there read as zeros, or preserve `held`
                // bytes under `VICTORY_NO_CACHE_ZEROS=1` so unmapped holes
                // never trigger `card_changed_runs` of zeros over GPU VRAM.)
                let had_hole = if no_cache_zeros {
                    crate::host::copy_mapped_preserving_from(
                        title.as_mut_ptr(),
                        at as *const u8,
                        held.as_ptr(),
                        n,
                    )
                } else {
                    crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                    false
                };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                let runs = if whole && !had_hole { vec![(0, n)] } else { refresh_runs(at, held, title) };
                for &(a, len) in &runs {
                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                    self.changed(at - start + a, at - start + a + len);
                }
                self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                let put: usize = runs.iter().map(|r| r.1).sum();
                crate::xfer::record(
                    crate::xfer::Path::RefreshCompare,
                    crate::xfer::Work {
                        ranges: runs.len() as u64,
                        scanned: n as u64,
                        copied: put as u64,
                        skipped: (n - put) as u64,
                        ..Default::default()
                    },
                );
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// [`Shadow::copy`] of `[from, to)` of guarded view memory the copy held
    /// before ([`guard_diff`]): title memory is read once, a 64 KiB piece at
    /// a time, and of each 4 KiB part only one that differs from the copy is
    /// written into it. What the copy holds afterwards is what the copy
    /// would hold: a part left alone holds those bytes already.
    fn take_diff(&self, from: usize, to: usize, mode: GuardDiff) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        // Compared, the same, written; parts written.
        let mut n = [0u64; 4];
        // Offsets of the parts written (for the card with `2`).
        let mut wrote: Vec<(usize, usize)> = Vec::new();
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        let mut any_hole = false;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let len = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..len];
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else writes there (no shader's range holds it, and
                // the parts of a refresh lie apart).
                let held = unsafe { std::slice::from_raw_parts_mut(self.twin().add(at - start), len) };
                // (Pages that are not there read as zeros, or preserve `held`
                // under `VICTORY_NO_CACHE_ZEROS=1`.)
                if no_cache_zeros {
                    if crate::host::copy_mapped_preserving_from(
                        title.as_mut_ptr(),
                        at as *const u8,
                        held.as_ptr(),
                        len,
                    ) {
                        any_hole = true;
                    }
                } else {
                    crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, len, false);
                }
                let parts = differing_parts(at, title, held);
                n[0] += len as u64;
                let differ: usize = parts.iter().map(|&(a, b)| b - a).sum();
                n[1] += (len - differ) as u64;
                if mode == GuardDiff::Audit {
                    // Counted only: the whole piece, as before.
                    held.copy_from_slice(title);
                    n[2] += len as u64;
                } else {
                    for &(a, b) in &parts {
                        held[a..b].copy_from_slice(&title[a..b]);
                        wrote.push((at - start + a, at - start + b));
                    }
                    n[2] += differ as u64;
                    n[3] += parts.len() as u64;
                }
                at += len;
            }
        });
        // (A snapshot taken meanwhile is told as before: it is cheap, and a
        // part left alone did not change.)
        self.changed(from - start, to - start);
        if mode == GuardDiff::Card || (any_hole && mode != GuardDiff::Audit) {
            // Only what changed goes up (see the switch, or preserving holes).
            let sent: u64 = wrote.iter().map(|r| (r.1 - r.0) as u64).sum();
            GUARD_DIFF[4].fetch_add((to - from) as u64 - sent, Ordering::Relaxed);
            self.card_changed_runs(wrote.into_iter());
        } else {
            self.card_changed(from - start, to - start);
        }
        for (i, v) in n.into_iter().enumerate() {
            GUARD_DIFF[i].fetch_add(v, Ordering::Relaxed);
        }
        crate::xfer::record(
            crate::xfer::Path::RefreshGuarded,
            crate::xfer::Work { scanned: n[0], ..Default::default() },
        );
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        self.took();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // An ordered window ([`windows_ordered`]): nothing is written here,
        // under the submissions on the card; the range goes up from title
        // memory with this submission's sends.
        if self.ordered() {
            if from >= to {
                return 0;
            }
            self.changed(from - start, to - start);
            self.own_changed(from - start, to - start);
            return to - from;
        }
        // Without its CPU side (`VICTORY_CARD_READONLY_DIRECT`): the range
        // goes up from title memory itself; nothing to copy here.
        if let Some(card) = self.card.as_ref().filter(|_| !self.window)
            && card.staging.get().is_none()
        {
            let _promoting = card.promoting.read().unwrap_or_else(|e| e.into_inner());
            if card.staging.get().is_none() {
                if from >= to {
                    return 0;
                }
                self.changed(from - start, to - start);
                self.card_changed(from - start, to - start);
                DIRECT[4].fetch_add((to - from) as u64, Ordering::Relaxed);
                return to - from;
            }
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.twin().add(from - start) };
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        let mut partial_valid: Option<Vec<(usize, usize)>> = None;
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            let mut upcheck_runs: Vec<(usize, usize)> = Vec::new();
            let mut upcheck_had_hole = false;
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                let dst = unsafe { self.twin().add(a) };
                if no_cache_zeros {
                    if let Some(runs) = crate::host::copy_mapped_valid_runs(
                        dst,
                        (start + a) as *const u8,
                        Some(dst.cast_const()),
                        b - a,
                    ) {
                        upcheck_had_hole = true;
                        upcheck_runs.extend(runs.into_iter().map(|(ra, rb)| (a + ra, a + rb)));
                    } else {
                        upcheck_runs.push((a, b));
                    }
                } else {
                    crate::host::copy_mapped(dst, (start + a) as *const u8, b - a, false);
                }
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
            if upcheck_had_hole {
                partial_valid = Some(upcheck_runs);
            }
        } else if no_cache_zeros {
            if let Some(runs) = crate::host::copy_mapped_valid_runs(
                at,
                from as *const u8,
                Some(at.cast_const()),
                to - from,
            ) {
                let base_off = from - start;
                partial_valid = Some(
                    runs.into_iter()
                        .map(|(ra, rb)| (base_off + ra, base_off + rb))
                        .collect(),
                );
            }
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        // Under `VICTORY_NO_CACHE_ZEROS=1`, skip marking unmapped hole subranges
        // as `card_changed` so existing VRAM bytes are never overwritten over holes.
        if let Some(runs) = partial_valid {
            for (ra, rb) in runs {
                if ra < rb {
                    self.changed(ra, rb);
                    self.card_changed(ra, rb);
                }
            }
        } else {
            self.changed(from - start, to - start);
            self.card_changed(from - start, to - start);
        }
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The view heap shows an unordered access view of this copy (the pass
    /// over the heap's buffer views, every look): counted from here on
    /// ([`UAV_REFRESHED`]), and with [`uav_keep`], a copy in the card's
    /// memory keeps what shaders store ([`Shadow::keep_stores`]).
    pub(crate) fn shown_unordered(&self) {
        // (Workers of the heap pass look at slots of one copy at once.)
        if self.uav_shown.swap(true, Ordering::Relaxed) {
            return;
        }
        if uav_keep() && self.card.is_some() && !self.changes_only.load(Ordering::Relaxed) {
            if self.card_direct() {
                UAV_KEEP_PROMOTED[0].fetch_add(1, Ordering::Relaxed);
                UAV_KEEP_PROMOTED[1].fetch_add(self.len, Ordering::Relaxed);
            }
            UAV_KEEP_PROMOTED[2].fetch_add(1, Ordering::Relaxed);
            self.keep_stores();
        }
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        if self.card_direct() {
            self.promote();
        }
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        // Queued when it was not set (`card_dirty_queue`).
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            DIRTY_CARDS.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// How often lists were recorded with shaders declared to write it, by
    /// any thread, since it was made.
    pub(crate) fn write_asks(&self) -> u64 {
        self.write_asks.load(Ordering::Relaxed)
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// Whether the view heap shows unordered views of it
    /// ([`Shadow::shown_unordered`]).
    pub(crate) fn unordered_shown(&self) -> bool {
        self.uav_shown.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.twin().add(from), bytes.len()) };
            // The CPU's side holds what the CPU sees of the copy; the card's
            // may hold other bytes (a source shaders wrote) that no compare
            // names if they are what it held before: owed to the landing
            // (`crate::land::placed`).
            crate::land::placed(std::ptr::from_ref(self) as usize, self.start as usize + from, self.start as usize + to);
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.twin()
    }

    /// The CPU side's bytes, made first if the copy has none
    /// ([`Shadow::promote`]).
    #[inline]
    fn twin(&self) -> *mut u8 {
        match &self.card {
            Some(card) if card.staging.get().is_none() && !self.window => self.promote(),
            _ => self.data.load(Ordering::Acquire),
        }
    }

    /// Whether this is a card copy without a CPU side
    /// (`VICTORY_CARD_READONLY_DIRECT=1`): its sends are read from title
    /// memory.
    pub(crate) fn card_direct(&self) -> bool {
        !self.window && self.card.as_ref().is_some_and(|c| c.staging.get().is_none())
    }

    /// `VICTORY_LATE_REFRESH_TRACE`: whether a refresh begun now reads its
    /// runs from title memory on this thread. Not for a card copy without a
    /// CPU side ([`Shadow::copy`] copies nothing; its sends read later).
    /// Once it has its CPU side it keeps it, so a copy found with one here
    /// is read; one found without may get it meanwhile, and its read is then
    /// counted as not observed (never as observed when it was not).
    #[cfg(feature = "diagnostics")]
    fn read_here(&self) -> bool {
        !self.card_direct()
    }

    /// Where a send of this card copy reads its bytes: the CPU side, or title
    /// memory itself for a copy without one ([`Shadow::card_direct`]), and
    /// which. Never makes the CPU side.
    pub(crate) fn card_source(&self) -> (*const u8, bool) {
        // (An ordered window's mapping is the buffer the card reads:
        // [`windows_ordered`].)
        if self.ordered() {
            return (self.start as *const u8, true);
        }
        let direct = self.card_direct();
        (self.data.load(Ordering::Acquire), direct)
    }

    /// The CPU side of a card copy as a buffer the card copies from, made
    /// first if the copy has none.
    pub(crate) fn card_staging(&self) -> Option<&ID3D12Resource> {
        let card = self.card.as_ref()?;
        if card.staging.get().is_none() {
            self.promote();
        }
        card.staging.get()
    }

    /// A card copy without a CPU side gets one: a shader is to write it, or
    /// a path that keeps the CPU side as the card's reference touched it.
    /// It is filled from title memory, which is what was sent from (the
    /// ranges not sent yet are in `dirty` and go up from it). Under the
    /// lock [`Shadow::copy`] holds shared, so no refresh skips a copy into
    /// the CPU side while it is filled. Returns the CPU side (title memory
    /// if it could not be made: then it stays without one).
    fn promote(&self) -> *mut u8 {
        let Some(card) = &self.card else {
            return self.data.load(Ordering::Acquire);
        };
        let _promoting = card.promoting.write().unwrap_or_else(|e| e.into_inner());
        if card.staging.get().is_some() {
            return self.data.load(Ordering::Acquire);
        }
        let Some((buffer, data)) = host().and_then(|h| h.shared_buffer(card.size)) else {
            tracing::error!(start = format_args!("{:#x}", self.start), len = self.len, "no CPU side could be made for a card copy a shader writes (VICTORY_CARD_READONLY_DIRECT)");
            return self.data.load(Ordering::Acquire);
        };
        crate::host::name(&buffer, || format!("title buffer {:#x}+{:#x} (made on its first write)", self.start, self.len));
        let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
        let before_zeros = if no_cache_zeros {
            crate::host::thread_source_zero_count()
        } else {
            0
        };
        crate::host::copy_mapped(data, self.start as usize as *const u8, self.len as usize, false);
        if no_cache_zeros && crate::host::thread_source_zero_count() != before_zeros {
            crate::prebuild_v2::note_transient_zero();
            self.mark_pages_stale(self.start as usize, (self.start + self.len) as usize);
        }
        // The pointer first, then the buffer: whoever finds the buffer finds
        // the pointer too.
        self.data.store(data, Ordering::Release);
        let _ = card.staging.set(buffer);
        DIRECT[0].fetch_sub(1, Ordering::Relaxed);
        DIRECT[1].fetch_sub(card.size, Ordering::Relaxed);
        DIRECT[2].fetch_add(1, Ordering::Relaxed);
        DIRECT[3].fetch_add(card.size, Ordering::Relaxed);
        data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.twin().add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((card.staging.get(), before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.twin().add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.twin().add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        // (No buffer to ask for its width: retirement counts its bytes.)
        let _ = shadow.width.set(len);
        if card {
            shadow.card = Some(Card {
                staging: std::sync::OnceLock::from(none()),
                promoting: RwLock::default(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.twin().add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.twin().add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.pages.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: std::sync::OnceLock::from(buffer),
            promoting: std::sync::RwLock::default(),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
                me: Default::default(),
            size: len as u64,
        });
        Some(shadow)
    }

    /// 1B (`VICTORY_CARD_READONLY_DIRECT`): a card copy made without a CPU
    /// side takes a refresh without copying anything (the range is only
    /// noted to go up, and its sends read title memory itself), and gets a
    /// CPU side holding title memory's bytes on the first declared write.
    #[test]
    fn a_copy_no_shader_writes_has_no_cpu_side_until_one_does() {
        const LEN: usize = 2 * PIECE;
        let title = memory(LEN, false);
        let Some((card_side, _)) = crate::host::host().and_then(|h| h.shared_buffer(LEN as u64)) else {
            return; // no host GPU
        };
        let mut shadow = Shadow::new(card_side, title as *mut u8, 0, title as u64, LEN as u64);
        shadow.card = Some(Card {
            staging: std::sync::OnceLock::new(),
            promoting: std::sync::RwLock::default(),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
                me: Default::default(),
            size: LEN as u64,
        });
        super::DIRECT[0].fetch_add(1, Ordering::Relaxed);
        super::DIRECT[1].fetch_add(LEN as u64, Ordering::Relaxed);
        // SAFETY: our memory, `LEN` bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title as *mut u8, LEN) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        assert!(shadow.card_direct());
        assert_eq!(shadow.card_source(), (title as *const u8, true));
        let sent_before = super::DIRECT[4].load(Ordering::Relaxed);
        assert_eq!(shadow.copy(title + 100, title + PIECE + 50), PIECE - 50);
        assert!(super::DIRECT[4].load(Ordering::Relaxed) >= sent_before + (PIECE - 50) as u64);
        let card = shadow.card.as_ref().unwrap();
        assert_eq!(*card.dirty.lock().unwrap(), vec![(100, PIECE + 50)]);
        assert!(card.staging.get().is_none(), "a refresh makes no CPU side");
        // A declared write: the CPU side is made, from title memory.
        let promoted = super::DIRECT[2].load(Ordering::Relaxed);
        shadow.writing(title + 64, 64);
        assert!(!shadow.card_direct());
        assert!(card.staging.get().is_some());
        assert!(super::DIRECT[2].load(Ordering::Relaxed) > promoted);
        let twin = shadow.twin();
        assert_ne!(twin as usize, title);
        // SAFETY: the CPU side's mapping, `LEN` bytes.
        assert!(unsafe { std::slice::from_raw_parts(twin, LEN) } == bytes);
        assert_eq!(shadow.card_source(), (twin.cast_const(), false));
        // From here on a refresh copies into it as before.
        bytes[200] ^= 0xff;
        shadow.copy(title + 200, title + 201);
        // SAFETY: as above.
        assert_eq!(unsafe { *twin.add(200) }, bytes[200]);
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.twin() as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.twin() as usize) == bytes(many.twin() as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

#[track_caller]
fn buffers() -> Held<std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>>> {
    let site = std::panic::Location::caller();
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    if crate::object::in_go() {
        BUFFERS_CHANGED_IN_GO.fetch_add(1, Ordering::Relaxed);
    }
    Held::new(map, crate::spikes::k::BUFFERS_HELD, site)
}

/// A write lock's guard that says, when let go, how long it was held and
/// where it was taken (the spike lines: who held readers up).
struct Held<G> {
    guard: G,
    since: Option<std::time::Instant>,
    kind: usize,
    site: &'static std::panic::Location<'static>,
}

impl<G> Held<G> {
    fn new(guard: G, kind: usize, site: &'static std::panic::Location<'static>) -> Self {
        Held { guard, since: crate::spikes::now(), kind, site }
    }
}

impl<G> std::ops::Deref for Held<G> {
    type Target = G;
    fn deref(&self) -> &G {
        &self.guard
    }
}

impl<G> std::ops::DerefMut for Held<G> {
    fn deref_mut(&mut self) -> &mut G {
        &mut self.guard
    }
}

impl<G> Drop for Held<G> {
    fn drop(&mut self) {
        let site = self.site;
        crate::spikes::since(self.kind, self.since, || (crate::spikes::site(site), 0));
    }
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);
/// Of those, by a thread freeing objects whose last release had waited for
/// thin lists (`crate::object::in_go`).
static BUFFERS_CHANGED_IN_GO: AtomicU64 = AtomicU64::new(0);

/// For the thin lists' line, since the start: how often the buffers' table
/// was taken to be changed (each makes every thread that remembered a
/// buffer look it up again), and how often of those in a go.
pub(crate) fn buffers_changed() -> [u64; 2] {
    [BUFFERS_CHANGED.load(Ordering::Relaxed), BUFFERS_CHANGED_IN_GO.load(Ordering::Relaxed)]
}

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let gone = buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    if let Some(shadow) = gone.and_then(|e| e.shadow) {
        placed_left(&shadow);
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let gone = buffers().remove(&(start, resource));
    if let Some(shadow) = gone.and_then(|e| e.shadow) {
        placed_left(&shadow);
        crate::prebuild_v2::on_shadow_retired(shadow.id);
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Every copy in place in the tables (window or title buffer), by start
/// and identity: its end, whether a window, its key's second half (a
/// window's length, a buffer's resource). Noted under the table's write
/// lock before the copy's making ticket goes ([`placed_add`]), so that a
/// change of mapping finds either the ticket ([`making_changed`]) or the
/// entry, at every instant; taken off wherever the copy leaves its table
/// ([`placed_left`]). Few (one title buffer in every gameplay session measured).
struct PlacedIndex {
    /// By (start, serial).
    by_start: BTreeMap<(u64, u64), PlacedEntry>,
    /// How many entries have each length: the longest is the last, and a
    /// change looks from that far below it.
    lens: BTreeMap<u64, usize>,
    /// How many entries end at each address: the highest end is the last.
    ends: BTreeMap<u64, usize>,
}

/// The lowest start and highest end of every entry of [`PLACED`] (`MAX`, 0:
/// none), set under its lock: a change of mapping outside them has nothing
/// in place over it, and looks at no table ([`in_place_let_go`]). Every copy
/// in place enters a table only where it enters [`PLACED`] first (`lookup`,
/// [`loose`]).
static PLACED_BOUNDS: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];

fn placed_bounds(placed: &PlacedIndex) {
    PLACED_BOUNDS[0].store(placed.by_start.first_key_value().map_or(u64::MAX, |(key, _)| key.0), Ordering::Release);
    PLACED_BOUNDS[1].store(placed.ends.last_key_value().map_or(0, |(&end, _)| end), Ordering::Release);
}

struct PlacedEntry {
    len: u64,
    window: bool,
    second: u64,
}

static PLACED: Mutex<PlacedIndex> = Mutex::new(PlacedIndex { by_start: BTreeMap::new(), lens: BTreeMap::new(), ends: BTreeMap::new() });

/// The next copy in place's serial (from 1).
static PLACED_SERIAL: AtomicU64 = AtomicU64::new(1);

/// In place and let go at a change of mapping although the bounded looks
/// of [`in_place_let_go`] did not find it: since the start, since the last
/// line ([`placed_missed_counts`]).
static PLACED_MISSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// (Since the start, since the last call.)
pub(crate) fn placed_missed_counts() -> (u64, u64) {
    (PLACED_MISSED[0].load(Ordering::Relaxed), PLACED_MISSED[1].swap(0, Ordering::Relaxed))
}

/// `shadow` goes into its table under (`shadow.start`, `second`): noted
/// if in place. Called with the table's write lock held, before
/// [`making_end`].
fn placed_add(shadow: &Arc<Shadow>, second: u64, window: bool) {
    if shadow.place.is_none() {
        return;
    }
    let mut placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    let PlacedIndex { by_start, lens, ends } = &mut *placed;
    if by_start.insert((shadow.start, shadow.serial), PlacedEntry { len: shadow.len, window, second }).is_none() {
        *lens.entry(shadow.len).or_insert(0) += 1;
        *ends.entry(shadow.start + shadow.len).or_insert(0) += 1;
    }
    placed_bounds(&placed);
}

/// One fewer of `key` in a count of entries.
fn uncount(counts: &mut BTreeMap<u64, usize>, key: u64) {
    if let Some(n) = counts.get_mut(&key) {
        *n -= 1;
        if *n == 0 {
            counts.remove(&key);
        }
    }
}

/// `shadow` left its table (or was never put in it).
fn placed_left(shadow: &Shadow) {
    if shadow.place.is_none() {
        return;
    }
    let mut placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    let PlacedIndex { by_start, lens, ends } = &mut *placed;
    if let Some(entry) = by_start.remove(&(shadow.start, shadow.serial)) {
        uncount(lens, entry.len);
        uncount(ends, shadow.start + entry.len);
        placed_bounds(&placed);
    }
}

/// The copies in place over `[at, end)` still in the tables, taken out:
/// one look of the index from its longest entry below `at`; then, for each
/// table with a candidate, a look under its read lock, and its write lock
/// only if a candidate is still there. Found by serial (an ordinary copy's
/// is 0, never an entry's).
fn placed_missed(at: u64, end: u64) -> Vec<Arc<Shadow>> {
    let over: Vec<(u64, u64, bool, u64)> = {
        let placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
        let longest = placed.lens.last_key_value().map_or(0, |(&len, _)| len);
        placed
            .by_start
            .range((at.saturating_sub(longest), 0)..(end, 0))
            .filter(|(key, e)| key.0 + e.len > at)
            .map(|(&(start, serial), e)| (start, serial, e.window, e.second))
            .collect()
    };
    #[cfg(test)]
    test_pause(5);
    let mut gone = Vec::new();
    let same = |s: &Arc<Shadow>, serial: u64| s.place.is_some() && s.serial == serial;
    let windows: Vec<_> = over.iter().filter(|o| o.2).map(|&(start, serial, _, len)| ((start, len), serial)).collect();
    let still = |map: &BTreeMap<(u64, u64), Arc<Shadow>>| windows.iter().any(|(key, serial)| map.get(key).is_some_and(|s| same(s, *serial)));
    if !windows.is_empty() && still(&LOOSE.read().unwrap_or_else(|e| e.into_inner())) {
        let mut map = loose_write();
        for (key, serial) in &windows {
            if map.get(key).is_some_and(|s| same(s, *serial)) {
                gone.extend(map.remove(key));
            }
        }
    }
    let buffers_over: Vec<_> = over.iter().filter(|o| !o.2).map(|&(start, serial, _, resource)| ((start, resource as usize), serial)).collect();
    let held = |e: &Entry, serial: u64| e.shadow.as_ref().is_some_and(|s| same(s, serial));
    if !buffers_over.is_empty() && {
        let map = buffers_read();
        buffers_over.iter().any(|(key, serial)| map.get(key).is_some_and(|e| held(e, *serial)))
    } {
        let mut map = buffers();
        for (key, serial) in &buffers_over {
            if let Some(entry) = map.get_mut(key)
                && held(entry, *serial)
            {
                gone.extend(entry.shadow.take());
            }
        }
    }
    for shadow in &gone {
        placed_left(shadow);
    }
    gone
}

/// Test only: how many entries the index holds.
#[cfg(test)]
pub(crate) fn test_placed_entries() -> usize {
    PLACED.lock().unwrap_or_else(|e| e.into_inner()).by_start.len()
}

/// Test only: makes the next window or buffer copy (`start`, `len`,
/// whether a window) in place of the real making.
#[cfg(test)]
pub(crate) type TestMake = Arc<dyn Fn(u64, u64, bool) -> Option<Arc<Shadow>> + Send + Sync>;
#[cfg(test)]
pub(crate) static TEST_MAKE: Mutex<Option<TestMake>> = Mutex::new(None);

/// Test only: a publisher stops once at `point` (1: a window after its
/// table is unlocked, 2: a buffer's copy after; 3, 4: the same before
/// their table is locked, the making ticket still there; 5: a change of
/// mapping after its look of the index; 6: renderer port 1 after placing,
/// before counting; 7: renderer port 1 with a region opened, before it is
/// kept; 8: a change of mapping after its first mark, before the counts)
/// until let go.
#[cfg(test)]
#[allow(clippy::type_complexity)]
static PAUSE: Mutex<Option<(u8, std::sync::mpsc::SyncSender<()>, std::sync::mpsc::Receiver<()>)>> = Mutex::new(None);

#[cfg(test)]
pub(crate) fn test_pause(point: u8) {
    let taken = {
        let mut pause = PAUSE.lock().unwrap_or_else(|e| e.into_inner());
        if pause.as_ref().is_some_and(|p| p.0 == point) { pause.take() } else { None }
    };
    if let Some((_, reached, go)) = taken {
        let _ = reached.send(());
        let _ = go.recv();
    }
}

/// Test only: the next publisher to reach `point` stops; (reached, go).
#[cfg(test)]
pub(crate) fn test_pause_at(point: u8) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::SyncSender<()>) {
    let (reached_tx, reached) = std::sync::mpsc::sync_channel(1);
    let (go, go_rx) = std::sync::mpsc::sync_channel(1);
    *PAUSE.lock().unwrap_or_else(|e| e.into_inner()) = Some((point, reached_tx, go_rx));
    (reached, go)
}

/// Test only: `shadow` (in place) put in the tables as a window
/// (`resource` `None`) or as the copy of a title buffer registered here.
#[cfg(test)]
pub(crate) fn test_publish_placed(shadow: &Arc<Shadow>, resource: Option<usize>) {
    match resource {
        None => {
            let mut map = loose_write();
            placed_add(shadow, shadow.len, true);
            map.insert((shadow.start, shadow.len), shadow.clone());
        }
        Some(resource) => {
            let mut map = buffers();
            placed_add(shadow, resource as u64, false);
            map.insert((shadow.start, resource), Entry { end: shadow.start + shadow.len, shadow: Some(shadow.clone()) });
        }
    }
}

/// Test only: whether the tables still serve `shadow`.
#[cfg(test)]
pub(crate) fn test_served(shadow: &Arc<Shadow>, resource: Option<usize>) -> bool {
    match resource {
        None => loose_write().get(&(shadow.start, shadow.len)).is_some_and(|s| Arc::ptr_eq(s, shadow)),
        Some(resource) => buffers().get(&(shadow.start, resource)).and_then(|e| e.shadow.as_ref()).is_some_and(|s| Arc::ptr_eq(s, shadow)),
    }
}

/// Test only: the copy `slot` alone holds goes (dropped where it lies) and
/// an ordinary copy of `[start, start + len)` over `buffer` takes its
/// place: a new copy at the old one's address, as the allocator may give.
#[cfg(test)]
pub(crate) fn test_reuse_as_ordinary(slot: &mut Arc<Shadow>, buffer: ID3D12Resource, data: *mut u8, start: u64, len: u64) {
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    *Arc::get_mut(slot).expect("held alone") = Shadow::new(buffer, data, gpu, start, len);
}

/// Test only: a copy in place of `[start, start + len)` from `placed`.
#[cfg(test)]
pub(crate) fn test_placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Arc<Shadow> {
    Arc::new(Shadow::placed(placed, start, len, window))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    crate::prebuild_v2::on_guest_remap(at, len);
    making_changed(at, at.saturating_add(len));
    in_place_let_go_marked(at, len)
}

/// [`in_place_let_go`] with the making tickets over the change already
/// marked ([`making_changed`]).
pub(crate) fn in_place_let_go_marked(at: u64, len: u64) -> u64 {
    use crate::spikes::{k, timer};
    let end = at.saturating_add(len);
    // Outside every copy in place: no table looked at. (A copy whose making
    // ticket was gone when the tickets were marked was in [`PLACED`] before
    // its ticket went, and the ticket's lock orders the two: its bounds are
    // seen here. One whose ticket was there is not published.)
    if end <= PLACED_BOUNDS[0].load(Ordering::Acquire) || at >= PLACED_BOUNDS[1].load(Ordering::Acquire) {
        return 0;
    }
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    // Looked for under the read locks first: a change of mapping nearly
    // never has anything in place over it, and the write locks waited for
    // every thread that made a window under them (a card buffer made with
    // the windows' lock held) and, for the buffers', made every thread look
    // its buffers up again ([`BUFFERS_CHANGED`]). Run of 2026-11-30 17:09:
    // 132.7 ms in 326 changes of one frame, their thread on the CPU 6.4 ms.
    // The read look sees what the write look saw: a read waits for a writer
    // that is putting a window in place, as the write did. One put in place
    // after the look is missed either way (as before: making one does not
    // hold the mapping); what is found is taken out under the write lock.
    let in_window = |key: &(u64, u64), shadow: &Arc<Shadow>| shadow.place.is_some() && key.0 + key.1 > at;
    let max_loose = MAX_LOOSE_LEN.load(Ordering::Acquire).max(WINDOW);
    let loose_has = {
        let _wait = timer(k::FREE_LOOSE_LOOK);
        LOOSE.read().unwrap_or_else(|e| e.into_inner()).range((at.saturating_sub(max_loose), 0)..(end, 0)).any(|(key, s)| in_window(key, s))
    };
    if loose_has {
        let _held = timer(k::FREE_LOOSE_TAKE);
        let mut map = loose_write();
        let keys: Vec<(u64, u64)> = map.range((at.saturating_sub(max_loose), 0)..(end, 0)).filter(|(key, s)| in_window(key, s)).map(|(key, _)| *key).collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    // As `lookup` finds a buffer: among the 256 that start below.
    let in_buffer = |entry: &Entry| entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some());
    let buffers_have = {
        let _wait = timer(k::FREE_BUFFERS_LOOK);
        buffers_read().range(..(end, 0)).rev().take(256).any(|(_, e)| in_buffer(e))
    };
    if buffers_have {
        let _held = timer(k::FREE_BUFFERS_TAKE);
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if in_buffer(entry) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    // Those the looks above miss: a window that begins more than one cell
    // (4 MiB) below the change, a title buffer with more than 256 others
    // beginning between it and the change's end. Exact: every copy in place
    // there is in [`PLACED`].
    for shadow in &gone {
        placed_left(shadow);
        crate::prebuild_v2::on_shadow_retired(shadow.id);
    }
    let missed = placed_missed(at, end);
    if !missed.is_empty() {
        PLACED_MISSED[0].fetch_add(missed.len() as u64, Ordering::Relaxed);
        PLACED_MISSED[1].fetch_add(missed.len() as u64, Ordering::Relaxed);
        if PLACED_MISSED[0].load(Ordering::Relaxed) <= 8 {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                len,
                missed = missed.len(),
                "title memory in place let go at a change of its mapping that the bounded looks missed"
            );
        }
        gone.extend(missed);
    }
    let n = gone.len() as u64;
    crate::spikes::count(k::FREE_FOUND, u64::from(n > 0));
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = loose_write();
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// A copy, made already, of a title buffer that overlaps `[address, end)`
/// (buffer objects only, not windows outside them).
pub(crate) fn overlapping(address: u64, end: u64) -> Option<Arc<Shadow>> {
    buffers_read()
        .range(..(end, 0))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address && e.shadow.is_some())
        .and_then(|(_, e)| e.shadow.clone())
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if let Some(shadow) = &entry.shadow {
        return Some(shadow.clone());
    }
    // Made outside the lock, as a window is ([`loose`]): every view a draw
    // names reads this map.
    let (start, stop, asked) = (key.0, entry.end, len);
    let making = match making_take(BUFFER_COPIES, start, stop) {
        Ok(ours) => ours,
        Err(theirs) => {
            drop(map);
            theirs.wait();
            return lookup(address, asked, any);
        }
    };
    drop(map);
    let _undone = Undone(making.clone());
    let made = make_buffer_copy(start, stop - start);
    #[cfg(test)]
    test_pause(4);
    let mut map = buffers();
    // In the index before the ticket goes (taken off below if it is not
    // published): a change of mapping sees one or the other.
    if let Some(shadow) = &made {
        placed_add(shadow, key.1 as u64, false);
    }
    making_end(&making);
    let now = map.get_mut(&key).filter(|e| e.end == stop);
    match (made, now) {
        (None, _) => {
            drop(map);
            making.finish();
            None
        }
        (Some(shadow), Some(entry)) if entry.shadow.is_none() && !(shadow.place.is_some() && making.stale.load(Ordering::Acquire)) => {
            carded(&shadow);
            entry.shadow = Some(shadow.clone());
            drop(map);
            crate::prebuild_v2::register_shadow(&shadow);
            #[cfg(test)]
            test_pause(2);
            making.finish();
            Some(shadow)
        }
        // The buffer went, or its memory changed under a copy made in
        // place: not published; looked up again.
        (Some(shadow), _) => {
            drop(map);
            placed_left(&shadow);
            making.finish();
            crate::host::retire(shadow);
            lookup(address, asked, any)
        }
    }
}

/// The copy of title buffer `[start, start + len)`, made (outside the
/// buffers' lock: [`lookup`]).
fn make_buffer_copy(start: u64, len: u64) -> Option<Arc<Shadow>> {
    #[cfg(test)]
    if let Some(make) = TEST_MAKE.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return make(start, len, false);
    }
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
    // title's 32-bit graphics heap in place, big or not.
    if let Some(placed) = crate::port::place_for(start, len, false) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    if !big && let Some(placed) = crate::inplace::place_for(start, len, false) {
        return Some(Arc::new(Shadow::placed(placed, start, len, false)));
    }
    // A big one, with `cards`: shaders get a buffer in the card's own
    // memory, and the one made here is the CPU's side; with
    // `VICTORY_CARD_READONLY_DIRECT=1` none is made until a shader is
    // declared to write the copy (`Shadow::promote`).
    let on_card = card_for(size);
    let direct = on_card.is_some() && readonly_direct();
    let (staging, data) = if direct {
        (None, start as usize as *mut u8)
    } else {
        match host().and_then(|h| h.shared_buffer(size)) {
            Some((buffer, data)) => (Some(buffer), data),
            None => {
                if on_card.is_some() {
                    CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                }
                return None;
            }
        }
    };
    if let Some(staging) = &staging {
        crate::host::name(staging, || format!("title buffer {:#x}+{len:#x}", start));
    }
    let (buffer, card) = match (on_card, staging) {
        (Some(on_card), staging) => {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", start));
            if victory_core::logging::detail_events() {
                tracing::info!(
                    start = format_args!("{:#x}", start),
                    len,
                    direct,
                    "a buffer's host copy is in the card's memory"
                );
            }
            if direct {
                DIRECT[0].fetch_add(1, Ordering::Relaxed);
                DIRECT[1].fetch_add(size, Ordering::Relaxed);
            }
            let card = Card {
                staging: staging.map_or_else(std::sync::OnceLock::new, std::sync::OnceLock::from),
                promoting: RwLock::default(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
            me: Default::default(),
                size,
            };
            (on_card, Some(card))
        }
        (None, Some(staging)) => (staging, None),
        (None, None) => return None,
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    if len >= 16 << 20 {
        tracing::info!(
            start = format_args!("{:#x}", start),
            len,
            "large buffer copied to the host"
        );
    } else {
        tracing::debug!(
            start = format_args!("{:#x}", start),
            len,
            "buffer copied to the host"
        );
    }
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.card = card;
    Some(Arc::new(shadow))
}

/// A new copy with a side on the card is known to those that bring such
/// sides up to date (with its map's lock held, as when it was made there).
fn carded(shadow: &Arc<Shadow>) {
    if shadow.card.is_some() {
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
        if let Some(card) = &shadow.card {
            let _ = card.me.set(Arc::downgrade(shadow));
            // Touched before it could be queued: queued now.
            if card.touched.load(Ordering::Acquire) {
                DIRTY_CARDS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(shadow));
            }
        }
    }
}

/// A copy being made outside its map's lock ([`loose`], [`lookup`]): who
/// asks for memory it covers waits for it alone, and a change of mapping
/// over it marks it ([`in_place_let_go`]) so that one made in place is not
/// published.
#[derive(Default, Debug)]
struct Making {
    done: Mutex<bool>,
    finished: std::sync::Condvar,
    stale: std::sync::atomic::AtomicBool,
}

impl Making {
    fn wait(&self) {
        let mut done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        while !*done {
            done = self.finished.wait(done).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn finish(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.finished.notify_all();
    }
}

/// Which map a copy being made goes into.
const WINDOWS: u8 = 0;
const BUFFER_COPIES: u8 = 1;

/// The copies being made now: map, start, end. Taken with the map's lock
/// held (or alone).
static MAKING: Mutex<Vec<(u8, u64, u64, Arc<Making>)>> = Mutex::new(Vec::new());

/// `[start, end)` of `map` to be made by the caller (`Ok`), or the copy
/// being made over it by another thread to wait for (`Err`): looked at and
/// taken in one step under [`MAKING`]'s lock.
fn making_take(map: u8, start: u64, end: u64) -> Result<Arc<Making>, Arc<Making>> {
    let mut making = MAKING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = making.iter().find(|m| m.0 == map && m.1 < end && start < m.2) {
        return Err(m.3.clone());
    }
    let ours = Arc::new(Making::default());
    making.push((map, start, end, ours.clone()));
    Ok(ours)
}

/// Whatever happens while a copy is made (a panic in the driver's call
/// included): its place is given up and those waiting are woken.
struct Undone(Arc<Making>);

impl Drop for Undone {
    fn drop(&mut self) {
        making_end(&self.0);
        self.0.finish();
    }
}

fn making_end(making: &Arc<Making>) {
    MAKING.lock().unwrap_or_else(|e| e.into_inner()).retain(|m| !Arc::ptr_eq(&m.3, making));
}

/// A change of mapping over `[start, end)`: what is being made in place there
/// is not published.
pub(crate) fn making_changed(start: u64, end: u64) {
    for m in MAKING.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|m| m.1 < end && start < m.2) {
        m.3.stale.store(true, Ordering::Release);
    }
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let asked = std::env::var("VICTORY_WINDOW_KB").ok();
        let kb = asked.as_deref().and_then(|v| v.trim().parse::<u64>().ok());
        let bytes = grid(kb);
        // Said once, in release builds too: a value that is not taken gave
        // 4 MiB without a word, and a run then measured the default.
        if let Some(asked) = &asked
            && kb.and_then(|kb| kb.checked_mul(1024)) != Some(bytes)
        {
            tracing::warn!(
                "VICTORY_WINDOW_KB={asked:?} is not taken (a power of two from 64 to 4096 is): the windows' grid stays {} KiB",
                bytes >> 10
            );
        }
        tracing::info!(
            "windows of asks that give a length are cut on a grid of {} KiB (VICTORY_WINDOW_KB: {}; asks without a length keep 4096 KiB)",
            bytes >> 10,
            asked.as_deref().map_or("unset".to_owned(), |v| format!("{v:?}"))
        );
        bytes
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = loose_write();
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    by_address_at(Some(start), len)
}

/// [`by_address`] of memory that is nobody's but the copy's: its CPU side is
/// the only CPU memory it has, and stands for title memory too (its `start`
/// is the CPU side's mapping). What is written there goes up with
/// [`Shadow::resend`]; nothing refreshes it ([`crate::memory`]'s arenas with
/// `VICTORY_ARENA_ONE_SIDE`).
pub(crate) fn by_address_own(len: u64) -> Option<Arc<Shadow>> {
    by_address_at(None, len)
}

/// Whether `shadow` is still the copy of a title buffer the title holds:
/// the buffer it was made for is not released, and the copy was not taken
/// out of the tables (`in_place_let_go`).
pub(crate) fn still_held(shadow: &Arc<Shadow>) -> bool {
    let map = buffers_read();
    map.range((shadow.start, 0)..=(shadow.start, usize::MAX))
        .any(|(_, e)| e.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, shadow)))
}

fn by_address_at(start: Option<u64>, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // None more while commit is critical (`crate::commit`): an arena is
    // charged three times (its CPU side, its card side and the card's charge
    // of that), and a page without one is read as zeros, where the process
    // out of commit is killed.
    if crate::commit::critical() {
        crate::commit::COUNTS[crate::commit::ARENAS_REFUSED].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let (staging, data) = host.shared_buffer(len)?;
    let start = start.unwrap_or(data as u64);
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len).or_else(|| {
            USED.fetch_sub(len, Ordering::Relaxed);
            None
        })
    } else {
        if room {
            USED.fetch_sub(len, Ordering::Relaxed);
        }
        None
    };
    let buffer = match on_card {
        Some(buffer) => {
            BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
            buffer
        }
        None => {
            let (buffer, _) = host.shared_buffer(len)?;
            BY_ADDRESS_BYTES[1].fetch_add(len, Ordering::Relaxed);
            buffer
        }
    };
    BY_ADDRESS_BYTES[0].fetch_add(len, Ordering::Relaxed);
    crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging: std::sync::OnceLock::from(staging),
        promoting: RwLock::default(),
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
                me: Default::default(),
        size: len,
    });
    let shadow = Arc::new(shadow);
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
        if let Some(card) = &shadow.card {
            let _ = card.me.set(Arc::downgrade(&shadow));
            // Touched before it could be queued: queued now.
            if card.touched.load(Ordering::Acquire) {
                DIRTY_CARDS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&shadow));
            }
        }
    Some(shadow)
}

impl Shadow {
    /// Whether this is a window in the PC's memory or in card memory the CPU
    /// maps, with one buffer: the one a slot that shows it shows.
    pub(crate) fn plain_window(&self) -> bool {
        self.window && self.card.is_none() && self.place.is_none()
    }

    /// Whether the copy lies in card memory the CPU maps
    /// ([`window_mapped_for`]).
    #[cfg(test)]
    pub(crate) fn in_mapped_card(&self) -> bool {
        self.mapped
    }

    /// [`Shadow::plain_window`], and never asked for without a length: the
    /// lookup of an ask with a length names it by the grid alone, the same
    /// window each time (a tail is the longest alive when it is asked for).
    pub(crate) fn plain_sized_window(&self) -> bool {
        self.plain_window() && self.unsized_asks.load(Ordering::Relaxed) == 0
    }

    /// The pass keeps the copy for a slot (`VICTORY_PASS_SHOWN_ONLY`, or
    /// that switched off): not one it keeps no hold of any more.
    pub(crate) fn pass_kept(&self) {
        if self.unkept.load(Ordering::Relaxed) != 0 {
            self.unkept.store(0, Ordering::Relaxed);
        }
    }

    /// The pass over a heap's buffer views keeps no hold of the window for a
    /// slot (`VICTORY_PASS_SHOWN_ONLY`), in `phase` of the switch; returns
    /// its bytes the first time in that phase.
    pub(crate) fn pass_unkept(&self, phase: u32) -> Option<u64> {
        (self.unkept.swap(phase, Ordering::Relaxed) != phase).then_some(self.len)
    }
}

/// Windows the sweep let go of after the pass over a heap's views kept no
/// hold of them (`VICTORY_PASS_SHOWN_ONLY`), by (start, length), with when
/// (`crate::host::now_ms`); and whether there are any (one load for each
/// window made while there are none).
static UNKEPT_GONE: Mutex<Option<std::collections::HashMap<(u64, u64), u64>>> = Mutex::new(None);
static UNKEPT_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Since the start: such windows let go and their bytes; those made again
/// within [`UNKEPT_REMADE_MS`] and their bytes (the cost of being wrong).
static UNKEPT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const UNKEPT_REMADE_MS: u64 = 10_000;

/// The idle time the sweep last went by ([`let_go_idle`]), in milliseconds.
static SWEEP_IDLE_MS: AtomicU64 = AtomicU64::new(0);

/// For the memory accounts line: the idle time the sweep last went by (ms),
/// and the windows it let go since the start and their bytes.
pub(crate) fn sweep_counts() -> [u64; 3] {
    [SWEEP_IDLE_MS.load(Ordering::Relaxed), LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed)]
}

/// [`UNKEPT`], for the memory accounts line.
pub(crate) fn unkept_counts() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| UNKEPT[i].load(Ordering::Relaxed))
}

/// The sweep let go of a window the pass had kept no hold of, at `now`.
fn unkept_let_go_at(start: u64, len: u64, now: u64) {
    UNKEPT[0].fetch_add(1, Ordering::Relaxed);
    UNKEPT[1].fetch_add(len, Ordering::Relaxed);
    let mut gone = UNKEPT_GONE.lock().unwrap_or_else(|e| e.into_inner());
    let gone = gone.get_or_insert_with(Default::default);
    gone.retain(|_, &mut at| now.saturating_sub(at) < UNKEPT_REMADE_MS);
    gone.insert((start, len), now);
    UNKEPT_ANY.store(true, Ordering::Relaxed);
}

/// A window is made at `now`: counted if it is one of [`UNKEPT_GONE`] let
/// go within [`UNKEPT_REMADE_MS`].
fn unkept_remade_at(start: u64, len: u64, now: u64) {
    let mut gone = UNKEPT_GONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(map) = gone.as_mut() else { return };
    if map.remove(&(start, len)).is_some_and(|at| now.saturating_sub(at) < UNKEPT_REMADE_MS) {
        UNKEPT[2].fetch_add(1, Ordering::Relaxed);
        UNKEPT[3].fetch_add(len, Ordering::Relaxed);
    }
    map.retain(|_, &mut at| now.saturating_sub(at) < UNKEPT_REMADE_MS);
    UNKEPT_ANY.store(!map.is_empty(), Ordering::Relaxed);
}

thread_local! {
    /// Whether this thread's lookups are those of the pass over a heap's
    /// buffer views ([`beside_pass`]).
    static PASS_LOOKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f`, the pass over a heap's buffer views looking at some of its
/// slots (`crate::draw`): the windows it looks up are asked for as before
/// (`Shadow::used`), and not by anything beside the pass
/// (`Shadow::asked_beside`).
pub(crate) fn beside_pass<R>(f: impl FnOnce() -> R) -> R {
    /// The flag as it was, however `f` ends.
    struct Was(bool);
    impl Drop for Was {
        fn drop(&mut self) {
            PASS_LOOKS.set(self.0);
        }
    }
    let _was = Was(PASS_LOOKS.replace(true));
    f()
}

/// For the memory accounts line (`crate::window_holds`): every window
/// alive, each once, with how long nothing but the pass over the heap's
/// views asked for it and how many hold its copy and its buffer beside the
/// table of windows; and the longest the table was read-locked for it. The
/// table is read [`ASKED_PIECE`] windows at a time, so that one being made
/// or the sweep waits for no more: a window made or let go between two
/// pieces is seen or not, as one made a moment later would be.
pub(crate) fn windows_asked() -> (Vec<crate::window_holds::Window>, std::time::Duration) {
    use crate::window_holds::{Place, SHORT_S, Window};
    const ASKED_PIECE: usize = 512;
    let now = crate::host::moment();
    let mut seen = std::collections::HashSet::new();
    let (mut out, mut longest) = (Vec::new(), std::time::Duration::ZERO);
    let mut after: Option<(u64, u64)> = None;
    loop {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let locked = std::time::Instant::now();
        let from = after.map_or(std::ops::Bound::Unbounded, std::ops::Bound::Excluded);
        let mut taken = 0;
        for (&key, s) in loose.range((from, std::ops::Bound::Unbounded)).take(ASKED_PIECE) {
            (after, taken) = (Some(key), taken + 1);
            if !seen.insert(Arc::as_ptr(s) as usize) {
                continue;
            }
            let place = if s.place.is_some() || s.card.is_some() {
                Place::Other
            } else if s.mapped {
                Place::Mapped
            } else if s.unsized_asks.load(Ordering::Relaxed) > 0 {
                Place::Tail
            } else {
                Place::Sized
            };
            let unasked = unasked_s(now, s.asked_beside.load(Ordering::Relaxed));
            let stamped = unasked_s(now, s.used.load(Ordering::Relaxed)).is_none_or(|s| s < SHORT_S);
            // (The pair of COM calls only for those that are counted.)
            let buffer_holders = if unasked.is_some_and(|s| s >= SHORT_S) { crate::host::references(&s.buffer).saturating_sub(1) } else { 0 };
            out.push(Window {
                copy: Arc::as_ptr(s) as usize,
                buffer: windows::core::Interface::as_raw(&s.buffer) as usize,
                start: s.start,
                bytes: s.len,
                place,
                unasked_s: unasked,
                stamped,
                plain_sized: s.plain_sized_window(),
                copy_holders: (Arc::strong_count(s) as u32).saturating_sub(1),
                root_holds: std::array::from_fn(|i| s.root_holds[i].load(Ordering::Relaxed)),
                buffer_holders,
            });
        }
        longest = longest.max(locked.elapsed());
        if taken < ASKED_PIECE {
            return (out, longest);
        }
    }
}

/// Seconds from the moment `asked` to the moment `now`
/// (`crate::host::moment`), if `asked` is four frames back too, as the
/// sweep counts idle ([`let_go_idle`]): at seconds a frame what every frame
/// uses is not asked for for seconds.
fn unasked_s(now: u64, asked: u64) -> Option<u64> {
    const FRAMES: u64 = 4;
    let tenths = (now & 0xffff_ffff).saturating_sub(asked & 0xffff_ffff);
    ((now >> 32).saturating_sub(asked >> 32) >= FRAMES).then_some(tenths / 10)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

/// The windows' write lock, its holding timed by where it was taken
/// ([`Held`]).
#[track_caller]
/// Whether an ask whose own window is not there is served from a live window
/// that holds all of that window, instead of a copy of its own
/// (`VICTORY_WINDOW_WITHIN=1`; off by default).
///
/// A window is named by its ask alone ([`find`]): asks of different lengths
/// from the same grid line, and an ask inside the tail of a root view, each
/// get a copy of the same title memory (session 9 of 2026-12-02: 3,431 MB
/// of windows over 2,073 MB of title memory). With the switch an ask whose
/// window is not there takes the longest live window that begins in its
/// 4 MiB cell and holds its whole window, at an offset; callers already
/// take a copy that begins below their ask (a title buffer's, a tail).
///
/// The choice stands ([`WITHIN`]): a descriptor slot shows the copy its
/// view found when it was made, and the pass over the heap must find the
/// same one each time, also after a longer window has come. It ends when
/// the window chosen is no longer in the table; the ask then chooses anew
/// or makes its own, as an ask does today whose window was let go.
/// A window that is there is taken as before (one lookup, nothing added),
/// so windows made before a longer one came stay until they are let go.
///
/// Not one of those `VICTORY_AB` alternates: turned off in a run, the asks
/// that stand would make windows of their own while their slots still show
/// the longer one.
pub(crate) fn within() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_WITHIN").is_some_and(|v| v == "1"))
}

/// With [`within`]: the windows (by their key) that are not made, each with
/// the key of the live window that serves it. Taken after the windows'
/// lock, never before it.
static WITHIN: RwLock<BTreeMap<(u64, u64), (u64, u64)>> = RwLock::new(BTreeMap::new());

/// [`within`], since the start: windows not made because a live one holds
/// them, their bytes, lookups answered from the standing choice, choices
/// ended because their window went, windows made and given up because a
/// choice came while they were made.
static WITHIN_COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Of `windows` (start, bytes), the one that serves the window `named`
/// instead of a copy of its own: the longest other one that holds all of it.
fn within_of(windows: impl Iterator<Item = (u64, u64)>, named: (u64, u64)) -> Option<(u64, u64)> {
    holder(windows.filter(|&w| w != named), named.0, named.0 + named.1)
}

/// Of `keys` (the windows' keys, in order), those that lie wholly in a
/// longer live window of their 4 MiB cell, and their bytes: what
/// [`within`] would not have made had the longer one been there first, and
/// what still doubles with it on (a short window made first stays while
/// something holds it).
fn within_reach_of(keys: &[(u64, u64)]) -> (u64, u64) {
    keys.iter().fold((0, 0), |(windows, bytes), &named| {
        let (cell, _) = window_of(named.0, named.0 + named.1, WINDOW);
        let from = keys.partition_point(|&key| key < (cell, 0));
        let to = keys.partition_point(|&key| key <= (named.0, u64::MAX));
        match within_of(keys[from..to].iter().copied(), named) {
            Some(_) => (windows + 1, bytes + named.1),
            None => (windows, bytes),
        }
    })
}

/// For the memory accounts line, with `VICTORY_WINDOW_HOLDS=1` or
/// [`within`]: [`within_reach_of`] the windows alive now. The keys are
/// copied under the read lock and looked at without it.
pub(crate) fn within_reach() -> (u64, u64) {
    let keys: Vec<(u64, u64)> = LOOSE.read().unwrap_or_else(|e| e.into_inner()).keys().copied().collect();
    within_reach_of(&keys)
}

/// Maximum byte length of any loose window ever published in `LOOSE`
/// (initially `WINDOW` = 4 MiB; grows dynamically when cross-4 MiB spans are
/// inserted under `VICTORY_PREBUILD_V2=1` so `served_within` and
/// `in_place_let_go_marked` scan back far enough without any arbitrary cap).
static MAX_LOOSE_LEN: AtomicU64 = AtomicU64::new(WINDOW);

/// With [`within`] (or `VICTORY_PREBUILD_V2=1`), for an ask whose window
/// `named` is not in `map` (the windows, read-locked by the caller): the live
/// window that serves it.
///
/// Under legacy `VICTORY_WINDOW_WITHIN=1` (`!prebuild_v2`), searches only the
/// current 4 MiB cell and skips unsized asks (whose tails are handled by
/// [`longest_tail`]). Under `VICTORY_PREBUILD_V2=1`, searches back by
/// `MAX_LOOSE_LEN` so second-cell asks reuse covering multi-4 MiB spans, and
/// allows unsized asks to reuse a live covering cross-span as well (F-08).
fn served_within(
    map: &BTreeMap<(u64, u64), Arc<Shadow>>,
    named: (u64, u64),
    unsized_ask: bool,
    prebuild_v2: bool,
) -> Option<Arc<Shadow>> {
    let standing = WITHIN.read().unwrap_or_else(|e| e.into_inner()).get(&named).copied();
    if let Some(outer) = standing
        && let Some(shadow) = map.get(&outer)
    {
        WITHIN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if standing.is_none() && unsized_ask && !prebuild_v2 {
        return None;
    }
    // Chosen under the table's own lock: one choice for a window, whichever
    // thread comes first.
    let mut table = WITHIN.write().unwrap_or_else(|e| e.into_inner());
    if let Some(outer) = table.get(&named).copied() {
        if let Some(shadow) = map.get(&outer) {
            WITHIN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            return Some(shadow.clone());
        }
        // Its window went (let go, or taken out of its place).
        table.remove(&named);
        WITHIN_COUNTS[3].fetch_add(1, Ordering::Relaxed);
    }
    if unsized_ask && !prebuild_v2 {
        return None;
    }
    let scan_low = if prebuild_v2 {
        let max_len = MAX_LOOSE_LEN.load(Ordering::Acquire).max(WINDOW);
        named.0.saturating_sub(max_len)
    } else {
        window_of(named.0, named.0 + named.1, WINDOW).0
    };
    let outer = within_of(map.range((scan_low, 0)..=(named.0, u64::MAX)).map(|(key, _)| *key), named)?;
    let shadow = map.get(&outer)?.clone();
    table.insert(named, outer);
    WITHIN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
    WITHIN_COUNTS[1].fetch_add(named.1, Ordering::Relaxed);
    Some(shadow)
}

/// With [`within`] (or `VICTORY_PREBUILD_V2=1`), under the windows' write lock,
/// before the window `key` just made is put into `map`: whether a choice came
/// for it meanwhile (the window made is then given up). A choice whose window
/// went is ended here, so that the window made is the only answer.
fn within_came(map: &BTreeMap<(u64, u64), Arc<Shadow>>, key: (u64, u64)) -> bool {
    let mut table = WITHIN.write().unwrap_or_else(|e| e.into_inner());
    match table.get(&key).copied() {
        Some(outer) if map.contains_key(&outer) => true,
        Some(_) => {
            table.remove(&key);
            WITHIN_COUNTS[3].fetch_add(1, Ordering::Relaxed);
            false
        }
        None => false,
    }
}

/// For the memory accounts line ([`within`]): the counts since the start
/// ([`WITHIN_COUNTS`]) and the choices standing now. Choices whose window
/// went and that nothing asked for again are ended here.
pub(crate) fn within_counts() -> ([u64; 5], u64) {
    let counts = std::array::from_fn(|i| WITHIN_COUNTS[i].load(Ordering::Relaxed));
    if !within() && !crate::prebuild_v2::on() {
        return (counts, 0);
    }
    let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let mut table = WITHIN.write().unwrap_or_else(|e| e.into_inner());
    let before = table.len();
    table.retain(|_, outer| map.contains_key(outer));
    WITHIN_COUNTS[3].fetch_add((before - table.len()) as u64, Ordering::Relaxed);
    (counts, table.len() as u64)
}

impl Shadow {
    /// A recorded producer may still hold a copy whose title registration
    /// ended. Only a published copy can be chosen for a new draw binding.
    pub(crate) fn current_draw_input(&self) -> bool {
        let same = |copy: &Arc<Shadow>| std::ptr::eq(copy.as_ref(), self);
        if self.window {
            LOOSE.read().unwrap_or_else(|e| e.into_inner()).get(&(self.start, self.len)).is_some_and(same)
        } else {
            buffers_read().range((self.start, 0)..=(self.start, usize::MAX))
                .any(|(_, entry)| entry.shadow.as_ref().is_some_and(same))
        }
    }

    /// A list's root view took (`true`) or gave up a hold of this copy, the
    /// list in state `phase` (0 open, 1 closed and not sent, 2 sent and not
    /// reset): counted for the holder line, with `VICTORY_WINDOW_HOLDS=1`.
    pub(crate) fn root_held(&self, phase: u8, taken: bool) {
        let count = &self.root_holds[usize::from(phase.min(2))];
        if taken {
            count.fetch_add(1, Ordering::Relaxed);
        } else {
            count.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// The bytes of this copy if it is a window (title memory outside
    /// buffer objects).
    pub(crate) fn window_bytes(&self) -> Option<u64> {
        self.window.then_some(self.len)
    }

    /// [`Shadow::root_held`]'s counts.
    #[cfg(test)]
    pub(crate) fn root_holds(&self) -> [u32; 3] {
        std::array::from_fn(|i| self.root_holds[i].load(Ordering::Relaxed))
    }
}

fn loose_write() -> Held<std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, u64), Arc<Shadow>>>> {
    let site = std::panic::Location::caller();
    Held::new(LOOSE.write().unwrap_or_else(|e| e.into_inner()), crate::spikes::k::LOOSE_HELD, site)
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let prebuild_v2 = crate::prebuild_v2::on();
    let (cell, _) = window_of(address, end, WINDOW);
    let named = if prebuild_v2 {
        crate::prebuild_v2::canonical_loose_key(address, end)
    } else {
        window_of(address, end, if unsized_ask { WINDOW } else { window() })
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        // (The same line as `used`; the thread's flag is read, and the store
        // made, only when the moment is another: the moment holds the frame,
        // so once a window a frame at most.)
        if shadow.asked_beside.load(Ordering::Relaxed) != now && !PASS_LOOKS.get() {
            shadow.asked_beside.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // The window is there already (nearly always): readers share the lock.
    if prebuild_v2 || (!(unsized_ask && tails()) && !(any && fine() && !unsized_ask)) {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&named) {
            note(shadow);
            return Some(shadow.clone());
        }
    }
    // Looked for again with the whole key chosen (read lock: nothing is made
    // under it any more; a window being made is in [`MAKING`], whose own
    // lock makes looking there and taking a place there one step).
    let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if prebuild_v2 {
        named
    } else if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    // (`VICTORY_WINDOW_WITHIN` or `VICTORY_PREBUILD_V2`: reuse an already-live
    // covering window, e.g. a contiguous cross-4 MiB span, instead of creating
    // a duplicate 4 MiB cell alongside it.)
    if (within() || prebuild_v2)
        && let Some(shadow) = served_within(&map, (start, len), unsized_ask, prebuild_v2)
    {
        note(&shadow);
        return Some(shadow);
    }
    // Made outside the lock ([`Making`]): making one creates buffers (in
    // place, mapped, in the PC's and the card's memory), and every reader
    // of the windows waited for it (run of 2026-11-30 17:50: 402 ms of a
    // 611 ms frame was changes of mapping looking under this read lock).
    // One that overlaps a window being made waits for that one alone.
    let making = match making_take(WINDOWS, start, start + len) {
        Ok(ours) => ours,
        Err(theirs) => {
            drop(map);
            theirs.wait();
            return loose(address, end, unsized_ask, any);
        }
    };
    drop(map);
    let _undone = Undone(making.clone());
    let made = make_window(start, len);
    #[cfg(test)]
    test_pause(3);
    let mut map = loose_write();
    // In the index before the ticket goes (taken off below if it is not
    // published): a change of mapping sees one or the other.
    if let Some(shadow) = &made {
        placed_add(shadow, len, true);
    }
    making_end(&making);
    // (`VICTORY_WINDOW_WITHIN` or `VICTORY_PREBUILD_V2`: an ask chose a longer
    // window for this one while it was made, and its slot shows that one: this
    // one is given up.)
    if (within() || prebuild_v2) && made.is_some() && within_came(&map, (start, len)) {
        drop(map);
        if let Some(shadow) = &made {
            placed_left(shadow);
        }
        making.finish();
        WITHIN_COUNTS[4].fetch_add(1, Ordering::Relaxed);
        if let Some(shadow) = made {
            crate::host::retire(shadow);
        }
        return loose(address, end, unsized_ask, any);
    }
    let shadow = match made {
        // Its memory changed while it was made in place: not that memory
        // any more ([`in_place_let_go`] marked it).
        Some(shadow) if shadow.place.is_some() && making.stale.load(Ordering::Acquire) => {
            drop(map);
            placed_left(&shadow);
            making.finish();
            crate::host::retire(shadow);
            return loose(address, end, unsized_ask, any);
        }
        Some(shadow) => shadow,
        None => {
            drop(map);
            making.finish();
            return None;
        }
    };
    carded(&shadow);
    ordered_candidate(&shadow);
    note(&shadow);
    if len > WINDOW {
        MAX_LOOSE_LEN.fetch_max(len, Ordering::Release);
    }
    if let Some(old) = map.insert((start, len), shadow.clone()) {
        placed_left(&old);
        crate::prebuild_v2::on_shadow_retired(old.id);
    }
    drop(map);
    if prebuild_v2 {
        crate::prebuild_v2::register_shadow(&shadow);
    }
    #[cfg(test)]
    test_pause(1);
    making.finish();
    Some(shadow)
}

/// A window's copy of title memory `[start, start + len)`, made (outside
/// the windows' lock: [`loose`]).
fn make_window(start: u64, len: u64) -> Option<Arc<Shadow>> {
    #[cfg(test)]
    if let Some(make) = TEST_MAKE.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        return make(start, len, true);
    }
    line_remade(start, len);
    if UNKEPT_ANY.load(Ordering::Relaxed) {
        unkept_remade_at(start, len, crate::host::now_ms());
    }
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true).or_else(|| crate::inplace::place_for(start, len, true)) {
        return Some(Arc::new(Shadow::placed(placed, start, len, true)));
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some(Arc::new(shadow));
    }
    // A window of the same size let go of lately ([`spare_take`]): no
    // creation, no fault per page; else a new one.
    let (buffer, data) = match spare_take(len) {
        Some(spare) => {
            // The book of objects (diagnostics, `crate::book`) keeps this
            // buffer's entry, by its pointer and GPU address, under the new
            // name given below: a note says it held another window, for a
            // fault at its address from something that still named that one.
            #[cfg(feature = "diagnostics")]
            crate::book::note(windows::core::Interface::as_raw(&spare.0) as usize, || {
                format!("; made again from a spare for {start:#x}+{len:#x} at {} ms", crate::host::now_ms())
            });
            spare
        }
        None => {
            let made = host()?.shared_buffer(len)?;
            if reuse_most() != 0 {
                SPARE_STATS[1].fetch_add(1, Ordering::Relaxed);
            }
            made
        }
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // With room for windows on the card (`window_card_most`): shaders get a
    // buffer there, and the one just made is the CPU's side.
    let (buffer, card) = match window_card_for(len) {
        Some(on_card) => {
            crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
            let card = Card {
                staging: std::sync::OnceLock::from(buffer),
                promoting: RwLock::default(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: Default::default(),
                size: len,
            };
            (on_card, Some(card))
        }
        None => (buffer, None),
    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    Some(Arc::new(shadow))
}


/// Windows in the PC's memory let go of lately, kept to be a new window of
/// the same size instead of being released and made again
/// (`VICTORY_WINDOW_REUSE_MB`, 64; `0`: released as before). Gameplay lets
/// go of 25-32 windows a second and makes as many (the checkpoint runs of
/// 2026-12-02); making one took 0.50-0.65 ms and a fault per 4 KiB page,
/// releasing one 0.17 ms and, one time in a hundred at 4 MiB, 18-24 ms
/// (`crate::memprobe::l0_window_population`). A spare is RAM the process
/// holds: at most this many bytes, for at most [`SPARE_AGE_MS`], none while
/// the PC is short of RAM ([`spares_tick`]). Its bytes are zeroed when it is
/// put aside, so a window made from it starts as a new one does.
fn reuse_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        reuse_most_from(std::env::var("VICTORY_WINDOW_REUSE_MB").ok().as_deref(), crate::residency::limited_host_ram())
    })
}

/// [`reuse_most`] for a setting: MiB up to 1024; unset or unreadable, 64,
/// or 16 on a PC of limited RAM with the memory budgets on (`limited`:
/// `crate::residency::limited_host_ram`), until a run there shows what the
/// spares cost.
fn reuse_most_from(value: Option<&str>, limited: bool) -> u64 {
    let default = if limited { 16 } else { 64 };
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default).min(1024) << 20
}

/// How long a spare is kept at most.
const SPARE_AGE_MS: u64 = 2_000;

/// A released window's buffer and its mapping, owned by [`SPARES`] alone.
struct Spare {
    buffer: ID3D12Resource,
    data: *mut u8,
    len: u64,
    at: std::time::Instant,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping, which
// nothing else names while it is a spare.
unsafe impl Send for Spare {}

/// The spares, oldest first.
static SPARES: Mutex<Vec<Spare>> = Mutex::new(Vec::new());
/// Bytes of [`SPARES`].
static SPARE_BYTES: AtomicU64 = AtomicU64::new(0);
/// No spare is kept (the PC short of RAM, as [`spares_tick`] last found).
static SPARES_REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Since the start: windows made from a spare, windows made new (with
/// reuse on), windows put aside, windows released for no room, spares let
/// go of for their age, spares let go of for the PC short of RAM.
static SPARE_STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

std::thread_local! {
    /// Windows dropped on this thread now are released, not put aside (an
    /// early tail is let go of for the RAM its release gives back).
    static NO_SPARE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A spare of exactly `len` bytes (the newest), zeroed already.
fn spare_take(len: u64) -> Option<(ID3D12Resource, *mut u8)> {
    if reuse_most() == 0 {
        return None;
    }
    let spare = {
        let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        let at = spares.iter().rposition(|s| s.len == len)?;
        spares.remove(at)
    };
    SPARE_BYTES.fetch_sub(spare.len, Ordering::Relaxed);
    SPARE_STATS[0].fetch_add(1, Ordering::Relaxed);
    Some((spare.buffer, spare.data))
}

/// Puts a released window's buffer aside ([`reuse_most`]); `false`: not
/// kept, the caller releases it.
fn spare_put(buffer: &ID3D12Resource, data: *mut u8, len: u64) -> bool {
    let most = reuse_most();
    if most == 0 || data.is_null() || len == 0 || NO_SPARE.try_with(std::cell::Cell::get).unwrap_or(true) {
        return false;
    }
    if SPARES_REFUSED.load(Ordering::Relaxed)
        || SPARE_BYTES.load(Ordering::Relaxed) + len > most
        || !spares_fit_shared(most)
    {
        SPARE_STATS[3].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    // A new window reads zeros where nothing was copied into it: so does
    // one made from a spare. Here, on the thread that lets go of it (the
    // reaper's, as a rule), not on the one that makes the next.
    // SAFETY: the buffer's persistent mapping of `len` bytes; nothing else
    // names the buffer any more (its last reference is the caller's).
    unsafe { std::ptr::write_bytes(data, 0, len as usize) };
    {
        let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        // (Checked again under the lock: two threads may put at once.)
        if SPARE_BYTES.load(Ordering::Relaxed) + len > most {
            SPARE_STATS[3].fetch_add(1, Ordering::Relaxed);
            return false;
        }
        SPARE_BYTES.fetch_add(len, Ordering::Relaxed);
        spares.push(Spare { buffer: buffer.clone(), data, len, at: std::time::Instant::now() });
    }
    SPARE_STATS[2].fetch_add(1, Ordering::Relaxed);
    true
}

/// The line in the PC's memory shared with the card (DXGI's non-local
/// group), in percent of its budget (`VICTORY_SHARED_LINE_PCT`; 90, from 50
/// to 100; `0`: no line, as before).
///
/// Windows decides that budget, half the PC's memory as a rule, and past it
/// new buffers in that memory are refused: a run then ends with commit to
/// spare. Every window of title memory in the PC's memory, the spares, the
/// upload and staging buffers count there. Past the line, idle windows go as
/// in the high band, as many bytes as it is over by, and every spare; within
/// the spare pool's cap of it, no window is put aside.
pub(crate) fn shared_line_pct() -> u64 {
    static PCT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *PCT.get_or_init(|| shared_line_from(std::env::var("VICTORY_SHARED_LINE_PCT").ok().as_deref()))
}

/// [`shared_line_pct`] from the switch's value.
fn shared_line_from(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        None | Some("") => 90,
        Some(v) => v.parse::<u64>().map_or(90, |p| if p == 0 { 0 } else { p.clamp(50, 100) }),
    }
}

/// The shared group's use and budget at the last look ([`shared_look`]),
/// bytes; 0 and 0 before one, or without the line.
static SHARED_SEEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The line in bytes for a budget of `budget` bytes at `pct` percent; `None`:
/// no line.
fn shared_line(budget: u64, pct: u64) -> Option<u64> {
    (pct != 0 && budget != 0).then(|| budget / 100 * pct)
}

/// Windows let go of by the sweep and not released yet (bytes): retired,
/// waiting for the bury lag and the reaper, which DXGI's count of the shared
/// group still holds.
static SWEPT_UNRELEASED: AtomicU64 = AtomicU64::new(0);
/// The shared line's rest after it let go of windows ([`shared_decide`]):
/// when it last did ([`crate::host::now_ms`], at least 1; 0: it may act),
/// and the bytes let go of and not released before it did
/// ([`SWEPT_UNRELEASED`]).
static SHARED_REST: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// The least time between two actions of the shared line, ms.
const SHARED_GAP_MS: u64 = 3_000;
/// Since the start: times the line let go of windows.
static SHARED_ACTED: AtomicU64 = AtomicU64::new(0);

/// The shared group at the last look: whether it is past its line, and how
/// many bytes of windows to let go of for it, 0 if none: what it is over
/// 95 % of the line by, less what the sweep let go of and is not released
/// yet ([`SWEPT_UNRELEASED`]); and none while the line rests, after it let
/// go of windows, until what it let go of is released or the group is under
/// the line, and at least [`SHARED_GAP_MS`] (DXGI's figure falls only after
/// the bury lag and the reaper: acting on it every second let go of up to
/// twice the excess, and near the line windows were let go of and made
/// again). Asked of DXGI once a second by [`let_go_idle`] (the sweep), and
/// kept for [`spares_fit_shared`].
fn shared_look() -> (bool, u64) {
    let pct = shared_line_pct();
    if pct == 0 {
        return (false, 0);
    }
    let Some([_, _, budget, used]) = crate::host::host().and_then(|h| h.video_memory()) else {
        return (false, 0);
    };
    // A stand-in for a PC of less memory (diagnostics builds, a test):
    // `VICTORY_SHARED_BUDGET_MB` in place of the budget the system gives.
    #[cfg(feature = "diagnostics")]
    let budget = {
        static ASKED: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        ASKED
            .get_or_init(|| std::env::var("VICTORY_SHARED_BUDGET_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()))
            .map_or(budget, |mb| mb << 20)
    };
    SHARED_SEEN[0].store(used, Ordering::Relaxed);
    SHARED_SEEN[1].store(budget, Ordering::Relaxed);
    let Some(line) = shared_line(budget, pct) else {
        return (false, 0);
    };
    shared_decide(used, line, SWEPT_UNRELEASED.load(Ordering::Relaxed), crate::host::now_ms(), &SHARED_REST)
}

/// The shared line let go of windows at `now` ([`crate::host::now_ms`]),
/// with `pending` bytes let go of before and not released: it rests
/// ([`SHARED_REST`]).
fn shared_rest(now: u64, pending: u64, rest: &[AtomicU64; 2]) {
    rest[1].store(pending, Ordering::Relaxed);
    rest[0].store(now.max(1), Ordering::Relaxed);
}

/// [`shared_look`]'s rule: past `line` at `used`, with `pending` bytes let
/// go of and not released, at `now`. After an action (`rest`, [`shared_rest`])
/// none until what it let go of is released (`pending` back down to what it
/// was before) or the group is under the line, whichever comes first, and
/// [`SHARED_GAP_MS`] after it at least; so it acts again under sustained
/// growth, and not before the last action has taken effect. Under the line
/// the rest is marked released and its time kept: a group about the line
/// acts no more often than the gap.
fn shared_decide(used: u64, line: u64, pending: u64, now: u64, rest: &[AtomicU64; 2]) -> (bool, u64) {
    if used <= line {
        rest[1].store(u64::MAX, Ordering::Relaxed);
        return (false, 0);
    }
    let acted = rest[0].load(Ordering::Relaxed);
    if acted != 0 {
        let released = pending <= rest[1].load(Ordering::Relaxed);
        if !released || now.saturating_sub(acted) < SHARED_GAP_MS {
            return (true, 0);
        }
        rest[0].store(0, Ordering::Relaxed);
    }
    let aim = line - line / 20;
    (true, used.saturating_sub(aim).saturating_sub(pending))
}

/// Windows let go of for the shared line lately, by title start, and when
/// ([`crate::host::now_ms`]); whether there are any; when the newest was
/// (changed and read under `LINE_GONE`'s lock).
static LINE_GONE: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
static LINE_GONE_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static LINE_GONE_NEWEST: AtomicU64 = AtomicU64::new(0);
/// How long after the line let go of a window making it again counts
/// ([`LINE_REMADE`]), ms.
const LINE_REMADE_MS: u64 = 10_000;
/// Since the start: windows the shared line let go of that were made again
/// within [`LINE_REMADE_MS`], and their bytes.
static LINE_REMADE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The shared line let go of the windows at `starts` ([`LINE_GONE`]).
fn line_let_go(starts: impl Iterator<Item = u64>) {
    let now = crate::host::now_ms();
    let mut gone = LINE_GONE.lock().unwrap_or_else(|e| e.into_inner());
    let gone = gone.get_or_insert_with(std::collections::HashMap::new);
    gone.retain(|_, &mut at| now.saturating_sub(at) < LINE_REMADE_MS);
    gone.extend(starts.map(|start| (start, now)));
    LINE_GONE_NEWEST.store(now, Ordering::Relaxed);
    LINE_GONE_ANY.store(!gone.is_empty(), Ordering::Relaxed);
}

/// A window at `start` of `len` bytes is made: counted if the shared line
/// let go of one there within [`LINE_REMADE_MS`]. One atomic load while
/// the line has let go of none in the last [`LINE_REMADE_MS`]: once its
/// newest is that old, the next window made clears them all.
fn line_remade(start: u64, len: u64) {
    if !LINE_GONE_ANY.load(Ordering::Relaxed) {
        return;
    }
    line_remade_at(start, len, crate::host::now_ms());
}

/// [`line_remade`] at `now` ([`crate::host::now_ms`]).
fn line_remade_at(start: u64, len: u64, now: u64) {
    let mut gone = LINE_GONE.lock().unwrap_or_else(|e| e.into_inner());
    if now.saturating_sub(LINE_GONE_NEWEST.load(Ordering::Relaxed)) >= LINE_REMADE_MS {
        *gone = None;
        LINE_GONE_ANY.store(false, Ordering::Relaxed);
        return;
    }
    let Some(gone) = gone.as_mut() else { return };
    if gone.remove(&start).is_some_and(|at| now.saturating_sub(at) < LINE_REMADE_MS) {
        LINE_REMADE[0].fetch_add(1, Ordering::Relaxed);
        LINE_REMADE[1].fetch_add(len, Ordering::Relaxed);
    }
    if gone.len() > 4096 {
        gone.retain(|_, &mut at| now.saturating_sub(at) < LINE_REMADE_MS);
    }
    LINE_GONE_ANY.store(!gone.is_empty(), Ordering::Relaxed);
}

/// For the copystat window line: times the shared line let go of windows,
/// windows it let go of that were made again within 10 s and their bytes,
/// and window bytes let go of by the sweep and not released yet.
pub(crate) fn shared_line_counts() -> [u64; 4] {
    [
        SHARED_ACTED.load(Ordering::Relaxed),
        LINE_REMADE[0].load(Ordering::Relaxed),
        LINE_REMADE[1].load(Ordering::Relaxed),
        SWEPT_UNRELEASED.load(Ordering::Relaxed),
    ]
}

/// Whether spares of up to `most` bytes may be kept: the shared group at
/// the last look was at least that far under its line (or there is none).
fn spares_fit_shared(most: u64) -> bool {
    let (used, budget) = (SHARED_SEEN[0].load(Ordering::Relaxed), SHARED_SEEN[1].load(Ordering::Relaxed));
    shared_line(budget, shared_line_pct()).is_none_or(|line| used.saturating_add(most) <= line)
}

/// Lets go of the spares older than [`SPARE_AGE_MS`] (or than `idle_ms`,
/// what windows themselves wait when RAM runs short), or of all of them
/// when `short` (the PC short of RAM), on the reaper's thread; while
/// `short`, none is kept. Called with the sweep of idle windows
/// ([`let_go_idle`], before each submission).
fn spares_tick(short: bool, idle_ms: u64) {
    if reuse_most() == 0 {
        return;
    }
    SPARES_REFUSED.store(short, Ordering::Relaxed);
    let age = std::time::Duration::from_millis(SPARE_AGE_MS.min(idle_ms));
    let gone: Vec<Spare> = {
        let mut spares = SPARES.lock().unwrap_or_else(|e| e.into_inner());
        if spares.is_empty() {
            return;
        }
        let n = if short { spares.len() } else { spares.iter().take_while(|s| s.at.elapsed() >= age).count() };
        spares.drain(..n).collect()
    };
    if gone.is_empty() {
        return;
    }
    let bytes: u64 = gone.iter().map(|s| s.len).sum();
    SPARE_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    SPARE_STATS[if short { 5 } else { 4 }].fetch_add(gone.len() as u64, Ordering::Relaxed);
    crate::host::let_go_aside(gone);
}

/// For the memory line: spares kept now and their bytes, and
/// [`SPARE_STATS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn spares() -> (u64, u64, [u64; 6]) {
    let n = SPARES.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    (n, SPARE_BYTES.load(Ordering::Relaxed), std::array::from_fn(|i| SPARE_STATS[i].load(Ordering::Relaxed)))
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    crate::prebuild_v2::register_shadow(&shadow);
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, cover, default_card_limits_mb, grid, holder, longest_tail, resolve_card_limits,
        tail_of, unique_window_bytes, window_of, window_victim_count,
    };

    #[test]
    #[ignore = "native D3D12, isolated process with the fine root-tail grid"]
    fn covered_root_tail_reclaims_its_system_allocation_after_last_owner() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        use super::{EARLY_TAIL_BACKING, LOOSE, TAIL_STEP, let_go_idle, loose, root_tail_retirement};

        ensure!(super::tails() && super::window() == 4 * TAIL_STEP, "requires VICTORY_WINDOW_KB=1024 and VICTORY_WINDOW_TAILS=1");
        let gpu = crate::host::host().context("native D3D12 host")?;
        struct Range(*mut std::ffi::c_void);
        impl Drop for Range {
            fn drop(&mut self) {
                // SAFETY: this test owns a single fresh reservation.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }
        // SAFETY: a private reservation with room for an aligned cell.
        let memory = Range(unsafe {
            VirtualAlloc(std::ptr::null(), 2 * WINDOW as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        });
        ensure!(!memory.0.is_null(), "test reservation");
        let cell = (memory.0 as u64).next_multiple_of(WINDOW);
        let short_at = cell + 13 * TAIL_STEP;
        let long_at = cell + 9 * TAIL_STEP;
        let value = 0x7015_e283_u32;
        // SAFETY: inside the fresh writable cell.
        unsafe { (short_at as *mut u32).write(value) };

        let short = loose(short_at, short_at + 4, true, true).context("allocate shorter root tail")?;
        let cover = loose(long_at, long_at + 4, true, true).context("allocate covering tail")?;
        ensure!(short.id() != cover.id() && !short.mapped && short.card.is_none() && short.place.is_none(),
            "need two distinct system-memory allocations");
        let key = short.span();
        let wanted = unsafe {
            let desc = short.buffer.GetDesc();
            gpu.device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes
        };
        ensure!(wanted > 0 && wanted < u64::MAX, "valid committed allocation size");
        let before = *EARLY_TAIL_BACKING.lock().unwrap();
        let retained_descriptor = short.buffer.clone();
        drop(short);
        let is_indexed = || LOOSE.read().unwrap().contains_key(&key);
        let_go_idle();
        ensure!(is_indexed(), "a descriptor reference must retain its old buffer");
        ensure!(*EARLY_TAIL_BACKING.lock().unwrap() == before, "live buffer was counted as released");
        drop(retained_descriptor);
        let_go_idle();

        let eager = root_tail_retirement() == 2;
        ensure!(is_indexed() != eager, "covered tail should retire early only in mode 2");
        let after = *EARLY_TAIL_BACKING.lock().unwrap();
        ensure!(after == if eager { [before[0] + 1, before[1] + wanted] } else { before },
            "fence retirement did not release the expected committed backing: {after:?}");
        let next = loose(short_at, short_at + 4, true, true).context("reuse longer root tail")?;
        assert_eq!(next.id(), cover.id());
        let readback = gpu.read_back_buffer(4).context("root result buffer")?;
        let list = gpu.new_list()?;
        next.refresh(&list, short_at, 4);
        // SAFETY: the source and result ranges are valid and live until execution completes.
        unsafe { list.list.CopyBufferRegion(&readback, 0, &next.buffer, next.offset(short_at), 4) };
        list.close();
        gpu.execute(&[&list]);
        let mut bytes = std::ptr::null_mut();
        // SAFETY: the completed copy wrote these four bytes.
        unsafe {
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut bytes))?;
            assert_eq!(bytes.cast::<u32>().read_unaligned(), value);
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
        eprintln!("early={eager} committed_tail_bytes={wanted} released_bytes={} retained_gpu_value={value:#x}", after[1] - before[1]);
        Ok(())
    }

    #[test]
    fn window_budget_evicts_oldest_only_until_it_fits() {
        const M: u64 = 1 << 20;
        // Oldest first: 10, 20 and 30 MiB. Keeping 50 MiB must free only the
        // oldest copy (60 MiB left before, 50 MiB after).
        let eligible = [10 * M, 20 * M, 30 * M];
        assert_eq!(window_victim_count(60 * M, 50 * M, eligible.into_iter()), 1);
        // A tighter cap takes the newest as well.
        assert_eq!(window_victim_count(60 * M, 20 * M, eligible.into_iter()), 3);
    }

    #[test]
    fn window_budget_includes_protected_copies_and_counts_aliases_once() {
        const M: u64 = 1 << 20;
        // The first window is protected and indexed twice. The 10 and 20 MiB
        // windows are eligible, with the 10 MiB one oldest.
        let indexed = [(7, 30 * M), (7, 30 * M), (8, 10 * M), (9, 20 * M)];
        let eligible = [10 * M, 20 * M];
        let total = unique_window_bytes(indexed.into_iter());
        assert_eq!(total, 60 * M);
        assert_eq!(window_victim_count(total, 60 * M, eligible.into_iter()), 0);
        assert_eq!(window_victim_count(total, 50 * M, eligible.into_iter()), 1);
        assert_eq!(window_victim_count(total, 20 * M, eligible.into_iter()), 2);
    }

    #[test]
    fn card_limits_follow_a_falling_budget() {
        const MIB: u64 = 1 << 20;
        assert!(super::budget_moved(15_419 * MIB, 12_992 * MIB));
        assert!(!super::budget_moved(12_992 * MIB, 12_800 * MIB));
        assert!(!super::budget_moved(12_992 * MIB, 0));
        // The owner's budgets: the start's and the world's.
        assert_eq!(resolve_card_limits(Some(15_419 * MIB), None, None), (4 * MIB, 2048 * MIB));
        assert_eq!(resolve_card_limits(Some(12_992 * MIB), None, None), (4 * MIB, 2048 * MIB));
        assert_eq!(resolve_card_limits(Some(12_000 * MIB), None, None), (16 * MIB, 512 * MIB));
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure) and <= 12 GiB keep the 12 GB baseline.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(11 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 512));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
#[path = "shadow_tail_tests.rs"]
mod tail_tests;

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod making_tests {
    use super::*;

    #[test]
    fn a_copy_being_made_is_taken_once_and_waited_for() {
        // (A range no other test uses: the list is global.)
        let (a, b) = (0x7_7900_0000u64, 0x7_7900_4000u64);
        let ours = making_take(WINDOWS, a, b).expect("free");
        // Another map's copies are apart; the same map's overlapping ones wait.
        let other_map = making_take(BUFFER_COPIES, a, b).expect("another map");
        let theirs = making_take(WINDOWS, a + 0x100, a + 0x200).expect_err("overlaps");
        assert!(Arc::ptr_eq(&theirs, &ours));
        let after = making_take(WINDOWS, b, b + 0x100).expect("touching is not overlapping");
        // A change of mapping over it marks it, and not the one beside it.
        making_changed(a + 0x1000, a + 0x2000);
        assert!(ours.stale.load(Ordering::Acquire));
        assert!(!after.stale.load(Ordering::Acquire));
        // Given up (as a panic would): a waiter returns, and the place is free.
        let waiter = std::thread::spawn(move || theirs.wait());
        drop(Undone(ours));
        waiter.join().unwrap();
        let again = making_take(WINDOWS, a, b).expect("free again");
        for m in [other_map, after, again] {
            drop(Undone(m));
        }
        assert!(MAKING.lock().unwrap().iter().all(|m| m.2 <= a || m.1 >= b + 0x100));
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;

    #[test]
    fn reuse_size_setting() {
        assert_eq!(reuse_most_from(None, false), 64 << 20);
        assert_eq!(reuse_most_from(None, true), 16 << 20);
        assert_eq!(reuse_most_from(Some("64"), true), 64 << 20);
        assert_eq!(reuse_most_from(Some("0"), false), 0);
        assert_eq!(reuse_most_from(Some(" 16 "), false), 16 << 20);
        assert_eq!(reuse_most_from(Some("4096"), false), 1024 << 20);
        assert_eq!(reuse_most_from(Some("lots"), false), 64 << 20);
    }

    /// A window made from a spare reads zeros, as a new one does.
    #[test]
    fn a_window_made_from_a_spare_starts_zeroed() {
        if reuse_most() == 0 || host().is_none() {
            return;
        }
        // (An odd size no other test makes: the spares are global.)
        let len = (1 << 20) + (192 << 10);
        let Some(first) = make_window(0x9_1000_0000, len) else { return };
        if first.mapped || first.card.is_some() || first.place.is_some() {
            return;
        }
        let data = first.data.load(Ordering::Acquire);
        // SAFETY: the window's own mapping of `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0xab, len as usize) };
        let before = SPARE_STATS[0].load(Ordering::Relaxed);
        drop(first);
        let Some(second) = make_window(0x9_2000_0000, len) else { return };
        let again = second.data.load(Ordering::Acquire);
        // SAFETY: as above.
        let bytes = unsafe { std::slice::from_raw_parts(again, len as usize) };
        assert!(bytes.iter().all(|&b| b == 0), "a window made from a spare holds old bytes");
        if again == data {
            assert!(SPARE_STATS[0].load(Ordering::Relaxed) > before);
        }
    }

    fn thread_cpu_us() -> u64 {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
        let (mut c, mut e, mut k, mut u) = (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        // SAFETY: this thread's pseudo handle and four out structures.
        unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
        let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) / 10;
        t(k) + t(u)
    }

    /// (working set, private bytes, available RAM) now.
    fn memory_now() -> (u64, u64, u64) {
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c = PROCESS_MEMORY_COUNTERS_EX { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
        // SAFETY: our own process and a sized structure.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
        (c.WorkingSetSize as u64, c.PrivateUsage as u64, crate::host::available_physical_ram().unwrap_or(0))
    }

    fn us_line(v: &mut [u64]) -> String {
        if v.is_empty() {
            return "none".into();
        }
        v.sort_unstable();
        let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
        format!("median {} us, p99 {} us, p99.9 {} us, max {} us", at(0.5), at(0.99), at(0.999), v[v.len() - 1])
    }

    /// Windows made, written in part and let go of at gameplay rates, as
    /// `make_window` makes them and as the reaper lets them go (a thread of
    /// its own drops the last reference), with the spares' tick before each
    /// window as `let_go_idle` runs it before each submission. Run once with
    /// `VICTORY_WINDOW_REUSE_MB=0` (as before) and once without it:
    /// `VICTORY_PROBE_L0=1 <test exe> shadow::reuse_tests::window_streaming_load --exact --ignored --nocapture`
    /// `VICTORY_PROBE_LOAD_SECS` (20), `VICTORY_PROBE_LOAD_RATE` (windows made
    /// a second, 30), `VICTORY_PROBE_LOAD_ALIVE` (windows alive, 800).
    /// Sizes, by an assumed mix: 1 MiB 60 %, 2 MiB 15 %, 4 MiB 10 %, tails of
    /// 256 KiB steps to 3.75 MiB 15 %.
    #[test]
    #[ignore = "a streaming load of PC-memory windows on the host GPU; VICTORY_PROBE_L0=1, by hand with --nocapture"]
    fn window_streaming_load() {
        if std::env::var_os("VICTORY_PROBE_L0").is_none_or(|v| v != "1") {
            println!("LOAD: skipped (VICTORY_PROBE_L0=1 runs it)");
            return;
        }
        if host().is_none() {
            println!("LOAD: skipped (no host D3D12 device)");
            return;
        }
        let num = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(d);
        let secs = num("VICTORY_PROBE_LOAD_SECS", 20).clamp(5, 600);
        let rate = num("VICTORY_PROBE_LOAD_RATE", 30).clamp(1, 1000);
        let alive_most = num("VICTORY_PROBE_LOAD_ALIVE", 800).clamp(1, 4000) as usize;
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let size = |r: u64| -> u64 {
            match r % 100 {
                0..60 => 1 << 20,
                60..75 => 2 << 20,
                75..85 => 4 << 20,
                _ => (1 + (r >> 32) % 15) * (256 << 10),
            }
        };
        let source = vec![0x5au8; 4 << 20];
        let mut address = 0x20_0000_0000u64;
        let mut make = |len: u64| {
            address += 4 << 20;
            make_window(address, len).expect("a window")
        };
        // The releaser: drops what it is handed, timed (the reaper).
        let (tx, rx) = std::sync::mpsc::channel::<Arc<Shadow>>();
        let releaser = std::thread::spawn(move || {
            let cpu = thread_cpu_us();
            let mut times = Vec::new();
            for shadow in rx {
                let t = std::time::Instant::now();
                drop(shadow);
                times.push(t.elapsed().as_micros() as u64);
            }
            (times, thread_cpu_us() - cpu)
        });
        println!(
            "LOAD: VICTORY_WINDOW_REUSE_MB={:?} (spares up to {} MiB); {secs} s at {rate} windows a second, {alive_most} alive",
            std::env::var("VICTORY_WINDOW_REUSE_MB").ok(),
            reuse_most() >> 20
        );
        let mut alive: std::collections::VecDeque<Arc<Shadow>> = std::collections::VecDeque::new();
        for _ in 0..alive_most {
            let r = next();
            alive.push_back(make(size(r)));
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
        let stats_before: [u64; 6] = std::array::from_fn(|i| SPARE_STATS[i].load(Ordering::Relaxed));
        let (ws0, private0, avail0) = memory_now();
        let cpu0 = thread_cpu_us();
        let began = std::time::Instant::now();
        let (mut creates, mut ticks, mut writes) = (Vec::new(), Vec::new(), Vec::new());
        let (mut written, mut write_us) = (0u64, 0u64);
        let mut samples: Vec<(u64, u64, u64)> = Vec::new();
        let mut last_sample = began;
        let total = secs * rate;
        for n in 0..total {
            let due = began + std::time::Duration::from_micros(n * 1_000_000 / rate);
            if let Some(wait) = due.checked_duration_since(std::time::Instant::now()) {
                std::thread::sleep(wait);
            }
            let tick = std::time::Instant::now();
            // As `let_go_idle` before a submission.
            let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
            spares_tick(idle_ms <= 2_000, idle_ms);
            let r = next();
            let len = size(r);
            let t = std::time::Instant::now();
            let window = make(len);
            creates.push(t.elapsed().as_micros() as u64);
            // A refresh of what is asked: 60 % of it, from "title memory".
            let part = (len * 6 / 10) as usize;
            let t = std::time::Instant::now();
            // SAFETY: the window's own mapping, at least `len` bytes; the
            // source is 4 MiB.
            unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), window.data.load(Ordering::Acquire), part) };
            let w = t.elapsed().as_micros() as u64;
            writes.push(w);
            written += part as u64;
            write_us += w;
            alive.push_back(window);
            while alive.len() > alive_most {
                // Not always the oldest: windows go by their own idleness.
                let at = (next() as usize) % (alive.len() / 2).max(1);
                if let Some(old) = alive.remove(at) {
                    tx.send(old).expect("the releaser");
                }
            }
            ticks.push(tick.elapsed().as_micros() as u64);
            if last_sample.elapsed() >= std::time::Duration::from_secs(1) {
                last_sample = std::time::Instant::now();
                samples.push(memory_now());
            }
        }
        let wall = began.elapsed().as_secs_f64();
        let cpu = thread_cpu_us() - cpu0;
        let stats: [u64; 6] = std::array::from_fn(|i| SPARE_STATS[i].load(Ordering::Relaxed) - stats_before[i]);
        drop(tx);
        let (mut releases, release_cpu) = releaser.join().expect("the releaser");
        let released = releases.len();
        let mb = |b: u64| b as f64 / 1048576.0;
        let mid = |f: fn(&(u64, u64, u64)) -> u64| {
            let mut v: Vec<u64> = samples.iter().map(f).collect();
            v.sort_unstable();
            (v.get(v.len() / 2).copied().unwrap_or(0), v.last().copied().unwrap_or(0))
        };
        let (ws_mid, ws_max) = mid(|s| s.0);
        let (pr_mid, pr_max) = mid(|s| s.1);
        let (av_mid, _) = mid(|s| s.2);
        println!(
            "LOAD: {total} windows made in {wall:.1} s ({:.1} a second), {released} released ({:.1} a second); {} alive at the end",
            total as f64 / wall,
            released as f64 / wall,
            alive.len()
        );
        println!(
            "LOAD: held, against the start of the load: working set median {:+.0} MB, max {:+.0} MB; private median {:+.0} MB, max {:+.0} MB; available RAM median {:+.0} MB; spares at the end {} MB",
            mb(ws_mid) - mb(ws0),
            mb(ws_max) - mb(ws0),
            mb(pr_mid) - mb(private0),
            mb(pr_max) - mb(private0),
            mb(av_mid) - mb(avail0),
            mb(SPARE_BYTES.load(Ordering::Relaxed))
        );
        println!(
            "LOAD: making thread CPU {:.1} ms ({:.2} ms a second); releasing thread CPU {:.1} ms ({:.2} ms a second)",
            cpu as f64 / 1000.0,
            cpu as f64 / 1000.0 / wall,
            release_cpu as f64 / 1000.0,
            release_cpu as f64 / 1000.0 / wall
        );
        println!("LOAD: making a window: {}", us_line(&mut creates));
        println!("LOAD: releasing a window: {}", us_line(&mut releases));
        println!("LOAD: one tick (spares' tick, making, writing 60 %): {}", us_line(&mut ticks));
        println!(
            "LOAD: writing 60 % of each: {:.0} MB in {:.1} ms, {:.0} MB/s; {}",
            mb(written),
            write_us as f64 / 1000.0,
            mb(written) / (write_us as f64 / 1e6).max(1e-9),
            us_line(&mut writes)
        );
        println!(
            "LOAD: spares: {} windows made from one, {} made new, {} put aside, {} released for no room, {} let go of for age, {} for RAM short",
            stats[0], stats[1], stats[2], stats[3], stats[4], stats[5]
        );
        drop(alive);
    }

    #[test]
    fn shared_line_setting() {
        assert_eq!(shared_line_from(None), 90);
        assert_eq!(shared_line_from(Some("0")), 0);
        assert_eq!(shared_line_from(Some(" 80 ")), 80);
        assert_eq!(shared_line_from(Some("20")), 50);
        assert_eq!(shared_line_from(Some("120")), 100);
        assert_eq!(shared_line_from(Some("many")), 90);
        assert_eq!(shared_line(1000 << 20, 90), Some(900 << 20));
        assert_eq!(shared_line(1000 << 20, 0), None);
        assert_eq!(shared_line(0, 90), None);
    }

    /// The shared line acts past it, aiming 5 % under it, less what is let
    /// go of and not released; then rests until what it let go of is
    /// released or the group is under the line, and [`SHARED_GAP_MS`] at
    /// least.
    #[test]
    fn shared_line_rests_until_released_or_under() {
        let rest = [const { AtomicU64::new(0) }; 2];
        let line = 1000 << 20;
        let t = 100_000;
        assert_eq!(shared_decide(line - 1, line, 0, t, &rest), (false, 0));
        // 100 MiB over: 150 MiB to the aim, less 40 pending.
        assert_eq!(shared_decide(line + (100 << 20), line, 40 << 20, t, &rest), (true, 110 << 20));
        // Pending covers it all: nothing, and not resting.
        assert_eq!(shared_decide(line + (100 << 20), line, 200 << 20, t, &rest), (true, 0));
        assert_eq!(rest[0].load(Ordering::Relaxed), 0);
        // It acts with 40 MiB pending and lets go of 110 more (150 pending).
        shared_rest(t, 40 << 20, &rest);
        // Still growing, not released: nothing, also after the gap.
        assert_eq!(shared_decide(line + (300 << 20), line, 150 << 20, t + 1_000, &rest), (true, 0));
        assert_eq!(shared_decide(line + (300 << 20), line, 150 << 20, t + 10_000, &rest), (true, 0));
        // Released (pending back to 40) but within the gap: nothing.
        let _ = SHARED_GAP_MS;
        assert_eq!(shared_decide(line + (300 << 20), line, 40 << 20, t + SHARED_GAP_MS - 1, &rest), (true, 0));
        // Released, after the gap: it acts again, under sustained growth.
        assert_eq!(
            shared_decide(line + (300 << 20), line, 40 << 20, t + SHARED_GAP_MS, &rest),
            (true, (350 << 20) - (40 << 20))
        );
        assert_eq!(rest[0].load(Ordering::Relaxed), 0);
        // Or under the line first: released whatever is pending, but the
        // gap still holds.
        shared_rest(t, 0, &rest);
        assert_eq!(shared_decide(line, line, 500 << 20, t + 1, &rest), (false, 0));
        assert_eq!(shared_decide(line + (10 << 20), line, 500 << 20, t + 2, &rest), (true, 0));
        assert_eq!(shared_decide(line + (10 << 20), line, 0, t + SHARED_GAP_MS - 1, &rest), (true, 0));
        assert_eq!(
            shared_decide(line + (10 << 20), line, 0, t + SHARED_GAP_MS, &rest),
            (true, (10 << 20) + line / 20)
        );
        // A group about the line (N3a): it acted at t2; under, then over,
        // within the gap: it does not act.
        let t2 = t + SHARED_GAP_MS;
        shared_rest(t2, 0, &rest);
        assert_eq!(shared_decide(line - 1, line, 0, t2 + 1_000, &rest), (false, 0));
        assert_eq!(shared_decide(line + (10 << 20), line, 0, t2 + 2_000, &rest), (true, 0));
        assert_eq!(
            shared_decide(line + (10 << 20), line, 0, t2 + SHARED_GAP_MS, &rest),
            (true, (10 << 20) + line / 20)
        );
    }

    /// A window made again within 10 s of the shared line letting it go is
    /// counted; after the newest is 10 s old the lock is not taken again.
    #[test]
    fn line_remade_stops_after_ten_seconds() {
        // (Process-wide statics: this test alone uses them.)
        let start = 0x7e57_0000_0000;
        line_let_go(std::iter::once(start));
        assert!(LINE_GONE_ANY.load(Ordering::Relaxed));
        let before = LINE_REMADE[0].load(Ordering::Relaxed);
        line_remade(start, 4096);
        assert_eq!(LINE_REMADE[0].load(Ordering::Relaxed), before + 1);
        line_let_go(std::iter::once(start + 4096));
        // 10 s after the newest was let go of.
        line_remade_at(start + 4096, 4096, LINE_GONE_NEWEST.load(Ordering::Relaxed) + LINE_REMADE_MS);
        assert_eq!(LINE_REMADE[0].load(Ordering::Relaxed), before + 1);
        assert!(!LINE_GONE_ANY.load(Ordering::Relaxed));
        assert!(LINE_GONE.lock().unwrap().is_none());
    }

    /// A world's load as the sweep sees it: windows made in play, then no
    /// submission for seconds while more windows and commit are made, with
    /// the PC's memory shared with the card brought near its budget
    /// (`VICTORY_SHARED_BUDGET_MB`, set here from what is in use).
    ///
    /// `VICTORY_PROBE_L0=1`; `VICTORY_PROBE_QUIET_PLAY` windows of 1 MiB made in
    /// play (600), `VICTORY_PROBE_QUIET_SECS` of the load (10),
    /// `VICTORY_PROBE_QUIET_RATE` windows a second made in it (40),
    /// `VICTORY_PROBE_QUIET_COMMIT_MB` committed and touched a second (64),
    /// `VICTORY_PROBE_QUIET_OVER_MB`: the line this far under what play leaves
    /// in use (300); `VICTORY_PROBE_QUIET_UNSENT=1`: a title list closed
    /// before the load and never executed (the quiet bury held, unless the
    /// timed lapse `VICTORY_SWEEP_LAPSE_MS` takes it for abandoned). Old:
    /// `VICTORY_SWEEP_WATCH=0 VICTORY_SHARED_LINE_PCT=0`.
    #[test]
    #[ignore]
    fn quiet_load() {
        if std::env::var_os("VICTORY_PROBE_L0").is_none_or(|v| v != "1") || host().is_none() {
            return;
        }
        let num = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        let (play, secs, rate, commit_mb, over_mb) = (
            num("VICTORY_PROBE_QUIET_PLAY", 600),
            num("VICTORY_PROBE_QUIET_SECS", 10),
            num("VICTORY_PROBE_QUIET_RATE", 40),
            num("VICTORY_PROBE_QUIET_COMMIT_MB", 64),
            num("VICTORY_PROBE_QUIET_OVER_MB", 300),
        );
        let shared = || host().and_then(|h| h.video_memory()).map_or((0, 0), |m| (m[3], m[2]));
        let (used0, budget0) = shared();
        const MIB: u64 = 1 << 20;
        const LEN: u64 = 1 << 20;
        // Play: windows asked for, used in frames that then go by.
        let base = 0xa_0000_0000u64;
        let mut made = 0u64;
        for k in 0..play {
            let at = base + k * LEN;
            if loose(at, at + 4096, false, false).is_some() {
                made += 1;
            }
        }
        for _ in 0..6 {
            crate::frame::test_advance();
        }
        let (used_play, _) = shared();
        // The line: `over_mb` under what is in use now, as a budget that the
        // line's percentage puts there (read once, on the first look).
        let pct = shared_line_pct().max(1);
        let line = used_play.saturating_sub(over_mb * MIB);
        let budget = line / pct * 100;
        // SAFETY: set before the first look reads it, on the only thread
        // that reads the environment now.
        unsafe { std::env::set_var("VICTORY_SHARED_BUDGET_MB", (budget / MIB).to_string()) };
        let unsent = (num("VICTORY_PROBE_QUIET_UNSENT", 0) == 1).then(crate::list::test_closed_list);
        crate::host::quiet_watch_for_test();
        println!(
            "QUIET start: shared {} of {} MB before, {} MB after {} windows of play; line {} MB (budget given {} MB, {}%); \
             VICTORY_SWEEP_WATCH={:?} VICTORY_SHARED_LINE_PCT={:?}",
            used0 / MIB,
            budget0 / MIB,
            used_play / MIB,
            made,
            line / MIB,
            budget / MIB,
            shared_line_pct(),
            std::env::var("VICTORY_SWEEP_WATCH").ok(),
            std::env::var("VICTORY_SHARED_LINE_PCT").ok(),
        );
        // The load: no submission; windows and commit grow.
        let began = std::time::Instant::now();
        let mut held: Vec<Vec<u8>> = Vec::new();
        let mut next = base + play * LEN;
        let mut most_shared = 0u64;
        let mut first_under: Option<u128> = None;
        let mut second = 0;
        while began.elapsed().as_secs() < secs {
            for _ in 0..rate / 10 {
                let _ = loose(next, next + 4096, false, false);
                next += LEN;
            }
            if began.elapsed().as_millis() as u64 >= second * 1000 {
                second += 1;
                let mut block = vec![0u8; (commit_mb * MIB) as usize];
                for page in block.chunks_mut(4096) {
                    page[0] = 1;
                }
                held.push(block);
                let (used, _) = shared();
                most_shared = most_shared.max(used);
                if first_under.is_none() && used <= line && second > 1 {
                    first_under = Some(began.elapsed().as_millis());
                }
                let (ws, private, avail) = memory_now();
                let windows = LOOSE.read().unwrap_or_else(|e| e.into_inner()).len();
                let q = crate::host::quiet_sweeps();
                println!(
                    "QUIET t={:>5} ms: shared {} MB (line {} MB), windows {}, working set {} MB, private {} MB, available {} MB; \
                     quiet sweeps {} ({} us in all, longest {} us, lock taken {}, retired let go of {}, waiting {}, held for an open list {}, \
                     for a list closed and not executed {}, buried past one taken for abandoned {}); spares {} MB; line acted {}, remade {}, let go of and not released {} MB",
                    began.elapsed().as_millis(),
                    used / MIB,
                    line / MIB,
                    windows,
                    ws / MIB,
                    private / MIB,
                    avail / MIB,
                    q[0],
                    q[1],
                    q[2],
                    q[3],
                    q[4],
                    crate::host::retired_waiting(),
                    q[6],
                    q[7],
                    q[8],
                    SPARE_BYTES.load(Ordering::Relaxed) / MIB,
                    shared_line_counts()[0],
                    shared_line_counts()[1],
                    shared_line_counts()[3] / MIB,
                );
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let q = crate::host::quiet_sweeps();
        let (used_end, _) = shared();
        println!(
            "QUIET end: shared {} MB at the end, most {} MB, line {} MB; first under the line at {:?} ms; quiet sweeps {}, \
             {} us in all, longest {} us; {} retired objects let go of by them ({} bury runs); held for a list closed and not \
             executed {} times ({}; lapse {:?} ms; past one taken for abandoned {}; pauses whose bury never ran for one {}; \
             held now for {} ms); the line acted {} times, {} windows made again; {} MB committed by the load",
            used_end / MIB,
            most_shared / MIB,
            line / MIB,
            first_under,
            q[0],
            q[1],
            q[2],
            q[4],
            q[9],
            q[7],
            if unsent.is_some() { "a list closed and left unsent" } else { "no list left unsent" },
            crate::host::unsent_held().1,
            q[8],
            q[10],
            crate::host::unsent_held().0,
            shared_line_counts()[0],
            shared_line_counts()[1],
            held.len() as u64 * commit_mb,
        );
        let watch = std::env::var_os("VICTORY_SWEEP_WATCH").is_none_or(|v| v != "0");
        if watch {
            assert!(q[0] > 0, "no sweep while nothing was submitted");
        } else {
            assert_eq!(q[0], 0, "a quiet sweep with VICTORY_SWEEP_WATCH=0");
        }
        drop(held);
        drop(unsent);
    }
}

#[cfg(test)]
mod asked_tests {
    use super::{PASS_LOOKS, beside_pass, host, loose, unasked_s, windows_asked};

    /// A moment (`crate::host::moment`): a frame and tenths of a second.
    fn moment(frame: u64, tenths: u64) -> u64 {
        frame << 32 | tenths
    }

    #[test]
    fn unasked_is_seconds_and_four_frames_back() {
        // The same frame, or fewer than four back: asked for.
        assert_eq!(unasked_s(moment(10, 900), moment(10, 100)), None);
        assert_eq!(unasked_s(moment(13, 900), moment(10, 100)), None);
        // Four frames back: the seconds since, whole.
        assert_eq!(unasked_s(moment(14, 100), moment(10, 100)), Some(0));
        assert_eq!(unasked_s(moment(14, 199), moment(10, 100)), Some(9));
        assert_eq!(unasked_s(moment(900, 700), moment(10, 100)), Some(60));
        // A moment ahead of now (another thread's, just taken): no time.
        assert_eq!(unasked_s(moment(10, 100), moment(14, 200)), None);
        assert_eq!(unasked_s(moment(20, 100), moment(14, 200)), Some(0));
    }

    #[test]
    fn the_pass_marks_its_own_thread_for_as_long_as_it_looks() {
        assert!(!PASS_LOOKS.get());
        let inside = beside_pass(|| {
            // Another thread's lookups are its own.
            assert!(!std::thread::spawn(|| PASS_LOOKS.get()).join().unwrap());
            beside_pass(|| assert!(PASS_LOOKS.get()));
            PASS_LOOKS.get()
        });
        assert!(inside && !PASS_LOOKS.get());
        // And when the looking panics.
        let ended = std::panic::catch_unwind(|| beside_pass(|| {
            panic!("a look that fails");
        }));
        assert!(ended.is_err() && !PASS_LOOKS.get());
    }

    /// Cost: what the second moment adds to a lookup of a window, beside the
    /// first ([`loose`]'s note): a load and a compare while the moment is
    /// the same (a draw's every lookup but the first in a tenth of a
    /// second), the thread's flag and a store when it is another.
    /// `<test exe> shadow::asked_tests::cost_of_the_second_moment --exact --ignored --nocapture`.
    #[test]
    #[ignore = "cost test: prints nanoseconds a lookup; run alone with --nocapture"]
    fn cost_of_the_second_moment() {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let (used, asked) = (AtomicU64::new(0), AtomicU64::new(0));
        let n = 200_000_000u64;
        // `every`: lookups between two moments (a window asked for 30 times
        // a frame, and one asked for once).
        let run = |second: bool, every: u64| {
            let began = std::time::Instant::now();
            for i in 0..n {
                let now = std::hint::black_box(i / every);
                // (As a window's, somewhere: not folded into the loop.)
                let (used, asked) = (std::hint::black_box(&used), std::hint::black_box(&asked));
                if used.load(Relaxed) != now {
                    used.store(now, Relaxed);
                }
                if second && asked.load(Relaxed) != now && !PASS_LOOKS.get() {
                    asked.store(now, Relaxed);
                }
            }
            began.elapsed().as_nanos() as f64 / n as f64
        };
        for every in [30, 1] {
            let (before, after) = (run(false, every), run(true, every));
            println!("COST the note of a lookup, a new moment every {every}: {before:.2} ns with the first moment alone, {after:.2} ns with the second ({:+.2} ns)", after - before);
        }
    }

    /// A window the pass over the heap's views looks up stays new by
    /// `used`, as before, and counts as not asked for; one a draw asks for
    /// does not. Both held by this test are held by one more than the table.
    #[test]
    #[ignore = "native D3D12: windows on the host GPU; a process of its own (--exact --ignored --test-threads=1)"]
    fn a_window_only_the_pass_looks_up_is_not_asked_for() {
        if host().is_none() {
            println!("SKIPPED: no host GPU");
            return;
        }
        // (Two cells apart on any grid.)
        const LEN: u64 = 2 * super::WINDOW;
        let base = 0xb_4000_0000u64;
        let drawn = loose(base, base + 4096, false, false).expect("a window for a draw");
        let passed = loose(base + LEN, base + LEN + 4096, false, false).expect("a window for the pass");
        for _ in 0..6 {
            crate::frame::test_advance();
        }
        let again = loose(base, base + 4096, false, false).expect("the draw's window again");
        let looked = beside_pass(|| loose(base + LEN, base + LEN + 4096, false, false)).expect("the pass's window again");
        assert!(std::sync::Arc::ptr_eq(&drawn, &again) && std::sync::Arc::ptr_eq(&passed, &looked));
        let now = crate::host::moment();
        // As before: both were asked for, by the sweep's count.
        assert_eq!(drawn.used.load(std::sync::atomic::Ordering::Relaxed) >> 32, now >> 32);
        assert_eq!(passed.used.load(std::sync::atomic::Ordering::Relaxed) >> 32, now >> 32);
        let (windows, _) = windows_asked();
        let of = |start: u64| *windows.iter().find(|w| w.start == start).expect("the window is in the table");
        let (drawn_w, passed_w) = (of(base), of(base + LEN));
        println!("FIXTURE windows_asked: drawn {drawn_w:?}; passed {passed_w:?}; {} windows", windows.len());
        assert_eq!(drawn_w.unasked_s, None, "a draw asked for it this frame");
        assert!(passed_w.unasked_s.is_some(), "only the pass looked it up for six frames");
        // Two holds of this test's on each, beside the table's.
        assert_eq!((drawn_w.copy_holders, passed_w.copy_holders), (2, 2));
        assert!(drawn_w.bytes >= 4096 && drawn_w.bytes <= super::WINDOW, "{}", drawn_w.bytes);
        // What a lookup of a window that is there costs, with the second
        // moment: the draws' way, and the pass's.
        let lookups = 2_000_000u32;
        let time = |pass: bool| {
            let began = std::time::Instant::now();
            for _ in 0..lookups {
                let found = if pass { beside_pass(|| loose(base, base + 4096, false, false)) } else { loose(base, base + 4096, false, false) };
                std::hint::black_box(found);
            }
            began.elapsed().as_nanos() as f64 / f64::from(lookups)
        };
        let (draws, pass) = (time(false), time(true));
        println!("COST loose(): {draws:.1} ns a lookup of a window there (a draw's), {pass:.1} ns marked as the pass's, one thread");
        // And the line counts with them there.
        let line = crate::window_holds::line();
        println!("FIXTURE line: {line}");
        assert!(line.starts_with("WINDOWS NOT ASKED FOR by anything but the pass"), "{line}");
    }

    #[test]
    fn a_window_let_go_unkept_and_made_again_soon_is_counted_once() {
        use super::{UNKEPT_REMADE_MS, unkept_counts, unkept_let_go_at, unkept_remade_at};
        // (Keys of this test's own; the counts are the process's.)
        let (a, b, len) = (0x7e57_0000_0000u64, 0x7e57_4000_0000u64, 1u64 << 20);
        let before = unkept_counts();
        unkept_let_go_at(a, len, 1_000);
        unkept_let_go_at(b, len, 1_000);
        // Another window made: not one of them.
        unkept_remade_at(a + len, len, 2_000);
        // One made again within the time, once; the other after it.
        unkept_remade_at(a, len, 1_000 + UNKEPT_REMADE_MS - 1);
        unkept_remade_at(a, len, 1_000 + UNKEPT_REMADE_MS - 1);
        unkept_remade_at(b, len, 1_000 + UNKEPT_REMADE_MS);
        let after = unkept_counts();
        let added: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        assert_eq!(added, [2, 2 * len, 1, len]);
    }

    /// `VICTORY_PASS_SHOWN_ONLY`: a window the pass kept no hold of is the
    /// sweep's when nothing asks for it; asked for again it is made anew and
    /// reads what title memory holds then. (The pass's own choice is
    /// `draw::pass_keeps`, tested without a card.)
    #[test]
    #[ignore = "native D3D12: a window on the host GPU; sleeps the sweep's idle time (2 s to 5 min by the RAM free); a process of its own, with VICTORY_PASS_SHOWN_ONLY=1 (and VICTORY_KEEP_FREED=0 for the 10 s idle time)"]
    fn a_window_the_pass_did_not_keep_goes_and_reads_right_when_asked_again() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let gpu = crate::host::host().context("native D3D12 host")?;
        struct Range(*mut std::ffi::c_void);
        impl Drop for Range {
            fn drop(&mut self) {
                // SAFETY: this test owns the reservation.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }
        // SAFETY: a private reservation with room for an aligned cell.
        let memory = Range(unsafe { VirtualAlloc(std::ptr::null(), 2 * super::WINDOW as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
        ensure!(!memory.0.is_null(), "test reservation");
        let at = (memory.0 as u64).next_multiple_of(super::WINDOW) + 0x340;
        let read = |shadow: &std::sync::Arc<super::Shadow>| -> anyhow::Result<u32> {
            let readback = gpu.read_back_buffer(4).context("a read-back buffer")?;
            let list = gpu.new_list()?;
            shadow.refresh(&list, at, 4);
            // SAFETY: both ranges are valid and live until the list has run.
            unsafe { list.list.CopyBufferRegion(&readback, 0, &shadow.buffer, shadow.offset(at), 4) };
            list.close();
            gpu.execute(&[&list]);
            let mut bytes = std::ptr::null_mut();
            // SAFETY: the copy that ran wrote these four bytes.
            unsafe {
                readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut bytes))?;
                let value = bytes.cast::<u32>().read_unaligned();
                readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                Ok(value)
            }
        };
        // SAFETY: inside the writable reservation.
        unsafe { (at as *mut u32).write(0x1111_a5a5) };
        let first = loose(at, at + 4, false, false).context("a window")?;
        ensure!(crate::draw::pass_shown_only(), "run with VICTORY_PASS_SHOWN_ONLY=1: the sweep counts these only with the switch on");
        ensure!(first.plain_sized_window(), "a window in the PC's memory or mapped card memory, asked for with a length");
        ensure!(read(&first)? == 0x1111_a5a5, "the window reads title memory");
        let (id, key) = (first.id(), first.span());
        // The pass keeps no hold of it; nothing else does.
        let phase = crate::draw::pass_phase();
        ensure!(first.pass_unkept(phase) == Some(first.len) && first.pass_unkept(phase).is_none(), "marked once in a phase");
        drop(first);
        let before = super::unkept_counts();
        let indexed = || super::LOOSE.read().unwrap().contains_key(&key);
        super::let_go_idle();
        ensure!(indexed(), "not idle yet: asked for a moment ago");
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        std::thread::sleep(std::time::Duration::from_millis(idle_ms + 1_500));
        for _ in 0..6 {
            crate::frame::test_advance();
        }
        super::let_go_idle();
        ensure!(!indexed(), "held by nothing and not asked for {idle_ms} ms: the sweep's");
        let gone = super::unkept_counts();
        ensure!(gone[0] == before[0] + 1 && gone[2] == before[2], "counted as let go, not as made again: {before:?} {gone:?}");
        // Title memory changes while there is no window; asked for again.
        // SAFETY: inside the writable reservation.
        unsafe { (at as *mut u32).write(0x2222_5a5a) };
        let again = loose(at, at + 4, false, false).context("the window again")?;
        ensure!(again.id() != id, "made anew");
        let value = read(&again)?;
        let after = super::unkept_counts();
        println!("FIXTURE unkept: idle {idle_ms} ms, let go {:?} -> {:?} -> {:?}, read {value:#x}", before, gone, after);
        assert_eq!(value, 0x2222_5a5a, "the window made again reads title memory as it is now");
        assert_eq!((after[2], after[3]), (before[2] + 1, before[3] + again.len), "made again within 10 s is counted");
        Ok(())
    }
}

#[cfg(test)]
mod ordered_tests {
    use super::in_flight;
    use std::sync::atomic::AtomicU64;

    /// `VICTORY_WINDOWS_ORDERED`: a reader is on the card until the fence
    /// has reached the value the submission after it began with.
    #[test]
    fn a_reader_is_in_flight_until_the_fence_passes_it() {
        // Submissions 1 to 5 began with the fence's last signal at 10, 12,
        // 15, 15 (4 sent nothing more than 3) and 20.
        let before: [AtomicU64; 8] = Default::default();
        for (number, fence) in [(1, 10), (2, 12), (3, 15), (4, 15), (5, 20)] {
            before[number].store(fence, std::sync::atomic::Ordering::Relaxed);
        }
        // Submission 2 signalled up to 15: it has run once the fence is there.
        assert!(in_flight(2, 5, 14, &before));
        assert!(!in_flight(2, 5, 15, &before));
        // The one being prepared is no reader in flight, nor is none at all.
        assert!(!in_flight(5, 5, 0, &before));
        assert!(!in_flight(0, 5, 0, &before));
        // Its own predecessor: on the card until the fence is at 20.
        assert!(in_flight(4, 5, 19, &before));
        assert!(!in_flight(4, 5, 20, &before));
        // One so far back that its entry was written over has run.
        assert!(!in_flight(2, 2 + 8, 0, &before));
        assert!(in_flight(3, 2 + 8, 0, &before));
    }
}

/// `VICTORY_WINDOW_WITHIN` ([`within`]): an ask whose window is not there
/// is served from a live window that holds all of it.
#[cfg(test)]
mod within_tests {
    use super::{LOOSE, WINDOW, WITHIN, loose, within, within_counts, within_of, within_reach_of};

    const MIB: u64 = 1 << 20;

    /// The longest other window that holds all of the named one; none
    /// that holds a part, and never the window itself.
    #[test]
    fn the_longest_window_that_holds_all_of_it_serves() {
        let cell = 0x7_4000_0000u64;
        let named = (cell + MIB, MIB);
        let windows = [(cell, MIB), (cell, 2 * MIB), (cell, 3 * MIB), (cell + MIB, MIB), (cell + MIB, 3 * MIB), (cell + 2 * MIB, 2 * MIB)];
        assert_eq!(within_of(windows.iter().copied(), named), Some((cell, 3 * MIB)), "the longest; of two as long, the lower");
        assert_eq!(within_of([(cell, MIB), named, (cell + 2 * MIB, 2 * MIB)].into_iter(), named), None, "a part of it, or itself");
        assert_eq!(within_of([(cell + 256 * 1024, 4 * MIB - 256 * 1024)].into_iter(), named), Some((cell + 256 * 1024, 4 * MIB - 256 * 1024)), "a root view's tail");
        assert_eq!(within_of([(cell + MIB + 256 * 1024, 3 * MIB - 256 * 1024)].into_iter(), named), None, "a tail that begins above it");
        // A window of two cells that begins on the line is held by one of three.
        assert_eq!(within_of([(cell, 3 * MIB)].into_iter(), (cell, 2 * MIB)), Some((cell, 3 * MIB)));
        assert_eq!(within_of([(cell, 2 * MIB)].into_iter(), (cell, 3 * MIB)), None, "not by a shorter one");
    }

    /// The windows that lie wholly in a longer live one of their cell are
    /// counted once each, with their own bytes.
    #[test]
    fn the_windows_a_longer_one_holds_are_counted() {
        let cell = 0x7_4000_0000u64;
        let tail = (cell + 256 * 1024, 4 * MIB - 256 * 1024);
        let mut keys = vec![
            (cell - WINDOW + MIB, MIB),
            (cell, MIB),
            (cell, 2 * MIB),
            tail,
            (cell + MIB, MIB),
            (cell + 3 * MIB, MIB),
            (cell + WINDOW, MIB),
            (cell + WINDOW, 5 * MIB),
            (cell + 2 * WINDOW, MIB),
        ];
        keys.sort_unstable();
        // In the first cell: (cell, 1 MiB) in (cell, 2 MiB); two in the tail.
        // In the next: 1 MiB in 5 MiB. A window of the cell after that, which
        // the 5 MiB one reaches, is not counted: it begins in another cell.
        assert_eq!(within_reach_of(&keys), (4, 4 * MIB));
        assert_eq!(within_reach_of(&[]), (0, 0));
        assert_eq!(within_reach_of(&[tail]), (0, 0));
    }

    /// What a lookup costs that is answered from a standing choice, against
    /// one whose own window is there: the second is today's path, with
    /// nothing added; the first is that path's miss, the choice and the
    /// window chosen.
    /// `VICTORY_WINDOW_WITHIN=1 VICTORY_WINDOW_KB=1024 <test exe> shadow::within_tests::cost_of_a_lookup_served_within --exact --ignored --nocapture`.
    #[test]
    #[ignore = "cost test on the host GPU: prints nanoseconds a lookup; run alone with --nocapture"]
    fn cost_of_a_lookup_served_within() {
        if super::host().is_none() {
            println!("SKIPPED: no host GPU");
            return;
        }
        assert!(within() && super::window() == MIB, "run with VICTORY_WINDOW_WITHIN=1 and VICTORY_WINDOW_KB=1024");
        // 512 windows (768 MB), 224 choices standing: a fifth of a session's table.
        let base = 0xc_4000_0000u64;
        let mut held = Vec::new();
        for i in 0..256u64 {
            let cell = base + i * WINDOW;
            held.push(loose(cell, cell + 2 * MIB, false, false).expect("a window of two cells"));
            held.push(loose(cell + 3 * MIB, cell + 3 * MIB + 4096, false, false).expect("a window of its own"));
            if i < 224 {
                let inner = loose(cell + MIB + 0x340, cell + MIB + 0x1340, false, false).expect("served within");
                assert!(std::sync::Arc::ptr_eq(&inner, &held[held.len() - 2]), "from the window of two cells");
            } else {
                held.push(loose(cell + 3 * MIB + 4096, cell + 4 * MIB, false, false).expect("the same window"));
            }
        }
        let n = 4_000_000u64;
        let run = |at: u64| {
            let began = std::time::Instant::now();
            for i in 0..n {
                let cell = base + (i * 7 % 224) * WINDOW;
                std::hint::black_box(loose(cell + at, cell + at + 4096, false, false));
            }
            began.elapsed().as_nanos() as f64 / n as f64
        };
        let (own, served) = (run(3 * MIB), run(MIB + 0x340));
        let (own2, served2) = (run(3 * MIB), run(MIB + 0x340));
        println!(
            "COST loose(), {} windows, {} choices standing: {own:.1} / {own2:.1} ns a lookup of a window that is there, {served:.1} / {served2:.1} ns one served from a longer window ({:+.1} ns)",
            LOOSE.read().unwrap().len(),
            WITHIN.read().unwrap().len(),
            served.min(served2) - own.min(own2)
        );
    }

    /// An ask inside a live window gets that window, not a copy of its own;
    /// reads title memory through it, also after title memory changed; keeps
    /// it when a longer window has come; holds it against the sweep; and when
    /// it was let go, the ask makes a window of its own and reads right.
    /// `VICTORY_WINDOW_WITHIN=1 VICTORY_WINDOW_KB=1024 VICTORY_KEEP_FREED=0` (the idle time is then 10 s).
    #[test]
    #[ignore = "native D3D12: windows on the host GPU; a process of its own (--exact --ignored --test-threads=1)"]
    fn a_window_served_from_another_reads_right_and_lives_as_long_as_it_is_held() -> anyhow::Result<()> {
        use anyhow::{Context, ensure};
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let gpu = crate::host::host().context("native D3D12 host")?;
        ensure!(within() && super::window() == MIB, "run with VICTORY_WINDOW_WITHIN=1 and VICTORY_WINDOW_KB=1024: without the switch the ask makes a copy of its own");
        struct Range(*mut std::ffi::c_void);
        impl Drop for Range {
            fn drop(&mut self) {
                // SAFETY: this test owns the reservation.
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
            }
        }
        // SAFETY: a private reservation with room for an aligned cell.
        let memory = Range(unsafe { VirtualAlloc(std::ptr::null(), 2 * WINDOW as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
        ensure!(!memory.0.is_null(), "test reservation");
        let cell = (memory.0 as u64).next_multiple_of(WINDOW);
        let at = cell + MIB + 0x340;
        let read = |shadow: &std::sync::Arc<super::Shadow>| -> anyhow::Result<u32> {
            let readback = gpu.read_back_buffer(4).context("a read-back buffer")?;
            let list = gpu.new_list()?;
            shadow.refresh(&list, at, 4);
            // SAFETY: both ranges are valid and live until the list has run.
            unsafe { list.list.CopyBufferRegion(&readback, 0, &shadow.buffer, shadow.offset(at), 4) };
            list.close();
            gpu.execute(&[&list]);
            let mut bytes = std::ptr::null_mut();
            // SAFETY: the copy that ran wrote these four bytes.
            unsafe {
                readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut bytes))?;
                let value = bytes.cast::<u32>().read_unaligned();
                readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                Ok(value)
            }
        };
        let indexed = |key: (u64, u64)| LOOSE.read().unwrap().contains_key(&key);
        let named = (cell + MIB, MIB);
        // SAFETY: inside the writable reservation.
        unsafe { (at as *mut u32).write(0x1111_a5a5) };
        let outer = loose(cell, cell + 3 * MIB, false, false).context("the outer window")?;
        let (before, _) = within_counts();
        let inner = loose(at, at + 4, false, false).context("the ask inside it")?;
        let (chosen, standing) = within_counts();
        ensure!(std::sync::Arc::ptr_eq(&inner, &outer), "served from the outer window");
        ensure!(!indexed(named), "no window of its own was made");
        ensure!(chosen[0] == before[0] + 1 && chosen[1] == before[1] + MIB && standing >= 1, "counted: {before:?} {chosen:?}");
        ensure!(read(&inner)? == 0x1111_a5a5, "reads title memory at its offset in the outer window");
        // Title memory changes: the outer window is brought up to date.
        // SAFETY: inside the writable reservation.
        unsafe { (at as *mut u32).write(0x2222_5a5a) };
        ensure!(read(&inner)? == 0x2222_5a5a, "reads title memory as it is now");
        // A change of mapping over it takes only windows in place out.
        super::in_place_let_go(cell, WINDOW);
        ensure!(indexed(outer.span()) == outer.place.is_none(), "a copy stays over a change of mapping");
        // A longer window comes: the ask keeps the one it chose (its slot shows it).
        let longer = loose(cell, cell + 4 * MIB, false, false).context("a longer window")?;
        ensure!(!std::sync::Arc::ptr_eq(&longer, &outer), "another window");
        let again = loose(at, at + 4, false, false).context("the ask again")?;
        let (stood, _) = within_counts();
        ensure!(std::sync::Arc::ptr_eq(&again, &outer), "the choice stands");
        ensure!(stood[2] > chosen[2] && stood[0] == chosen[0], "answered from the standing choice: {chosen:?} {stood:?}");

        drop((again, longer));
        // Held by the ask alone, and not asked for: the sweep leaves it.
        let (outer_key, id) = (outer.span(), outer.id());
        drop(outer);
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle = || {
            std::thread::sleep(std::time::Duration::from_millis(idle_ms + 1_500));
            for _ in 0..6 {
                crate::frame::test_advance();
            }
            super::let_go_idle();
        };
        idle();
        ensure!(indexed(outer_key), "held by the ask it serves: not the sweep's after {idle_ms} ms");
        ensure!(!indexed((cell, 4 * MIB)), "the longer window, held by nothing, went");
        ensure!(read(&inner)? == 0x2222_5a5a, "still read through");
        // Let go of: the sweep takes it, and the choice ends.
        drop(inner);
        idle();
        ensure!(!indexed(outer_key), "held by nothing and not asked for {idle_ms} ms: the sweep's");
        // SAFETY: inside the writable reservation.
        unsafe { (at as *mut u32).write(0x3333_c3c3) };
        let own = loose(at, at + 4, false, false).context("the ask after its window went")?;
        let (ended, _) = within_counts();
        ensure!(own.id() != id && own.span() == named && indexed(named), "a window of its own, made anew");
        ensure!(ended[3] > stood[3], "the choice ended: {stood:?} {ended:?}");
        let value = read(&own)?;
        println!("FIXTURE within: idle {idle_ms} ms, counts {before:?} -> {chosen:?} -> {stood:?} -> {ended:?}, read {value:#x}");
        assert_eq!(value, 0x3333_c3c3, "the window made again reads title memory as it is now");
        Ok(())
    }
}

/// Test only (the cost fixture `port::tests::c4_cost_of_a_mapping_notice`):
/// a copy in place, an ordinary copy, and the tables filled and emptied.
#[cfg(test)]
pub(crate) fn bench_placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Arc<Shadow> {
    Arc::new(Shadow::placed(placed, start, len, window))
}

#[cfg(test)]
pub(crate) fn bench_ordinary(buffer: ID3D12Resource, data: *mut u8, start: u64, len: u64) -> Arc<Shadow> {
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Arc::new(Shadow::new(buffer, data, gpu, start, len))
}

#[cfg(test)]
pub(crate) fn bench_put_window(shadow: Arc<Shadow>) {
    let mut map = loose_write();
    placed_add(&shadow, shadow.len, true);
    map.insert((shadow.start, shadow.len), shadow);
}

#[cfg(test)]
pub(crate) fn bench_put_buffer(resource: usize, start: u64, len: u64, shadow: Option<Arc<Shadow>>) {
    let mut map = buffers();
    if let Some(s) = &shadow {
        placed_add(s, resource as u64, false);
    }
    map.insert((start, resource), Entry { end: start + len, shadow });
}

#[cfg(test)]
pub(crate) fn bench_in_place() -> usize {
    buffers_read().values().filter(|e| e.shadow.as_ref().is_some_and(|s| s.place.is_some())).count()
        + LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().filter(|s| s.place.is_some()).count()
}

#[cfg(test)]
pub(crate) fn bench_clear() -> Vec<Arc<Shadow>> {
    let mut all: Vec<Arc<Shadow>> = std::mem::take(&mut **loose_write()).into_values().collect();
    all.extend(std::mem::take(&mut **buffers()).into_values().filter_map(|e| e.shadow));
    for s in &all {
        placed_left(s);
    }
    all
}

#[cfg(test)]
mod prebuild_v2_backing_tests {
    use super::*;

    #[test]
    fn backing_identity_is_aba_free_and_pruned_on_unregister_and_drop_f07() {
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        // Part 1: unregister path (no GPU required) on a unique virtual address.
        let addr = 0x4200_0000_0000u64;
        let resource1 = 0x1111_0001usize;
        let resource2 = 0x1111_0002usize;
        let s1 = Shadow::unbacked(addr, std::ptr::null_mut(), PAGE as u64, false);
        let id1 = crate::prebuild_v2::ensure_backing_id(&s1);
        assert_eq!(id1, victory_prebuild::BackingId(s1.id()));
        {
            let mut map = buffers();
            map.insert(
                (addr, resource1),
                Entry {
                    end: addr + PAGE as u64,
                    shadow: Some(Arc::clone(&s1)),
                },
            );
        }
        let (before_s, before_i) = crate::prebuild_v2::tracked_backing_counts();
        assert!(before_s >= 1 && before_i >= 1);

        // Unregister S1 -> immediately removes S1 from SHADOWS + SPAN_INDEX.
        unregister(resource1, addr);
        let (after_s, after_i) = crate::prebuild_v2::tracked_backing_counts();
        assert!(
            after_s < before_s && after_i < before_i,
            "shadow::unregister must prune prebuild_v2 metadata (F-07)"
        );

        // Re-create S2 at the exact same guest VA -> strictly distinct BackingId (zero ABA!).
        let s2 = Shadow::unbacked(addr, std::ptr::null_mut(), PAGE as u64, false);
        let id2 = crate::prebuild_v2::ensure_backing_id(&s2);
        assert_ne!(id1, id2, "recreated shadow at reused guest VA must get distinct BackingId (F-07)");
        {
            let mut map = buffers();
            map.insert(
                (addr, resource2),
                Entry {
                    end: addr + PAGE as u64,
                    shadow: Some(Arc::clone(&s2)),
                },
            );
        }
        unregister(resource2, addr);

        // Part 2: real WARP D3D12 resource Drop path.
        if let Some(host) = crate::host::host()
            && let Some((buf, data)) = host.shared_buffer(PAGE as u64)
        {
            // SAFETY: live WARP buffer.
            let gpu = unsafe { buf.GetGPUVirtualAddress() };
            let real_shadow = Arc::new(Shadow::new(buf, data, gpu, addr + 0x10_0000, PAGE as u64));
            let _ = crate::prebuild_v2::ensure_backing_id(&real_shadow);
            let (with_real_s, with_real_i) = crate::prebuild_v2::tracked_backing_counts();
            drop(real_shadow);
            let (after_drop_s, after_drop_i) = crate::prebuild_v2::tracked_backing_counts();
            assert!(
                after_drop_s < with_real_s && after_drop_i < with_real_i,
                "Drop for Shadow must prune prebuild_v2 metadata (F-07)"
            );
        }
    }

    #[test]
    fn served_within_reuses_cross_cell_span_for_second_cell_and_unsized_ask_f08() {
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let cell0 = 0x5100_0000_0000u64;
        let cell1 = cell0 + WINDOW;
        let cross = Shadow::unbacked(cell0, std::ptr::null_mut(), 2 * WINDOW, false);
        let mut map = BTreeMap::new();
        map.insert((cell0, 2 * WINDOW), Arc::clone(&cross));
        MAX_LOOSE_LEN.fetch_max(2 * WINDOW, Ordering::Release);

        // (a) Second-cell sized ask inside cell1 MUST reuse `(cell0, 2 * WINDOW)`.
        let hit_cell1 = served_within(&map, (cell1, WINDOW), false, true)
            .expect("second-cell ask must reuse covering cross-cell span (F-08)");
        assert!(Arc::ptr_eq(&hit_cell1, &cross));

        // (b) Unsized root-view ask inside cell0 MUST reuse `(cell0, 2 * WINDOW)`.
        let hit_unsized = served_within(&map, (cell0, WINDOW), true, true)
            .expect("unsized ask must reuse covering cross-cell span under V2 (F-08)");
        assert!(Arc::ptr_eq(&hit_unsized, &cross));

        // (c) `within_counts()` must prune stale `WITHIN` entries under V2 even if
        // `VICTORY_WINDOW_WITHIN=0` (`(cell0, 2*WINDOW)` is not in global `LOOSE`).
        let _ = within_counts();
        let table = WITHIN.read().unwrap_or_else(|e| e.into_inner());
        assert!(
            !table.contains_key(&(cell1, WINDOW)) && !table.contains_key(&(cell0, WINDOW)),
            "within_counts() must prune dead entries under VICTORY_PREBUILD_V2=1 (F-08)"
        );
    }

    #[test]
    fn partial_overlap_gpu_landing_invalidates_sibling_shadow_freshness_f08() {
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let base = 0x5200_0000_0000u64;
        let len = 2 * PAGE as u64;
        // Overlapping pair sharing middle page `[base + PAGE, base + 2*PAGE)`:
        // s_ab covers [base, base + 2*PAGE), s_bc covers [base + PAGE, base + 3*PAGE).
        let s_ab = Shadow::unbacked(base, std::ptr::null_mut(), len, false);
        let s_bc = Shadow::unbacked(base + PAGE as u64, std::ptr::null_mut(), len, false);
        crate::prebuild_v2::register_shadow(&s_ab);
        crate::prebuild_v2::register_shadow(&s_bc);

        // Stamp `s_bc` fresh (both `copied.pages` and `copied.ranges`).
        {
            let mut copied = s_bc.copied.lock().unwrap_or_else(|e| e.into_inner());
            copied.pages.fill(9);
            copied.ranges[0] = ((base + PAGE as u64) as usize, (base + 3 * PAGE as u64) as usize, 9);
        }

        // GPU write lands in `s_ab` over the shared middle page `[PAGE, 2*PAGE)`.
        s_ab.note_landing(PAGE, 2 * PAGE);

        // Sibling `s_bc` MUST have its overlapping page 0 AND cached range invalidated!
        {
            let copied = s_bc.copied.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(
                copied.pages[0], 0,
                "overlapping page on sibling shadow must be marked stale on GPU landing (F-08)"
            );
            assert_eq!(
                copied.pages[1], 9,
                "non-overlapping page on sibling shadow should remain fresh"
            );
            assert_eq!(
                copied.ranges[0],
                (0, 0, 0),
                "overlapping cached whole-range freshness on sibling must be cleared (F-08)"
            );
        }

        crate::prebuild_v2::on_shadow_retired(s_ab.id());
        crate::prebuild_v2::on_shadow_retired(s_bc.id());
    }

    #[test]
    fn concurrent_backing_registration_and_retirement_has_zero_leak_n07() {
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        // Stress atomic single-lock BackingRegistry with 10,000 shadows across
        // 4 paired register/retire threads (8 OS threads total) continuously
        // racing `register_shadow` against `on_shadow_retired` on the same IDs.
        const PAIRS: usize = 4;
        const PER_PAIR: usize = 2_500;
        let base_va = 0x5600_0000_0000u64;
        let mut handles = Vec::with_capacity(PAIRS * 2);
        for p in 0..PAIRS {
            let (tx, rx) = std::sync::mpsc::channel::<(Arc<Shadow>, u64)>();
            handles.push(std::thread::spawn(move || {
                let _v2_reg = crate::prebuild_v2::ScopedPrebuildV2::enable();
                for i in 0..PER_PAIR {
                    let addr = base_va + ((p * PER_PAIR + i) as u64) * (PAGE as u64);
                    let s = Shadow::unbacked(addr, std::ptr::null_mut(), PAGE as u64, false);
                    let id = s.id();
                    let _ = tx.send((Arc::clone(&s), id));
                    crate::prebuild_v2::register_shadow(&s);
                }
            }));
            handles.push(std::thread::spawn(move || {
                let _v2_ret = crate::prebuild_v2::ScopedPrebuildV2::enable();
                let mut ids = Vec::with_capacity(PER_PAIR);
                while let Ok((_s, id)) = rx.recv() {
                    crate::prebuild_v2::on_shadow_retired(id);
                    ids.push(id);
                }
                // Second pass ensures any shadow whose `register_shadow` ran after
                // the racing retire is also cleanly retired before exit.
                for id in ids {
                    crate::prebuild_v2::on_shadow_retired(id);
                }
            }));
        }
        for h in handles {
            h.join().expect("worker panicked");
        }
        // Invariant: `shadows.len()` and `spans.len()` MUST ALWAYS stay strictly equal
        // (zero orphaned SPAN_INDEX entries under concurrent register/retire, N-07).
        let (shadows_len, spans_len) = crate::prebuild_v2::tracked_backing_counts();
        assert_eq!(
            shadows_len, spans_len,
            "atomic BackingRegistry must never orphan SPAN_INDEX entries (shadows={shadows_len}, spans={spans_len}, N-07)"
        );

        // Also verify `shadow::exact` registers its created shadow in `BACKINGS` (N-07).
        if crate::host::host().is_some() {
            let exact_va = 0x5900_0000_0010u64;
            if let Some(ex) = exact(exact_va, 4096) {
                let (s_after, i_after) = crate::prebuild_v2::tracked_backing_counts();
                assert_eq!(s_after, i_after);
                assert!(
                    s_after >= 1,
                    "shadow::exact must register its shadow in BACKINGS (N-07)"
                );
                // Clean up from EXACT cache so Drop/retire is verified too.
                EXACT
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .1
                    .remove(&(exact_va, 4096));
                drop(ex);
                let (s_done, i_done) = crate::prebuild_v2::tracked_backing_counts();
                assert_eq!(s_done, i_done);
            }
        }
    }
}

